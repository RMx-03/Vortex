"""Timing and memory contracts on a simulated asynchronous device; no inference packages."""

from contextlib import contextmanager, redirect_stderr, redirect_stdout
from dataclasses import replace
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

import test_reference_generation as fixtures

from vortex.executor import reference_manifest as manifest
from vortex.executor.reference_config import MODEL_ID, REVISION, ReferenceConfig
from vortex.executor.reference_loading import ReferenceLoadingError
from vortex.metrics import baseline_measurement as measurement
from vortex.metrics import trial_readings
from vortex.metrics.baseline_measurement import (
    GENERATION_INTERVAL, INTERVALS, PIPELINE_INTERVAL, LoadMeasurement, MeasurementError, TimingMemory,
    TrialMeasurement,
)

ROOT = Path(__file__).resolve().parents[2]
MIB = 1 << 20
EOS = (151645, 151643)
HOST_COST = 64.0  # Far above any generation interval, so timed host work is obvious.
PACKAGE_CHECK = fixtures.generation._dependencies  # The real one, before any test replaces it.
CPU = "Intel(R) Xeon(R) CPU @ 2.00GHz"
CPUINFO = "".join(f"processor\t: {index}\nmodel\t\t: 85\nmodel name\t: {CPU}\nflags\t\t: fpu vme\n\n"
                  for index in range(2))
STAT = "cpu  40 1 20 900 5 0 2 7 0 0 99\ncpu0 40 1 20 900 5 0 2 7 0 0\nintr 12 0\n"
TICKS = {"user": 40, "nice": 1, "system": 20, "idle": 900, "iowait": 5, "irq": 0, "softirq": 2, "steal": 7,
         "guest": 0, "guest_nice": 0}
GPU_UUID = "00000000-1111-2222-3333-444444444444"
GPU_STATE = {"gpu_sm_clock_mhz": 1000, "gpu_temperature_celsius": 50, "gpu_throttle_reasons": 2**40 + 4}
NO_GPU_STATE = dict.fromkeys(GPU_STATE)
LOAD = {"asset_source": "local_cache", "asset_acquisition_and_verification_seconds": 7.0,
        "tokenizer_and_config_seconds": 3.0, "model_load_seconds": 28.0}
PROFILES = {"windows-cpu": ("cpu", "float32", "2.10.0+cpu"),
            "t4-fp16": ("cuda:0", "float16", "2.10.0+cu126")}


class Device:
    """torch.cuda double: queued work costs time only once synchronized.

    Freed bytes leave the live count but stay in a pool grown in 2 MiB segments.
    """

    def __init__(self):
        self.now, self.pending, self.fault = 100.0, 0.0, None
        self.live = self.pool = self.peak_live = self.peak_pool = 0
        self.events = []
        self.allocate(MIB)  # Resident weights.

    def clock(self):
        self.events.append("clock")
        return self.now

    def submit(self, host, work):
        self.now += host
        self.pending += work

    def allocate(self, size):
        self.live += size
        self.pool = max(self.pool, -(-self.live // (2 * MIB)) * 2 * MIB)
        self.peak_live, self.peak_pool = max(self.peak_live, self.live), max(self.peak_pool, self.pool)

    def free(self, size):
        self.live -= size

    def record(self, event, device):
        if device != "cuda:0":
            raise AssertionError("wrong device selected")
        self.events.append(event)

    def synchronize(self, device):
        self.record("synchronize", device)
        if self.fault:
            raise self.fault
        self.now += self.pending
        self.pending = 0.0

    def reset_peak_memory_stats(self, device):
        self.record("reset", device)
        self.peak_live, self.peak_pool = self.live, self.pool

    def memory_allocated(self, device):
        self.record("read", device)
        return self.live

    def memory_reserved(self, device):
        self.record("read", device)
        return self.pool

    def max_memory_allocated(self, device):
        self.record("read", device)
        return self.peak_live

    def max_memory_reserved(self, device):
        self.record("read", device)
        return self.peak_pool

    def mem_get_info(self, device):
        return 15 * 1024 * MIB, 16 * 1024 * MIB

    def get_device_name(self, index):
        return "Tesla T4"

    def get_device_properties(self, device):
        return SimpleNamespace(uuid=GPU_UUID)


class Driver:
    """libnvidia-ml double for one GPU: fills the result that the caller passes by reference."""

    def __init__(self, gpu):
        self.gpu, self.status = gpu, {}
        self.answers = {"nvmlDeviceGetClockInfo": ((1,), 1000), "nvmlDeviceGetTemperature": ((0,), 50),
                        "nvmlDeviceGetCurrentClocksEventReasons": ((), 2**40 + 4)}

    def nvmlInit_v2(self):
        return self.status.get("nvmlInit_v2", 0)

    def nvmlDeviceGetHandleByUUID(self, uuid, handle):
        if uuid != f"GPU-{GPU_UUID}".encode("ascii"):
            return 6  # NVML_ERROR_NOT_FOUND
        handle._obj.value = 1
        return 0

    def __getattr__(self, name):
        if name not in self.answers:
            raise AttributeError(name)
        selector, answer = self.answers[name]

        def query(device, *arguments):
            if (device.value, arguments[:-1]) != (1, selector):
                raise AssertionError("wrong device or selector")
            self.gpu.events.append("driver")
            self.gpu.now += HOST_COST
            arguments[-1]._obj.value = answer
            return self.status.get(name, 0)
        return query


class SlowTensor(fixtures.Tensor):
    def __init__(self, gpu, rows, device):
        super().__init__(rows, device=device)
        self.gpu = gpu

    def tolist(self):
        self.gpu.now += HOST_COST
        return super().tolist()


class Host(fixtures.Boundary):
    """The real CLI and generation path above a simulated model, decoder and device."""

    CACHE_BYTES = 3 * MIB

    def __init__(self, profile="t4-fp16"):
        super().__init__()
        self.gpu, self.attempts = Device(), 0
        self.outputs = [21, 151643]
        self.on_attempt = lambda attempt, cache: None
        self.on_check = lambda loaded: None
        self.on_prepare = lambda: None
        self.on_decode = lambda: None
        self.stat, self.driver = STAT, Driver(self.gpu)
        self.cpuinfo, self.cpus, self.load = CPUINFO, 2, (.41, .52, .36)
        self.profile = profile
        device, dtype, version = PROFILES[profile]
        self.torch.cuda = self.gpu
        observed = {"python_version": "3.11.18", "python_build": ["fixture", "date"],
            "implementation": "CPython", "platform_build": "synthetic", "machine": "x86_64",
            "packages": {"torch": version, "transformers": "4.53.3"},
            "wheel_hashes": {"torch": "1" * 64, "transformers": "2" * 64}, "torch_git_version": "fixture",
            "glibc_version": None, "compute_capability": [7, 5], "driver_version": "580.95.5",
            "cuda_runtime": "12.6"}
        self.loaded = replace(self.loaded, device=device, dtype=dtype,
            config=ReferenceConfig(MODEL_ID, REVISION, REVISION, profile, device, dtype, max_new_tokens=2),
            assets=dict(manifest._KNOWN_ASSETS, tokenizer_assets_sha256="3" * 64, weights_sha256="4" * 64),
            environment=dict(self.loaded.environment, profile_id=profile, observation=observed), load_timing=LOAD)
        self.model.parameters = lambda: [SimpleNamespace(numel=lambda: MIB // 2, element_size=lambda: 2)]
        self.prompt = replace(self.prompt, input_ids=fixtures.Tensor([[11, 12, 13]], device=device),
                              attention_mask=fixtures.Tensor([[1, 1, 1]], device=device))

    def generate(self, **kwargs):
        if not self.active:
            raise AssertionError("model called outside inference mode")
        self.attempts += 1
        cache = kwargs["past_key_values"]
        cache.length = 3 + len(self.outputs) - 1
        self.gpu.allocate(self.CACHE_BYTES)
        weakref.finalize(cache, self.gpu.free, self.CACHE_BYTES)
        self.on_attempt(self.attempts, cache)
        self.gpu.submit(*((2.25, 0.0) if self.loaded.device == "cpu" else (.25, 2.0)))
        return SimpleNamespace(past_key_values=cache,
            sequences=SlowTensor(self.gpu, [[11, 12, 13] + self.outputs], self.loaded.device))

    def decode(self, ids, **kwargs):
        self.gpu.now += HOST_COST
        self.on_decode()
        return super().decode(ids, **kwargs)

    def installed(self):
        """A package check that costs host time, so a check inside an interval would lengthen it."""
        backend = SimpleNamespace(GenerationConfig=fixtures.GenerationConfig, DynamicCache=fixtures.Cache)

        def check(loaded):
            self.gpu.events.append("check")
            self.gpu.now += HOST_COST
            self.on_check(loaded)
            return backend
        return patch.object(fixtures.generation, "_dependencies", side_effect=check)

    def read_text(self, path, encoding):
        if path == Path("/proc/stat"):
            self.gpu.events.append("stat")
            self.gpu.now += HOST_COST
            text = self.stat
        elif path == Path("/proc/cpuinfo"):
            text = self.cpuinfo
        else:
            raise AssertionError("unexpected host file")
        if text is None:
            raise FileNotFoundError
        return text

    def process_time(self):
        """Processor time that passes at half the speed of the clock."""
        self.gpu.events.append("process")
        return self.gpu.now / 2

    def open_library(self, name):
        if self.driver is None or name != "libnvidia-ml.so.1":
            raise OSError
        return self.driver

    def load_average(self):
        if self.load is None:
            raise OSError
        return self.load

    @contextmanager
    def load_averages(self):
        """Replace os.getloadavg, or remove it when load_average is None, as on Windows."""
        with patch.object(os, "getloadavg", self.load_average, create=True):
            if self.load_average is None:
                del os.getloadavg
            try:
                yield
            finally:
                os.getloadavg = None  # patch can undo only a name that exists.

    @contextmanager
    def session(self, cli, load=None):
        """Replace the model, device, clock and host below the real measuring code."""
        def prepare(loaded, messages, config):
            self.gpu.events.append("prepare")
            self.gpu.now += HOST_COST
            self.on_prepare()
            return replace(self.prompt, messages_sha256=manifest.canonical_digest({"messages": messages}))
        self.determinism = {"seed": 0, "pythonhashseed": "0", "cublas_workspace_config": ":4096:8",
            "cudnn_benchmark": False, "allow_tf32_matmul": False, "allow_tf32_cudnn": False,
            "deterministic_algorithms": True}
        with self.installed(), patch.object(cli, "load_reference", side_effect=load, return_value=self.loaded), \
                patch.object(cli, "prepare_prompt", side_effect=prepare), \
                patch.object(cli, "configure_determinism", return_value=self.determinism), \
                patch.object(cli, "time", SimpleNamespace(perf_counter=self.gpu.clock)), \
                patch.object(trial_readings.time, "process_time", self.process_time), \
                patch.object(trial_readings.ctypes, "CDLL", self.open_library), \
                patch.object(Path, "read_text", autospec=True, side_effect=self.read_text), \
                patch.object(os, "cpu_count", return_value=self.cpus), \
                self.load_averages(), \
                patch.dict(sys.modules, {"torch": None if self.profile == "windows-cpu" else self.torch}), \
                patch.dict(os.environ, {"PYTHONHASHSEED": "0", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}):
            yield

    def run_cli(self, cli, *extra, load=None):
        out, error = io.StringIO(), io.StringIO()
        with self.session(cli, load), redirect_stdout(out), redirect_stderr(error):
            code = cli.main(["--profile", self.profile, "--source-sha", "1" * 40, "--max-new-tokens", "2",
                             "--workload", "A", *extra])
        return code, [json.loads(line) for line in out.getvalue().splitlines()], error.getvalue()


class MeasurementCase(unittest.TestCase):
    def assert_code(self, code, operation):
        with self.assertRaises(MeasurementError) as caught:
            operation()
        self.assertEqual(caught.exception.code, code)


class ObserverTests(MeasurementCase):
    def setUp(self):
        self.gpu = Device()

    def measure(self, operation, device="cuda:0", **options):
        with patch.dict(sys.modules, {"torch": SimpleNamespace(cuda=self.gpu)}):
            return measurement.measure_generation(operation, device=device, clock=self.gpu.clock, **options)

    def request(self, size):
        """An operation that queues 2 s of work and frees its workspace on return."""
        def operation():
            self.gpu.events.append("operation")
            self.gpu.allocate(size)
            self.gpu.submit(.25, 2.0)
            self.gpu.free(size)
            return "raw"
        return operation

    def test_sync_start_operation_sync_end_order(self):
        self.gpu.submit(0.0, 5.0)  # Earlier work must drain before the interval.
        raw, timing = self.measure(self.request(MIB))
        self.assertEqual(raw, "raw")
        self.assertEqual(timing.wall_seconds, 2.25)
        events = self.gpu.events
        self.assertEqual([event for event in events if event != "read"],
                         ["synchronize", "reset", "clock", "operation", "synchronize", "clock"])
        start = events.index("clock")
        self.assertEqual(events[start:events.index("clock", start + 1)], ["clock", "operation", "synchronize"])

    def test_readings_stay_next_to_the_clock_and_outside_the_interval(self):
        def observe(moment):
            self.gpu.events.append(moment)
            self.gpu.now += HOST_COST
        for device, seconds in (("cuda:0", 2.25), ("cpu", .25)):
            with self.subTest(device=device):
                self.gpu.events.clear()
                _, timing = self.measure(self.request(MIB), device, observe=observe)
                self.assertEqual(timing.wall_seconds, seconds)
                events = [event for event in self.gpu.events if event != "read"]
                synchronized = ["synchronize"] * (device != "cpu")
                self.assertEqual(events, [*synchronized, *["reset"] * len(synchronized), "before", "clock",
                                          "operation", *synchronized, "clock", "after"])
                if device != "cpu":
                    # The baseline is read before the readings, and the peaks after them.
                    self.assertEqual([self.gpu.events[index] for index in (1, 2, -2, -1)], ["read"] * 4)

    def test_failed_operation_or_reading_releases_the_output(self):
        moments, refs = [], []

        def fail():
            raise RuntimeError
        with self.assertRaises(RuntimeError):
            self.measure(fail, observe=moments.append)
        self.assertEqual(moments, ["before"])

        def operation():
            raw = fixtures.Cache()
            refs.append(weakref.ref(raw))
            return raw

        def interrupt(moment):
            if moment == "after":
                raise KeyboardInterrupt
        for device in ("cuda:0", "cpu"):
            retained = None
            try:
                self.measure(operation, device, observe=interrupt)
            except KeyboardInterrupt as error:
                retained = error
            self.assertIsNotNone(retained.__traceback__)
            self.assertIsNone(refs[-1]())

    def test_reset_after_warmup(self):
        _, warmup = self.measure(self.request(8 * MIB))
        _, measured = self.measure(self.request(2 * MIB))
        self.assertEqual(warmup.absolute_peak_allocated_bytes, 9 * MIB)
        self.assertEqual(measured.absolute_peak_allocated_bytes, 3 * MIB)
        # The allocator keeps the warmup pool; resetting statistics cannot shrink it.
        self.assertEqual(measured.baseline_reserved_bytes, 10 * MIB)

    def test_absolute_peak_not_added_to_baseline(self):
        _, timing = self.measure(self.request(3 * MIB))
        self.assertEqual((timing.baseline_allocated_bytes, timing.absolute_peak_allocated_bytes), (MIB, 4 * MIB))
        record = TrialMeasurement("success", timing, 2, 2).as_record()
        self.assertEqual(record["timing"]["absolute_peak_allocated_bytes"], 4 * MIB)
        self.assertEqual(record["peak_minus_baseline_allocated_bytes"], 3 * MIB)

    def test_reserved_and_allocated_separate(self):
        _, timing = self.measure(self.request(2 * MIB))
        self.assertEqual((timing.baseline_allocated_bytes, timing.baseline_reserved_bytes), (MIB, 2 * MIB))
        self.assertEqual((timing.absolute_peak_allocated_bytes, timing.absolute_peak_reserved_bytes),
                         (3 * MIB, 4 * MIB))

    def test_zero_duration_invalid(self):
        for end in (5.0, 4.0, float("nan"), float("inf")):
            for device in ("cpu", "cuda:0"):
                with self.subTest(end=end, device=device):
                    self.gpu.clock = iter((5.0, end)).__next__
                    self.assert_code("INVALID_DURATION", lambda: self.measure(self.request(MIB), device))

    def test_missing_or_inconsistent_memory_is_invalid(self):
        for name in ("memory_allocated", "memory_reserved", "max_memory_allocated", "max_memory_reserved"):
            # PyTorch itself reports a missing counter as zero.
            for reading in (0, None, -1, 1.5):
                with self.subTest(name=name, reading=reading), \
                        patch.object(self.gpu, name, return_value=reading):
                    self.assert_code("INVALID_MEMORY", lambda: self.measure(self.request(MIB)))
        for memory in ((4, 8, 3, 8), (4, 8, 6, 7), (4, 3, 4, 8), (4, 8, 9, 8), (0, 8, 6, 8), (0, 0, 0, 0)):
            with self.subTest(memory=memory):
                self.assert_code("INVALID_MEMORY", lambda: TimingMemory(1.0, *memory))

    def test_failed_synchronize_releases_output_while_error_is_held(self):
        refs = []

        def operation():
            raw = fixtures.Cache()
            refs.append(weakref.ref(raw))
            self.gpu.fault = RuntimeError("synthetic device fault")
            return raw
        # assertRaises would clear the traceback frames that this test must keep.
        retained = None
        try:
            self.measure(operation)
        except RuntimeError as error:
            retained = error
        self.assertIs(retained, self.gpu.fault)
        self.assertIsNotNone(retained.__traceback__)
        self.assertIsNone(refs[0]())

    def test_cpu_has_no_gpu_fields_and_cuda_never_falls_back(self):
        with patch.dict(sys.modules, {"torch": None}):
            _, timing = measurement.measure_generation(self.request(MIB), device="cpu", clock=self.gpu.clock)
            self.assertEqual(timing, TimingMemory(.25, None, None, None, None))
            self.assertEqual(self.gpu.events, ["clock", "operation", "clock"])
            with self.assertRaises(ImportError):
                measurement.measure_generation(self.request(MIB), device="cuda:0", clock=self.gpu.clock)
        for device in ("cuda", "cuda:1", "mps", None):
            self.assert_code("INVALID_DEVICE", lambda: self.measure(self.request(MIB), device))
        self.assertEqual(self.gpu.events.count("operation"), 1)


class TrialTests(MeasurementCase):
    def test_eos_only_useful_count_zero(self):
        for eos in EOS:
            self.assertEqual(measurement.count_useful_tokens((eos,), EOS), 0)
            self.assertEqual(measurement.count_useful_tokens((21, eos), EOS), 1)
        self.assertEqual(measurement.count_useful_tokens((21, 22), EOS), 2)
        self.assertEqual(TrialMeasurement("success", TimingMemory(2.0), 1, 0).useful_tokens_per_second, 0.0)
        self.assertEqual(TrialMeasurement("success", TimingMemory(2.0), 5, 4).useful_tokens_per_second, 2.0)

    def test_failed_trial_no_successful_rate(self):
        success = TrialMeasurement("success", TimingMemory(2.0), 5, 4)
        for outcome in ("failed", "interrupted"):
            trial = TrialMeasurement(outcome)
            self.assertFalse(trial.complete)
            self.assertIsNone(trial.useful_tokens_per_second)
            self.assertIsNone(trial.as_record()["useful_tokens_per_second"])
            summary = measurement.summarize_trials([success, trial])
            self.assertEqual((summary["attempted"], summary["completed"]), (2, 1))
            self.assertEqual(summary["aggregate_useful_tokens_per_second"], 2.0)
            for evidence in ((TimingMemory(2.0), None, None), (None, 5, None), (None, None, 4),
                             (TimingMemory(2.0), 5, 4)):
                self.assert_code("INVALID_TRIAL", lambda: TrialMeasurement(outcome, *evidence))

    def test_success_requires_timing_and_consistent_counts(self):
        timing = TimingMemory(2.0)
        for evidence in ((None, 5, 4), (timing, None, None), (timing, 0, 0), (timing, 5, 3), (timing, 5, 6),
                         (timing, True, 0), (timing, 1, -1)):
            with self.subTest(evidence=evidence):
                self.assert_code("INVALID_TRIAL", lambda: TrialMeasurement("success", *evidence))
        self.assert_code("INVALID_TRIAL", lambda: TrialMeasurement("complete", timing, 5, 4))

    def test_no_token_times_means_unavailable(self):
        for generated, useful in ((1, 0), (32, 32)):
            record = TrialMeasurement("success", TimingMemory(2.0), generated, useful).as_record()
            self.assertIsNone(record["ttft_seconds"])
            self.assertIsNone(record["tpot_seconds"])

    def test_summary_aggregates_totals_and_needs_three_completed(self):
        trials = [TrialMeasurement("success", TimingMemory(seconds), 2, useful)
                  for seconds, useful in ((1.0, 2), (4.0, 2), (1.0, 1))]
        summary = measurement.summarize_trials(trials)
        self.assertEqual(summary["wall_seconds"], {"min": 1.0, "median": 1.0, "max": 4.0})
        self.assertEqual(summary["aggregate_useful_tokens_per_second"], 5 / 6)
        self.assertEqual((summary["planned"], summary["completed"], summary["complete"]), (5, 3, True))
        self.assertFalse(measurement.summarize_trials(trials[:2])["complete"])
        empty = measurement.summarize_trials([])
        self.assertEqual((empty["complete"], empty["wall_seconds"],
                          empty["aggregate_useful_tokens_per_second"]), (False, None, None))

    def test_summary_rate_is_the_same_on_every_python(self):
        # sum() gives 9.999999999999998 here before Python 3.12.
        trials = [TrialMeasurement("success", TimingMemory(seconds), 2, 2) for seconds in (.1, .2, .3)]
        self.assertEqual(measurement.summarize_trials(trials)["aggregate_useful_tokens_per_second"], 10.0)

    def test_trials_of_different_intervals_are_never_summarized_together(self):
        generation = TrialMeasurement("success", TimingMemory(2.0), 5, 4)
        pipeline = TrialMeasurement("success", TimingMemory(3.0), 5, 4, PIPELINE_INTERVAL)
        self.assertEqual([trial.as_record()["interval"] for trial in (generation, pipeline)], list(INTERVALS))
        self.assertEqual(measurement.summarize_trials([pipeline], interval=PIPELINE_INTERVAL)["interval"],
                         PIPELINE_INTERVAL)
        for interval in INTERVALS:
            self.assert_code("INVALID_TRIAL",
                             lambda: measurement.summarize_trials([generation, pipeline], interval=interval))
        self.assert_code("INVALID_TRIAL", lambda: TrialMeasurement("failed", interval="service"))

    def test_load_measurement_needs_three_positive_times_and_a_known_source(self):
        for name in LOAD:
            for value in ("unknown", None) if name == "asset_source" else (0.0, -1.0, float("nan"), None, True):
                with self.subTest(name=name, value=value):
                    self.assert_code("INVALID_LOAD" if name == "asset_source" else "INVALID_DURATION",
                                     lambda: LoadMeasurement(**dict(LOAD, **{name: value})))


class ReadingTests(unittest.TestCase):
    def read(self, host, moment="before", uuid=f"GPU-{GPU_UUID}"):
        with patch.object(trial_readings.time, "process_time", host.process_time), \
                patch.object(trial_readings.ctypes, "CDLL", host.open_library), \
                patch.object(Path, "read_text", autospec=True, side_effect=host.read_text):
            return trial_readings.open_readings(uuid)(moment)

    def test_process_time_is_read_closest_to_the_clock(self):
        for moment, step in (("before", 1), ("after", -1)):
            host = Host()
            result = self.read(host, moment)
            self.assertEqual({key: result[key] for key in (*GPU_STATE, "system_cpu_ticks")},
                             {**GPU_STATE, "system_cpu_ticks": TICKS})
            self.assertEqual(host.gpu.events[::step], ["driver"] * 3 + ["stat", "process"])

    def test_unusable_processor_counters_are_unavailable(self):
        for text in (None, "", "\n", "cpu\n", "cpu0 1 2 3 4 5 6 7 8 9 10\n", "cpu 1 2 3 4 5 6 7 8 9\n",
                     "cpu 1 2 3 4 5 6 7 x 9 10\n", "cpu 1 2 3 -4 5 6 7 8 9 10\n", "cpu  0 0 0 0 0 0 0 0 0 0\n"):
            with self.subTest(text=text):
                host = Host()
                host.stat = text
                result = self.read(host)
                self.assertIsNone(result["system_cpu_ticks"])
                self.assertEqual(result["gpu_sm_clock_mhz"], 1000)

    def test_missing_driver_or_gpu_is_unavailable(self):
        missing = Host()
        missing.driver = None
        refused = Host()
        refused.driver.status["nvmlInit_v2"] = 9
        old = Host()
        old.driver = SimpleNamespace()  # A library without the needed functions.
        for host, uuid in ((missing, f"GPU-{GPU_UUID}"), (refused, f"GPU-{GPU_UUID}"), (old, f"GPU-{GPU_UUID}"),
                           (Host(), "GPU-None"), (Host(), None)):
            result = self.read(host, uuid=uuid)
            self.assertEqual({key: result[key] for key in GPU_STATE}, NO_GPU_STATE)
            self.assertEqual(result["system_cpu_ticks"], TICKS)

    def test_one_failed_gpu_reading_leaves_the_others(self):
        for name, function in zip(GPU_STATE, Host().driver.answers):
            failed, missing = Host(), Host()
            failed.driver.status[function] = 3
            del missing.driver.answers[function]
            for host in (failed, missing):
                result = self.read(host)
                self.assertEqual({key: result[key] for key in GPU_STATE}, dict(GPU_STATE, **{name: None}))


class MeasuredCLITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("measured_baseline_cli", ROOT / "benchmarks/run_baseline.py")
        cls.cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.cli)

    def measured(self, host, interval=GENERATION_INTERVAL):
        """Run one workload; return its exit code, one series with its summary, and stderr.

        The generation series always comes first, complete before the other one starts.
        """
        code, (load, *lines), error = host.run_cli(self.cli, "--execute", "--measure")
        self.assertEqual(load, {"measurement_schema_version": 3, "kind": "load", "session_id": load["session_id"],
                                **LOAD})
        found = {}
        for name in INTERVALS:
            series = [line for line in lines
                      if (line if line["kind"] == "summary" else line["measurement"])["interval"] == name]
            if series:
                self.assertEqual([line["kind"] for line in series], ["trial"] * (len(series) - 1) + ["summary"], error)
                found[name] = series
            for line in series[:-1]:
                manifest.validate_manifest(line["manifest"])
        self.assertEqual(lines, [line for series in found.values() for line in series])
        self.assertEqual({line["measurement_schema_version"] for line in lines}, {3})
        self.assertEqual(found[GENERATION_INTERVAL][-1]["session_id"], load["session_id"])
        return code, found[interval][:-1], found[interval][-1], error

    def test_warmups_and_five_trials_are_retained_and_summarized(self):
        host = Host()

        def slow_warmup(attempt, cache):
            if attempt <= 2:
                host.gpu.submit(8.0, 0.0)
        host.on_attempt = slow_warmup
        code, trials, summary, error = self.measured(host)
        self.assertEqual((code, error), (0, ""))
        self.assertEqual([(line["phase"], line["index"]) for line in trials],
                         [("warmup", 1), ("warmup", 2)] + [("measured", index) for index in range(1, 6)])
        self.assertEqual([line["measurement"]["timing"]["wall_seconds"] for line in trials],
                         [10.25] * 2 + [2.25] * 5)
        provenance = [line["manifest"]["provenance"] for line in trials]
        self.assertEqual(len({item["run_id"] for item in provenance}), 7)
        self.assertEqual({item["session_id"] for item in provenance}, {summary["session_id"]})
        for line in trials:
            result, timing = line["measurement"], line["measurement"]["timing"]
            self.assertIs(line["manifest"]["complete"], True)
            self.assertEqual(result["interval"], "generate_raw_reference")
            self.assertEqual(line["manifest"]["outputs"]["generated_ids"], [21, 151643])
            self.assertEqual((result["generated_tokens"], result["useful_tokens"]), (2, 1))
            self.assertEqual((result["ttft_seconds"], result["tpot_seconds"]), (None, None))
            # A cache kept from an earlier trial would raise this baseline.
            self.assertEqual(timing["baseline_allocated_bytes"], MIB)
            self.assertEqual(timing["absolute_peak_allocated_bytes"], MIB + host.CACHE_BYTES)
            self.assertEqual(line["device_memory_before"],
                             {"free_bytes": 15 * 1024 * MIB, "total_bytes": 16 * 1024 * MIB})
            self.assertEqual(line["host_before"], {"cpu_model": CPU, "logical_cpus": 2, "load_average_1m": .41})
            self.assertEqual(line["attention_implementation"], "eager")
        self.assertEqual((summary["attempted"], summary["completed"], summary["complete"]), (5, 5, True))
        self.assertIsNone(summary["error_code"])
        self.assertEqual(summary["wall_seconds"], {"min": 2.25, "median": 2.25, "max": 2.25})
        self.assertEqual(summary["aggregate_useful_tokens_per_second"], 5 / 11.25)

    def test_host_materialization_after_timer_end(self):
        host = Host()
        start = host.gpu.now
        _, trials, _, _ = self.measured(host)
        self.assertEqual({line["measurement"]["timing"]["wall_seconds"] for line in trials}, {2.25})
        # One package check, one ID transfer, two decodes and two sets of four readings per trial really happened,
        # outside the intervals. The pipeline trials repeat them and prepare the prompt again.
        self.assertEqual(host.gpu.now - start, 14 * (2.25 + 12 * HOST_COST) + 8 * HOST_COST)

    def test_package_check_ends_before_each_clock_starts(self):
        for profile in PROFILES:
            with self.subTest(profile=profile):
                host = Host(profile)
                self.assertEqual(self.measured(host)[0], 0)
                self.assertEqual([event for event in host.gpu.events if event in ("check", "clock")],
                                 ["check", "clock", "clock"] * 14)

    def test_failed_package_check_stops_before_its_trial_is_timed(self):
        mismatch = ReferenceLoadingError("ENVIRONMENT_MISMATCH")
        for changed, attempted, error, code, exit_code, outcome in (
                (1, 0, mismatch, "ENVIRONMENT_MISMATCH", 3, "failed"),
                (4, 2, mismatch, "ENVIRONMENT_MISMATCH", 3, "failed"),
                (1, 0, KeyboardInterrupt(), "INTERRUPTED", 130, "interrupted"),
                (4, 2, KeyboardInterrupt(), "INTERRUPTED", 130, "interrupted")):
            with self.subTest(changed=changed, code=code):
                host = Host()

                def check(loaded):
                    if host.gpu.events.count("check") == changed:
                        PACKAGE_CHECK(loaded)
                host.on_check = check
                with patch.object(fixtures.generation, "_import_origins", side_effect=error):
                    status, trials, summary, stderr = self.measured(host)
                self.assertEqual((status, json.loads(stderr)["error_code"]), (exit_code, code))
                self.assertEqual([line["error_code"] for line in trials], [None] * (changed - 1) + [code])
                self.assertEqual((trials[-1]["measurement"]["outcome"], trials[-1]["manifest"]["complete"]),
                                 (outcome, False))
                self.assertEqual((host.attempts, host.gpu.events.count("clock")), (changed - 1, 2 * (changed - 1)))
                self.assertEqual((summary["attempted"], summary["error_code"]), (attempted, code))

    def test_unavailable_host_values_are_null(self):
        def stop(attempt, cache):
            raise RuntimeError  # One failed trial is enough, and it must keep its host values.
        other = CPUINFO.replace(CPU, "Another CPU", 1)
        for cpuinfo, cpus, load, expected in (
                (None, None, None, (None, None, None)), ("", 2, (0.0, 0.0, 0.0), (None, 2, 0.0)),
                ("model name\t: unknown\n", 2, None, (None, 2, None)), ("model name\t:\n", 2, None, (None, 2, None)),
                (other, 2, None, (None, 2, None)), (CPUINFO, None, (.41, .52, .36), (CPU, None, .41))):
            with self.subTest(expected=expected, cpuinfo=cpuinfo):
                host = Host()
                host.on_attempt, host.cpuinfo, host.cpus, host.load = stop, cpuinfo, cpus, load
                _, trials, _, _ = self.measured(host)
                self.assertEqual([line["host_before"] for line in trials],
                                 [dict(zip(("cpu_model", "logical_cpus", "load_average_1m"), expected))])

    def test_platform_without_a_load_average_function_records_null(self):
        original, present = vars(os).get("getloadavg"), []
        host = Host()
        host.load_average = None
        host.on_check = lambda loaded: present.append(hasattr(os, "getloadavg"))
        code, trials, _, error = self.measured(host)
        self.assertEqual((code, present), (0, [False] * 14), error)
        self.assertEqual([line["host_before"]["load_average_1m"] for line in trials], [None] * 7)
        self.assertIs(vars(os).get("getloadavg"), original)

    def test_observed_attention_setting_is_recorded_when_it_is_refused(self):
        host = Host()
        host.model.config._attn_implementation = "sdpa"
        _, trials, _, _ = self.measured(host)
        self.assertEqual([(line["error_code"], line["attention_implementation"]) for line in trials],
                         [("INVALID_CONFIG", "sdpa")])

    def test_failure_stops_the_series_and_keeps_every_attempt(self):
        for attempt, error, code, exit_code, measured, completed in (
                (1, RuntimeError("sensitive"), "GENERATION_FAILED", 3, 0, 0),
                (4, KeyboardInterrupt(), "INTERRUPTED", 130, 2, 1),
                (6, MemoryError("sensitive"), "OUT_OF_MEMORY", 3, 4, 3)):
            with self.subTest(code=code):
                host = Host()

                def fail(current, cache):
                    if current == attempt:
                        raise error
                host.on_attempt = fail
                status, trials, summary, stderr = self.measured(host)
                self.assertEqual((status, json.loads(stderr)["error_code"]), (exit_code, code))
                self.assertEqual((host.attempts, len(trials)), (attempt, attempt))
                self.assertEqual([line["error_code"] for line in trials], [None] * (attempt - 1) + [code])
                last = trials[-1]
                self.assertIs(last["manifest"]["complete"], False)
                self.assertIs(last["measurement"]["complete"], False)
                self.assertIsNone(last["measurement"]["timing"])
                self.assertIsNone(last["measurement"]["useful_tokens_per_second"])
                self.assertEqual((summary["attempted"], summary["completed"], summary["complete"]),
                                 (measured, completed, completed >= 3))
                self.assertEqual(summary["error_code"], code)
                self.assertEqual(summary["wall_seconds"],
                                 {"min": 2.25, "median": 2.25, "max": 2.25} if completed else None)
                self.assertNotIn("sensitive", json.dumps(trials) + stderr)

    def test_device_fault_while_waiting_is_a_failed_trial(self):
        host = Host()

        def fault(attempt, cache):
            if attempt == 3:
                host.gpu.fault = RuntimeError("sensitive device state")
        host.on_attempt = fault
        status, trials, summary, stderr = self.measured(host)
        self.assertEqual((status, trials[-1]["error_code"], len(trials)), (3, "REQUEST_FAILED", 3))
        self.assertEqual((summary["attempted"], summary["completed"]), (1, 0))
        self.assertNotIn("sensitive", stderr)

    def test_retained_cache_invalidates_the_trial(self):
        host, kept = Host(), []
        host.on_attempt = lambda attempt, cache: kept.append(cache)
        status, trials, _, _ = self.measured(host)
        self.assertEqual((status, len(trials), trials[0]["error_code"]), (3, 1, "RETAINED_CACHE"))

    def test_changed_repeat_output_invalidates_the_series(self):
        # At attempt 6, three measured trials have already succeeded.
        for attempt, measured, completed in ((4, 2, 1), (6, 4, 3)):
            with self.subTest(attempt=attempt):
                host = Host()

                def drift(current, cache):
                    if current == attempt:
                        host.outputs = [22, 151643]
                host.on_attempt = drift
                status, trials, summary, _ = self.measured(host)
                self.assertEqual((status, len(trials), trials[-1]["error_code"]), (3, attempt, "OUTPUT_MISMATCH"))
                self.assertIs(trials[-1]["manifest"]["complete"], False)
                self.assertEqual((summary["attempted"], summary["completed"]), (measured, completed))
                self.assertEqual((summary["error_code"], summary["complete"]), ("OUTPUT_MISMATCH", False))
                self.assertIsNone(summary["wall_seconds"])
                self.assertIsNone(summary["aggregate_useful_tokens_per_second"])

    def test_prompt_to_text_series_is_separate_and_covers_the_whole_request(self):
        host = Host()
        code, trials, summary, error = self.measured(host, PIPELINE_INTERVAL)
        self.assertEqual((code, error), (0, ""))
        self.assertEqual([(line["phase"], line["index"]) for line in trials],
                         [("warmup", 1), ("warmup", 2)] + [("measured", index) for index in range(1, 6)])
        # Prompt preparation, the ID transfer and two decodes now belong to the interval.
        seconds = 2.25 + 4 * HOST_COST
        for line in trials:
            self.assertEqual(line["measurement"]["timing"]["wall_seconds"], seconds)
            self.assertEqual(line["measurement"]["timing"]["baseline_allocated_bytes"], MIB)
            self.assertEqual(line["manifest"]["outputs"]["generated_ids"], [21, 151643])
        self.assertEqual(summary["wall_seconds"], {"min": seconds, "median": seconds, "max": seconds})
        self.assertEqual(summary["aggregate_useful_tokens_per_second"], 1 / seconds)
        self.assertEqual((summary["interval"], summary["attempted"], summary["complete"]), ("prompt_to_text", 5, True))
        # Both series ran on one identity, so their outputs are comparable.
        _, generation, _, _ = self.measured(Host())
        self.assertEqual({line["manifest"]["comparison_key_sha256"] for line in trials},
                         {line["manifest"]["comparison_key_sha256"] for line in generation})

    def test_each_trial_orders_device_waits_readings_and_clock(self):
        host = Host()
        self.assertEqual(self.measured(host)[0], 0)
        events = [event for event in host.gpu.events if event != "read"]
        self.assertEqual(events.pop(0), "prepare")
        start = ["check", "synchronize", "reset", *["driver"] * 3, "stat", "process", "clock"]
        end = ["synchronize", "clock", "process", "stat", *["driver"] * 3]
        self.assertEqual(events, [*start, *end] * 7 + [*start, "prepare", *end] * 7)

    def test_readings_surround_every_trial(self):
        for profile, gpu_state in (("t4-fp16", GPU_STATE), ("windows-cpu", NO_GPU_STATE)):
            for interval in INTERVALS:
                with self.subTest(profile=profile, interval=interval):
                    _, trials, _, _ = self.measured(Host(profile), interval)
                    self.assertEqual(len(trials), 7)
                    for line in trials:
                        before, after = dict(line["readings_before"]), dict(line["readings_after"])
                        # Half of the interval, so no other reading is between process time and the clock.
                        self.assertEqual(after.pop("process_cpu_seconds") - before.pop("process_cpu_seconds"),
                                         line["measurement"]["timing"]["wall_seconds"] / 2)
                        self.assertEqual(before, {**gpu_state, "system_cpu_ticks": TICKS})
                        self.assertEqual(after, before)

    def test_unavailable_readings_do_not_change_a_result(self):
        def unnamed(device):
            raise RuntimeError("sensitive")
        for interval in INTERVALS:
            missing, nameless = Host(), Host()
            missing.stat = missing.driver = None
            nameless.stat, nameless.gpu.get_device_properties = None, unnamed
            for host in (missing, nameless):
                code, trials, summary, error = self.measured(host, interval)
                self.assertEqual((code, error, summary["complete"]), (0, "", True))
                for line in trials:
                    for readings in (line["readings_before"], line["readings_after"]):
                        self.assertGreater(readings.pop("process_cpu_seconds"), 0)
                        self.assertEqual(readings, {**NO_GPU_STATE, "system_cpu_ticks": None})

    def test_prompt_to_text_failure_keeps_the_generation_series(self):
        def fail(error):
            raise error
        # Attempts 8 and later are pipeline trials. Preparation also runs once for the generation series.
        for part, call, error, code, exit_code, attempt in (
                ("prepare", 2, ReferenceLoadingError("INVALID_PROMPT"), "INVALID_PROMPT", 3, 1),
                ("prepare", 5, KeyboardInterrupt(), "INTERRUPTED", 130, 4),
                ("attempt", 10, RuntimeError("sensitive"), "GENERATION_FAILED", 3, 3),
                ("decode", 15, MemoryError("sensitive"), "OUT_OF_MEMORY", 3, 1),
                ("decode", 25, KeyboardInterrupt(), "INTERRUPTED", 130, 6)):
            with self.subTest(part=part, call=call):
                host, calls = Host(), []

                def step(*unused):
                    calls.append(part)
                    if len(calls) == call:
                        fail(error)
                setattr(host, f"on_{part}", step)
                status, trials, summary, stderr = self.measured(host, PIPELINE_INTERVAL)
                self.assertEqual((status, json.loads(stderr)["error_code"]), (exit_code, code))
                self.assertEqual([line["error_code"] for line in trials], [None] * (attempt - 1) + [code])
                last = trials[-1]
                self.assertEqual((last["manifest"]["complete"], last["measurement"]["timing"]), (False, None))
                self.assertIsNotNone(last["readings_before"])
                self.assertIsNone(last["readings_after"])
                completed = max(attempt - 3, 0)
                self.assertEqual((summary["attempted"], summary["completed"], summary["error_code"]),
                                 (max(attempt - 2, 0), completed, code))
                self.assertEqual(summary["complete"], completed >= 3)
                self.assertNotIn("sensitive", json.dumps(trials) + stderr)

    def test_prompt_to_text_checks_cache_release_and_repeated_output(self):
        for code in ("RETAINED_CACHE", "OUTPUT_MISMATCH"):
            with self.subTest(code=code):
                host, kept = Host(), []

                def disturb(attempt, cache):
                    if attempt == 8 and code == "RETAINED_CACHE":
                        kept.append(cache)
                    elif attempt == 8:
                        host.outputs = [22, 151643]  # Differs from the generation series, not from a pipeline trial.
                host.on_attempt = disturb
                status, trials, summary, _ = self.measured(host, PIPELINE_INTERVAL)
                self.assertEqual((status, [line["error_code"] for line in trials]), (3, [code]))
                self.assertIsNotNone(trials[0]["readings_after"])
                self.assertEqual((summary["error_code"], summary["complete"]), (code, False))

    def test_cpu_profile_reports_unavailable_memory(self):
        code, trials, _, error = self.measured(Host("windows-cpu"))
        self.assertEqual(code, 0, error)
        for line in trials:
            self.assertIsNone(line["device_memory_before"])
            self.assertEqual(line["measurement"]["timing"], {"wall_seconds": 2.25,
                "baseline_allocated_bytes": None, "baseline_reserved_bytes": None,
                "absolute_peak_allocated_bytes": None, "absolute_peak_reserved_bytes": None})
            self.assertIsNone(line["measurement"]["peak_minus_baseline_allocated_bytes"])

    def test_loading_failure_is_not_an_attempted_trial(self):
        code, lines, error = Host().run_cli(self.cli, "--execute", "--measure",
                                            load=ReferenceLoadingError("ASSET_INVALID"))
        self.assertEqual((code, len(lines)), (3, 1))
        manifest.validate_manifest(lines[0])
        self.assertEqual((lines[0]["complete"], lines[0]["outcome"]), (False, "failed"))
        self.assertIn("ASSET_INVALID", error)

    def test_unusable_load_time_stops_before_any_measured_line(self):
        host = Host()
        host.loaded = replace(host.loaded, load_timing=dict(LOAD, model_load_seconds=0.0))
        code, lines, error = host.run_cli(self.cli, "--execute", "--measure")
        self.assertEqual((code, len(lines), host.attempts), (3, 1, 0))
        manifest.validate_manifest(lines[0])
        self.assertIn("INVALID_DURATION", error)

    def test_one_process_loads_and_reports_once(self):
        host, clocks = Host(), []

        def load(config, *, offline, clock):
            clocks.append(clock)
            return host.loaded
        code, lines, error = host.run_cli(self.cli, "--execute", "--measure", "--workload", "all", load=load)
        self.assertEqual((code, len(clocks)), (0, 1), error)
        self.assertEqual(clocks[0], host.gpu.clock)
        self.assertEqual([line["kind"] for line in lines], ["load"] + (["trial"] * 7 + ["summary"]) * 6)

        host = Host()
        code, lines, error = host.run_cli(self.cli, "--execute", load=load)
        self.assertEqual((code, clocks[1:]), (0, [None]), error)
        self.assertNotIn("kind", lines[0])

    def test_measurement_requires_explicit_execution(self):
        host = Host()
        code, lines, error = host.run_cli(self.cli, "--measure", load=AssertionError("loaded without --execute"))
        self.assertEqual((code, lines, host.attempts), (2, [], 0))
        self.assertIn("INVALID_CONFIG", error)


class GPUHarnessTests(unittest.TestCase):
    def gpu_module(self):
        source = ROOT / "tests/gpu/test_baseline_measurement.py"
        spec = importlib.util.spec_from_file_location("gpu_baseline_measurement", source)
        gpu = importlib.util.module_from_spec(spec)
        with patch.object(sys, "path", [str(source.parent), *sys.path]):
            spec.loader.exec_module(gpu)
        return gpu

    def run_gpu_test(self, host, root, confirm):
        """Run the real GPU test on the simulated host; confirm is the operator, at each poll of a wait."""
        result, now = unittest.TestResult(), [0]

        def preflight(paths, approval, source, state):
            state.update(config=host.loaded.config, determinism=host.determinism, torch=host.torch)

        def sleep(seconds):
            now[0] += seconds
            host.gpu.now += HOST_COST  # A wait inside an interval would lengthen it.
            confirm(max(root.glob("copy-*.jsonl")))
        clock = SimpleNamespace(perf_counter=object(), monotonic=lambda: now[0], sleep=sleep)
        with patch.object(sys, "path", [str(ROOT / "benchmarks"), *sys.path]), \
                patch.dict(os.environ, {"VORTEX_GPU_MEASURE": "1", "VORTEX_GPU_SOURCE_SHA": "a" * 40}):
            gpu = self.gpu_module()
            import run_baseline
            with host.session(run_baseline), patch.object(gpu, "time", clock), \
                    patch.multiple(gpu.harness, native_preflight=preflight,
                        checked_controls=lambda env: (dict.fromkeys(("root", "cache"), root), {}),
                        require_worker_path=lambda env: None, asset_inventory=lambda state, offline: None), \
                    patch.object(gpu.harness, "guarded_load", return_value=host.loaded) as load, \
                    patch.object(gpu.GPUMeasurementTests, "check_interval_waits_for_queued_work"):
                gpu.GPUMeasurementTests("test_load_and_two_series_of_fresh_cache_trials").run(result)
        self.assertIs(load.call_args.kwargs["clock"], clock.perf_counter)
        self.assertEqual((result.testsRun, result.skipped), (1, []))
        return result, [path.read_bytes() for path in sorted(root.glob("measurement-*.jsonl"))]

    def test_real_gpu_test_saves_the_load_first_and_both_series_of_each_workload(self):
        for missing in (None, "nvmlDeviceGetTemperature"):
            host, copies = Host(), []
            host.driver.answers.pop(missing, None)

            def confirm(request):
                copies.append(request.read_bytes())
                request.with_suffix(".sha256").write_bytes(hashlib.sha256(copies[-1]).hexdigest().encode() + b"\n")
            with self.subTest(missing=missing), tempfile.TemporaryDirectory() as directory:
                result, files = self.run_gpu_test(host, Path(directory), confirm)
                self.assertEqual(result.errors, [])
                lines = [list(map(json.loads, data.splitlines())) for data in files]
                series = (["trial"] * 7 + ["summary"]) * 2
                self.assertEqual([[line["kind"] for line in item] for item in lines],
                                 [["load", *series], series, series])
                # A driver that never gives one value fails the test, but only after every record is saved.
                self.assertEqual(len(result.failures), 0 if missing is None else 1, result.failures)
                if missing:
                    self.assertIn("gpu_temperature_celsius", result.failures[0][1])
                # One copy before each measured trial, and one before each series after the first.
                starts = range(1, 49, 8)  # Lines saved before each series.
                self.assertEqual([len(copy.splitlines()) for copy in copies],
                                 [start + done for start in starts for done in (0, 2, 3, 4, 5, 6)][1:])
                self.assertTrue(all(b"".join(files).startswith(copy) for copy in copies))
                self.assertEqual({line["measurement"]["timing"]["wall_seconds"]
                                  for item in lines for line in item if line["kind"] == "trial"},
                                 {2.25, 2.25 + 4 * HOST_COST})

    def test_unconfirmed_copy_stops_before_the_next_trial_and_keeps_every_record(self):
        host, receipts = Host(), []

        def confirm(request):
            if len(receipts) < 4:
                receipts.append(hashlib.sha256(request.read_bytes()).hexdigest().encode())
            request.with_suffix(".sha256").write_bytes(receipts[-1])  # Later requests get this old receipt.
        with tempfile.TemporaryDirectory() as directory:
            result, files = self.run_gpu_test(host, Path(directory), confirm)
            self.assertEqual((len(result.errors), result.failures), (1, []))
            self.assertIn("COPY_NOT_CONFIRMED", result.errors[0][1])
            lines = list(map(json.loads, b"".join(files).splitlines()))
            self.assertEqual([(line["kind"], line.get("phase"), line.get("index")) for line in lines],
                             [("load", None, None), ("trial", "warmup", 1), ("trial", "warmup", 2),
                              *(("trial", "measured", index) for index in range(1, 5))])
            self.assertTrue(all(line["manifest"]["complete"] for line in lines[1:]))
            self.assertEqual((host.attempts, len(list(Path(directory).glob("copy-*.jsonl")))), (6, 5))

    def test_only_a_receipt_for_the_exact_lines_releases_the_run(self):
        gpu = self.gpu_module()
        earlier, last = (json.dumps({"kind": "trial", "phase": "measured", "index": index}).encode() + b"\n"
                         for index in (1, 2))
        right, stale, early = (hashlib.sha256(data).hexdigest().encode()
                               for data in (earlier + last, earlier, earlier + last + last))
        limit = gpu.COPY_SECONDS
        for name, receipts, waited in (("right", {0: right}, 0), ("late", {limit: right}, limit),
                                       ("corrected", {0: stale, 5: right}, 5), ("missing", {}, None),
                                       ("empty", {0: b""}, None), ("stale", {0: stale}, None),
                                       ("early", {0: early}, None), ("cut off", {0: right[:-1]}, None)):
            with self.subTest(name), tempfile.TemporaryDirectory() as directory:
                root, now = Path(directory), [0]
                (root / "measurement-s-A.jsonl").write_bytes(earlier + last)
                # Another session in the same root, with a receipt that would be right here.
                (root / "measurement-t-A.jsonl").write_bytes(last)
                (root / "copy-t-02.sha256").write_bytes(right)

                def arrive():
                    if now[0] in receipts:
                        (root / "copy-s-02.sha256").write_bytes(receipts[now[0]])

                def sleep(seconds):
                    now[0] += seconds
                    arrive()
                arrive()
                with patch.object(gpu, "time", SimpleNamespace(monotonic=lambda: now[0], sleep=sleep)):
                    if waited is None:
                        with self.assertRaisesRegex(gpu.harness.Blocked, "^COPY_NOT_CONFIRMED$"):
                            gpu.wait_for_copy(root, "s")
                    else:
                        gpu.wait_for_copy(root, "s")
                self.assertEqual(now[0], limit if waited is None else waited)
                self.assertEqual((root / "copy-s-02.jsonl").read_bytes(), earlier + last)
                self.assertEqual((root / "measurement-s-A.jsonl").read_bytes(), earlier + last)

    def test_gpu_evidence_is_synced_per_record_to_a_new_private_file(self):
        gpu = self.gpu_module()
        with tempfile.TemporaryDirectory() as directory, patch.object(os, "fsync", wraps=os.fsync) as sync:
            path = Path(directory) / "measurement.jsonl"
            with gpu.harness.stdout_to_private_file(path):
                before = sync.call_count
                for count in (1, 2):
                    print("{}", flush=True)
                    # Readable now, so a later crash cannot lose this record.
                    self.assertEqual(path.read_bytes(), b"{}\n" * count)
                    self.assertEqual(sync.call_count - before, count)
            if os.name == "posix":
                self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            with self.assertRaises(FileExistsError), gpu.harness.stdout_to_private_file(path):
                pass
            self.assertEqual(path.read_bytes(), b"{}\n" * 2)
        public = ROOT / "measurement.jsonl"
        with self.assertRaises(gpu.harness.Blocked), gpu.harness.stdout_to_private_file(public):
            pass
        self.assertFalse(public.exists())

    def test_gpu_trials_skip_without_opt_in_or_inference_packages(self):
        environment = {key: value for key, value in os.environ.items() if not key.startswith("VORTEX_")}
        code = ("import sys, unittest; "
                "sys.modules.update(dict.fromkeys(('torch', 'transformers', 'numpy', 'huggingface_hub'))); "
                "unittest.main(module=None, argv=['unittest', 'discover', '-s', sys.argv[1], '-p', "
                "'test_baseline_measurement.py', '-v'])")
        run = subprocess.run([sys.executable, "-B", "-c", code, str(ROOT / "tests/gpu")], env=environment,
            cwd=ROOT, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60, check=False)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("OK (skipped=1)", run.stderr)
        self.assertIn("NOT VERIFIED", run.stderr)


if __name__ == "__main__":
    unittest.main()
