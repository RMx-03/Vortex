"""Timing and memory contracts on a simulated asynchronous device; no inference packages."""

from contextlib import contextmanager, redirect_stderr, redirect_stdout
from dataclasses import replace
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
from vortex.metrics.baseline_measurement import MeasurementError, TimingMemory, TrialMeasurement

ROOT = Path(__file__).resolve().parents[2]
MIB = 1 << 20
EOS = (151645, 151643)
HOST_COST = 64.0  # Far above any generation interval, so timed host work is obvious.
PACKAGE_CHECK = fixtures.generation._dependencies  # The real one, before any test replaces it.
CPU = "Intel(R) Xeon(R) CPU @ 2.00GHz"
CPUINFO = "".join(f"processor\t: {index}\nmodel\t\t: 85\nmodel name\t: {CPU}\nflags\t\t: fpu vme\n\n"
                  for index in range(2))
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
            environment=dict(self.loaded.environment, profile_id=profile, observation=observed))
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
        if path != Path("/proc/cpuinfo"):
            raise AssertionError("unexpected host file")
        if self.cpuinfo is None:
            raise FileNotFoundError
        return self.cpuinfo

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

    def run_cli(self, cli, *extra, load=None):
        def prepare(loaded, messages, config):
            return replace(self.prompt, messages_sha256=manifest.canonical_digest({"messages": messages}))
        determinism = {"seed": 0, "pythonhashseed": "0", "cublas_workspace_config": ":4096:8",
            "cudnn_benchmark": False, "allow_tf32_matmul": False, "allow_tf32_cudnn": False,
            "deterministic_algorithms": True}
        out, error = io.StringIO(), io.StringIO()
        with self.installed(), patch.object(cli, "load_reference", side_effect=load, return_value=self.loaded), \
                patch.object(cli, "prepare_prompt", side_effect=prepare), \
                patch.object(cli, "configure_determinism", return_value=determinism), \
                patch.object(cli, "time", SimpleNamespace(perf_counter=self.gpu.clock)), \
                patch.object(Path, "read_text", autospec=True, side_effect=self.read_text), \
                patch.object(os, "cpu_count", return_value=self.cpus), \
                self.load_averages(), \
                patch.dict(sys.modules, {"torch": None if self.profile == "windows-cpu" else self.torch}), \
                patch.dict(os.environ, {"PYTHONHASHSEED": "0", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}), \
                redirect_stdout(out), redirect_stderr(error):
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

    def measure(self, operation, device="cuda:0"):
        with patch.dict(sys.modules, {"torch": SimpleNamespace(cuda=self.gpu)}):
            return measurement.measure_generation(operation, device=device, clock=self.gpu.clock)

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


class MeasuredCLITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("measured_baseline_cli", ROOT / "benchmarks/run_baseline.py")
        cls.cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.cli)

    def measured(self, host):
        code, lines, error = host.run_cli(self.cli, "--execute", "--measure")
        self.assertEqual([line["kind"] for line in lines], ["trial"] * (len(lines) - 1) + ["summary"], error)
        for line in lines[:-1]:
            manifest.validate_manifest(line["manifest"])
        return code, lines[:-1], lines[-1], error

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
            self.assertEqual((line["measurement_schema_version"], line["attention_implementation"]), (2, "eager"))
        self.assertEqual(summary["measurement_schema_version"], 2)
        self.assertEqual((summary["attempted"], summary["completed"], summary["complete"]), (5, 5, True))
        self.assertIsNone(summary["error_code"])
        self.assertEqual(summary["wall_seconds"], {"min": 2.25, "median": 2.25, "max": 2.25})
        self.assertEqual(summary["aggregate_useful_tokens_per_second"], 5 / 11.25)

    def test_host_materialization_after_timer_end(self):
        host = Host()
        start = host.gpu.now
        _, trials, _, _ = self.measured(host)
        self.assertEqual({line["measurement"]["timing"]["wall_seconds"] for line in trials}, {2.25})
        # One package check, one ID transfer and two decodes per trial really happened, outside the intervals.
        self.assertEqual(host.gpu.now - start, 7 * (2.25 + 4 * HOST_COST))

    def test_package_check_ends_before_each_clock_starts(self):
        for profile in PROFILES:
            with self.subTest(profile=profile):
                host = Host(profile)
                self.assertEqual(self.measured(host)[0], 0)
                self.assertEqual([event for event in host.gpu.events if event in ("check", "clock")],
                                 ["check", "clock", "clock"] * 7)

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
        self.assertEqual((code, present), (0, [False] * 7), error)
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

    def test_measurement_requires_explicit_execution(self):
        host = Host()
        code, lines, error = host.run_cli(self.cli, "--measure", load=AssertionError("loaded without --execute"))
        self.assertEqual((code, lines, host.attempts), (2, [], 0))
        self.assertIn("INVALID_CONFIG", error)


class GPUHarnessTests(unittest.TestCase):
    def test_gpu_evidence_is_synced_per_record_to_a_new_private_file(self):
        source = ROOT / "tests/gpu/test_baseline_measurement.py"
        spec = importlib.util.spec_from_file_location("gpu_baseline_measurement", source)
        gpu = importlib.util.module_from_spec(spec)
        with patch.object(sys, "path", [str(source.parent), *sys.path]):
            spec.loader.exec_module(gpu)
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
