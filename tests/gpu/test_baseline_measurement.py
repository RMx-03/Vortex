"""Opt-in timed reference load and trials on the approved T4; discovery stays CPU-only.

Run alone, after a parity capture has populated the approved private asset cache.
It reuses that harness's approval, driver, source, asset and offline-load gates.
The load and each attempt are synced to a file under the approved private root when
they end, and never printed. After a measured trial, the next attempt waits until the
operator confirms a checked copy of all lines so far. A pass here approves no golden
output and establishes no capacity or improvement claim.
"""

from dataclasses import asdict
import os
import time
import unittest
from uuid import uuid4

import test_reference_parity as harness

COPY_SECONDS = 600  # For one copy. The operator's command limits the whole run.


def wait_for_copy(root, session):
    """Before an attempt: return once a receipt names the exact bytes of all lines so far.

    Every measured trial is copied before the next attempt starts. The wait after the
    second warmup only gives the first measured trial the same start as the others.
    """
    data = b"".join(map(harness.read_bytes, sorted(root.glob(f"measurement-{session}-*.jsonl"))))
    lines = data.splitlines()
    last = harness.parse_json(lines[-1])
    if last["kind"] == "load" or (last.get("phase"), last.get("index")) == ("warmup", 1):
        return
    request = root / f"copy-{session}-{len(lines):02d}.jsonl"
    digest = harness.atomic_bytes(request, data).encode("ascii")
    deadline = time.monotonic() + COPY_SECONDS
    while _received(request.with_suffix(".sha256")) != digest:
        harness.require(time.monotonic() < deadline, "COPY_NOT_CONFIRMED")
        time.sleep(1)


def _received(receipt):
    try:
        return receipt.read_bytes().strip()
    except OSError:  # Not written yet.
        return None


class GPUMeasurementTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("VORTEX_GPU_MEASURE") == "1",
                         "NOT VERIFIED: GPU measurement requires explicit approved Linux execution controls")
    def test_load_and_two_series_of_fresh_cache_trials(self):
        paths, approval = harness.checked_controls(os.environ)
        harness.require_worker_path(os.environ)
        # Hub paths are read once at import, so select them before native preflight.
        os.environ.update(HF_HOME=str(paths["cache"] / "home"), HF_HUB_CACHE=str(paths["cache"] / "hub"),
            HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
            HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
        source, state = os.environ["VORTEX_GPU_SOURCE_SHA"], {}
        harness.native_preflight(paths, approval, source, state)
        harness.asset_inventory(state, True)
        loaded = harness.guarded_load(state, offline=True, clock=time.perf_counter)

        from run_baseline import _draft, _emit_measured, _measure_workload, read_workloads
        from vortex.metrics.baseline_measurement import INTERVALS, LoadMeasurement
        from vortex.metrics.trial_readings import GPU_VALUES

        # Tied tensors are counted once, as they occupy device memory once.
        weights = sum(p.numel() * p.element_size() for p in loaded.model.parameters())
        session, load, readings = str(uuid4()), LoadMeasurement(**loaded.load_timing), []

        def draft():  # Called before every attempt, outside its clock.
            wait_for_copy(paths["root"], session)
            return _draft(state["config"], source, False, None, session)
        for workload in read_workloads():
            # No subTest: a device fault must end this process, not reach the next workload.
            path = paths["root"] / f"measurement-{session}-{workload['id']}.jsonl"
            with harness.stdout_to_private_file(path):
                if workload["id"] == "A":  # The exporter reads these files in order: one load line, first.
                    _emit_measured("load", session_id=session, **asdict(load))
                _measure_workload(workload, loaded, state["config"], state["determinism"], draft)
            lines = list(map(harness.parse_json, harness.read_bytes(path).splitlines()))
            if workload["id"] == "A":
                # The preflight hashed every cached file before this load.
                self.assertEqual(lines.pop(0)["asset_source"], "local_cache")
            self.assertEqual(len(lines), 16)
            for interval, (*trials, summary) in zip(INTERVALS, (lines[:8], lines[8:])):
                self.check_series(interval, trials, summary, weights)
                readings += [line[key] for line in trials for key in ("readings_before", "readings_after")]

        # After the trials, because its workspace would enlarge their reserved baseline.
        self.check_interval_waits_for_queued_work(state["torch"])
        # Last, since every record is already saved. One missing reading is allowed, a missing method is not.
        for name in GPU_VALUES:
            self.assertTrue(any(values[name] is not None for values in readings), f"the driver never gave {name}")

    def check_series(self, interval, trials, summary, weights):
        self.assertEqual([line["phase"] for line in trials], ["warmup"] * 2 + ["measured"] * 5)
        self.assertEqual((summary["interval"], summary["attempted"], summary["completed"], summary["complete"]),
                         (interval, 5, 5, True))
        for line in trials:
            harness.validate_manifest(line["manifest"])
            result, timing = line["measurement"], line["measurement"]["timing"]
            self.assertTrue(line["manifest"]["complete"] and result["complete"])
            self.assertEqual((result["interval"], line["attention_implementation"]), (interval, "eager"))
            self.assertEqual(result["generated_tokens"], len(line["manifest"]["outputs"]["generated_ids"]))
            self.assertGreater(timing["wall_seconds"], 0)
            # Loading finished before the interval, so the weights are already resident.
            self.assertGreaterEqual(timing["baseline_allocated_bytes"], weights)
            self.assertGreater(timing["absolute_peak_allocated_bytes"], timing["baseline_allocated_bytes"])
            self.assertGreaterEqual(timing["absolute_peak_reserved_bytes"], timing["absolute_peak_allocated_bytes"])
            self.assertGreater(line["readings_after"]["process_cpu_seconds"],
                               line["readings_before"]["process_cpu_seconds"])
        baselines = {line["measurement"]["timing"]["baseline_allocated_bytes"] for line in trials[2:]}
        self.assertEqual(len(baselines), 1, "live memory changed between trials")

    def check_interval_waits_for_queued_work(self, torch):
        from vortex.metrics.baseline_measurement import measure_generation
        matrix = torch.zeros((4096, 4096), device="cuda:0", dtype=torch.float16)
        stream = torch.cuda.current_stream()
        pending = []

        def operation():
            for _ in range(20):
                torch.mm(matrix, matrix)
            pending.append(not stream.query())
            return matrix
        measure_generation(operation, device="cuda:0", clock=time.perf_counter)
        finished = stream.query()
        self.assertTrue(pending[0], "queued work finished too early to test synchronization")
        self.assertTrue(finished, "the interval ended before queued device work")


if __name__ == "__main__":
    unittest.main()
