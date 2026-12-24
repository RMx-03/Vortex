"""Opt-in timed reference trials on the approved T4; discovery stays CPU-only.

Run alone, after a parity capture has populated the approved private asset cache.
It reuses that harness's approval, driver, source, asset and offline-load gates.
Each attempt is synced to a file under the approved private root when it ends, and
never printed. A pass here approves no golden output and establishes no capacity
or improvement claim.
"""

from contextlib import contextmanager, redirect_stdout
import io
import os
import shutil
import time
import unittest
from uuid import uuid4

import test_reference_parity as harness


class SyncedLines(io.TextIOWrapper):
    """The measured CLI flushes once per record, so each record reaches the disk."""

    def flush(self):
        super().flush()
        os.fsync(self.fileno())


@contextmanager
def stdout_to_private_file(path):
    """Refuse an existing or public path; a later crash keeps every synced record."""
    harness.private_path(str(path))
    harness.require(shutil.disk_usage(path.parent).free >= 2 * harness.LIMIT, "WRITE_SPACE")
    file = open(path, "xb", opener=lambda name, flags: os.open(name, flags, 0o600))
    with SyncedLines(file, encoding="ascii", newline="\n") as stream, redirect_stdout(stream):
        if os.name == "posix":
            directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        yield


class GPUMeasurementTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("VORTEX_GPU_MEASURE") == "1",
                         "NOT VERIFIED: GPU measurement requires explicit approved Linux execution controls")
    def test_two_warmups_and_five_fresh_cache_trials(self):
        paths, approval = harness.checked_controls(os.environ)
        harness.require_worker_path(os.environ)
        # Hub paths are read once at import, so select them before native preflight.
        os.environ.update(HF_HOME=str(paths["cache"] / "home"), HF_HUB_CACHE=str(paths["cache"] / "hub"),
            HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
            HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
        source, state = os.environ["VORTEX_GPU_SOURCE_SHA"], {}
        harness.native_preflight(paths, approval, source, state)
        harness.asset_inventory(state, True)
        loaded = harness.guarded_load(state, offline=True)

        from run_baseline import _draft, _measure_workload, read_workloads

        # Tied tensors are counted once, as they occupy device memory once.
        weights = sum(p.numel() * p.element_size() for p in loaded.model.parameters())
        session = str(uuid4())
        for workload in read_workloads():
            # No subTest: a device fault must end this process, not reach the next workload.
            path = paths["root"] / f"measurement-{session}-{workload['id']}.jsonl"
            with stdout_to_private_file(path):
                _measure_workload(workload, loaded, state["config"], state["determinism"],
                                  lambda: _draft(state["config"], source, False, None, session))
            *trials, summary = map(harness.parse_json, harness.read_bytes(path).splitlines())
            self.assertEqual([line["phase"] for line in trials], ["warmup"] * 2 + ["measured"] * 5)
            self.assertEqual((summary["attempted"], summary["completed"], summary["complete"]), (5, 5, True))
            for line in trials:
                harness.validate_manifest(line["manifest"])
                result, timing = line["measurement"], line["measurement"]["timing"]
                self.assertTrue(line["manifest"]["complete"] and result["complete"])
                self.assertEqual(result["generated_tokens"], len(line["manifest"]["outputs"]["generated_ids"]))
                self.assertGreater(timing["wall_seconds"], 0)
                # Loading finished before the interval, so the weights are already resident.
                self.assertGreaterEqual(timing["baseline_allocated_bytes"], weights)
                self.assertGreater(timing["absolute_peak_allocated_bytes"], timing["baseline_allocated_bytes"])
                self.assertGreaterEqual(timing["absolute_peak_reserved_bytes"],
                                        timing["absolute_peak_allocated_bytes"])
            baselines = {line["measurement"]["timing"]["baseline_allocated_bytes"] for line in trials[2:]}
            self.assertEqual(len(baselines), 1, "live memory changed between trials")

        # After the trials, because its workspace would enlarge their reserved baseline.
        self.check_interval_waits_for_queued_work(state["torch"])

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
