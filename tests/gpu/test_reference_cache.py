"""Opt-in pretrained cache probe on the approved T4; discovery stays CPU-only.

Run alone, after a parity capture has populated the approved private asset cache.
It reuses that harness's approval, driver, source, asset and offline-load gates.
Assertions never print token IDs. A pass here does not approve a golden output.
"""

import os
import unittest

import test_reference_parity as harness


class GPUCacheProbeTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("VORTEX_GPU_CACHE_PROBE") == "1",
                         "NOT VERIFIED: GPU cache probe requires explicit approved Linux execution controls")
    def test_pretrained_prefill_and_decode_cache(self):
        paths, approval = harness.checked_controls(os.environ)
        harness.require_worker_path(os.environ)
        # Hub paths are read once at import, so select them before native preflight.
        os.environ.update(HF_HOME=str(paths["cache"] / "home"), HF_HUB_CACHE=str(paths["cache"] / "hub"),
            HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
            HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
        state = {}
        harness.native_preflight(paths, approval, os.environ["VORTEX_GPU_SOURCE_SHA"], state)
        harness.asset_inventory(state, True)
        loaded = harness.guarded_load(state, offline=True)

        from run_baseline import read_workloads
        from vortex.executor.cache_inspection import inspect_prefill_decode
        from vortex.executor.reference_generation import generate_raw_reference, materialize_generation
        from vortex.executor.reference_loading import prepare_prompt

        config = state["config"]
        for workload in read_workloads():
            with self.subTest(workload=workload["id"]):
                prompt = prepare_prompt(loaded, workload["messages"], config)
                length = len(prompt.prompt_token_ids)
                raw = generate_raw_reference(loaded, prompt, config)
                generated = materialize_generation(raw, loaded, prompt, config).generated_ids
                self.assertEqual(raw.past_key_values.get_seq_length(), length + len(generated) - 1)
                del raw

                result = inspect_prefill_decode(loaded, prompt, decode_token_id=generated[0])
                self.assertTrue(result.predicted_first_id == generated[0], "first token diverged")
                if len(generated) > 1:
                    self.assertFalse(result.teacher_forced)
                    self.assertTrue(result.predicted_second_id == generated[1], "second token diverged")
                else:
                    self.assertTrue(result.teacher_forced, "EOS-first decode must be labelled")
                for snapshot, positions in ((result.prefill, length), (result.decode, length + 1)):
                    self.assertEqual((snapshot.layers, snapshot.kv_shape), (28, (1, 8, positions, 128)))
                    self.assertEqual((snapshot.dtype, snapshot.device), ("float16", "cuda:0"))
                    self.assertEqual(snapshot.payload_bytes, positions * 112 * 1024)


if __name__ == "__main__":
    unittest.main()
