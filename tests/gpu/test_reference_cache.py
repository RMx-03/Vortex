"""Opt-in pretrained cache probe on the approved T4; discovery stays CPU-only.

Run alone, after a parity capture has populated the approved private asset cache.
It reuses that harness's approval, driver, source, asset and offline-load gates, and
compares with the capture's own token IDs. Each prompt leaves one synced JSON line in a
new file under the approved private root. Neither that file nor an assertion holds token
IDs. A pass here does not approve a golden output.
"""

from dataclasses import asdict
import json
import os
import unittest
from uuid import uuid4

import test_reference_parity as harness

FIELDS = ("source_sha", "session_id", "capture_session_id", "workload", "error_code", "prompt_length",
          "generated_length", "generation_cache_length", "prefill", "decode", "teacher_forced", "matches")


def captured_outputs(root, source):
    """Return the only complete capture under root: its session and A1, B1 and C1 outputs.

    Attempts without a completion marker are not candidates. Two complete captures stop
    the check, because choosing one here would hide which evidence was compared.
    """
    candidates = [marker.parent for marker in root.glob("*/capture/capture.COMPLETE")]
    harness.require(candidates, "CAPTURE_MISSING")
    harness.require(len(candidates) == 1, "CAPTURE_AMBIGUOUS")
    try:
        contents = {name: harness.read_bytes(path) for name, path in harness.bundle_files(candidates[0]).items()}
        harness.checked_members(contents)
        harness.validate_execution_contents(contents)
    except (OSError, ValueError):
        raise harness.Blocked("CAPTURE_INVALID") from None
    session = harness.parse_json(contents["session.json"])
    harness.require(session["source_sha"] == source, "CAPTURE_SOURCE")
    return session["session_id"], {
        name: harness.parse_json(contents[f"manifests/{name}1.json"])["outputs"] for name in "ABC"}


def save_line(**fields):
    print(json.dumps({**dict.fromkeys(FIELDS), **fields}, sort_keys=True), flush=True)


def probe(loaded, messages, config, captured):
    """Generate, then inspect two forwards; return lengths, cache metadata and match results."""
    from vortex.executor.cache_inspection import CacheSnapshot, inspect_prefill_decode
    from vortex.executor.reference_generation import generate_raw_reference, materialize_generation
    from vortex.executor.reference_loading import prepare_prompt

    prompt = prepare_prompt(loaded, messages, config)
    length = len(prompt.prompt_token_ids)
    raw = generate_raw_reference(loaded, prompt, config)
    generated = materialize_generation(raw, loaded, prompt, config).generated_ids
    cache_length = raw.past_key_values.get_seq_length()
    del raw
    result = inspect_prefill_decode(loaded, prompt, decode_token_id=generated[0])

    def expected(first, positions):
        return CacheSnapshot(first, positions, 28, (1, 8, positions, 128), "float16", "cuda:0",
                             positions * 112 * 1024)
    reference = captured["generated_ids"]
    return {"prompt_length": length, "generated_length": len(generated), "generation_cache_length": cache_length,
            "prefill": asdict(result.prefill), "decode": asdict(result.decode),
            "teacher_forced": result.teacher_forced, "matches": {
                "prompt_ids": list(prompt.prompt_token_ids) == captured["prompt_ids"],
                "generated_ids": list(generated) == reference,
                "first_prediction": result.predicted_first_id == reference[0],
                # An EOS-first capture has no second token to compare.
                "second_prediction": result.predicted_second_id == reference[1] if len(reference) > 1 else None,
                "teacher_forced": result.teacher_forced == (len(generated) == 1),
                "generation_cache_length": cache_length == length + len(generated) - 1,
                "prefill_cache": result.prefill == expected(0, length),
                "decode_cache": result.decode == expected(length, length + 1)}}


class GPUCacheProbeTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("VORTEX_GPU_CACHE_PROBE") == "1",
                         "NOT VERIFIED: GPU cache probe requires explicit approved Linux execution controls")
    def test_pretrained_prefill_and_decode_cache(self):
        paths, approval = harness.checked_controls(os.environ)
        harness.require_worker_path(os.environ)
        source, session = os.environ["VORTEX_GPU_SOURCE_SHA"], str(uuid4())
        path = paths["root"] / f"cache-check-{session}.jsonl"
        try:
            capture_session, captured = captured_outputs(paths["root"], source)
        except harness.Blocked as error:
            # No prompt ran, so this line names none.
            with harness.stdout_to_private_file(path):
                save_line(source_sha=source, session_id=session, error_code=str(error))
            raise
        # Hub paths are read once at import, so select them before native preflight.
        os.environ.update(HF_HOME=str(paths["cache"] / "home"), HF_HUB_CACHE=str(paths["cache"] / "hub"),
            HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
            HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
        state = {}
        harness.native_preflight(paths, approval, source, state)
        harness.asset_inventory(state, True)
        loaded = harness.guarded_load(state, offline=True)

        from run_baseline import _failure, read_workloads

        with harness.stdout_to_private_file(path):
            for workload in read_workloads():
                name = workload["id"]
                identity = {"source_sha": source, "session_id": session, "capture_session_id": capture_session,
                            "workload": name}
                with self.subTest(workload=name):
                    try:
                        evidence = probe(loaded, workload["messages"], state["config"], captured[name])
                    except (KeyboardInterrupt, Exception) as error:
                        save_line(**identity, error_code=_failure(error)[0])
                        raise
                    # Saved before it is judged, so a mismatch keeps its line.
                    save_line(**identity, **evidence)
                    failed = [check for check, matched in evidence["matches"].items() if matched is False]
                    self.assertEqual(failed, [], "cache check failed")


if __name__ == "__main__":
    unittest.main()
