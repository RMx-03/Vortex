#!/usr/bin/env python3
"""Emit schema-1 reference drafts; explicitly opt in to execution on an authorized host.

This is a sequential single-request HF reference CLI, untimed unless --measure is
given. It is not a golden qualifier, system comparison, export service or custom
Vortex decoding engine.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import asdict
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import random
import re
import sys
import time
from uuid import uuid4
import weakref

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vortex.executor.reference_config import MODEL_ID, REVISION, ReferenceConfig
from vortex.executor.reference_generation import (
    GenerationResult, ReferenceGenerationError, generate_raw_reference, generate_reference,
    materialize_generation, verified_backend,
)
from vortex.executor.reference_loading import (
    SYNTHETIC_PROMPTS, LoadedReference, PreparedPrompt, ReferenceLoadingError, load_reference, prepare_prompt,
)
from vortex.executor.reference_manifest import _generation, canonical_digest, validate_manifest
from vortex.metrics.baseline_measurement import (
    GENERATION_INTERVAL, INTERVALS, MEASURED_TRIALS, MEASUREMENT_SCHEMA_VERSION, PIPELINE_INTERVAL,
    WARMUP_TRIALS, LoadMeasurement, MeasurementError, TimingMemory, TrialMeasurement, count_useful_tokens,
    measure_generation, summarize_trials,
)
from vortex.metrics.trial_readings import open_readings


def read_workloads() -> list[dict[str, object]]:
    """Read only the three fixed synthetic messages; reject file/schema drift."""
    path = ROOT / "benchmarks/workloads/phase0-prompts.json"
    with path.open("rb") as stream:
        data = stream.read(16385)
    if len(data) > 16384:
        raise ValueError("workload exceeds limit")
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate workload field")
            result[key] = value
        return result
    parsed = json.loads(data, object_pairs_hook=pairs)
    expected = {"schema_version": 1, "workloads": [
        {"id": name, "messages": [{"role": "user", "content": content}], "max_new_tokens": 32}
        for name, content in zip(("A", "B", "C"), SYNTHETIC_PROMPTS)]}
    if canonical_digest(parsed) != canonical_digest(expected):
        raise ValueError("unsupported workload")
    return parsed["workloads"]


def configure_determinism(loaded: LoadedReference) -> dict[str, object]:
    """Set strict process-local settings after early environment preflight.

    This intentionally affects the CLI process. Library callers own their own
    process initialization and must record actual settings before comparisons.
    These settings alone do not qualify token parity across devices.
    """
    import numpy
    torch = loaded._torch
    random.seed(0)
    numpy.random.seed(0)
    torch.manual_seed(0)
    if loaded.device != "cpu":
        torch.cuda.manual_seed_all(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    return {"seed": 0, "pythonhashseed": os.environ["PYTHONHASHSEED"],
        "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "allow_tf32_cudnn": torch.backends.cudnn.allow_tf32,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()}


def _environment(loaded: LoadedReference) -> dict[str, object]:
    observed = loaded.environment["observation"]
    hardware = {"device": loaded.device, "gpu_name": None, "compute_capability": None,
                "driver_version": None, "cuda_runtime": None}
    if loaded.device != "cpu":
        hardware.update(gpu_name=loaded._torch.cuda.get_device_name(0),
            compute_capability=observed["compute_capability"],
            driver_version=observed["driver_version"], cuda_runtime=observed["cuda_runtime"])
    return {"python_version": observed["python_version"],
        "python_build": json.dumps({key: observed[key] for key in
            ("python_build", "implementation", "torch_git_version", "glibc_version")}, sort_keys=True),
        "platform": observed["platform_build"], "machine": observed["machine"],
        "packages": {name: {"version": version, "wheel_sha256": observed["wheel_hashes"][name]}
                     for name, version in observed["packages"].items()}, "hardware": hardware}


def _draft(config: ReferenceConfig, source: str, dirty: bool, patch: str | None,
           session: str) -> dict[str, object]:
    payload = {"schema_version": 1, "config": asdict(config), "chat_template": {
        "tokenize": True, "add_generation_prompt": True, "enable_thinking": False},
        "generation": _generation(config)}
    return dict(payload, config_sha256=canonical_digest(payload), numerical=None,
        comparison_key_sha256=None, provenance={"source_sha": source, "dirty": dirty,
            "patch_sha256": patch, "adapter_version": "reference-generation-1",
            "run_id": str(uuid4()), "session_id": session,
            "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")},
        outputs=None, complete=False, outcome="configured")


def _incomplete(outcome: str) -> dict[str, object]:
    return {"complete": False, "outcome": outcome, "outputs": None, "numerical": None,
            "comparison_key_sha256": None}


def _execute(record: dict[str, object], loaded: LoadedReference, messages: list[dict[str, str]],
             config: ReferenceConfig, determinism: dict[str, object]) -> None:
    prompt = prepare_prompt(loaded, messages, config)
    result = generate_reference(loaded, prompt, config)
    _complete(record, loaded, messages, prompt, result, determinism)


def _complete(record: dict[str, object], loaded: LoadedReference, messages: list[dict[str, str]],
              prompt: PreparedPrompt, result: GenerationResult, determinism: dict[str, object]) -> None:
    numerical = {"assets": dict(loaded.assets), "prompt": {"messages": messages,
        "messages_sha256": prompt.messages_sha256, "rendered_prompt": prompt.rendered_prompt,
        "rendered_sha256": prompt.rendered_sha256, "input_ids": list(prompt.prompt_token_ids)},
        "environment": _environment(loaded), "determinism": determinism,
        "effective_generation_config": result.effective_generation_config}
    outputs = {"prompt_ids": list(result.prompt_ids), "sequence_ids": list(result.sequence_ids),
        "generated_ids": list(result.generated_ids), "raw_text": result.raw_text,
        "display_text": result.display_text, "stop_reason": result.stop_reason,
        "reached_limit": result.reached_limit}
    candidate = dict(record, numerical=numerical, outputs=outputs, complete=True, outcome="success",
        comparison_key_sha256=canonical_digest({"config_sha256": record["config_sha256"], "numerical": numerical}))
    validate_manifest(candidate)
    record.update(candidate)


def _emit(record: dict[str, object]) -> None:
    validate_manifest(record)
    print(json.dumps(record, sort_keys=True, ensure_ascii=True, allow_nan=False))


def _failure(error: BaseException) -> tuple[str, str, int]:
    """Map an escaped error to its finite code, manifest outcome and exit status."""
    if isinstance(error, KeyboardInterrupt):
        return "INTERRUPTED", "interrupted", 130
    if isinstance(error, (ReferenceLoadingError, ReferenceGenerationError, MeasurementError)):
        return error.code, "failed", 3
    # Native/import/determinism failures have no closed exception hierarchy.
    # Preserve failure evidence without exposing backend diagnostics.
    return "REQUEST_FAILED", "failed", 3


def _device_memory(loaded: LoadedReference) -> dict[str, int] | None:
    """Device-wide free/total bytes, unlike the per-process allocator counters."""
    if loaded.device == "cpu":
        return None
    free, total = loaded._torch.cuda.mem_get_info(loaded.device)
    return {"free_bytes": free, "total_bytes": total}


def _host_state() -> dict[str, object]:
    """Processor model, logical CPU count and 1-minute load average; null means unavailable."""
    models = set()
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="ascii").splitlines():
            key, _, value = line.partition(":")
            if key.strip() == "model name":
                models.add(value.strip())
    except (OSError, ValueError):
        models.clear()  # Not Linux, or not readable as the expected text.
    model = models.pop() if len(models) == 1 else None
    try:
        load = os.getloadavg()[0]
    except (AttributeError, OSError):  # Windows has no load average.
        load = None
    # Linux itself prints "unknown" when the processor reports no name.
    return {"cpu_model": None if model in ("", "unknown") else model,
            "logical_cpus": os.cpu_count(), "load_average_1m": load}


def _emit_measured(kind: str, **fields: object) -> None:
    print(json.dumps({"measurement_schema_version": MEASUREMENT_SCHEMA_VERSION, "kind": kind, **fields},
                     sort_keys=True, ensure_ascii=True, allow_nan=False), flush=True)


def _open_readings(loaded: LoadedReference) -> Callable[[str], dict[str, object]]:
    if loaded.device == "cpu":
        return open_readings(None)
    # The driver can number GPUs differently from CUDA, so an index could name another GPU.
    try:
        name = f"GPU-{loaded._torch.cuda.get_device_properties(loaded.device).uuid}"
    except (AttributeError, RuntimeError):
        name = None  # The trials report a device fault; a reading must not end the run.
    return open_readings(name)


def _finish_trial(interval: str, timing: TimingMemory, cache: weakref.ref, loaded: LoadedReference,
                  result: GenerationResult) -> TrialMeasurement:
    """Call after dropping the raw output; refuse a trial whose cache is still referenced."""
    gc.collect()
    if cache() is not None:
        raise MeasurementError("RETAINED_CACHE")
    useful = count_useful_tokens(result.generated_ids, loaded.eos_token_ids)
    return TrialMeasurement("success", timing, len(result.generated_ids), useful, interval)


def _measure_trial(loaded: LoadedReference, prompt: PreparedPrompt, config: ReferenceConfig,
                   observe: Callable[[str], object]) -> tuple[TrialMeasurement, GenerationResult]:
    """Time generate_raw_reference alone, with a prepared prompt and host conversion afterwards."""
    backend = verified_backend(loaded)  # Every trial is checked, but before its clock starts.
    raw, timing = measure_generation(
        lambda: generate_raw_reference(loaded, prompt, config, backend=backend),
        device=loaded.device, clock=time.perf_counter, observe=observe)
    cache = weakref.ref(raw.past_key_values)
    try:
        result = materialize_generation(raw, loaded, prompt, config)
    finally:
        del raw
    return _finish_trial(GENERATION_INTERVAL, timing, cache, loaded, result), result


def _measure_pipeline_trial(
        loaded: LoadedReference, messages: list[dict[str, str]], config: ReferenceConfig,
        observe: Callable[[str], object]) -> tuple[TrialMeasurement, PreparedPrompt, GenerationResult]:
    """Time the whole request: render, tokenize, transfer, generate, copy to the host and decode."""
    backend = verified_backend(loaded)  # Outside the clock, as for the generation trials.

    def prompt_to_text():
        prompt = prepare_prompt(loaded, messages, config)
        raw = generate_raw_reference(loaded, prompt, config, backend=backend)
        try:
            return prompt, raw, materialize_generation(raw, loaded, prompt, config)
        finally:
            del raw  # A held decoding error must not keep the request cache.
    (prompt, raw, result), timing = measure_generation(
        prompt_to_text, device=loaded.device, clock=time.perf_counter, observe=observe)
    cache = weakref.ref(raw.past_key_values)
    del raw
    return _finish_trial(PIPELINE_INTERVAL, timing, cache, loaded, result), prompt, result


def _measure_workload(workload: dict[str, object], loaded: LoadedReference, config: ReferenceConfig,
                      determinism: dict[str, object], draft: Callable[[], dict[str, object]]) -> None:
    """Run one series per interval: fixed warmups, then measured trials, then a summary.

    The generation series runs before the prompt-to-text series, and they share no trial.
    Each attempt is printed when it ends. The first failure ends the workload and is
    re-raised after its own record and the summary of its series. Nothing is retried,
    since a CUDA fault may invalidate the session. draft returns a new incomplete
    schema-1 manifest for each attempt.
    """
    prompt = expected = failure = None
    read = _open_readings(loaded)
    schedule = [("warmup", index + 1) for index in range(WARMUP_TRIALS)]
    schedule += [("measured", index + 1) for index in range(MEASURED_TRIALS)]
    for interval in INTERVALS:
        measured: list[TrialMeasurement] = []
        for phase, index in schedule:
            record, host, memory, code = draft(), _host_state(), None, None
            readings: dict[str, object] = {"before": None, "after": None}

            def observe(moment: str) -> None:
                readings[moment] = read(moment)
            try:
                if prompt is None:
                    prompt = prepare_prompt(loaded, workload["messages"], config)
                memory = _device_memory(loaded)
                if interval == PIPELINE_INTERVAL:
                    trial, prompt, result = _measure_pipeline_trial(loaded, workload["messages"], config, observe)
                else:
                    trial, result = _measure_trial(loaded, prompt, config, observe)
                if expected is None:
                    expected = result.generated_ids
                if result.generated_ids != expected:
                    raise MeasurementError("OUTPUT_MISMATCH")
                _complete(record, loaded, workload["messages"], prompt, result, determinism)
            except (KeyboardInterrupt, Exception) as error:
                failure = error
                code, status, _ = _failure(error)
                trial = TrialMeasurement(status, interval=interval)
                record.update(_incomplete(status))
            validate_manifest(record)
            if phase == "measured":
                measured.append(trial)
            _emit_measured("trial", workload=workload["id"], phase=phase, index=index, error_code=code,
                           host_before=host, device_memory_before=memory,
                           readings_before=readings["before"], readings_after=readings["after"],
                           attention_implementation=loaded.model.config._attn_implementation,
                           measurement=trial.as_record(), manifest=record)
            if failure is not None:
                break
        _emit_measured("summary", workload=workload["id"], session_id=record["provenance"]["session_id"],
                       **summarize_trials(measured, code, interval=interval))
        if failure is not None:
            try:
                raise failure
            finally:
                failure = None  # Its traceback holds this frame; break that cycle.


def main(argv: list[str] | None = None) -> int:
    """Print one schema-valid JSON line per request; diagnostics use finite codes.

    Exit 0: configured drafts or successful adapter requests; 2: invalid preflight;
    3: failed request; 130: interruption. Success never implies GPU qualification.
    Stdout may contain synthetic prompt/output evidence: keep captures outside Git.
    With --measure, lines are instead one load record, then for each workload two
    series of trials. Each trial embeds its manifest and each series has a summary.
    A failure before the load record prints only the plain incomplete manifest. No
    destination files or golden comparisons exist here.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("windows-cpu", "t4-fp16"), required=True)
    parser.add_argument("--source-sha", required=True, help="Operator-supplied reviewed source commit")
    parser.add_argument("--dirty", action="store_true")
    parser.add_argument("--patch-sha256")
    parser.add_argument("--workload", choices=("A", "B", "C", "all"), default="all")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--offline", action="store_true", help="Never acquire missing assets")
    parser.add_argument("--execute", action="store_true", help="Load/generate only on a separately authorized host")
    parser.add_argument("--measure", action="store_true",
        help="With --execute: time the load, then two warmups and five measured trials "
             "of generation and of prompt-to-text per workload")
    args = parser.parse_args(argv)
    try:
        if args.measure and not args.execute:
            raise ValueError("measurement requires execution")
        if (re.fullmatch(r"[0-9a-f]{40}", args.source_sha) is None
                or (args.dirty and (args.patch_sha256 is None
                    or re.fullmatch(r"[0-9a-f]{64}", args.patch_sha256) is None))
                or (not args.dirty and args.patch_sha256 is not None)):
            raise ValueError("invalid source provenance")
        device, dtype = ("cpu", "float32") if args.profile == "windows-cpu" else ("cuda:0", "float16")
        config = ReferenceConfig(MODEL_ID, REVISION, REVISION, args.profile, device, dtype,
                                 max_new_tokens=args.max_new_tokens)
        workloads = read_workloads()
        selected = [w for w in workloads if args.workload in ("all", w["id"])]
        if args.execute and (os.environ.get("PYTHONHASHSEED") != "0"
                             or os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8"):
            print(json.dumps({"error_code": "DETERMINISM_REQUIRED", "complete": False}), file=sys.stderr)
            return 2
    except (ValueError, OSError, TypeError, RecursionError):
        print(json.dumps({"error_code": "INVALID_CONFIG", "complete": False}), file=sys.stderr)
        return 2
    session = str(uuid4())
    loaded = None
    record = None
    try:
        for workload in selected:
            record = _draft(config, args.source_sha, args.dirty, args.patch_sha256, session)
            if args.execute:
                if loaded is None:
                    loaded = load_reference(config, offline=args.offline,
                                            clock=time.perf_counter if args.measure else None)
                    determinism = configure_determinism(loaded)
                    if args.measure:
                        load = LoadMeasurement(**loaded.load_timing)
                        record = None  # From here on, the measured lines are the evidence.
                        _emit_measured("load", session_id=session, **asdict(load))
                if args.measure:
                    record = None  # Each trial now owns and prints its own manifest.
                    _measure_workload(workload, loaded, config, determinism, lambda: _draft(
                        config, args.source_sha, args.dirty, args.patch_sha256, session))
                    continue
                _execute(record, loaded, workload["messages"], config, determinism)
            _emit(record)
        return 0
    except (KeyboardInterrupt, Exception) as error:
        code, status, exit_code = _failure(error)
    finally:
        loaded = None
    if record is not None:
        record.update(_incomplete(status))
        _emit(record)
    print(json.dumps({"error_code": code, "complete": False}), file=sys.stderr)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
