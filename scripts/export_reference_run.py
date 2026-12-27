#!/usr/bin/env python3
"""Save measured reference trials as a private checksummed bundle; never upload or publish.

Reads measured JSON lines, as the gated GPU test saves them, from standard input. Each line
is a synced file before the next line is read, so a later crash keeps every earlier trial.
A bundle holds prompts and generated text: keep it in private storage outside Git.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, fields
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import signal
import stat
import sys
from typing import BinaryIO
from uuid import UUID

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from publication import secret_present, strict_json
from vortex.executor.reference_loading import SYNTHETIC_PROMPTS
from vortex.executor.reference_manifest import _canonical_bytes, canonical_digest, validate_manifest
from vortex.metrics.baseline_measurement import (
    GENERATION_INTERVAL, INTERVALS, MEASURED_TRIALS, MEASUREMENT_SCHEMA_VERSION, WARMUP_TRIALS, LoadMeasurement,
    TimingMemory, TrialMeasurement, count_useful_tokens, summarize_trials,
)
from vortex.metrics.trial_readings import CPU_COUNTERS, GPU_VALUES

_MAX_FILE_BYTES = 1_048_576
_SUMS, _COMPLETE, _INCOMPLETE = "SHA256SUMS", "COMPLETE", "INCOMPLETE"
_PROMPTS = dict(zip(("A", "B", "C"), SYNTHETIC_PROMPTS))
_SCHEDULE = [("warmup", index + 1) for index in range(WARMUP_TRIALS)]
_SCHEDULE += [("measured", index + 1) for index in range(MEASURED_TRIALS)]
_SERIES_LINES = len(_SCHEDULE) + 1  # The trials of one interval and their summary.
# Absolute local paths, email addresses and Hugging Face tokens. The leading exclusions
# keep "and/or", "4/2", "(a + b)/2", URLs and the chat template's "</think>" legal.
_PRIVATE = re.compile(r"(?i)file:/|(?<![a-z0-9])[a-z]:[\\/]|\\\\[a-z0-9]"
                      r"|(?<![\w<./])~?/[\w.-]+/|(?<![\w<./)])~?/[\w.-]+$"
                      r"|[\w.+-]@[\w-]+\.\w|\bhf_[a-z0-9]{20}")
_ERRORS = {
    "DESTINATION_INVALID": "Name a new absolute directory outside the checkout, in an existing parent, "
                           "without links or '..'.",
    "RECORD_INVALID": "A line was cut off, out of order, or held a field or value outside the whitelist.",
    "PRIVATE_DATA": "A record held a credential, address, local path, user name or host name.",
    "IO_FAILED": "Reading or writing failed; check free space and permissions.",
    "CHECKSUM_MISMATCH": "A saved file is missing, changed, unexpected or unreadable.",
    "SERIES_INCOMPLETE": "A workload lacks a summary for an interval, or that series has fewer than three "
                         "successful measured trials.",
    "OUTPUT_MISMATCH": "Repeated output changed, so no timing in that workload can be used.",
    "UNFINISHED": "The export stopped before its final checks.",
}


class ExportError(Exception):
    """Finite reason an export or a copy is not complete; never holds paths or record values."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(_ERRORS[code])


def _require(condition: bool) -> None:
    if not condition:
        raise ValueError("unsupported evidence")


def _same(value: object, expected: object) -> None:
    # Digests keep True, 1 and 1.0 apart, and refuse missing and extra fields.
    _require(canonical_digest({"v": value}) == canonical_digest({"v": expected}))


def _measurement(result: dict) -> TrialMeasurement:
    """Rebuild the trial from its inputs; every other recorded field must follow from them."""
    timing = result["timing"]
    trial = TrialMeasurement(result["outcome"], None if timing is None else TimingMemory(**timing),
                             result["generated_tokens"], result["useful_tokens"], result["interval"])
    _same(result, trial.as_record())
    return trial


def _host(host: dict) -> None:
    """Accept only the three host fields; null is a value that the platform did not give."""
    _require(host.keys() == {"cpu_model", "logical_cpus", "load_average_1m"})
    model, cpus, load = host["cpu_model"], host["logical_cpus"], host["load_average_1m"]
    _require((model is None or re.fullmatch(r"[!-~](?:[ -~]{0,126}[!-~])?", model) is not None)
             and (cpus is None or (type(cpus) is int and cpus >= 1))
             and (load is None or (type(load) is float and load >= 0)))


def _readings(readings: dict, device: str) -> None:
    """Accept only the known readings; null is a value that the platform did not give."""
    _require(readings.keys() == {"process_cpu_seconds", "system_cpu_ticks", *GPU_VALUES})
    seconds, ticks = readings["process_cpu_seconds"], readings["system_cpu_ticks"]
    _require(type(seconds) is float and seconds >= 0)
    if ticks is not None:
        _require(ticks.keys() == set(CPU_COUNTERS) and any(ticks.values())
                 and all(type(value) is int and value >= 0 for value in ticks.values()))
    for name in GPU_VALUES:
        value = readings[name]
        _require(value is None or (device != "cpu" and type(value) is int and value >= 0))


def _load_label(record: dict, accepted: list[dict]) -> str:
    """Check the one load line, which opens a run and names its session."""
    session = record["session_id"]
    _require(not accepted and str(UUID(session)) == session)
    load = LoadMeasurement(**{field.name: record[field.name] for field in fields(LoadMeasurement)})
    _same(record, {"measurement_schema_version": MEASUREMENT_SCHEMA_VERSION, "kind": "load",
                   "session_id": session, **asdict(load)})
    return "load"


def _measured_label(record: dict, accepted: list[dict]) -> str:
    """Check a trial or summary against the whitelist and the order the runner prints them in."""
    workload = record["workload"]
    prompt = _PROMPTS[workload]
    session = accepted[0]["session_id"]  # The load line comes before every trial.
    done = [item for item in accepted if item.get("workload") == workload]
    # Every earlier workload is finished, so only this one can have an unfinished part.
    _require(len(done) == (len(accepted) - 1) % (len(INTERVALS) * _SERIES_LINES))
    position = len(done) // _SERIES_LINES
    interval, series = INTERVALS[position], done[position * _SERIES_LINES:]
    name = workload if interval == GENERATION_INTERVAL else f"{workload}-prompt-to-text"
    common = {"measurement_schema_version": MEASUREMENT_SCHEMA_VERSION, "workload": workload}
    if record["kind"] == "summary":
        code = series[-1]["error_code"]
        _require(series[-1]["kind"] == "trial" and (code is not None or len(series) == len(_SCHEDULE)))
        _same(record, {**common, "kind": "summary", "session_id": session,
                       **summarize_trials([_measurement(item["measurement"]) for item in series
                                           if item["phase"] == "measured"], code, interval=interval)})
        return f"{name}-summary"

    phase, index = _SCHEDULE[len(series)]
    manifest, code, memory = record["manifest"], record["error_code"], record["device_memory_before"]
    host, attention = record["host_before"], record["attention_implementation"]
    before, after = record["readings_before"], record["readings_after"]
    _same(record, {**common, "kind": "trial", "phase": phase, "index": index, "error_code": code,
                   "host_before": host, "device_memory_before": memory, "attention_implementation": attention,
                   "readings_before": before, "readings_after": after,
                   "measurement": record["measurement"], "manifest": manifest})
    validate_manifest(manifest)
    _host(host)
    # A refused setting is evidence for a failed trial, but a successful one always ran eager.
    _require(attention == "eager" or (not manifest["complete"] and (attention is None or type(attention) is str)))
    trial = _measurement(record["measurement"])
    _require(trial.interval == interval and manifest["outcome"] == trial.outcome)
    # The first failure ends a run, and one bundle holds one run.
    _require(accepted[-1].get("error_code") is None and manifest["provenance"]["session_id"] == session)
    _require(all(item["manifest"]["provenance"]["run_id"] != manifest["provenance"]["run_id"]
                 for item in accepted if item["kind"] == "trial"))
    for readings in (before, after):
        if readings is not None:
            _readings(readings, manifest["config"]["device"])
    _require(before is not None or after is None)
    _require(after is None or before["process_cpu_seconds"] <= after["process_cpu_seconds"])
    if memory is not None:
        _require(memory.keys() == {"free_bytes", "total_bytes"}
                 and all(type(value) is int and value >= 0 for value in memory.values()))
    if trial.complete:
        ids = manifest["outputs"]["generated_ids"]
        _require(code is None and after is not None
                 and manifest["numerical"]["prompt"]["messages"][0]["content"] == prompt
                 and (trial.timing.baseline_allocated_bytes is None) == (manifest["config"]["device"] == "cpu")
                 and trial.generated_tokens == len(ids)
                 and trial.useful_tokens == count_useful_tokens(ids, manifest["generation"]["eos_token_id"]))
        # The first trial succeeded if this one did; a silent change must not enter the bundle.
        first = done[0]["manifest"] if done else manifest
        _require(ids == first["outputs"]["generated_ids"]
                 and manifest["comparison_key_sha256"] == first["comparison_key_sha256"])
    else:
        _require(re.fullmatch(r"[A-Z_]{1,64}", code) is not None and manifest["numerical"] is None)
    return f"{name}-{phase}-{index}"


def _strings(value: object) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def _names_this_machine(record: dict) -> bool:
    """Search the metadata only; prompts and output are ordinary words."""
    manifest = record.get("manifest", record)
    numerical = manifest.get("numerical") or {}
    metadata = list(_strings([record.get("host_before"), manifest.get("provenance"), numerical.get("environment"),
                              numerical.get("effective_generation_config")]))
    names = {platform.node(), *(os.environ.get(key, "") for key in ("USER", "USERNAME", "LOGNAME"))}
    return any(re.search(rf"(?i)(?<!\w){re.escape(name)}(?!\w)", text)
               for name in names - {"", "root", "localhost"} for text in metadata)


def _accept(record: Mapping[str, object], accepted: list[dict]) -> tuple[str, bytes]:
    """Append an owned copy of one permitted record; return its file name and exact bytes.

    Unknown fields are refused, not dropped: a changed runner must not lose evidence silently.
    The one exception is effective_generation_config. The manifest contract allows extra
    library keys there, so they are kept, and only the pattern and name scans cover them.
    """
    try:
        data = _canonical_bytes(record)
        owned = json.loads(data)
        if "kind" in owned:
            _require(not accepted or "kind" in accepted[0])
            label = (_load_label if owned["kind"] == "load" else _measured_label)(owned, accepted)
        else:
            # A failure before the load line prints one plain manifest and nothing else.
            validate_manifest(owned)
            _require(not accepted and owned["numerical"] is None)
            label = "manifest"
    except (ValueError, TypeError, LookupError, AttributeError, ArithmeticError):
        raise ExportError("RECORD_INVALID") from None
    if any(_PRIVATE.search(text) or secret_present(text.encode("utf-8")) for text in _strings(owned)):
        raise ExportError("PRIVATE_DATA")
    accepted.append(owned)
    return f"{len(accepted):02d}-{label}.json", data


def _unfinished(accepted: list[dict]) -> str | None:
    """Return why these records are not a complete run, or None."""
    if any(item.get("error_code") == "OUTPUT_MISMATCH" for item in accepted):
        return "OUTPUT_MISMATCH"
    complete = [item["workload"] for item in accepted if item.get("kind") == "summary" and item["complete"]]
    workloads = {item["workload"] for item in accepted if "workload" in item}
    # The accepted order allows one summary for each interval.
    finished = workloads and all(complete.count(workload) == len(INTERVALS) for workload in workloads)
    return None if finished else "SERIES_INCOMPLETE"


def _create(destination: Path) -> Path:
    """Create the one new directory this export owns; an existing path is never reused."""
    try:
        text = os.fspath(destination).replace("\\", "/")
        _require(destination.is_absolute() and ".." not in text.split("/") and not text.startswith("//"))
        for parent in destination.parents:
            info = parent.lstat()
            _require(not stat.S_ISLNK(info.st_mode)
                     and not getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)
        _require(not destination.resolve().is_relative_to(ROOT))
        destination.mkdir(mode=0o700)
    except (OSError, ValueError):
        raise ExportError("DESTINATION_INVALID") from None
    return destination


def _sync_directory(directory: Path) -> None:
    if os.name == "posix":
        descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def _write(path: Path, data: bytes) -> None:
    """Sync data and read it back before it takes its final name, so no partial file has one."""
    temporary = path.with_name(f".pending-{path.name}")
    try:
        with temporary.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        if temporary.read_bytes() != data:
            raise ExportError("CHECKSUM_MISMATCH")
        os.replace(temporary, path)
        _sync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def _read(path: Path) -> bytes:
    _require(path.is_file() and not path.is_symlink() and path.stat().st_size <= _MAX_FILE_BYTES)
    return path.read_bytes()


def _reopen(bundle: Path) -> tuple[list[dict], bytes]:
    """Hash every listed file and repeat all record checks on the stored bytes."""
    accepted: list[dict] = []
    try:
        sums = _read(bundle / _SUMS)
        for line in sums.decode("ascii").splitlines():
            digest, name = line.split("  ")
            _require(re.fullmatch(r"[0-9]{2}-[A-Za-z0-9-]+\.json", name) is not None)
            data = _read(bundle / name)
            _require(hashlib.sha256(data).hexdigest() == digest)
            _require(_accept(json.loads(data), accepted) == (name, data))
    except (OSError, ValueError, RecursionError):
        raise ExportError("CHECKSUM_MISMATCH") from None
    return accepted, sums


def _mark_failed(bundle: Path, code: str) -> None:
    try:
        if (bundle / _COMPLETE).exists():
            os.replace(bundle / _COMPLETE, bundle / _INCOMPLETE)  # Works on a full disk.
        _write(bundle / _INCOMPLETE, f"{code}\n".encode("ascii"))
    except (OSError, ExportError):
        pass  # A full disk can refuse the reason; the existing marker still says incomplete.


def _export(records: Iterable[Mapping[str, object]], destination: Path) -> Path:
    bundle = _create(destination)
    accepted: list[dict] = []
    sums = b""
    try:
        _write(bundle / _INCOMPLETE, b"UNFINISHED\n")
        _sync_directory(bundle.parent)
        _write(bundle / _SUMS, sums)
        for record in records:
            name, data = _accept(record, accepted)
            # Only here: the computer that verifies a copy later has its own, unrelated names.
            if _names_this_machine(accepted[-1]):
                raise ExportError("PRIVATE_DATA")
            _write(bundle / name, data)
            sums += f"{hashlib.sha256(data).hexdigest()}  {name}\n".encode("ascii")
            _write(bundle / _SUMS, sums)
        reopened, stored = _reopen(bundle)
        if stored != sums:
            raise ExportError("CHECKSUM_MISMATCH")
        if reason := _unfinished(reopened):
            raise ExportError(reason)
        _write(bundle / _INCOMPLETE, f"{hashlib.sha256(sums).hexdigest()}\n".encode("ascii"))
        # One rename, after every check, is the only way a bundle becomes complete.
        os.replace(bundle / _INCOMPLETE, bundle / _COMPLETE)
        _sync_directory(bundle)
    except (OSError, ExportError) as error:
        code = error.code if isinstance(error, ExportError) else "IO_FAILED"
        _mark_failed(bundle, code)
        raise ExportError(code) from None
    return bundle


def export_run(records: Sequence[Mapping[str, object]], destination: Path) -> Path:
    """Write one run's measured lines to a new private directory and return it.

    destination is an absolute path that does not exist yet, outside this checkout, whose
    parent exists. Records are saved and synced one at a time. Returning means that every
    saved file was read back and every series is complete, including its summary. Otherwise
    ExportError is raised, and the saved records stay in destination, marked INCOMPLETE.
    An interruption propagates and leaves the same marker. Input is not mutated.
    """
    return _export(records, destination)


def verify_bundle(bundle: Path) -> dict[str, object]:
    """Check a bundle or a copy of it without writing; return its identity when complete.

    ExportError carries CHECKSUM_MISMATCH for damage, otherwise the reason an intact bundle
    is incomplete. Matching checksums show an unchanged copy, not who measured it.
    """
    accepted, sums = _reopen(bundle)
    digest = hashlib.sha256(sums).hexdigest()
    try:
        names = {item.name for item in bundle.iterdir()}
        if _INCOMPLETE in names or _COMPLETE not in names:
            code = _read(bundle / _INCOMPLETE).decode("ascii").strip() if _INCOMPLETE in names else ""
            raise ExportError(code if code in _ERRORS else "UNFINISHED")
        _require(len(names) == len(accepted) + 2 and _unfinished(accepted) is None
                 and _read(bundle / _COMPLETE) == f"{digest}\n".encode("ascii"))
    except (OSError, ValueError):
        raise ExportError("CHECKSUM_MISMATCH") from None
    return {"complete": True, "sha256sums_sha256": digest,
            "workloads": list(dict.fromkeys(item["workload"] for item in accepted if item["kind"] == "summary"))}


def _read_lines(stream: BinaryIO) -> Iterator[Mapping[str, object]]:
    while line := stream.readline(2 * _MAX_FILE_BYTES):
        try:
            _require(line.endswith(b"\n"))  # A crashed runner can leave half a line.
            record = strict_json(line.decode("utf-8"))
        except (ValueError, RecursionError):
            raise ExportError("RECORD_INVALID") from None
        yield record


def main(argv: list[str] | None = None) -> int:
    """Print one JSON report. Exit 0: complete; 2: destination refused; 3: incomplete or damaged."""
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--destination", type=Path, help="New private directory for the lines on standard input")
    action.add_argument("--verify", type=Path, help="Existing bundle, or a copy of one, to check")
    args = parser.parse_args(argv)
    try:
        bundle = args.verify
        if bundle is None:
            # Ctrl-C reaches both ends of a pipe. Stay to save the runner's interrupted trial and summary.
            previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
            try:
                bundle = _export(_read_lines(sys.stdin.buffer), args.destination)
            finally:
                signal.signal(signal.SIGINT, previous)
        report, status = verify_bundle(bundle), 0
    except ExportError as error:
        report = {"complete": False, "error_code": error.code, "error": str(error)}
        status = 2 if error.code == "DESTINATION_INVALID" else 3
    print(json.dumps(report, sort_keys=True))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
