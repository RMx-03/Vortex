"""Private export contracts on real measured CLI records from a simulated device; no inference packages."""

from contextlib import redirect_stdout
from copy import deepcopy
import errno
from functools import cache
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import test_baseline_measurement as runner
from test_reference_manifest import resign

import export_reference_run as export
from export_reference_run import ExportError
import publication
from vortex.executor.reference_loading import ReferenceLoadingError
from vortex.executor.reference_manifest import canonical_digest

SUMS = "SHA256SUMS"
A_FILES = ["01-load.json", "02-A-warmup-1.json", "03-A-warmup-2.json", "04-A-measured-1.json",
           "05-A-measured-2.json", "06-A-measured-3.json", "07-A-measured-4.json", "08-A-measured-5.json",
           "09-A-summary.json", "10-A-prompt-to-text-warmup-1.json", "11-A-prompt-to-text-warmup-2.json",
           "12-A-prompt-to-text-measured-1.json", "13-A-prompt-to-text-measured-2.json",
           "14-A-prompt-to-text-measured-3.json", "15-A-prompt-to-text-measured-4.json",
           "16-A-prompt-to-text-measured-5.json", "17-A-prompt-to-text-summary.json"]
# Positions in these files: the load, a measured trial, the generation summary and the first prompt-to-text trial.
LOAD, TRIAL, SUMMARY, PIPELINE = 0, 3, 8, 9
# Every name written before COMPLETE, in order.
WRITTEN = ["INCOMPLETE", SUMS, *(item for name in A_FILES for item in (name, SUMS)), "INCOMPLETE"]
OTHER_UUID = "00000000-0000-4000-8000-000000000009"


@cache
def measured_cli():
    spec = importlib.util.spec_from_file_location("exported_baseline_cli", ROOT / "benchmarks/run_baseline.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_records(host=None, *extra, load=None):
    """What run_baseline.py --measure prints; the last --workload wins."""
    host = runner.Host() if host is None else host
    return host.run_cli(measured_cli(), "--execute", "--measure", *extra, load=load)[1]


@cache
def successful_run():
    return run_records(None, "--workload", "all")


def encoded(records):
    return b"".join(json.dumps(record).encode("ascii") + b"\n" for record in records)


class Lines:
    """Standard input that runs a check each time the exporter asks for the next line."""

    def __init__(self, records, before_read):
        self.lines, self.before_read, self.reads = [encoded([record]) for record in records], before_read, 0

    def readline(self, limit):
        self.before_read(self.reads)
        self.reads += 1
        return self.lines[self.reads - 1] if self.reads <= len(self.lines) else b""


class ExportCase(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.bundle = self.root / "bundle"
        self.all = deepcopy(successful_run())
        self.lines = self.all[:len(A_FILES)]
        # The real names of the test machine must not decide a result.
        for context in (patch.object(export.platform, "node", return_value="fixture-host"),
                        patch.dict(os.environ, dict.fromkeys(("USER", "USERNAME", "LOGNAME"), "fixture-user"))):
            context.start()
            self.addCleanup(context.stop)

    def refused(self, code, operation):
        with self.assertRaises(ExportError) as caught:
            operation()
        self.assertEqual(caught.exception.code, code)
        self.assertNotIn(str(self.root), str(caught.exception))

    def files(self):
        return {path.name for path in self.bundle.iterdir()}

    def saved(self):
        """Records listed in the bundle, after an independent check of their checksums."""
        records = []
        for line in (self.bundle / SUMS).read_bytes().decode("ascii").splitlines():
            digest, name = line.split("  ")
            data = (self.bundle / name).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), digest)
            records.append(json.loads(data))
        return records

    def assert_incomplete(self, code, records):
        self.assertNotIn("COMPLETE", self.files())
        self.assertEqual((self.bundle / "INCOMPLETE").read_bytes(), code.encode("ascii") + b"\n")
        self.assertEqual(self.saved(), records)
        self.assertEqual(len(self.files()), len(records) + 2, "a refused or partial file was left behind")
        self.refused(code, lambda: export.verify_bundle(self.bundle))

    def run_main(self, stream, *arguments):
        output = io.StringIO()
        with patch.object(sys, "stdin", SimpleNamespace(buffer=stream)), redirect_stdout(output):
            status = export.main([str(argument) for argument in arguments])
        return status, json.loads(output.getvalue())


class DestinationTests(ExportCase):
    def test_export_outside_checkout(self):
        taken = self.root / "taken"
        taken.mkdir()
        public = (ROOT / "measurement-export", ROOT / "results" / "measurement-export")
        for destination in (*public, Path("measurement-export"), taken / ".." / "bundle",
                            Path("//server/share/bundle"), self.root / "absent" / "bundle", taken):
            with self.subTest(destination=destination.parts[-3:]):
                self.refused("DESTINATION_INVALID", lambda: export.export_run(self.lines, destination))
        self.assertEqual([path.name for path in self.root.iterdir()], ["taken"])
        self.assertEqual(list(taken.iterdir()), [])
        self.assertFalse(any(path.exists() for path in public))

        self.assertEqual(export.export_run(self.lines, self.bundle), self.bundle)
        before = {name: (self.bundle / name).read_bytes() for name in self.files()}
        self.refused("DESTINATION_INVALID", lambda: export.export_run(self.all, self.bundle))
        self.assertEqual({name: (self.bundle / name).read_bytes() for name in self.files()}, before)

    def test_linked_destination_is_refused(self):
        private, link = self.root / "private", self.root / "link"
        private.mkdir()
        for target in (private, ROOT / "results"):
            try:
                link.symlink_to(target, target_is_directory=True)
            except OSError:
                self.skipTest("Windows symlink fixture permission unavailable; Linux path NOT VERIFIED")
            self.refused("DESTINATION_INVALID", lambda: export.export_run(self.lines, link / "bundle"))
            self.assertFalse((target / "bundle").exists())
            link.unlink()

    @unittest.skipUnless(os.name == "nt", "junctions exist only on Windows")
    def test_junction_destination_is_refused(self):
        private, junction = self.root / "private", self.root / "junction"
        private.mkdir()
        subprocess.run(["cmd", "/c", "mklink", "/J", str(junction), str(private)],
                       capture_output=True, timeout=60, check=True)
        self.addCleanup(os.rmdir, junction)  # Removes the junction, never its target.
        self.assertTrue(os.path.samefile(junction, private))
        self.refused("DESTINATION_INVALID", lambda: export.export_run(self.lines, junction / "bundle"))
        self.assertEqual(list(private.iterdir()), [])


class WhitelistTests(ExportCase):
    def export_changed(self, index, change, code):
        """Change one record, then require that it is refused and that only earlier records are saved."""
        lines = deepcopy(self.lines)
        change(lines[index])
        if "manifest" in lines[index]:
            resign(lines[index]["manifest"])  # Reach the semantic checks behind the digests.
        self.bundle = Path(tempfile.mkdtemp(dir=self.root)) / "bundle"
        self.refused(code, lambda: export.export_run(lines, self.bundle))
        self.assert_incomplete(code, self.lines[:index])

    def test_manifest_whitelist(self):
        export.export_run(self.all, self.bundle)
        self.assertEqual(self.saved(), self.all)

        trial, summary = TRIAL, SUMMARY
        cases = [(trial, path, "x") for path in (
            ("hostname",), ("measurement", "note"), ("measurement", "timing", "note"),
            ("device_memory_before", "note"), ("manifest", "note"), ("manifest", "provenance", "account"),
            ("manifest", "numerical", "environment", "hostname"), ("manifest", "outputs", "note"))]
        cases += [(summary, ("note",), "x"), (summary, ("wall_seconds", "p99"), 1.0),
                  (trial, ("measurement", "ttft_seconds"), .1), (trial, ("measurement", "complete"), 1),
                  (trial, ("measurement", "useful_tokens_per_second"), 99.0),
                  (trial, ("measurement", "useful_tokens"), 2), (trial, ("measurement", "timing"), None),
                  (trial, ("measurement", "timing", "wall_seconds"), 0.0),
                  (trial, ("measurement", "interval"), "prompt_to_text"), (summary, ("interval",), "prompt_to_text"),
                  (PIPELINE, ("measurement", "interval"), "generate_raw_reference"),
                  (trial, ("kind",), "event"),
                  (trial, ("workload",), "D"), (trial, ("workload",), "B"), (trial, ("index",), 2),
                  (trial, ("phase",), "warmup"), (trial, ("error_code",), "OUT_OF_MEMORY"),
                  (trial, ("device_memory_before",), {"free_bytes": "x", "total_bytes": 1}),
                  (trial, ("manifest", "provenance", "session_id"), OTHER_UUID),
                  (summary, ("session_id",), OTHER_UUID), (summary, ("complete",), False),
                  (summary, ("completed",), 4), (summary, ("error_code",), "OUT_OF_MEMORY"),
                  (summary, ("aggregate_useful_tokens_per_second",), 99.0),
                  (trial, ("attention_implementation",), "sdpa"), (trial, ("attention_implementation",), None),
                  (trial, ("host_before",), None), (trial, ("host_before", "hostname"), "x")]
        cases += [(index, ("measurement_schema_version",), version)
                  for index in (LOAD, trial, summary) for version in (1, 2)]
        cases += [(LOAD, (field,), value) for field, values in (
            ("note", ("x",)), ("asset_source", ("network", None)), ("session_id", ("x", None)),
            ("asset_acquisition_and_verification_seconds", (0.0, None)), ("tokenizer_and_config_seconds", (-1.0, "1")),
            ("model_load_seconds", (0.0, True))) for value in values]
        ticks = self.lines[trial]["readings_before"]["system_cpu_ticks"]
        cases += [(trial, (side, field), value) for side in ("readings_before", "readings_after")
                  for field, values in (
                      ("hostname", ("x",)), ("process_cpu_seconds", (None, -1.0, 1)),
                      ("system_cpu_ticks", (0, dict.fromkeys(ticks, 0), dict(ticks, steal=None), dict(ticks, user=-1),
                                            dict(ticks, user=1.0), dict(ticks, total=1), {"user": 1})),
                      ("gpu_sm_clock_mhz", (-1, 1.0, True)), ("gpu_temperature_celsius", ("50",)),
                      ("gpu_throttle_reasons", (["idle"],))) for value in values]
        # A successful trial has both sets of readings.
        cases += [(trial, (side,), None) for side in ("readings_before", "readings_after")]
        cases += [(trial, ("host_before", field), value) for field, values in (
            ("cpu_model", ("", " padded", "two\nlines", "x" * 129, 85)), ("logical_cpus", (0, True, 2.0, "2")),
            ("load_average_1m", (-.1, True, 1, "0.41"))) for value in values]
        for index, path, value in cases:
            def change(record):
                for key in path[:-1]:
                    record = record[key]
                record[path[-1]] = value
            with self.subTest(path=path, value=value):
                self.export_changed(index, change, "RECORD_INVALID")

    def test_missing_trial_context_is_refused(self):
        for path in (("host_before",), ("attention_implementation",), ("host_before", "cpu_model"),
                     ("host_before", "logical_cpus"), ("host_before", "load_average_1m"), ("readings_before",),
                     ("readings_after",), ("readings_before", "process_cpu_seconds"),
                     ("readings_before", "system_cpu_ticks"), ("readings_before", "system_cpu_ticks", "steal"),
                     ("readings_after", "gpu_throttle_reasons")):
            def remove(record):
                for key in path[:-1]:
                    record = record[key]
                del record[path[-1]]
            with self.subTest(path=path):
                self.export_changed(TRIAL, remove, "RECORD_INVALID")

    def test_one_load_line_opens_every_run(self):
        load, first = self.lines[:2]
        for name, lines, kept in (("missing", self.lines[1:], 0), ("repeated", [load, load], 1),
                                  ("late", [load, first, load], 2)):
            with self.subTest(name):
                self.bundle = self.root / name
                self.refused("RECORD_INVALID", lambda: export.export_run(lines, self.bundle))
                self.assert_incomplete("RECORD_INVALID", lines[:kept])
        for field in load.keys() - {"kind"}:
            with self.subTest(missing=field):
                self.export_changed(LOAD, lambda record: record.pop(field), "RECORD_INVALID")

    def test_a_workload_must_finish_before_another_starts(self):
        load, first = self.lines[:2]
        workload_b = self.all[len(A_FILES):]
        for name, lines, kept in (("alternating", [load, first, workload_b[0]], 2),
                                  ("between-series", [*self.lines[:PIPELINE], workload_b[0]], PIPELINE)):
            with self.subTest(name):
                self.bundle = self.root / name
                self.refused("RECORD_INVALID", lambda: export.export_run(lines, self.bundle))
                self.assert_incomplete("RECORD_INVALID", lines[:kept])

    def test_repeated_run_and_backward_process_time_are_refused(self):
        def repeat(record):
            record["manifest"]["provenance"]["run_id"] = self.lines[1]["manifest"]["provenance"]["run_id"]

        def swap(record):
            record.update(readings_before=record["readings_after"], readings_after=record["readings_before"])
        for index in (TRIAL, PIPELINE):
            for change in (repeat, swap):
                with self.subTest(index=index, change=change.__name__):
                    self.export_changed(index, change, "RECORD_INVALID")

    def test_unavailable_values_and_a_refused_attention_setting_are_kept(self):
        host = runner.Host()
        host.cpuinfo = host.cpus = host.load = host.stat = host.driver = None
        lines = run_records(host)
        export.export_run(lines, self.bundle)
        self.assertEqual(self.saved(), lines)
        self.assertEqual(set(lines[1]["host_before"].values()), {None})
        readings = lines[1]["readings_after"]
        self.assertEqual({key for key, value in readings.items() if value is None},
                         readings.keys() - {"process_cpu_seconds"})

        host = runner.Host()
        host.model.config._attn_implementation = "sdpa"
        lines = run_records(host)
        self.bundle = self.root / "refused-attention"
        self.refused("SERIES_INCOMPLETE", lambda: export.export_run(lines, self.bundle))
        self.assert_incomplete("SERIES_INCOMPLETE", lines)

    def test_stale_manifest_is_refused_by_the_existing_validator(self):
        self.lines[TRIAL]["manifest"]["config_sha256"] = "0" * 64
        self.refused("RECORD_INVALID", lambda: export.export_run(self.lines, self.bundle))
        self.assert_incomplete("RECORD_INVALID", self.lines[:TRIAL])

    def test_trial_must_match_the_reviewed_prompt_and_its_own_output(self):
        def prompt(record):
            messages = [{"role": "user", "content": "An unreviewed prompt."}]
            record["manifest"]["numerical"]["prompt"].update(
                messages=messages, messages_sha256=canonical_digest({"messages": messages}))

        def output(record):
            record["manifest"]["outputs"].update(generated_ids=[22, 151643], sequence_ids=[11, 12, 13, 22, 151643])
        self.export_changed(1, prompt, "RECORD_INVALID")
        self.export_changed(TRIAL, output, "RECORD_INVALID")
        # A prompt-to-text trial must repeat the output of the generation series.
        self.export_changed(PIPELINE, output, "RECORD_INVALID")

        def count(record):
            # Self-consistent, but it counts the terminal EOS as useful output.
            record["measurement"].update(useful_tokens=2, useful_tokens_per_second=2 / 2.25)
        self.export_changed(TRIAL, count, "RECORD_INVALID")

    def test_missing_gpu_memory_is_refused(self):
        def change(record):
            timing = record["measurement"]["timing"]
            timing.update({key: None for key in timing if key != "wall_seconds"})
            record["measurement"]["peak_minus_baseline_allocated_bytes"] = None
        self.export_changed(TRIAL, change, "RECORD_INVALID")
        cpu = run_records(runner.Host("windows-cpu"))
        self.bundle = self.root / "cpu"
        export.export_run(cpu, self.bundle)
        self.assertEqual(self.saved(), cpu)

        cpu[TRIAL]["readings_before"]["gpu_temperature_celsius"] = 50  # No GPU ran this trial.
        self.bundle = self.root / "cpu-with-gpu-reading"
        self.refused("RECORD_INVALID", lambda: export.export_run(cpu, self.bundle))
        self.assert_incomplete("RECORD_INVALID", cpu[:TRIAL])

    def test_private_values_are_refused(self):
        values = ("/home/alice/runs", "C:\\Users\\alice", "~/runs/a", "file:/tmp", "\\\\server\\share",
                  "(copy)/home/alice", "/root", "alice@example.com", "hf_" + "a" * 34, "ghp_" + "a" * 36,
                  "Linux on FIXTURE-HOST", "built by fixture-user")
        for value in values:
            def platform(record):
                record["manifest"]["numerical"]["environment"]["platform"] = value

            def processor(record):
                record["host_before"]["cpu_model"] = value
            with self.subTest(value=value):
                self.export_changed(1, platform, "PRIVATE_DATA")
                self.export_changed(1, processor, "PRIVATE_DATA")

        def output(record):
            record["manifest"]["outputs"]["raw_text"] = "see /home/alice/runs"
        self.export_changed(TRIAL, output, "PRIVATE_DATA")

    def test_verifying_computer_does_not_add_its_own_names(self):
        export.export_run(self.lines, self.bundle)
        with patch.object(export.platform, "node", return_value="t4"):
            self.assertIs(export.verify_bundle(self.bundle)["complete"], True)
            # The same name is in the metadata, so an export on that computer is refused.
            self.bundle = self.root / "second"
            self.refused("PRIVATE_DATA", lambda: export.export_run(self.lines, self.bundle))
            self.assert_incomplete("PRIVATE_DATA", self.lines[:1])  # The load line names no machine.

        # A path that reached a bundle is still found in its copy.
        self.lines[TRIAL]["manifest"]["outputs"]["raw_text"] = "see /home/alice/runs"
        self.bundle = self.root / "third"
        with patch.object(export, "_PRIVATE", re.compile(r"(?!)")):
            export.export_run(self.lines, self.bundle)
        self.refused("PRIVATE_DATA", lambda: export.verify_bundle(self.bundle))

    def test_ordinary_text_is_not_mistaken_for_private_data(self):
        rendered = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        texts = ("4/2 and/or https://example.invalid/page </think>", "(a + b)/2", "(km)/h")
        for index, line in enumerate(line for line in self.lines if line["kind"] == "trial"):
            line["manifest"]["numerical"]["prompt"].update(
                rendered_prompt=rendered, rendered_sha256=hashlib.sha256(rendered.encode()).hexdigest())
            line["manifest"]["outputs"].update(raw_text=texts[index % len(texts)])
            resign(line["manifest"])
        self.assertEqual(self.lines[1]["host_before"]["cpu_model"], "Intel(R) Xeon(R) CPU @ 2.00GHz")
        # A user name can also be a prompt word, and root names nobody.
        with patch.dict(os.environ, USER="vortex", USERNAME="root"):
            export.export_run(self.lines, self.bundle)
        self.assertEqual(self.saved(), self.lines)


class CompletionTests(ExportCase):
    def test_atomic_complete_marker(self):
        events = []
        real_sync, real_replace = os.fsync, os.replace

        def sync(descriptor):
            if stat.S_ISREG(os.fstat(descriptor).st_mode):
                events.append("sync")
            real_sync(descriptor)

        def replace(source, target):
            self.assertNotIn("COMPLETE", self.files())
            if Path(target).name == "COMPLETE":
                self.assertEqual(self.saved(), self.lines)
            events.append(Path(target).name)
            real_replace(source, target)
        with patch.object(os, "fsync", sync), patch.object(os, "replace", replace):
            export.export_run(self.lines, self.bundle)
        self.assertEqual(events, [item for name in WRITTEN for item in ("sync", name)] + ["COMPLETE"])
        self.assertEqual(self.files(), {*A_FILES, SUMS, "COMPLETE"})
        self.assertEqual(export.verify_bundle(self.bundle), {"complete": True, "workloads": ["A"],
            "sha256sums_sha256": hashlib.sha256((self.bundle / SUMS).read_bytes()).hexdigest()})

        # Stop at every rename in turn: nothing before the last one may look complete.
        for step in range(len(WRITTEN) + 1):
            self.bundle = self.root / f"stopped-{step}"
            calls = []

            def stop(source, target):
                calls.append(target)
                if len(calls) > step:
                    raise KeyboardInterrupt
                real_replace(source, target)
            with self.subTest(step=step), patch.object(os, "fsync", lambda descriptor: None), \
                    patch.object(os, "replace", stop):
                with self.assertRaises(KeyboardInterrupt):
                    export.export_run(self.lines, self.bundle)
                self.assertNotIn("COMPLETE", self.files())
                if step >= 2:
                    self.assertEqual(self.saved(), self.lines[:(step - 2) // 2])
                    self.refused("UNFINISHED", lambda: export.verify_bundle(self.bundle))

    @unittest.skipUnless(os.name == "posix", "only POSIX can sync a directory")
    def test_every_new_name_is_synced_to_its_directory(self):
        events = []
        real_replace = os.replace

        def sync(descriptor):
            info = os.fstat(descriptor)
            if stat.S_ISDIR(info.st_mode):
                events.append(next(label for label, path in (("parent", self.root), ("bundle", self.bundle))
                                   if os.path.samestat(info, path.stat())))

        def replace(source, target):
            real_replace(source, target)
            events.append(Path(target).name)
        with patch.object(os, "fsync", sync), patch.object(os, "replace", replace):
            export.export_run(self.lines, self.bundle)
        expected = [item for name in (*WRITTEN, "COMPLETE") for item in (name, "bundle")]
        expected.insert(2, "parent")  # The bundle's own entry, before any trial is saved.
        self.assertEqual(events, expected)

    def test_each_trial_is_saved_before_the_next_line_is_read(self):
        def before_read(count):
            self.assertEqual(self.saved(), self.all[:count])
            self.assertIn("INCOMPLETE", self.files())
        stream = Lines(self.all, before_read)
        status, report = self.run_main(stream, "--destination", self.bundle)
        self.assertEqual((status, report["complete"], report["workloads"]), (0, True, ["A", "B", "C"]))
        self.assertEqual(stream.reads, len(self.all) + 1)

    def test_interruption_retains_prior_trials(self):
        def interrupted():
            yield from self.lines[:4]
            raise KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            export.export_run(interrupted(), self.bundle)
        self.assert_incomplete("UNFINISHED", self.lines[:4])

        # A crashed runner leaves half a line, or no summary.
        cut = encoded(self.lines[:4])[:-40]
        for name, data, code, kept in (("cut", cut, "RECORD_INVALID", 3),
                                       ("load-only", encoded(self.lines[:1]), "SERIES_INCOMPLETE", 1),
                                       ("no-summary", encoded(self.lines[:8]), "SERIES_INCOMPLETE", 8),
                                       ("one-series", encoded(self.lines[:9]), "SERIES_INCOMPLETE", 9),
                                       ("no-last-summary", encoded(self.lines[:16]), "SERIES_INCOMPLETE", 16),
                                       ("next-workload", encoded(self.all[:22]), "SERIES_INCOMPLETE", 22),
                                       ("empty", b"", "SERIES_INCOMPLETE", 0)):
            with self.subTest(name):
                self.bundle = self.root / name
                status, report = self.run_main(io.BytesIO(data), "--destination", self.bundle)
                self.assertEqual((status, report["complete"], report["error_code"]), (3, False, code))
                self.assert_incomplete(code, self.all[:kept])

    def test_interrupt_signal_does_not_lose_the_runners_last_lines(self):
        host = runner.Host()

        def interrupt(attempt, cache):
            if attempt == 4:
                raise KeyboardInterrupt
        host.on_attempt = interrupt
        lines = run_records(host)
        self.assertEqual(lines[4]["measurement"]["outcome"], "interrupted")
        handler = signal.getsignal(signal.SIGINT)

        def before_read(count):
            if count == 4:
                signal.raise_signal(signal.SIGINT)
        try:
            status, report = self.run_main(Lines(lines, before_read), "--destination", self.bundle)
        except KeyboardInterrupt:
            self.fail("the exporter stopped before the runner's last lines")
        self.assertEqual((status, report["error_code"]), (3, "SERIES_INCOMPLETE"))
        self.assert_incomplete("SERIES_INCOMPLETE", lines)
        self.assertEqual(signal.getsignal(signal.SIGINT), handler)

    def test_output_mismatch_discredits_the_series_but_other_late_failures_do_not(self):
        def drift(host):
            host.outputs = [22, 151643]

        def exhaust(host):
            raise MemoryError
        # At attempts 6 and 13, three measured trials of that series have already succeeded. A failure at
        # attempt 6 also ends the run before its prompt-to-text series, so the bundle stays incomplete.
        for fault, failing, code in ((drift, 6, "OUTPUT_MISMATCH"), (drift, 13, "OUTPUT_MISMATCH"),
                                     (exhaust, 6, "SERIES_INCOMPLETE"), (exhaust, 13, None)):
            host = runner.Host()
            host.on_attempt = lambda attempt, cache: fault(host) if attempt == failing else None
            lines = run_records(host)
            self.bundle = self.root / f"{fault.__name__}-{failing}"
            with self.subTest(self.bundle.name):
                if code:
                    self.refused(code, lambda: export.export_run(lines, self.bundle))
                    self.assert_incomplete(code, lines)
                else:
                    export.export_run(lines, self.bundle)
                    self.assertEqual(self.saved(), lines)
                    self.assertEqual(self.saved()[-2]["error_code"], "OUT_OF_MEMORY")
                    self.assertIs(export.verify_bundle(self.bundle)["complete"], True)

    def test_loading_failure_is_kept_as_incomplete_evidence(self):
        lines = run_records(load=ReferenceLoadingError("ASSET_INVALID"))
        self.refused("SERIES_INCOMPLETE", lambda: export.export_run(lines, self.bundle))
        self.assert_incomplete("SERIES_INCOMPLETE", lines)
        self.assertIn("01-manifest.json", self.files())


class StorageFailureTests(ExportCase):
    def test_checksum_readback_failure(self):
        real_sync, synced = os.fsync, []

        def corrupt(descriptor):
            if stat.S_ISREG(os.fstat(descriptor).st_mode):
                synced.append(descriptor)
                if len(synced) == 5:  # Two marker files, then line 1 and its checksum, then line 2.
                    os.lseek(descriptor, 0, os.SEEK_SET)
                    os.write(descriptor, b"X")
            real_sync(descriptor)
        with patch.object(os, "fsync", corrupt):
            self.refused("CHECKSUM_MISMATCH", lambda: export.export_run(self.lines, self.bundle))
        self.assert_incomplete("CHECKSUM_MISMATCH", self.lines[:1])

        # A file damaged after it was saved is found before completion.
        self.bundle = self.root / "damaged"

        def damaged():
            yield from self.lines
            path = self.bundle / A_FILES[2]
            path.write_bytes(path.read_bytes().replace(b"2.25", b"1.25"))
        self.refused("CHECKSUM_MISMATCH", lambda: export.export_run(damaged(), self.bundle))
        self.assertNotIn("COMPLETE", self.files())
        self.assertEqual((self.bundle / "INCOMPLETE").read_bytes(), b"CHECKSUM_MISMATCH\n")

    def test_private_copy_is_verified_without_the_original(self):
        original = export.export_run(self.lines, self.bundle)
        report = export.verify_bundle(original)

        def change(name, edit):
            def damage(copy):
                (copy / name).write_bytes(edit((copy / name).read_bytes()))
            return damage
        cases = {"intact": lambda copy: None,
                 "changed": change(A_FILES[2], lambda data: data.replace(b"2.25", b"1.25")),
                 "truncated": change(A_FILES[7], lambda data: data[:-1]),
                 "missing": lambda copy: (copy / A_FILES[0]).unlink(),
                 "extra": lambda copy: (copy / "notes.txt").write_bytes(b""),
                 "shorter list": change(SUMS, lambda data: b"".join(data.splitlines(True)[:-1])),
                 "outside": change(SUMS, lambda data: data.replace(b"  01-", b"  ../01-")),
                 "marker": change("COMPLETE", lambda data: b"")}
        for name, damage in cases.items():
            with self.subTest(name):
                copy = Path(shutil.copytree(original, self.root / name.replace(" ", "-")))
                damage(copy)
                status, result = self.run_main(None, "--verify", copy)
                if name == "intact":
                    self.assertEqual((status, result), (0, report))
                else:
                    self.assertEqual((status, result["error_code"]), (3, "CHECKSUM_MISMATCH"))

    def test_lines_so_far_make_a_checked_bundle(self):
        # Two warmups, five measured trials, a finished workload, and the start of the next one.
        for count, code in ((3, "SERIES_INCOMPLETE"), (8, "SERIES_INCOMPLETE"), (17, None), (19, "SERIES_INCOMPLETE")):
            with self.subTest(count=count):
                self.bundle = self.root / f"copy-{count}"
                status, report = self.run_main(io.BytesIO(encoded(self.all[:count])), "--destination", self.bundle)
                self.assertEqual((status, report.get("error_code")), (0 if code is None else 3, code))
                self.assertEqual(self.saved(), self.all[:count])

    def test_marker_alone_cannot_make_an_incomplete_series_complete(self):
        self.refused("SERIES_INCOMPLETE", lambda: export.export_run(self.lines[:7], self.bundle))
        digest = hashlib.sha256((self.bundle / SUMS).read_bytes()).hexdigest()
        (self.bundle / "COMPLETE").write_bytes(digest.encode("ascii") + b"\n")
        self.refused("SERIES_INCOMPLETE", lambda: export.verify_bundle(self.bundle))
        (self.bundle / "INCOMPLETE").unlink()
        self.refused("CHECKSUM_MISMATCH", lambda: export.verify_bundle(self.bundle))

    def test_disk_error_not_complete(self):
        calls = []
        with patch.object(os, "fsync", calls.append):
            export.export_run(self.lines, self.bundle)
        # The disk fills at each sync in turn and stays full, so even the reason cannot be written.
        for working in range(len(calls)):
            self.bundle = self.root / f"full-{working}"
            count = []

            def full(descriptor):
                count.append(descriptor)
                if len(count) > working:
                    raise OSError(errno.ENOSPC, "synthetic full disk")
            with self.subTest(working=working), patch.object(os, "fsync", full):
                self.refused("IO_FAILED", lambda: export.export_run(self.lines, self.bundle))
                self.assertNotIn("COMPLETE", self.files())
                self.assertFalse(any(name.startswith(".pending-") for name in self.files()))
                self.assertEqual("INCOMPLETE" in self.files(), working > 0)
                if working >= len(calls) // 2:
                    kept = self.saved()
                    self.assertGreaterEqual(len(kept), 3)
                    self.assertEqual(kept, self.lines[:len(kept)])
                with self.assertRaises(ExportError):
                    export.verify_bundle(self.bundle)


class CommandTests(ExportCase):
    def test_fresh_process_exports_and_verifies(self):
        def command(*arguments, data=b""):
            run = subprocess.run([sys.executable, "-B", str(ROOT / "scripts/export_reference_run.py"),
                *map(str, arguments)], input=data, cwd=self.root, capture_output=True, timeout=60, check=False)
            return run.returncode, json.loads(run.stdout)
        status, report = command("--destination", self.bundle, data=encoded(self.all))
        self.assertEqual((status, report["workloads"]), (0, ["A", "B", "C"]))
        self.assertEqual(self.saved(), self.all)
        self.assertEqual(command("--verify", self.bundle), (0, report))
        status, report = command("--destination", ROOT / "results" / "bundle", data=encoded(self.all))
        self.assertEqual((status, report["error_code"]), (2, "DESTINATION_INVALID"))


class WorkflowDocumentTests(unittest.TestCase):
    NOTEBOOKS = ("notebooks/colab/00_gpu_check.ipynb", "notebooks/kaggle/00_gpu_check.ipynb")
    RUNBOOK = "docs/reference-gpu-workflow.md"

    def cells(self, name, kind):
        notebook = json.loads((ROOT / name).read_text(encoding="utf-8"))
        return [cell for cell in notebook["cells"] if cell["cell_type"] == kind]

    def text(self, name):
        if name in self.NOTEBOOKS:
            return "\n".join("".join(cell["source"]) for cell in self.cells(name, "markdown"))
        return (ROOT / name).read_text(encoding="utf-8")

    def test_notebooks_stay_capability_probes_without_outputs_or_attachments(self):
        for name in self.NOTEBOOKS:
            with self.subTest(name):
                code = self.cells(name, "code")
                self.assertEqual([(cell["outputs"], cell["execution_count"]) for cell in code], [([], None)] * 2)
                self.assertFalse(any("attachments" in cell for cell in self.cells(name, "markdown")))
                source = "".join("".join(cell["source"]) for cell in code)
                # No shell or magic line, and no path to an install, download or experiment.
                self.assertIsNone(re.search(r"(?m)^\s*[!%]", source))
                self.assertNotRegex(source, r"subprocess|os\.system|urllib|vortex|run_baseline|export_reference_run")
                self.assertIn("../../" + self.RUNBOOK, self.text(name))

    def test_publication_policy_accepts_each_public_file(self):
        for name in (*self.NOTEBOOKS, self.RUNBOOK, "docs/reproducibility.md", "results/README.md",
                     "scripts/export_reference_run.py", "tests/unit/test_reference_export.py"):
            with self.subTest(name):
                data = (ROOT / name).read_bytes()
                self.assertIsNone(publication.safe_blob(name, "100644", data, publication.policy()))

    def test_documented_commands_match_the_repository(self):
        found = {}
        for name in (self.RUNBOOK, *self.NOTEBOOKS):
            text = self.text(name).replace("\\\n", " ")
            for script, arguments in re.findall(r"((?:benchmarks|scripts|tests)/[\w/]+\.py)([^\n|`]*)", text):
                source = (ROOT / script).read_text(encoding="utf-8")
                flags = re.findall(r"(?<=\s)--[a-z][a-z0-9-]*", arguments)
                for flag in flags:
                    self.assertIn(f'"{flag}"', source, f"{name}: {script} {flag}")
                found.setdefault(script, set()).update(flags)
            for directory, pattern in re.findall(r'discover -s (\S+) -p "([^"]+)"', text):
                self.assertTrue(list((ROOT / directory).glob(pattern)), f"{name}: {pattern}")
        # The direct command skips the approval and preflight checks of the gated test.
        self.assertNotIn("benchmarks/run_baseline.py", found)
        self.assertEqual(found["scripts/export_reference_run.py"], {"--destination", "--verify"})
        self.assertEqual(found["tests/gpu/test_reference_parity.py"],
                         {"--reopen", "--destination", "--archive-sha256", "--index-sha256"})

    def test_runbook_sets_exactly_the_harness_controls(self):
        with patch.object(sys, "path", [str(ROOT / "tests/gpu"), *sys.path]):
            import test_reference_parity as harness
        controls = harness._OPERATOR_ENVIRONMENT - {"PATH", "LANG", "LC_ALL"}
        text = self.text(self.RUNBOOK)
        self.assertEqual({name for name in controls if not re.search(rf"\b{name}=", text)}, set())
        self.assertEqual(set(re.findall(r"\bVORTEX_[A-Z0-9_]+", text)),
                         {name for name in controls if name.startswith("VORTEX_")}
                         | {"VORTEX_GPU_MEASURE", "VORTEX_GPU_CACHE_PROBE"})
        for name, value in harness._EARLY_CONTROLS.items():
            self.assertIn(f"{name}={value}", text)
        self.assertIn('"VORTEX_GPU_MEASURE"', (ROOT / "tests/gpu/test_baseline_measurement.py").read_text("utf-8"))

    def test_relative_links_resolve(self):
        for name in (*self.NOTEBOOKS, self.RUNBOOK, "docs/reproducibility.md", "results/README.md"):
            for link in re.findall(r"\]\(([^)#\s]+)[^)]*\)", self.text(name)):
                if "://" not in link:
                    self.assertTrue(((ROOT / name).parent / link).exists(), f"{name}: {link}")


if __name__ == "__main__":
    unittest.main()
