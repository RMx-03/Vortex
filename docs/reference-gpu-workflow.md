# Reference run on a free GPU session

This runbook takes the pinned [reference baseline](reference-baseline.md) from a free
Colab or private Kaggle session to a verified private copy of its evidence.

**Status: passed on Colab only, with prepared cells.** In three sessions in December 2026, the
captures, the cache check, the timed runs and the export passed in FP16 on a Tesla T4 with
driver 580.82.07. The sessions ran on a paid Colab plan. The load record, the prompt-to-text
series and the copy step were part of the last session only. One private reference is approved.
The evidence and the numbers are private, so a reader cannot check them, and the results hold
only for this exact setup. They show that the tokens repeat, not that the answers are correct.
Read [what is not verified](#not-verified) first. Each run needs a separate approval of its
source SHA and session.

```mermaid
flowchart TD
    A[1. Check the free session] -->|suitable T4| B[2. Check out the reviewed source SHA]
    B --> C[3. Build the locked environment]
    C --> D[4. Capture and compare reference tokens]
    D --> E[5. Run timed trials, copy after each one]
    E --> F[6. Export a checksummed private bundle]
    F --> G[7. Download the copy and verify it]
    A -->|no suitable GPU| X[Defer]
    C -->|gate not met| X
    D -->|mismatch or failure| Y[Keep incomplete evidence and stop]
    E -->|failure| F
    F -->|incomplete| Y
    G -->|mismatch, download again| G
```

## Limits

- Use a GPU that the provider offers free of charge in an interactive session. If none is
  available, defer. Never buy compute units or switch to a paid runtime automatically.
- One exception: the owner can approve a run on the included monthly units of a Colab Pro plan
  that they already have. The approval then names `colab-pro` as the provider, so that the
  evidence does not call the session free.
- Quotas, session length and GPU type can change. Check what the session supplies.
- Grant no new account permissions. Do not mount Drive, add a provider secret or sign in to
  Hugging Face. The pinned model is public.
- Use one GPU, even when the session offers two.
- Keep the notebook and its output private. Clear all output before you share a notebook.

## Settings

Run steps 2 to 6 in `%%bash` cells. Each cell starts a new shell, so begin each one with
this block. Replace the two placeholders with the reviewed values. Do not calculate the
approval digest from the file in the session, because the digest exists to check that file.

```sh
set -euo pipefail
unset PYTHONPATH PYTHONHOME LD_PRELOAD  # The provider can preset these.
WORK=/content  # On Kaggle: /kaggle/working
SOURCE_SHA=REPLACE_WITH_REVIEWED_40_CHARACTER_SHA
APPROVAL_SHA256=REPLACE_WITH_REVIEWED_APPROVAL_SHA256
SRC=/tmp/vortex-source
RUN="$WORK/vortex-runs"
BASE=/tmp/vortex-environment
PYTHON="$BASE/t4-fp16/bin/python"
export CUDA_VISIBLE_DEVICES=0 PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1
export VORTEX_GPU_PROFILE=t4-fp16 VORTEX_GPU_SOURCE_SHA="$SOURCE_SHA"
export VORTEX_GPU_PRIVATE_ROOT="$RUN/private" VORTEX_GPU_CACHE=/tmp/vortex-assets
export VORTEX_GPU_UV="$BASE/uv"
export VORTEX_GPU_APPROVAL="$RUN/approval.json" VORTEX_GPU_APPROVAL_SHA256="$APPROVAL_SHA256"
```

`BASE` and `VORTEX_GPU_UV` must name the environment directory and the approved uv executable
from step 3. Source, environment and model assets stay in `/tmp`, so they do not mix with
the evidence under `RUN`.

## 1. Check the free session

Select a free GPU in the provider's own settings. The
[Colab](../notebooks/colab/00_gpu_check.ipynb) and
[Kaggle](../notebooks/kaggle/00_gpu_check.ipynb) notebooks print what PyTorch can see. This
command prints the values that the harness checks later:

```sh
env -u LD_LIBRARY_PATH nvidia-smi --id=0 --query-gpu=name,driver_version,memory.total,memory.free --format=csv,noheader
grep MemAvailable /proc/meminfo
df -h /tmp /content  # On Kaggle: df -h /tmp /kaggle/working
ldconfig -p | grep -E 'lib(cuda|nvidia-ml)\.so\.1'
```

The last command must list both libraries, and `nvidia-smi` must work without
`LD_LIBRARY_PATH`, because the harness does not pass it to its workers. If not, run
`ldconfig /usr/lib64-nvidia` on Colab or `ldconfig /usr/local/nvidia/lib64` on Kaggle, then
repeat both checks. Colab needed this in the one session where it was checked.
**NOT VERIFIED:** whether Kaggle needs it.

Continue only with a `Tesla T4` or `NVIDIA T4`, driver 560.35.05 or later, and at least
8 GiB of free GPU memory, 8 GiB of available host memory and 4 GiB of free space on the
evidence disk. The evidence disk is `/content` on Colab and `/kaggle/working` on Kaggle.
`/tmp` must also hold the locked environment and the model assets. On Colab, `df` showed
6.6 GiB in use after the installation, and the model files add about 1.4 GiB. The peak during
the installation was not recorded and can be higher. The harness does not check `/tmp`.

The driver floor is a compatibility check. The approval in step 4 needs a separate security
review of the exact driver version. In every other case, [defer](#defer).

## 2. Check out the reviewed source

```sh
git clone --no-checkout https://github.com/RMx-03/Vortex.git "$SRC"
git -C "$SRC" checkout --quiet --detach "$SOURCE_SHA"
test "$(git -C "$SRC" rev-parse HEAD)" = "$SOURCE_SHA"
test -z "$(git -C "$SRC" status --porcelain=v1 --untracked-files=all)"
mkdir -p -m 700 "$RUN"
```

Use the full reviewed commit SHA, never a branch or a tag. Do not upload other source.

## 3. Build the locked environment

Run the [Linux cloud bootstrap](reference-environment.md#linux-cloud-bootstrap) with the same
`SRC` and `BASE`, in one cell. That section owns the commands and states their limits. The
provider's preinstalled Python and packages are not a substitute.

The last command there must print `IMPORTS_VERIFIED`. To repeat that check alone:

```sh
cd "$SRC"
env -u LD_LIBRARY_PATH "$PYTHON" -B scripts/verify_reference_environment.py --profile t4-fp16
```

## 4. Check correctness

Print the values that the approval needs:

```sh
"$PYTHON" -c 'import json, sys; print(json.dumps(sys.version))'
sha256sum "$(readlink -f "$PYTHON")" "$VORTEX_GPU_UV"
nvidia-smi --id=0 --query-gpu=driver_version --format=csv,noheader
```

Place the reviewed approval JSON at `$VORTEX_GPU_APPROVAL`. The
[harness guide](../tests/gpu/README.md#exact-opt-in-controls) defines its fields. The harness
stops with a `BLOCKED` or approval error when a control is missing, wrong or older than
24 hours. `VORTEX_GPU_CACHE` must not exist yet.

```sh
cd "$SRC"
VORTEX_GPU_EXECUTE=1 "$PYTHON" -B -m unittest discover -s tests/gpu -p "test_reference_parity.py" -v
```

The test captures twelve outputs and compares nine pairs. A skipped capture test is NOT
VERIFIED, not a pass. A failed test stops its cell, so print the digests in a new cell,
after a pass or a failure:

```sh
cat "$VORTEX_GPU_PRIVATE_ROOT"/*/review/qualification.INCOMPLETE
cat "$VORTEX_GPU_PRIVATE_ROOT"/*/review/primary-export.json
```

Each file gives the `archive_sha256` and `capture_index_sha256` of one archive in the
`exports` directory of the same attempt. Download every archive that exists:

- `exports/primary.zip` holds the first nine captures. It and `primary-export.json` are
  missing when the test fails before those captures finish.
- `exports/capture.zip` holds the whole attempt, complete or not.

If the test stops before an attempt starts, neither file exists. Reopen each archive from a
checkout on the computer that keeps the copy. `primary.zip` and an incomplete `capture.zip`
return exit code 2, because they are partial evidence.

```powershell
python -B tests/gpu/test_reference_parity.py --reopen $DownloadedArchive --destination $NewPrivateDestination --archive-sha256 $ArchiveSha256 --index-sha256 $IndexSha256
```

After a failure, stop here. After a pass, check the cache of the pinned model:

```sh
cd "$SRC"
VORTEX_GPU_EXECUTE=1 VORTEX_GPU_CACHE_PROBE=1 "$PYTHON" -B -m unittest discover -s tests/gpu -p "test_reference_cache.py" -v 2>&1 | tee "$RUN/cache-check.txt"
```

The check compares its output with the token IDs of captures `A1`, `B1` and `C1`. It needs
exactly one complete capture under `VORTEX_GPU_PRIVATE_ROOT`, made from the same source SHA.
Otherwise it stops before it loads the model:

| Code | Cause |
| --- | --- |
| `CAPTURE_MISSING` | No attempt under the private root has a complete capture. |
| `CAPTURE_AMBIGUOUS` | More than one attempt has a complete capture. |
| `CAPTURE_INVALID` | The capture is damaged or lacks required evidence. |
| `CAPTURE_SOURCE` | The capture was made from another source SHA. |

Use a new, empty `VORTEX_GPU_PRIVATE_ROOT` for each capture. If two complete captures exist,
move the older attempt out of the root and repeat only the cache check. The check never
chooses between them.

It syncs one line for each prompt to `cache-check-<session>.jsonl` under the private root,
also when a comparison fails. When there is no usable capture, the file holds one line with
the code. A failure in the preflight, the asset check or the model load leaves no JSON line,
and its reason is only in `cache-check.txt`. Download both files with the archives.

Timings from step 5 count only after this capture has passed its
independent review and received human approval.

## 5. Run the timed trials

Use the same session, approval and asset cache. The run waits for you after every measured
trial, so start it in the background. The cells for the copies can then run beside it:

```sh
cd "$SRC"
VORTEX_GPU_EXECUTE=1 VORTEX_GPU_MEASURE=1 setsid nohup timeout --kill-after=30 5400 "$PYTHON" -B -m unittest discover -s tests/gpu -p "test_baseline_measurement.py" -v \
  > "$RUN/timed-run.txt" 2>&1 < /dev/null &
```

`timeout` ends the whole run after 5400 seconds and leaves no code in the log. Use a lower
value if less of the approved time is left. The run waits for 35 copies, so with 5400 seconds each
copy must take about 2 minutes on average. The result of the test is in `timed-run.txt`, not
in the output of the cell.

The model loads once, and that load is timed. Each workload then runs two series, one for
generation and one from prompt to text, each with two warmups and five measured trials. The
test checks the approval again, then syncs every line to
`measurement-<session>-<workload>.jsonl` under `VORTEX_GPU_PRIVATE_ROOT` as the trial ends.
The file of workload A starts with the load record. The test passes only when all five
measured trials of every series succeed and the driver gave each GPU value at least once.
Export the files after a failure too. The
[benchmark protocol](benchmarks.md#sequential-reference-measurement) defines the intervals,
the fields and the failure codes.

### Copy the records after each measured trial

The synced files are only on the session's disk. A checked copy must be in your own private
storage before the next trial starts, so the run waits 35 times: after every measured trial
except the last, and before the first measured trial of each series. The last trial is
covered by steps 6 and 7. This wait has no off switch.

At each wait the run writes all lines so far to `copy-<session>-<lines>.jsonl` under
`VORTEX_GPU_PRIVATE_ROOT`. Look at the state of the run:

```sh
ls -tr "$VORTEX_GPU_PRIVATE_ROOT"
tail -n 5 "$RUN/timed-run.txt"
```

The test has ended when the log shows `OK` or `FAILED`, or when the time limit has passed.
Before that, the run waits when the last file in the list is a `copy-*.jsonl` file. If a
`.sha256` file stays last for more than a minute, the receipt was wrong. Enter the right one.

Download that copy file. On your own computer, move it to private storage and make a bundle
from it there. `$NewPrivateBundle` must be a new absolute path each time, and its parent must
exist. Run this in a checkout of the same source SHA. The exporter needs Python 3.11 or later
and no packages. `cmd` gives it the exact bytes, which a PowerShell pipeline can change:

```powershell
Move-Item -LiteralPath $DownloadedCopy -Destination $PrivateCopy
cmd /c "python -B scripts/export_reference_run.py --destination ""$NewPrivateBundle"" < ""$PrivateCopy"""
(Get-FileHash -Algorithm SHA256 -LiteralPath $PrivateCopy).Hash.ToLower()
```

The exporter must report `SERIES_INCOMPLETE`, which is normal for an unfinished run, or
`"complete": true`, which the lines up to the end of a workload give. After
`DESTINATION_INVALID`, choose a new folder and repeat the last two commands. After any other
result, download the file again. `PRIVATE_DATA` can also mean that the name of your computer or
account is a word in the metadata.

The printed digest is the receipt. Enter it in the session:

```sh
DIGEST=REPLACE_WITH_DIGEST_FROM_YOUR_COMPUTER
REQUEST="$(ls -tr "$VORTEX_GPU_PRIVATE_ROOT"/copy-*.jsonl | tail -n 1)"
echo "$DIGEST" > "${REQUEST%.jsonl}.sha256"
```

The digest proves that the file reached your computer, so never calculate it in the session.
The run continues within about a second, and only when the receipt is the SHA-256 of the exact
lines that it waits for. It ignores a wrong or old receipt, so you can correct a mistake. After
10 minutes without the right receipt, the test stops with `COPY_NOT_CONFIRMED` in
`timed-run.txt`. All earlier records stay. Export them with step 6.

Keep the session idle between a receipt and the next copy file, because other work can slow
the trial. The pauses also change the timings. Read
[what they change](benchmarks.md#gpu-trials) before you compare runs.

In one Colab session, the run stayed alive in the background and all 35 copies were
downloaded while it ran. **NOT VERIFIED:** whether Kaggle allows both.

## 6. Export a private bundle

Find the session in the file names `measurement-<session>-<workload>.jsonl`:

```sh
ls "$VORTEX_GPU_PRIVATE_ROOT"
```

Wait until the test has ended. In a new cell, replace the placeholder and export the files of
that session together. `ls` stops the cell when no file matches. The bundle directory must
not exist yet, and its parent must.

```sh
cd "$SRC"
SESSION=REPLACE_WITH_SESSION_FROM_THE_FILE_NAMES
ls "$VORTEX_GPU_PRIVATE_ROOT/measurement-$SESSION"-*.jsonl
cat "$VORTEX_GPU_PRIVATE_ROOT/measurement-$SESSION"-*.jsonl \
  | "$PYTHON" -B scripts/export_reference_run.py --destination "$RUN/measurement-$SESSION"
"$PYTHON" -m zipfile -c "$RUN/measurement-$SESSION.zip" "$RUN/measurement-$SESSION"
sha256sum "$RUN/measurement-$SESSION.zip"
```

Keep the printed `sha256sums_sha256` and the ZIP digest. An incomplete export stops the cell
before the ZIP step. To keep that bundle, set `SESSION` and run the last two commands in a
new cell.

| Exit code | Meaning |
| --- | --- |
| 0 | Every saved file was read back and every workload in the bundle is complete. |
| 2 | The destination was refused and nothing was written. |
| 3 | The bundle is incomplete or damaged. `error_code` gives the reason. |

### Bundle contents

| File | Content |
| --- | --- |
| `01-load.json` | The load record |
| `02-A-warmup-1.json`, ... | One validated trial or series summary each, numbered in run order. Names of the prompt-to-text series contain `prompt-to-text`. |
| `SHA256SUMS` | Checksum of every saved record, in the format that `sha256sum -c` reads |
| `INCOMPLETE` | Present from the start. Holds the reason once the export fails. |
| `COMPLETE` | Replaces `INCOMPLETE` in one rename, after every check. Holds the digest of `SHA256SUMS`. |

Each record is synced, read back and listed before the exporter reads the next line. A crash,
a full disk or a rejected line leaves the earlier records and `INCOMPLETE` in place. An
existing directory is never reused.

A bundle is complete when each workload in it has a summary for both series, each with at
least three successful measured trials. `OUTPUT_MISMATCH` makes the bundle incomplete, because
changed output discredits the whole workload. Another failure after three good trials of the
prompt-to-text series does not, so also read `error_code` in each summary. A failure in the
generation series ends the run before the other series, so that bundle is incomplete.
`COMPLETE` covers only the workloads in the bundle. For a full run, check that the report
lists `A`, `B` and `C`.

The exporter accepts `measurement_schema_version` 3 only. Verify an older bundle with the
source commit that made it, because its records or its interval were different.

The exporter validates each embedded manifest and recalculates each rate and summary. It
refuses unknown fields instead of dropping them, with one exception. The manifest contract
allows extra library keys in `effective_generation_config`. Those keys are kept, and only the
scans below cover them.

The exporter refuses credentials, email addresses and absolute local paths. It also refuses
the user or host name of the exporting machine in the metadata. `--verify` repeats every
check except the name check. The scans recognize known patterns only, and a bundle still
holds prompts and generated text. A bundle is private evidence, not a publication candidate.

## 7. Verify the private copy

Everything under `RUN` is on the session's disk. Losing the session loses every file that
you have not copied, so download the ZIP before you do anything else.

- **Colab:** download the ZIP from the Files pane. Saving the notebook does not save files.
- **Kaggle:** keep the notebook private and download the ZIP from its output files.
  **NOT VERIFIED:** how a private session currently keeps, shows and downloads files under
  `/kaggle/working`. Check this with a harmless file before step 4. Do not publish a dataset
  or a public version to move the files.

On the computer that keeps the copy, compare the ZIP digest, extract to a new private
directory outside the checkout, and verify every file:

```powershell
Get-FileHash -Algorithm SHA256 $DownloadedArchive
Expand-Archive -LiteralPath $DownloadedArchive -DestinationPath $NewPrivateDirectory
python -B scripts/export_reference_run.py --verify "$NewPrivateDirectory/measurement-$Session"
```

The run is exported when this prints `"complete": true` and the same `sha256sums_sha256` as
step 6. Matching checksums show an unchanged copy. They do not show who measured it or
approve a result. After that, stop the session to release the GPU.

A new session is a new run. Repeat every step, and never add its trials to an earlier bundle.

## Defer

Stop and record the reason when:

- no free T4 is available, or the free allowance ends;
- the driver, memory, disk or locked environment does not match;
- an approval is missing or out of date;
- you cannot confirm that storage is private, or cannot verify the downloaded copy.

Keep incomplete evidence as it is. Do not change the precision, model, prompts or limits to
get a result, and do not report an estimate in its place.

## Not verified

- Every step on Kaggle, and a free session on either provider.
- The exact commands of this guide. The prepared Colab cells followed it, with differences. In
  the last session, they started the timed run through a small script with `setsid nohup`,
  wrote the receipts and made the final bundle from Python, and downloaded files with Colab's
  `files.download` function.
- Other GPU types and other driver versions.
- Long prompts, and an answer that reaches the 32-token limit, on a GPU.
- Failures on a real GPU. Continuous integration checks failure handling with a simulated
  device, on Linux and Windows, but no test raises the GPU library's own out-of-memory error.
- Time to first token. The runner receives no per-token events, so it cannot supply this value.
