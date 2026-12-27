# Benchmark protocol

**Planned protocol; no comparative benchmark runner and no measurement of the Vortex runtime exist yet.** The one implemented part is the [sequential reference measurement](#sequential-reference-measurement) below. It has run on a GPU, but its numbers are private and no performance result is published. Separate correctness from performance: a variant must first pass the relevant [integration](../tests/integration/README.md) and [GPU correctness](../tests/gpu/README.md) checks. For a Vortex variant, these checks are still planned. A faster incorrect output is not a serving improvement.

## Comparable systems and workloads

Compare sequential Hugging Face, static batching and each implemented Vortex variant on **the same GPU, model/tokenizer revision, precision, generation settings and workload manifest**. Record any deliberate difference, such as batching or cache policy, as the variable under study. The initial reference model is `Qwen/Qwen3-0.6B`; its exact revision and execution configuration are pinned in the [reference baseline](reference-baseline.md).

| Planned system | Work contract |
| --- | --- |
| Sequential HF | One `model.generate()` request at a time; concurrent offered requests wait in the same measurement adapter. Queue time must include that wait. |
| Static batch HF | Fixed membership for each generation batch. Declare batch size, arrival-order grouping, maximum formation wait, padding/masking and per-request stopping. Finished rows cannot be counted as useful generation while the batch drains. |
| Vortex variant | Explicit prefill/decode runtime loop with the variant's declared scheduler, token/sequence budgets and KV policy. Continuous membership changes occur between iterations. |

Use the same synthetic request IDs, tokenized prompts and output limits for each comparison cell. Start with greedy token-ID parity; do not compare different chat templates, EOS rules, quantization or sampling settings as if only scheduling changed. Record actual output lengths and exclude prompt/padding/terminal-only control tokens consistently from reported output-token counts.

Run two distinct load modes: a fixed **open-loop arrival trace**, independent of completions, and a **closed-loop concurrency** sweep whose clients submit the next request after a terminal outcome. Their results must not be pooled. Closed-loop arrival times naturally differ across systems; its comparable controls are client count, request sequence and replenishment rule. Open-loop runs must record intended versus actual arrivals and load-generator delays, so an overloaded driver is not mistaken for a fast server. See the [workload manifest contract](../benchmarks/workloads/README.md).

Cancellation and prefix reuse need separate scenarios. If a baseline cannot interrupt generation or expose a metric, report that capability as unsupported/NOT VERIFIED rather than assigning it a zero or a fabricated equivalent. Keep comparisons to measurements that share the same observable boundary.

## Metric definitions

Use one monotonic server/adapter clock for `a` (actual request arrival), `s` (first scheduling), `t1 ... tn` (ordered output-token events emitted to the response channel), and `f` (terminal outcome observed after the last output event). Declare this instrumentation boundary for every engine. Record client arrival/receipt/connection-end timing separately on a client clock; do not subtract timestamps from different machines or label internal sampling time as streamed TTFT. Coalesced SSE chunks or text decoding may not expose individual token times: use token-event instrumentation or mark token cadence unavailable.

| Metric | Definition / unit / missing case |
| --- | --- |
| TTFT | `t1 - a`, seconds to first streamed output-token event. No emitted output means unavailable, with outcome/reason retained. |
| Queue latency | `s - a`, seconds to first scheduling; includes validation/admission and waiting under this boundary. Unscheduled requests have no queue-latency sample. |
| End-to-end latency | `f - a`, seconds to terminal outcome. Keep successful, cancelled, rejected and failed populations separate; device retirement time is recorded separately. |
| TPOT | Per-request mean `(tn - t1) / (n - 1)`, seconds/output token after the first. `n < 2` means unavailable, never zero. Also retain individual inter-token gaps as a separate distribution. |
| Throughput | Actual output tokens emitted during a declared trial divided by trial wall seconds. Report both total emitted tokens and the subset from successfully completed requests; include attempts/outcomes so cancelled output cannot masquerade as successful goodput. |
| Request rates | Offered, admitted and successfully completed requests/second, with explicit denominators and the same trial window. Report rejection/failure/cancellation counts and rates over all attempts. |
| GPU memory | Report resident baseline, absolute peak allocated bytes and absolute peak reserved bytes separately for the selected device; label any incremental peak explicitly. Do not add the baseline to an absolute peak that already includes it. Optionally report device-wide usage from a named tool; distinguish allocator reservation, process tensors, total device memory and host RAM. |
| KV utilization | Time series/peak of unavailable KV blocks divided by pool blocks, partitioned into reserved/owned and retiring capacity without double-counting. Also report populated cached tokens and capacity. A baseline without block telemetry is unavailable, not zero. |
| Cancellation | Cancellation signal to scheduling stop and to safe resource retirement, separately. Record tokens/work after the signal, cancel-before-prefill versus active-decode cases, and timeouts as cancellation reasons. |
| Concurrency scaling | Offered clients, queue depth, resident sequences, rate, latency, outcomes and memory per concurrency point. Offered concurrency is not necessarily active GPU concurrency. |

For an open-loop finite trial, start at the first intended arrival and stop only after all attempts have a terminal outcome **and** outstanding device work/resources are retired. Closed-loop trials use a predeclared request count or duration and the same explicit drain rule. Include idle gaps, queueing and drain in the wall window. If interrupted, retain it as incomplete; report an explicitly bounded partial window separately, never as a completed run.

Compute empirical p50/p95/p99 separately per metric, scenario, system and repetition. Use nearest-rank quantiles: sort `N` valid samples and select one-based index `ceil(p * N)` for `p = 0.50, 0.95, 0.99`; empty populations are unavailable. Publish sample counts and missing/outcome counts. TPOT percentiles over per-request means and percentiles over all inter-token gaps are different statistics and must be labelled. Report between-repetition variation; do not average percentile values and call them a pooled percentile. Small samples do not establish tail guarantees, and dropping cancellations or failures from a latency plot requires adjacent counts/outcome distributions.

## Warmup, timing and repetition

Pin the [environment/run metadata](reproducibility.md#run-record) and predeclare warmup count/criterion, measured request count or duration, and repeat count. Plan at least three separately reset measured repetitions per cell; this is a minimum descriptive protocol, not a statistical confidence guarantee. Increase evidence when dispersion or tail claims warrant it, within authorized resource limits.

Load/download/setup are outside steady-state inference timing; cold-start costs are separate experiments. Warm every compared method consistently, drain warmup work, then reset counters, peak statistics and per-request state. Declare whether prefix caches are empty or intentionally warm; ordinary model warmup must not secretly warm only Vortex's measured prefixes. Repeat at matched settings, alternate method order to reduce drift, and retain every trial and exclusion reason rather than selecting the best run.

CUDA submission is asynchronous. Host end-to-end measurement must observe actual completion at the trial boundary; device-region timings need appropriately ordered CUDA events or synchronization outside the region. Do not insert global synchronization after every token solely to measure a concurrent service: it changes overlap and the workload. Keep wall-clock and device-region results distinct. See [PyTorch CUDA semantics](https://docs.pytorch.org/docs/stable/notes/cuda.html).

Collect profiler traces in separate labelled runs: instrumentation, console printing and artifact export can distort latency. Report attention backend/compilation and deterministic settings; seeds alone do not ensure identical outputs across releases or devices. Do not pool GPU types or treat different notebook sessions as controlled implementation-only comparisons. Rerun all compared methods on the new hardware/session and retain session identity when availability changes.

## Sequential reference measurement

`benchmarks/run_baseline.py --measure` times the pinned Hugging Face reference, one request at a time. It describes one method on one device. It does not serve concurrent requests, compare systems or establish an improvement, a capacity or a latency guarantee.

The [timed GPU test](#gpu-trials) passed in three sessions on [one Colab setup](reference-gpu-workflow.md). Only the last session used the current version, with the load record, both series and the waits for copies. The numbers are private. **NOT VERIFIED:** the direct command below on a GPU, Kaggle, other GPUs and time to first token. Continuous integration checks the ordering, arithmetic and failure handling against a simulated device only.

Run it only on a separately authorized host with the locked environment and reviewed cached assets. Accept its numbers only after the [token parity qualification](../tests/gpu/README.md) passes for the same profile. The command does not check that qualification.

```sh
PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 python benchmarks/run_baseline.py \
  --profile t4-fp16 --source-sha "$(git rev-parse HEAD)" --execute --offline --measure
```

One process loads the model once, and the first line it prints is the [load record](#load-record). Each workload then runs two separate series, first for the interval `generate_raw_reference` and then for `prompt_to_text`. A series has two warmups and five planned measured trials in a fixed order, each with a fresh cache, and ends with its own summary. The two series share no trial, no summary and no rate.

```mermaid
flowchart LR
    W[Two warmups] --> P[Check installed packages]
    P --> S1[Synchronize, read baseline, reset peaks]
    S1 --> B[Read processor and GPU state]
    B --> C1[Start clock]
    C1 --> G[Work of the interval]
    G --> S2[Synchronize]
    S2 --> C2[Stop clock]
    C2 --> A[Read processor and GPU state, then peaks]
    A --> M[Finish work outside the interval, release cache]
    M --> R[Print trial record]
    R -->|next trial| P
```

Warmups follow the same steps as measured trials. Their records are kept and labelled, and the summary excludes them.

### Load record

The load record has `kind` `load`, `measurement_schema_version`, `session_id` and four values:

| Field | Meaning |
| --- | --- |
| `asset_source` | What the local snapshot held just before each file was requested. `local_cache` means all seven files, `partial_cache` some of them, and `first_acquisition` none. |
| `asset_acquisition_and_verification_seconds` | Path checks, download or cache lookup, and hashing of every file. This is not model loading. |
| `tokenizer_and_config_seconds` | Building the model and generation configuration and the tokenizer, with the tokenizer checks. |
| `model_load_seconds` | Building the model on the CPU, reading its weights, moving it to the device and setting evaluation mode. On `cuda:0` the clock stops only after synchronization. |

The three times follow each other without a gap. The environment check and the package imports come before the first one, and so does the start of CUDA. The parameter checks come after the last one.

A process loads once, so each value is one sample. It shows no variation, and trials do not make it more certain. `asset_source` does not describe the operating system's file cache. Hashing reads every file just before the model load, so `model_load_seconds` usually reads weights that are already in memory. Do not present it as a cold start.

### Timed intervals

#### `generate_raw_reference`

The interval is the whole `generate_raw_reference` call, from an idle device to observed completion. It includes work on the host that is not model execution: input and configuration validation, generation settings and cache construction, the Hugging Face generation loop, and checks of the output's shape, type, device and cache length. Do not present this interval as model or device time.

The installed-package and import-origin check runs before the clock starts, in every warmup and measured trial. A changed environment therefore stops the series with `ENVIRONMENT_MISMATCH` before that trial is timed, and the failed attempt keeps its record. Other callers of `generate_raw_reference` get the same check inside the call.

Loading, prompt preparation, copying token IDs to the host, validating those IDs, decoding and printing are outside the interval.

#### `prompt_to_text`

The interval starts on an idle device with the chat messages and ends, after synchronization, with the decoded text on the host. It covers prompt rendering and tokenization, the transfer of the prompt tensors, the `generate_raw_reference` call, the copy of the token IDs to the host, output slicing and decoding. The package check, the cache release and the printing stay outside.

It also includes the checks that the reference makes on the way. The prompt is rendered, tokenized directly and tokenized again as a check, the IDs are validated, and the output is decoded twice, with and without special tokens. The interval therefore includes more work than a pipeline without these checks would need. It is the time of one call in one process. It has no queue, network or server, so do not call it service or serving latency.

`useful_tokens_per_second` of this series divides by the whole pipeline time. It is not generation throughput.

### Trial records

Each attempt prints one JSON line when it ends. The line embeds the unchanged schema-1 manifest under `manifest`, next to `measurement_schema_version`, `kind`, `workload`, `phase`, `index` and `error_code`. `measurement_schema_version` is 3. Version 1 timed the package check too, so never combine or compare its durations with a later version. Version 2 timed the same `generate_raw_reference` interval, but it had no readings next to the clock, no load record and no `prompt_to_text` series. Do not pool its trials with version 3. The `measurement` object holds:

| Field | Meaning |
| --- | --- |
| `interval` | `generate_raw_reference` or `prompt_to_text`, the work that `wall_seconds` covers. |
| `complete`, `outcome` | `success`, `failed` or `interrupted`. Only a success has timing, counts or a rate. |
| `timing.wall_seconds` | The named interval, in seconds. |
| `timing.baseline_allocated_bytes`, `timing.baseline_reserved_bytes` | PyTorch allocator readings before the interval. Allocated bytes belong to live tensors. Reserved bytes are the allocator's pool. |
| `timing.absolute_peak_allocated_bytes`, `timing.absolute_peak_reserved_bytes` | Highest readings during the interval. They already include the baseline, so do not add the two. |
| `peak_minus_baseline_allocated_bytes` | Increase in allocated bytes over the baseline. |
| `generated_tokens`, `useful_tokens` | Generated IDs with and without a terminal EOS. An EOS-only output has zero useful tokens. |
| `useful_tokens_per_second` | Useful tokens divided by `wall_seconds`. |
| `ttft_seconds`, `tpot_seconds` | Always null. The runner receives no per-token events, and a total duration cannot supply them. |

On `cuda:0`, `device_memory_before` gives free and total device bytes, which also reflect the CUDA context and other processes. All memory fields are null on CPU, which means unavailable, not zero.

`host_before` describes the host just before the attempt, outside the interval. A null value is unavailable, never an estimate:

| Field | Meaning |
| --- | --- |
| `cpu_model` | Processor name from `/proc/cpuinfo`. Null on other systems, and when that file gives no name or more than one. |
| `logical_cpus` | Logical processors in the system. A container or an affinity setting can allow fewer. |
| `load_average_1m` | 1-minute system load average. Null on Windows. |

`attention_implementation` is the setting read from the loaded model. Generation refuses every value except `eager`.

`readings_before` and `readings_after` hold the state just before the clock starts and just after it stops. A null value is unavailable, never zero or an estimate:

| Field | Meaning |
| --- | --- |
| `process_cpu_seconds` | Processor time of this process, summed over all its threads. |
| `system_cpu_ticks` | The first line of `/proc/stat` as named counters since boot: `user`, `nice`, `system`, `idle`, `iowait`, `irq`, `softirq`, `steal`, `guest` and `guest_nice`. One tick is normally 1/100 s. `guest` time is already part of `user`, and `guest_nice` of `nice`. Null outside Linux, and when the line is incomplete or holds only zeros. |
| `gpu_sm_clock_mhz` | Current clock of the GPU's streaming multiprocessors. |
| `gpu_temperature_celsius` | GPU core temperature. |
| `gpu_throttle_reasons` | Bit mask of the reasons that the driver gives for the current clocks, listed below. Zero means that it gives none. |

The GPU values come from NVML, the library of the NVIDIA driver, and are null on CPU. NVML defines the [reason bits](https://docs.nvidia.com/deploy/nvml-api/group__nvmlClocksEventReasons.html), and a mask can combine them:

| Value | Reason |
| --- | --- |
| 1 | GPU idle |
| 2 | Application clocks setting |
| 4 | Software power cap |
| 8 | Hardware slowdown |
| 16 | Sync boost |
| 32 | Software thermal slowdown |
| 64 | Hardware thermal slowdown |
| 128 | Hardware power brake |
| 256 | Display clock setting |

The difference between the two readings covers the interval, but not the same length for every value. Process time is read last before the clock starts and first after it stops. The system counters also include their own reading. The GPU values are three separate moments at each end, not an average or a maximum of the interval, and the GPU is already idle at both. They cannot show a short slowdown inside it. A `steal` difference of zero does not prove that no other machine used the same processor, because a host does not have to report it.

The readings are outside the interval, but they are not free of influence. They run on the same thread just before the clock starts, so they add a short idle time for the GPU and leave some of their own data in the processor's caches. They also add time between trials. The library is opened once per workload, before its first trial. A failed attempt can have `readings_before` without `readings_after`. A reading that fails is null and does not change the outcome of the trial.

One summary line for each series gives its `interval` and the planned, attempted and completed measured trials, with the minimum, median and maximum `wall_seconds`. Its rate is total useful tokens divided by total seconds, not a mean of per-trial rates. `error_code` is the code that ended the series early, or null. `complete` is true when at least three measured trials succeeded, even if another error then ended the series. `OUTPUT_MISMATCH` is the exception: changed output discredits every timing in the series, so `complete` is false and the wall statistics and rate are null, while the counts remain. Timings on the earlier trial lines of such a series must not be used either. Every trial of a workload, in both series, is compared with its first output, so a mismatch in the `prompt_to_text` series discredits the `generate_raw_reference` series too, although the summary of that series was already printed. Samples this small support no percentile or tail claim.

### Failures

The first failure ends the run, because a CUDA fault can invalidate the session. Nothing is retried. The failed attempt and the summary of its series are still printed, earlier lines remain, and the exit codes match the [reference CLI](reference-baseline.md#cli-and-verification). A failure in the `generate_raw_reference` series means that the workload has no `prompt_to_text` series. A failure before the load record, such as a loading error, prints only the plain incomplete manifest.

| Code | Cause |
| --- | --- |
| `INVALID_DURATION` | An interval or a load time was zero, negative or not finite. |
| `INVALID_MEMORY` | A CUDA reading was missing, zero or inconsistent. PyTorch reports a missing counter as zero. |
| `RETAINED_CACHE` | The request cache was still referenced after the trial, so later readings would include it. |
| `OUTPUT_MISMATCH` | Token IDs differed from the first attempt, so no timing of the workload can be trusted. |
| `REQUEST_FAILED` | Another native error, including a device fault reported while synchronizing. |

An interruption that lands between trials, while a manifest is being drafted or validated, the host is being read or a line is being printed, can lose that attempt's line and the summary. Earlier lines remain and the exit code is still 130. Treat a series without a summary line as incomplete.

Loading and generation errors keep their own codes. Output lines contain prompts and generated text. Redirect them to private storage outside the checkout. The command writes no files. `scripts/export_reference_run.py` saves lines in this format as a checksummed private bundle. The [free GPU workflow](reference-gpu-workflow.md#6-export-a-private-bundle) gives the gated procedure.

### GPU trials

`tests/gpu/test_baseline_measurement.py` is opt-in with `VORTEX_GPU_MEASURE=1`. It also needs the controls in the [GPU harness guide](../tests/gpu/README.md), with one exception: point `VORTEX_GPU_CACHE` at the populated asset cache from an earlier parity capture. Run it alone:

```sh
python -B -m unittest discover -s tests/gpu -p "test_baseline_measurement.py" -v
```

It times the load from the verified local cache, runs both series for all three workloads and checks that queued device work finishes inside the interval. The load record is the first line of the file for workload A. Each line is synced, as it is printed, to a new owner-only file under `VORTEX_GPU_PRIVATE_ROOT`, so a later crash of the process does not lose earlier attempts. Losing the machine can still lose that disk. The test passes only when all five measured trials of every series succeed and the driver gave each GPU value at least once. The last check comes after every record is saved. A series that stops after three or four still leaves its records for review.

After every measured trial except the last, the test waits until the operator confirms a checked copy of all lines so far in their own private storage. It also waits before the first measured trial of each series, so that every measured trial starts after a wait. That makes 35 waits in a full run. Each wait ends only when a receipt file holds the SHA-256 of those exact lines. After 10 minutes the test stops with `COPY_NOT_CONFIRMED`, before the next attempt. A series that stops this way has no summary line. The [workflow](reference-gpu-workflow.md#copy-the-records-after-each-measured-trial) gives the steps. The wait has no off switch in this test. `run_baseline.py --measure` alone never waits.

The waits are outside every interval, but they change what the trials measure. During a wait the GPU is idle, so it cools down and can lower its clock, and the processor's caches lose their content. Every measured trial therefore starts from an idle state, not directly after another trial or warmup. The waits also differ in length, because a person ends them.

The existing readings show part of this. `readings_before` holds the GPU clock, the temperature and the throttle reasons at the start, and the idle reason can be among them. The manifest timestamp is taken after the wait, so the difference between two timestamps includes it. No reading shows how fast the clock rises inside the interval.

Do not pool or compare these timings with timings of a run without such waits, including runs made before this rule was in the test. The records have no field for the waits. Use `source_sha` and the timestamps to tell the runs apart.

## Evidence and publication

No speedup, supported capacity or numerical result is asserted by this protocol. Retain raw events, manifests, output checks and environment records in operator-controlled private storage. Only separately approved sanitized evidence may be published, following the [results policy](../results/README.md); current policy permits only its README under `results/`.

```mermaid
flowchart TD
    Manifest["Pin environment and synthetic workload"] --> Correctness["Future correctness gate"]
    Correctness --> Warmup["Matched warmup / reset state"]
    Warmup --> Trials["Sequential HF / static HF / Vortex trials"]
    Trials --> Drain["Observe terminal outcomes / safe device drain"]
    Drain --> Retain["Checksummed private raw records / incomplete status"]
    Retain --> Analysis["Metric populations / repeated-run variation"]
    Analysis --> Review["Sanitize evidence / explicit human review"]
    Review --> Policy["Separate publication-policy approval when needed"]
    Policy --> Public["Approved public evidence only"]
```
