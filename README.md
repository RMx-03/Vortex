# Vortex

Vortex is an experimental single-GPU inference runtime for decoder-only language models. The project explores how concurrent requests share GPU compute and memory through explicit scheduling, continuous batching, sequence lifecycle management, and KV-cache ownership.

**Development scaffold complete. Phase 0 reference implementation built and run on one GPU setup.** The default branch contains the development scaffold. The reference implementation and qualification tooling are on [`feat/phase0-baseline`](https://github.com/RMx-03/Vortex/tree/feat/phase0-baseline). Phase 0 is not closed. The serving runtime is planned.

## Phase 0 reference baseline

Phase 0 establishes a reproducible token reference before Vortex develops its own prefill and decode loop. The reference path uses Hugging Face Transformers generation on PyTorch with greedy decoding, a fresh Transformers cache for each request, and explicit prompt and output token limits. Reference runs pin the seed to zero.

| Component | Implemented on the Phase 0 branch |
| --- | --- |
| Reference configuration | Immutable model and tokenizer configuration for `Qwen/Qwen3-0.6B` at [`c1899de`](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca). Explicit profiles target Windows CPU/FP32 and one Linux NVIDIA T4 on `cuda:0` with FP16. |
| Environment and loading | Hash-locked dependency profiles for CPython 3.11.18, explicit device and dtype selection, and fixed-revision model asset validation. |
| Generation | Bounded non-thinking chat generation with the pinned tokenizer template. The adapter returns generated token IDs and validates request-level cache behavior. |
| Manifests and comparison | Versioned run manifests record source, environment, inputs, and outputs. The offline comparator checks exact token IDs for compatible records. |
| GPU qualification | An opt-in harness defines twelve real captures across primary and fresh replay processes, with nine same-prompt comparisons. It passed in three Colab T4 sessions. Golden approval is a separate acceptance step. |
| Benchmark infrastructure | A reference runner and fixed prompt workloads provide a starting point for controlled experiments. Timed runs passed on the same T4 setup. Their numbers are private, and no performance result or comparison is published. |

Read the [reference contract](https://github.com/RMx-03/Vortex/blob/000f4b39864a6f3ea85cb04dfda6fed23c591f9f/docs/reference-baseline.md), [environment and locks](https://github.com/RMx-03/Vortex/blob/000f4b39864a6f3ea85cb04dfda6fed23c591f9f/docs/reference-environment.md), [GPU workflow](https://github.com/RMx-03/Vortex/blob/000f4b39864a6f3ea85cb04dfda6fed23c591f9f/docs/reference-gpu-workflow.md), [GPU harness guide](https://github.com/RMx-03/Vortex/blob/000f4b39864a6f3ea85cb04dfda6fed23c591f9f/tests/gpu/README.md), and [benchmark methodology](https://github.com/RMx-03/Vortex/blob/000f4b39864a6f3ea85cb04dfda6fed23c591f9f/docs/benchmarks.md).

### Verified public coverage

All four Windows and Ubuntu jobs on Python 3.11 and 3.14 passed [hosted CI for commit `f708d01`](https://github.com/RMx-03/Vortex/actions/runs/52081989971), the last commit that changed code or tests, including publication checks. Counts below are per Python version.

| Runner | CPU suite | GPU harness synthetic suite |
| --- | --- | --- |
| Windows | 352 passed, 1 expected POSIX-only skip | 57 passed, 1 intentional real-GPU skip |
| Ubuntu | 351 passed, 2 expected Windows-only skips | 57 passed, 1 intentional real-GPU skip |

CI exercises the harness on CPU with synthetic fixtures. It never uses a GPU or the pretrained model.

### GPU runs

In three Colab sessions in December 2026, the locked environment, the twelve captures with a fresh-process replay, the cache check, the timed runs, and the private export passed on a Tesla T4 with driver 580.82.07 in FP16. The outputs of the first session are approved as the private reference.

The evidence and the numbers are private, so a reader cannot check them. The results hold only for this exact setup. They show that the tokens repeat, not that the answers are correct. These points remain **NOT VERIFIED**: Kaggle, a free Colab session, other GPUs and driver versions, any model on Windows, the tiny random-weight CPU test, long prompts, the 32-token output limit on a GPU, the GPU library's own out-of-memory error, and time to first token.

## Intended serving architecture

The target is a FastAPI interface with token streaming over Server-Sent Events. Admission control bounds the queue, the scheduler selects work under token and capacity budgets, and the sequence manager owns request state, cancellation, and cleanup. The batch engine assembles prefill and decode work for a PyTorch executor. Explicit KV-cache allocation tracks capacity, ownership, and reclamation. Profiling measures latency, throughput, and memory across those boundaries.

```mermaid
flowchart LR
    API["API and tokenization"] --> Q["Admission and queue"]
    Q --> S["Scheduler"]
    S <--> L["Sequence lifecycle"]
    S --> B["Continuous batch engine"]
    B <--> K["KV-cache manager"]
    B --> E["PyTorch executor on CUDA"]
    E --> T["Sampling and token events"]
    T --> L
    T --> R["SSE response"]
```

The [architecture design](https://github.com/RMx-03/Vortex/blob/000f4b39864a6f3ea85cb04dfda6fed23c591f9f/docs/architecture.md), [scheduler notes](docs/scheduler.md), and [KV-cache design](docs/kv-cache.md) describe the planned runtime. The initial scope is one node and one GPU for small open-weight models. Multi-GPU execution, disaggregated prefill, speculative decoding, training, custom CUDA kernels, and production hosting are outside the initial scope.

## Roadmap

| Phase | Objective | Status |
| --- | --- | --- |
| 0 | Establish a reproducible reference inference baseline | In progress. The reference passed on one Colab T4 setup. Final acceptance pending. |
| 1 | Implement explicit autoregressive prefill and decode | Planned |
| 2 | Add request and sequence lifecycle management | Planned |
| 3 | Add admission control and scheduling across requests | Planned |
| 4 | Implement continuous batching | Planned |
| 5 | Implement explicit KV-cache allocation and reclamation | Planned |
| 6 | Add exact-prefix KV-cache reuse | Planned |
| 7 | Profile and benchmark against sequential generation and static batching | Planned |
| 8 | Document the system, measured results, and limitations for release | Planned |

## Development checks

Run the scaffold checks from the repository root with Git and Python 3.11 or newer. The command runs the CPU unit tests and the Git index publication check. It requires only the Python standard library.

```sh
python -B scripts/verify.py
```

See the [setup and reproducibility notes](docs/reproducibility.md), [contribution guide](CONTRIBUTING.md), and [engineering standards](CODE_QUALITY.md).

## License

Project licensing has not been finalized. No license grant is declared at this stage.
