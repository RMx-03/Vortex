"""Wall time and CUDA allocator memory for one raw generation at a time.

Imports are standard-library only; a CUDA measurement imports torch when called.
Nothing here loads a model, decodes output, profiles, exports or compares systems.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
import math
from statistics import median
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vortex.executor.reference_generation import RawGenerationOutput

WARMUP_TRIALS = 2
MEASURED_TRIALS = 5
MINIMUM_TRIALS = 3
_ERRORS = {
    "INVALID_DEVICE": "Measure only the explicit cpu or cuda:0 profile device.",
    "INVALID_DURATION": "The clock did not report a positive finite interval; discard this attempt.",
    "INVALID_MEMORY": "CUDA memory counters are missing or inconsistent; discard this attempt.",
    "INVALID_TRIAL": "A trial needs a known outcome; only success carries timing and token counts.",
    "OUTPUT_MISMATCH": "Repeated greedy output changed; do not trust timing from this series.",
    "RETAINED_CACHE": "The request cache outlived its trial; later memory readings would be wrong.",
}


class MeasurementError(ValueError):
    """Finite sanitized reason code for a measurement that must not be used."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(_ERRORS[code])


@dataclass(frozen=True)
class TimingMemory:
    """One interval in seconds, with allocator readings in bytes for one CUDA device.

    Baselines are resident before the interval. Absolute peaks already include
    them, so never add the two. Reserved bytes are the caching allocator's pool,
    not live tensors, and neither covers other processes or the CUDA context.
    All four memory fields are None on CPU, where they are unavailable, not zero.
    """

    wall_seconds: float
    baseline_allocated_bytes: int | None = None
    baseline_reserved_bytes: int | None = None
    absolute_peak_allocated_bytes: int | None = None
    absolute_peak_reserved_bytes: int | None = None

    def __post_init__(self) -> None:
        if (type(self.wall_seconds) not in (int, float) or not math.isfinite(self.wall_seconds)
                or self.wall_seconds <= 0):
            raise MeasurementError("INVALID_DURATION")
        allocated, reserved = self.baseline_allocated_bytes, self.baseline_reserved_bytes
        peak_allocated = self.absolute_peak_allocated_bytes
        peak_reserved = self.absolute_peak_reserved_bytes
        memory = (allocated, reserved, peak_allocated, peak_reserved)
        if memory == (None,) * 4:
            return
        # PyTorch reports a missing counter as zero, but loaded weights are never zero bytes.
        if (any(type(value) is not int or value <= 0 for value in memory)
                or not allocated <= reserved <= peak_reserved
                or not allocated <= peak_allocated <= peak_reserved):
            raise MeasurementError("INVALID_MEMORY")


@dataclass(frozen=True)
class TrialMeasurement:
    """One attempt. Only a success may hold timing or counts, so no other has a rate.

    generated_tokens includes a terminal EOS; useful_tokens excludes it.
    """

    outcome: str
    timing: TimingMemory | None = None
    generated_tokens: int | None = None
    useful_tokens: int | None = None

    def __post_init__(self) -> None:
        if self.complete:
            # At most one terminal control token separates the two counts.
            valid = (isinstance(self.timing, TimingMemory) and type(self.generated_tokens) is int
                     and type(self.useful_tokens) is int and self.generated_tokens >= 1
                     and self.generated_tokens - self.useful_tokens in (0, 1))
        else:
            valid = (self.outcome in ("failed", "interrupted")
                     and self.timing is self.generated_tokens is self.useful_tokens is None)
        if not valid:
            raise MeasurementError("INVALID_TRIAL")

    @property
    def complete(self) -> bool:
        return self.outcome == "success"

    @property
    def useful_tokens_per_second(self) -> float | None:
        """Zero for an EOS-only success; None when the attempt has no valid interval."""
        return self.useful_tokens / self.timing.wall_seconds if self.complete else None

    def as_record(self) -> dict[str, object]:
        """Return JSON-compatible evidence, naming unavailable metrics as null.

        generate exposes no per-token events. TTFT and TPOT are therefore
        unavailable and must never be derived from the duration and token count.
        """
        timing = self.timing
        increase = None
        if timing is not None and timing.baseline_allocated_bytes is not None:
            increase = timing.absolute_peak_allocated_bytes - timing.baseline_allocated_bytes
        return {"interval": "generate_raw_reference",
                "complete": self.complete, "outcome": self.outcome,
                "timing": None if timing is None else asdict(timing),
                "peak_minus_baseline_allocated_bytes": increase,
                "generated_tokens": self.generated_tokens, "useful_tokens": self.useful_tokens,
                "useful_tokens_per_second": self.useful_tokens_per_second,
                "ttft_seconds": None, "tpot_seconds": None}


def measure_generation(operation: Callable[[], RawGenerationOutput], *, device: str,
                       clock: Callable[[], float]) -> tuple[RawGenerationOutput, TimingMemory]:
    """Time one raw generation from an idle device to observed completion.

    clock returns monotonic seconds. On cuda:0 this drains earlier work, reads the
    baseline and resets peak statistics before the interval, then synchronizes
    before the clock stops and reads peaks before returning. It blocks the caller
    and changes process-wide peak statistics; use one measurement at a time.

    The interval covers all of operation, so pass only generate_raw_reference.
    Convert, decode and serialize the output afterwards, and release it before the
    next trial. Raises MeasurementError for an unusable reading; operation and
    native device errors propagate unchanged.
    """
    if device not in ("cpu", "cuda:0"):
        raise MeasurementError("INVALID_DEVICE")
    if device == "cpu":
        start = clock()
        raw = operation()
        try:
            return raw, TimingMemory(clock() - start)
        finally:
            del raw

    from torch import cuda
    cuda.synchronize(device)
    baseline = cuda.memory_allocated(device), cuda.memory_reserved(device)
    cuda.reset_peak_memory_stats(device)
    start = clock()
    raw = operation()
    try:
        cuda.synchronize(device)
        seconds = clock() - start
        return raw, TimingMemory(seconds, *baseline, cuda.max_memory_allocated(device),
                                 cuda.max_memory_reserved(device))
    finally:
        # A held error keeps this frame; do not let it keep the request cache too.
        del raw


def count_useful_tokens(generated_ids: Sequence[int], eos_token_ids: Sequence[int]) -> int:
    """Count generated IDs without a terminal EOS/pad control; EOS alone gives zero."""
    return len(generated_ids) - (generated_ids[-1] in eos_token_ids)


def summarize_trials(trials: Sequence[TrialMeasurement], error_code: str | None = None) -> dict[str, object]:
    """Describe one workload's measured attempts; exclude warmups before calling.

    error_code is the code that ended the series early, or None. Failed attempts
    stay in the counts but not in the timings. The aggregate rate is total useful
    tokens over total seconds, not a mean of per-trial rates. complete means at
    least MINIMUM_TRIALS succeeded. OUTPUT_MISMATCH withdraws completeness, timing
    and rate, since it discredits the earlier successes too. So few samples
    support no percentile, capacity or improvement claim.
    """
    done = [trial for trial in trials if trial.complete]
    trusted = error_code != "OUTPUT_MISMATCH"
    seconds = [trial.timing.wall_seconds for trial in done] if trusted else []
    return {"planned": MEASURED_TRIALS, "attempted": len(trials), "completed": len(done),
            "error_code": error_code, "complete": trusted and len(done) >= MINIMUM_TRIALS,
            "wall_seconds": {"min": min(seconds), "median": median(seconds),
                             "max": max(seconds)} if seconds else None,
            "aggregate_useful_tokens_per_second":
                sum(trial.useful_tokens for trial in done) / sum(seconds) if seconds else None}
