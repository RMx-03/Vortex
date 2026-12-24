"""Bounded two-forward inspection of the model-owned cache; not a decoding loop.

Imports are standard-library only. Execution needs an already loaded reference on
an authorized host. The native DynamicCache stays model-owned: nothing here
allocates, pools, reuses or returns its storage.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from vortex.executor.reference_generation import _checked, _dependencies, _require, _validate
from vortex.executor.reference_loading import LoadedReference, PreparedPrompt

if TYPE_CHECKING:
    from torch import Tensor
    from transformers import DynamicCache


@dataclass(frozen=True)
class CacheSnapshot:
    """Scalars copied after one forward; every layer's K and V matched kv_shape.

    first_position is the first position fed to that forward, sequence_length the
    populated positions afterwards. payload_bytes sums K/V elements only, without
    allocator overhead, attention workspace or transient concatenation copies.
    """

    first_position: int
    sequence_length: int
    layers: int
    kv_shape: tuple[int, int, int, int]
    dtype: str
    device: str
    payload_bytes: int


@dataclass(frozen=True)
class CacheInspection:
    """Prefill/decode metadata plus the greedy ID each forward predicted.

    teacher_forced is true when the decode forward is not a legal continuation of
    this prefill: the prediction was EOS, or another token was supplied.
    """

    prefill: CacheSnapshot
    decode: CacheSnapshot
    decode_token_id: int
    predicted_first_id: int
    predicted_second_id: int
    teacher_forced: bool


def _forward(loaded: LoadedReference, input_ids: Tensor, start: int,
             cache: DynamicCache) -> tuple[CacheSnapshot, int]:
    torch, config = loaded._torch, loaded.model.config
    dtype = getattr(torch, loaded.dtype)
    stop = start + input_ids.shape[1]
    positions = torch.arange(start, stop, dtype=torch.long, device=loaded.device)
    output = loaded.model(input_ids=input_ids,
        attention_mask=torch.ones((1, stop), dtype=torch.long, device=loaded.device),
        position_ids=positions.unsqueeze(0), cache_position=positions,
        past_key_values=cache, use_cache=True, logits_to_keep=1)
    logits = output.logits
    _require(tuple(logits.shape) == (1, 1, config.vocab_size) and logits.dtype == dtype
             and str(logits.device) == loaded.device and bool(torch.isfinite(logits).all()), "INVALID_OUTPUT")
    # head_dim is configured independently; hidden_size / heads is wrong for Qwen3.
    shape = (1, config.num_key_value_heads, stop, config.head_dim)
    tensors = [*cache.key_cache, *cache.value_cache]
    _require(output.past_key_values is cache and cache.get_seq_length() == stop
             and len(cache.key_cache) == len(cache.value_cache) == config.num_hidden_layers
             and all(tuple(t.shape) == shape and t.dtype == dtype and str(t.device) == loaded.device
                     for t in tensors), "INVALID_OUTPUT")
    snapshot = CacheSnapshot(start, stop, config.num_hidden_layers, shape, loaded.dtype, loaded.device,
                             sum(t.numel() * t.element_size() for t in tensors))
    # Match generate's float32 argmax so FP16 ties resolve through the same operation.
    return snapshot, int(logits[:, -1, :].float().argmax(dim=-1))


def _inspect(loaded: LoadedReference, prompt: PreparedPrompt, decode_token_id: int) -> CacheInspection:
    _require(isinstance(loaded, LoadedReference), "INVALID_CONFIG")
    _validate(loaded, prompt, loaded.config)
    _require(type(decode_token_id) is int and 0 <= decode_token_id < loaded.model.config.vocab_size,
             "INVALID_PROMPT")
    cache = _dependencies(loaded).DynamicCache()
    _require(cache.get_seq_length() == 0, "INVALID_OUTPUT")
    torch = loaded._torch
    token = torch.tensor([[decode_token_id]], dtype=torch.long, device=loaded.device)
    with loaded.inference_context():
        # Snapshot before decoding: the native cache may grow in place.
        prefill, first = _forward(loaded, prompt.input_ids, 0, cache)
        decode, second = _forward(loaded, token, prefill.sequence_length, cache)
    return CacheInspection(prefill, decode, decode_token_id, first, second,
                           first in loaded.eos_token_ids or first != decode_token_id)


def inspect_prefill_decode(loaded: LoadedReference, prompt: PreparedPrompt, *,
                           decode_token_id: int) -> CacheInspection:
    """Run one prefill and one decode forward, returning metadata without tensors.

    decode_token_id is the first reference output ID; it is consumed at position P
    whatever the prefill predicts, and teacher_forced labels any difference.
    Raises ReferenceGenerationError with a sanitized code on invalid input, native
    failure or an unexpected cache/logits contract. The cache is dropped on every
    exit; allocator-reserved memory is not reclaimed. Reading predictions
    synchronizes the device, so never call this inside a timed interval.
    """
    return _checked(_inspect, loaded, prompt, decode_token_id)
