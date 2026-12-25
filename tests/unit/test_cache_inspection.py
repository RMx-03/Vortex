"""Two-forward cache probe contracts with small CPU doubles; no inference packages."""

from dataclasses import astuple, replace
import gc
import math
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

import test_reference_generation as fixtures

from vortex.executor import cache_inspection as inspection
from vortex.executor.reference_config import MODEL_ID, REVISION, ReferenceConfig
from vortex.executor.reference_generation import ReferenceGenerationError

ROOT = Path(__file__).resolve().parents[2]
PROFILES = {"windows-cpu": ("cpu", "float32"), "t4-fp16": ("cuda:0", "float16")}


class Vector:
    def __init__(self, values, dtype, device):
        self.values, self.dtype, self.device = list(values), dtype, device
        self.shape = (len(self.values),)

    def unsqueeze(self, axis):
        assert axis == 0
        return fixtures.Tensor([self.values], self.dtype, self.device)


class Torch(fixtures.Torch):
    float32, float16 = "float32", "float16"
    arange = staticmethod(lambda start, stop, **kw: Vector(range(start, stop), **kw))
    ones = staticmethod(lambda shape, **kw: fixtures.Tensor([[1] * shape[1]] * shape[0], **kw))
    isfinite = staticmethod(lambda logits: SimpleNamespace(all=lambda: logits.finite))


class Logits:
    """Last-position logits reduced to the token they select."""

    def __init__(self, token, dtype, device):
        self.token, self.dtype, self.device = token, dtype, device
        self.shape, self.finite = (1, 1, 151936), True

    def __getitem__(self, index):
        # Only the last position, cast to float32, exposes a prediction.
        assert index == (slice(None), -1, slice(None))
        return SimpleNamespace(float=lambda: SimpleNamespace(argmax=lambda dim: self.token))


class KeyValue:
    def __init__(self, shape, dtype, device):
        self.shape, self.dtype, self.device = shape, dtype, device

    def numel(self):
        return math.prod(self.shape)

    def element_size(self):
        return {"float16": 2, "float32": 4}[self.dtype]


class Cache:
    def __init__(self):
        self.key_cache, self.value_cache = [], []

    def get_seq_length(self):
        return self.key_cache[0].shape[2] if self.key_cache else 0


class Model:
    """Grows the same K/V objects in place, as a native cache may."""

    training = False

    def __init__(self, boundary, tokens, device, dtype):
        self.boundary, self.tokens, self.device, self.dtype = boundary, tokens, device, dtype
        self.config = SimpleNamespace(model_type="qwen3", vocab_size=151936, _attn_implementation="eager",
            hidden_size=1024, num_hidden_layers=28, num_attention_heads=16, num_key_value_heads=8, head_dim=128)
        self.calls = []
        self.corrupt = lambda call, output: output

    def __call__(self, **kwargs):
        if not self.boundary.active:
            raise AssertionError("model called outside inference mode")
        self.calls.append(kwargs)
        cache = kwargs["past_key_values"]
        shape = (1, 8, kwargs["cache_position"].values[-1] + 1, 128)
        for tensors in (cache.key_cache, cache.value_cache):
            if not tensors:
                tensors.extend(KeyValue(shape, self.dtype, self.device) for _ in range(28))
            for tensor in tensors:
                tensor.shape = shape
        call = len(self.calls)
        output = SimpleNamespace(logits=Logits(self.tokens[call - 1], self.dtype, self.device),
                                 past_key_values=cache)
        return self.corrupt(call, output)


class CacheInspectionTests(unittest.TestCase):
    def setUp(self):
        self.use("windows-cpu")
        context = patch.object(inspection, "_dependencies", return_value=SimpleNamespace(DynamicCache=Cache))
        context.start()
        self.addCleanup(context.stop)

    def use(self, profile, tokens=(21, 22)):
        device, dtype = PROFILES[profile]
        base = fixtures.Boundary()
        self.model = Model(base, tokens, device, dtype)
        self.loaded = replace(base.loaded, model=self.model, device=device, dtype=dtype, _torch=Torch(),
            config=ReferenceConfig(MODEL_ID, REVISION, REVISION, profile, device, dtype),
            environment=dict(base.loaded.environment, profile_id=profile))
        self.prompt = replace(base.prompt, input_ids=fixtures.Tensor([[11, 12, 13]], device=device),
                              attention_mask=fixtures.Tensor([[1, 1, 1]], device=device))

    def inspect(self, token=21):
        return inspection.inspect_prefill_decode(self.loaded, self.prompt, decode_token_id=token)

    def assert_code(self, code, operation):
        with self.assertRaises(ReferenceGenerationError) as caught:
            operation()
        self.assertEqual(caught.exception.code, code)
        self.assertIsNone(caught.exception.__context__)
        return caught.exception

    def test_prefill_p_decode_p_plus_one(self):
        for profile, (device, dtype) in PROFILES.items():
            with self.subTest(profile=profile):
                self.use(profile)
                result = self.inspect()
                self.assertEqual(len(self.model.calls), 2)
                self.assertEqual((result.prefill.first_position, result.prefill.sequence_length), (0, 3))
                self.assertEqual((result.decode.first_position, result.decode.sequence_length), (3, 4))
                for snapshot in (result.prefill, result.decode):
                    self.assertEqual((snapshot.layers, snapshot.device, snapshot.dtype), (28, device, dtype))
                self.assertEqual((result.predicted_first_id, result.predicted_second_id), (21, 22))
                self.assertFalse(result.teacher_forced)

    def test_mask_total_length_and_integer_position(self):
        self.use("t4-fp16")
        self.inspect()
        expected = (([[11, 12, 13]], [0, 1, 2], 3), ([[21]], [3], 4))
        for call, (ids, positions, total) in zip(self.model.calls, expected, strict=True):
            self.assertEqual(call["input_ids"].rows, ids)
            self.assertEqual(call["attention_mask"].rows, [[1] * total])
            self.assertEqual(call["cache_position"].values, positions)
            self.assertEqual(call["position_ids"].rows, [positions])
            for name in ("input_ids", "attention_mask", "cache_position", "position_ids"):
                self.assertEqual((call[name].dtype, call[name].device), ("int64", "cuda:0"), name)

    def test_parity_probe_logits_to_keep_one(self):
        self.inspect()
        for call in self.model.calls:
            self.assertEqual(call["logits_to_keep"], 1)
            self.assertIs(call["use_cache"], True)
        self.assertIs(self.model.calls[0]["past_key_values"], self.model.calls[1]["past_key_values"])

    def test_config_head_dim_used_not_hidden_div_heads(self):
        result = self.inspect()
        self.assertEqual(result.prefill.kv_shape, (1, 8, 3, 128))
        self.assertEqual(result.decode.kv_shape, (1, 8, 4, 128))

        def divided(call, output):
            for tensor in output.past_key_values.key_cache:
                tensor.shape = (1, 8, tensor.shape[2], 1024 // 16)
            return output
        self.use("windows-cpu")
        self.model.corrupt = divided
        self.assert_code("INVALID_OUTPUT", self.inspect)

    def test_payload_112kib(self):
        for profile, per_token in (("t4-fp16", 112 * 1024), ("windows-cpu", 224 * 1024)):
            self.use(profile)
            result = self.inspect()
            self.assertEqual((result.prefill.payload_bytes, result.decode.payload_bytes),
                             (3 * per_token, 4 * per_token))

    def test_cache_snapshot_not_mutable_alias(self):
        result = self.inspect()
        before = astuple(result)
        for tensor in self.model.calls[0]["past_key_values"].key_cache:
            tensor.shape = (0,)
        self.assertEqual(astuple(result), before)
        self.assertEqual(result.prefill.sequence_length, 3)

        def leaves(value):
            return [leaf for item in value for leaf in leaves(item)] if type(value) is tuple else [value]
        self.assertLessEqual({type(leaf) for leaf in leaves(before)}, {int, bool, str})

    def test_eos_first_teacher_forced_label(self):
        # After an EOS prediction, no choice of decode token is a legal continuation.
        for eos in (151645, 151643):
            for token in (eos, 21):
                self.use("windows-cpu", tokens=(eos, 22))
                self.assertTrue(self.inspect(token).teacher_forced)

    def test_token_other_than_prediction_is_teacher_forced(self):
        result = self.inspect(99)
        self.assertTrue(result.teacher_forced)
        self.assertEqual((result.predicted_first_id, result.decode_token_id), (21, 99))

    def test_inconsistent_cache_or_logits_fail_at_either_forward(self):
        def legacy(output):
            output.past_key_values = ()

        def replaced(output):
            output.past_key_values = Cache()

        def off_by_one(output):
            for tensor in output.past_key_values.value_cache:
                tensor.shape = (1, 8, tensor.shape[2] + 1, 128)

        def missing_layer(output):
            output.past_key_values.value_cache.pop()

        def wrong_dtype(output):
            output.past_key_values.key_cache[27].dtype = "float16"

        def wrong_device(output):
            output.past_key_values.key_cache[27].device = "cuda:0"

        def full_logits(output):
            output.logits.shape = (1, 3, 151936)

        def nonfinite(output):
            output.logits.finite = False

        for corrupt in (legacy, replaced, off_by_one, missing_layer, wrong_dtype, wrong_device,
                        full_logits, nonfinite):
            for target in (1, 2):
                with self.subTest(corrupt=corrupt.__name__, forward=target):
                    self.use("windows-cpu")

                    def boundary(call, output):
                        if call == target:
                            corrupt(output)
                        return output
                    self.model.corrupt = boundary
                    self.assert_code("INVALID_OUTPUT", self.inspect)
                    self.assertEqual(len(self.model.calls), target)

    def test_invalid_inputs_fail_before_any_forward(self):
        for token in (True, -1, 151936, 21.0, None):
            self.assert_code("INVALID_PROMPT", lambda: self.inspect(token))
        self.prompt = replace(self.prompt, attention_mask=fixtures.Tensor([[1, 0, 1]]))
        self.assert_code("INVALID_PROMPT", self.inspect)
        self.loaded = SimpleNamespace()
        self.assert_code("INVALID_CONFIG", self.inspect)
        self.assertEqual(self.model.calls, [])

    def test_failed_probe_is_sanitized_and_releases_cache(self):
        for error, code in ((RuntimeError("sensitive"), "GENERATION_FAILED"), (MemoryError(), "OUT_OF_MEMORY")):
            self.use("windows-cpu")
            refs = []

            def fail(call, output):
                refs.append(weakref.ref(output.past_key_values))
                raise error
            self.model.corrupt = fail
            exception = self.assert_code(code, self.inspect)
            self.assertNotIn("sensitive", str(exception))
            self.model.calls.clear()  # Remove only this double's intentional ownership.
            error.__traceback__ = None
            gc.collect()
            self.assertIsNone(refs[0]())

    def test_completed_probe_releases_cache_while_result_is_held(self):
        refs = []

        def observe(call, output):
            refs.append(weakref.ref(output.past_key_values))
            return output
        self.model.corrupt = observe
        result = self.inspect()
        self.model.calls.clear()  # Remove only this double's intentional ownership.
        gc.collect()
        self.assertEqual(result.decode.sequence_length, 4)
        self.assertEqual([ref() for ref in refs], [None, None])
        self.assertFalse(self.model.boundary.active)

    def test_native_probes_skip_without_explicit_opt_in(self):
        environment = {key: value for key, value in os.environ.items() if not key.startswith("VORTEX_")}
        for directory, name in (("gpu", "test_reference_cache.py"), ("integration", "test_cache_inspection.py")):
            with self.subTest(directory=directory):
                run = subprocess.run([sys.executable, "-B", "-m", "unittest", "discover", "-s",
                    str(ROOT / "tests" / directory), "-p", name, "-v"], env=environment, cwd=ROOT,
                    stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60, check=False)
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertIn("OK (skipped=1)", run.stderr)
                self.assertIn("NOT VERIFIED", run.stderr)


if __name__ == "__main__":
    unittest.main()
