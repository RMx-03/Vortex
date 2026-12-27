"""Opt-in native cache checks with a tiny random Qwen3; no pretrained weights or network.

Random-weight agreement checks the pinned cache API, never pretrained parity.
"""

import hashlib
import importlib.metadata
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from vortex.executor import cache_inspection as inspection
from vortex.executor import reference_generation as generation
from vortex.executor.reference_config import MODEL_ID, REVISION, ReferenceConfig
from vortex.executor.reference_loading import LoadedReference, PreparedPrompt


@unittest.skipUnless(os.environ.get("VORTEX_CACHE_INSPECTION_API") == "1",
                     "NOT VERIFIED: opt in inside the existing locked CPU profile")
class InstalledCacheInspectionTests(unittest.TestCase):
    def test_tiny_random_model_prefill_decode_matches_generate(self):
        self.assertEqual(importlib.metadata.version("transformers"), "4.53.3")
        self.assertEqual(importlib.metadata.version("torch"), "2.10.0+cpu")
        import torch
        from transformers import DynamicCache, GenerationConfig, Qwen3Config, Qwen3ForCausalLM

        torch.manual_seed(0)
        # head_dim differs from hidden_size / heads, so a derived dimension fails.
        native = Qwen3Config(vocab_size=151936, hidden_size=8, intermediate_size=16, num_hidden_layers=2,
            num_attention_heads=2, num_key_value_heads=1, head_dim=8, max_position_embeddings=32,
            bos_token_id=151643, eos_token_id=151645, attention_dropout=0.0)
        native._attn_implementation = "eager"
        model = Qwen3ForCausalLM(native).to(dtype=torch.float32).eval()
        cfg = ReferenceConfig(MODEL_ID, REVISION, REVISION, "windows-cpu", "cpu", "float32", max_new_tokens=2)
        loaded = LoadedReference(model, SimpleNamespace(), "cpu", "float32", cfg, {},
            {"profile_id": "windows-cpu", "status": "IMPORTS_VERIFIED", "qualified": False},
            torch, torch.inference_mode)
        prompt = PreparedPrompt(torch.tensor([[11, 12, 13]]), torch.ones((1, 3), dtype=torch.int64),
            (11, 12, 13), hashlib.sha256(b"synthetic").hexdigest(), "synthetic", "a" * 64)
        backend = SimpleNamespace(DynamicCache=DynamicCache, GenerationConfig=GenerationConfig)
        with patch.object(generation, "_dependencies", return_value=backend), \
                patch.object(inspection, "_dependencies", return_value=backend):
            raw = generation.generate_raw_reference(loaded, prompt, cfg)
            first, second = raw.sequences.tolist()[0][3:]
            result = inspection.inspect_prefill_decode(loaded, prompt, decode_token_id=first)
        self.assertEqual(raw.past_key_values.get_seq_length(), 4)
        self.assertEqual((result.predicted_first_id, result.predicted_second_id), (first, second))
        self.assertFalse(result.teacher_forced)
        self.assertEqual((result.prefill.layers, result.prefill.kv_shape), (2, (1, 1, 3, 8)))
        self.assertEqual((result.decode.layers, result.decode.kv_shape), (2, (1, 1, 4, 8)))
        self.assertEqual(result.decode.payload_bytes, 2 * 2 * 1 * 4 * 8 * 4)


if __name__ == "__main__":
    unittest.main()
