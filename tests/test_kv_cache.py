"""Unit tests for LLM KV-cache memory growth calculator."""

from __future__ import annotations

import unittest

from gpuvet.kv_cache import estimate_kv_cache


class TestKVCache(unittest.TestCase):
    def test_llama3_8b_gqa_fp16_vs_int8_and_budget(self) -> None:
        # Llama 3 8B uses 32 layers, 8 KV heads (GQA), head_dim=128.
        fp16 = estimate_kv_cache(
            layers=32,
            kv_heads=8,
            head_dim=128,
            context_length=8192,
            batch_size=1,
            dtype="fp16",
            budget_mb=2048.0,
        )
        self.assertAlmostEqual(fp16.kv_cache_mb, 1024.0, places=1)
        self.assertEqual(fp16.max_context_for_budget, 16384)

        int8 = estimate_kv_cache(
            layers=32,
            kv_heads=8,
            head_dim=128,
            context_length=8192,
            batch_size=1,
            dtype="int8",
        )
        self.assertAlmostEqual(int8.kv_cache_mb, 512.0, places=1)

    def test_rejects_invalid_dtype_or_dimensions(self) -> None:
        with self.assertRaises(ValueError):
            estimate_kv_cache(layers=32, kv_heads=8, head_dim=128, dtype="int2")
        with self.assertRaises(ValueError):
            estimate_kv_cache(layers=0, kv_heads=8, head_dim=128)


if __name__ == "__main__":
    unittest.main()
