"""Unit tests for VRAM & model-fit estimator."""

from __future__ import annotations

import unittest

from gpuvet.vram_estimator import estimate_vram


class TestVRAMEstimator(unittest.TestCase):
    def test_llama_8b_int4_fits_on_8gb_gpu_while_fp16_ooms(self) -> None:
        int4_est = estimate_vram(
            model="llama-3.1-8b",
            quant="int4",
            mode="inference",
            vram_gb=8.0,
            batch_size=1,
            seq_len=4096,
        )
        self.assertIn(int4_est.fit_status, {"fits", "tight"})
        self.assertGreaterEqual(int4_est.recommended_max_batch_size, 1)

        fp16_est = estimate_vram(
            model="llama-3.1-8b",
            quant="fp16",
            mode="inference",
            vram_gb=8.0,
            batch_size=1,
            seq_len=4096,
        )
        self.assertEqual(fp16_est.fit_status, "oom")
        self.assertLess(fp16_est.headroom_gb, 0.0)
        self.assertTrue(any("int4" in r for r in fp16_est.recommendations))

    def test_full_ft_recommends_qlora_and_gradient_checkpointing(self) -> None:
        est = estimate_vram(
            params_b=7.0,
            quant="bf16",
            mode="full-ft",
            vram_gb=16.0,
            batch_size=2,
            seq_len=2048,
        )
        self.assertEqual(est.fit_status, "oom")
        joined = " ".join(est.recommendations)
        self.assertIn("qlora", joined)
        self.assertIn("gradient_checkpointing", joined)

    def test_diffusion_model_estimate(self) -> None:
        sdxl = estimate_vram(model="sdxl-base", quant="fp16", mode="inference", vram_gb=12.0)
        self.assertEqual(sdxl.kv_cache_gb, 0.0)
        self.assertEqual(sdxl.fit_status, "fits")
        self.assertIn("Verdict: FITS", sdxl.format_text())
