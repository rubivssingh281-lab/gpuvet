"""Unit tests for the LoRA/QLoRA fine-tuning memory breakdown planner."""

from __future__ import annotations

import unittest

from gpuvet.finetune_planner import plan_finetune_memory


class TestFineTunePlanner(unittest.TestCase):
    def test_qlora_7b_fits_on_8gb_while_full_ft_ooms(self) -> None:
        qlora = plan_finetune_memory(
            params_b=7.0,
            method="qlora",
            optimizer="adamw8bit",
            lora_rank=16,
            seq_len=2048,
            micro_batch_size=1,
            grad_checkpointing=True,
            vram_gb=8.0,
        )
        full = plan_finetune_memory(
            params_b=7.0,
            method="full",
            optimizer="adamw",
            grad_checkpointing=False,
            vram_gb=8.0,
        )
        self.assertTrue(qlora.fits)
        self.assertGreater(qlora.headroom_gb or 0.0, 0.0)
        self.assertFalse(full.fits)
        self.assertGreater(full.total_gb, 80.0)
        self.assertTrue(any("qlora" in r for r in full.recommendations))
        self.assertTrue(any("checkpointing" in r for r in full.recommendations))

    def test_rejects_invalid_method_optimizer_or_dimensions(self) -> None:
        with self.assertRaises(ValueError):
            plan_finetune_memory(params_b=7.0, method="invalid")
        with self.assertRaises(ValueError):
            plan_finetune_memory(params_b=7.0, optimizer="invalid")
        with self.assertRaises(ValueError):
            plan_finetune_memory(params_b=0.0)


if __name__ == "__main__":
    unittest.main()
