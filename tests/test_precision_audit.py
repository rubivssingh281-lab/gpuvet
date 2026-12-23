"""Unit tests for hardware precision, AMP dtype, and determinism compatibility auditor."""

from __future__ import annotations

import unittest

from gpuvet.precision_audit import audit_precision_support


class TestPrecisionAudit(unittest.TestCase):
    def test_blackwell_sm120_supports_bf16_fp8_fp4_and_fa3(self) -> None:
        rep = audit_precision_support(backend="cuda", compute_capability="12.0")
        self.assertIn("Blackwell", rep.architecture)
        self.assertTrue(rep.tf32)
        self.assertTrue(rep.bf16)
        self.assertTrue(rep.fp8)
        self.assertTrue(rep.fp4)
        self.assertTrue(rep.flash_attn_3)
        self.assertEqual(rep.recommended_amp_dtype, "bfloat16")

    def test_turing_warns_on_bf16_and_ampere_warns_on_fp8(self) -> None:
        turing = audit_precision_support(
            backend="cuda", compute_capability="7.5", requested_dtype="bf16"
        )
        self.assertFalse(turing.bf16)
        self.assertTrue(any("bf16" in w for w in turing.warnings))

        ampere = audit_precision_support(
            backend="cuda",
            compute_capability="8.6",
            requested_dtype="fp8",
            strict_determinism=True,
        )
        self.assertFalse(ampere.fp8)
        self.assertTrue(any("fp8" in w for w in ampere.warnings))
        self.assertTrue(any("allow_tf32 = False" in f for f in ampere.pytorch_flags))

    def test_mps_flags_fp64_limitation(self) -> None:
        mps = audit_precision_support(backend="mps", requested_dtype="fp64")
        self.assertFalse(mps.fp64)
        self.assertIn("Apple Silicon", mps.format_text())
