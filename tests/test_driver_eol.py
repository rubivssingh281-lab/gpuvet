"""Tests for offline NVIDIA driver EOL security-window checks."""

from __future__ import annotations

import unittest
from datetime import date

from gpuvet.doctor.driver_eol import check_driver_eol


class TestDriverEOL(unittest.TestCase):
    def test_flags_past_eol_branch_as_warn_with_reboot_boundary(self) -> None:
        finding = check_driver_eol("550.90.07", today=date(2026, 12, 17))
        self.assertIsNotNone(finding)
        assert finding is not None
        self.assertEqual(finding.code, "GPUVET009")
        self.assertEqual(finding.severity, "warn")
        self.assertTrue(finding.requires_reboot)
        self.assertFalse(finding.auto_fixable)

    def test_flags_near_eol_within_90_days_as_info(self) -> None:
        finding = check_driver_eol("590.12", today=date(2026, 12, 17))
        self.assertIsNotNone(finding)
        assert finding is not None
        self.assertEqual(finding.severity, "info")
        self.assertIn("days remaining", finding.detail)

    def test_supported_branch_returns_none(self) -> None:
        finding = check_driver_eol("621.47", today=date(2026, 12, 17))
        self.assertIsNone(finding)
