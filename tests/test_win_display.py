"""Unit tests for Windows TDR timeout and HAGS display scheduler advisor."""

from __future__ import annotations

import unittest

from gpuvet.doctor.win_display import WindowsDisplayConfig, evaluate_windows_display


class TestWinDisplay(unittest.TestCase):
    def test_default_tdr_flags_short_timeout_and_emits_reg_hint(self) -> None:
        rep = evaluate_windows_display(WindowsDisplayConfig(hw_sch_mode=2))
        self.assertFalse(rep.ok)
        self.assertIsNotNone(rep.reg_hint)
        self.assertEqual(len(rep.advisories), 2)

    def test_safe_tdr_delay_passes(self) -> None:
        rep = evaluate_windows_display(
            WindowsDisplayConfig(tdr_delay_seconds=10, tdr_level=3, hw_sch_mode=1)
        )
        self.assertTrue(rep.ok)
        self.assertEqual(rep.advisories, [])
        self.assertIsNone(rep.reg_hint)


if __name__ == "__main__":
    unittest.main()
