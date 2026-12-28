"""Unit tests for composite GPU environment health score calculator."""

from __future__ import annotations

import unittest

from gpuvet.health_score import compute_health_score
from gpuvet.models import DiagnosticFinding


class TestHealthScore(unittest.TestCase):
    def test_healthy_environment_scores_100_grade_a(self) -> None:
        rep = compute_health_score(
            [
                DiagnosticFinding(
                    code="GPUVET000",
                    severity="ok",
                    title="Healthy",
                    detail="All checks passed.",
                )
            ]
        )
        self.assertEqual(rep.score, 100)
        self.assertEqual(rep.grade, "A")
        self.assertIsNone(rep.top_action)

    def test_mixed_findings_deduct_and_surface_top_action(self) -> None:
        rep = compute_health_score(
            [
                DiagnosticFinding(
                    code="GPUVET007",
                    severity="warn",
                    title="Shadowed DLL",
                    detail="PATH shadow.",
                    fix_command="gpuvet sanitize",
                ),
                DiagnosticFinding(
                    code="GPUVET017",
                    severity="error",
                    title="NumPy 2 ABI mismatch",
                    detail="Incompatible.",
                    fix_command='pip install "numpy<2"',
                ),
                DiagnosticFinding(
                    code="GPUVET016",
                    severity="info",
                    title="ReBAR disabled",
                    detail="BAR1 256 MiB.",
                ),
            ]
        )
        self.assertEqual(rep.score, 55)
        self.assertEqual(rep.grade, "D")
        self.assertEqual(rep.error_count, 1)
        self.assertEqual(rep.warn_count, 1)
        self.assertEqual(rep.info_count, 1)
        self.assertEqual(rep.top_action, 'pip install "numpy<2"')

    def test_score_floors_at_zero(self) -> None:
        errs = [
            DiagnosticFinding(code=f"GPUVET00{i}", severity="error", title="err", detail="bad")
            for i in range(5)
        ]
        rep = compute_health_score(errs)
        self.assertEqual(rep.score, 0)
        self.assertEqual(rep.grade, "F")


if __name__ == "__main__":
    unittest.main()
