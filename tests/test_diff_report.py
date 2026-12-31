"""Unit tests for environment drift summary and Markdown formatter."""

from __future__ import annotations

import unittest

from gpuvet.diff_report import format_drift_markdown, summarize_env_drift
from gpuvet.models import DiagnosticFinding, Fingerprint, WheelInfo


class TestDiffReport(unittest.TestCase):
    def test_detects_driver_wheel_and_score_delta(self) -> None:
        before = Fingerprint(
            schema_version="1.0",
            timestamp_utc="2026-12-01T00:00:00Z",
            os_name="Windows",
            os_release="11",
            python_version="3.12.10",
            backend="cuda",
            driver_version="566.14",
            driver_max_cuda="12.7",
            wheels=[WheelInfo(name="torch", version="2.5.1+cu124", local_tag="cu124")],
            findings=[
                DiagnosticFinding(
                    code="GPUVET008",
                    severity="error",
                    title="Blackwell needs cu128",
                    detail="Upgrade wheel.",
                )
            ],
        )
        after = Fingerprint(
            schema_version="1.0",
            timestamp_utc="2026-12-31T00:00:00Z",
            os_name="Windows",
            os_release="11",
            python_version="3.12.10",
            backend="cuda",
            driver_version="621.47",
            driver_max_cuda="13.5",
            wheels=[WheelInfo(name="torch", version="2.11.0+cu128", local_tag="cu128")],
            findings=[],
        )
        summary = summarize_env_drift(before, after)
        self.assertEqual(summary.score_before, 70)
        self.assertEqual(summary.score_after, 100)
        self.assertEqual(summary.score_delta, 30)
        self.assertEqual(len(summary.changes), 3)

        md = format_drift_markdown(summary)
        self.assertIn("+30", md)
        self.assertIn("2.11.0+cu128", md)


if __name__ == "__main__":
    unittest.main()
