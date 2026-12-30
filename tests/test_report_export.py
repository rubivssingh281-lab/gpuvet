"""Unit tests for CSV and Markdown diagnostic matrix table exporters."""

from __future__ import annotations

import csv
import io
import tempfile
import unittest
from pathlib import Path

from gpuvet.models import DiagnosticFinding
from gpuvet.report_export import export_findings


class TestReportExport(unittest.TestCase):
    def test_csv_and_markdown_export_round_trip(self) -> None:
        findings = [
            DiagnosticFinding(
                code="GPUVET007",
                severity="warn",
                title="Shadowed CUDA DLL",
                detail="PATH shadow.",
                fix_command="gpuvet sanitize",
                auto_fixable=False,
            )
        ]
        csv_text = export_findings(findings, fmt="csv")
        rows = list(csv.reader(io.StringIO(csv_text)))
        self.assertEqual(rows[0][0], "code")
        self.assertEqual(rows[1][0], "GPUVET007")

        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "report.md"
            md_text = export_findings(findings, fmt="markdown", output_path=out)
            self.assertTrue(out.is_file())
            self.assertIn("| GPUVET007 | WARN |", md_text)

    def test_empty_findings_and_invalid_format(self) -> None:
        md_empty = export_findings([], fmt="md")
        self.assertIn("GPUVET000", md_empty)
        with self.assertRaises(ValueError):
            export_findings([], fmt="yaml")


if __name__ == "__main__":
    unittest.main()
