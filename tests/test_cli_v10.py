"""Focused CLI tests for v1.0.0 commands: score and completion."""

from __future__ import annotations

import io
import json
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from gpuvet.cli import main
from gpuvet.models import DiagnosticFinding, Fingerprint


class TestCLIV10(unittest.TestCase):
    def test_completion_outputs_powershell_script(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["completion", "powershell"])
        self.assertEqual(rc, 0)
        self.assertIn("Register-ArgumentCompleter", buf.getvalue())

    def test_score_json_reports_grade_and_deductions(self) -> None:
        fake_fp = Fingerprint(
            schema_version="1.0",
            timestamp_utc="2026-12-28T00:00:00Z",
            os_name="Windows",
            os_release="11",
            python_version="3.12.10",
            backend="cuda",
            findings=[
                DiagnosticFinding(
                    code="GPUVET007",
                    severity="warn",
                    title="Shadowed CUDA DLL",
                    detail="PATH shadow.",
                    fix_command="gpuvet sanitize",
                )
            ],
        )
        buf = io.StringIO()
        with patch("gpuvet.cli.collect_fingerprint", return_value=fake_fp), redirect_stdout(buf):
            rc = main(["score", "--json"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["score"], 88)
        self.assertEqual(data["grade"], "B")
        self.assertEqual(data["top_action"], "gpuvet sanitize")


if __name__ == "__main__":
    unittest.main()
