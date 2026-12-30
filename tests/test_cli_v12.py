"""Focused CLI tests for v1.2.0 commands: cache-audit, batch-plan, and export."""

from __future__ import annotations

import io
import json
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from gpuvet.cli import main
from gpuvet.models import DiagnosticFinding, Fingerprint


class TestCLIV12(unittest.TestCase):
    def test_batch_plan_json(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(
                [
                    "batch-plan",
                    "--vram-mb",
                    "8151",
                    "--static-mb",
                    "4200",
                    "--per-sample-mb",
                    "450",
                    "--effective-batch",
                    "32",
                    "--json",
                ]
            )
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["micro_batch_size"], 4)
        self.assertEqual(data["grad_accum_steps"], 8)

    def test_export_markdown_and_cache_audit_json(self) -> None:
        fake_fp = Fingerprint(
            schema_version="1.0",
            timestamp_utc="2026-12-30T00:00:00Z",
            os_name="Windows",
            os_release="11",
            python_version="3.12.10",
            backend="cuda",
            findings=[
                DiagnosticFinding(
                    code="GPUVET007",
                    severity="warn",
                    title="Shadowed DLL",
                    detail="PATH shadow.",
                )
            ],
        )
        buf = io.StringIO()
        with patch("gpuvet.cli.collect_fingerprint", return_value=fake_fp), redirect_stdout(buf):
            rc = main(["export", "--format", "markdown"])
        self.assertEqual(rc, 0)
        self.assertIn("| GPUVET007 | WARN |", buf.getvalue())

        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            rc2 = main(["cache-audit", "--json"])
        self.assertEqual(rc2, 0)
        self.assertIn("entries", json.loads(buf2.getvalue()))


if __name__ == "__main__":
    unittest.main()
