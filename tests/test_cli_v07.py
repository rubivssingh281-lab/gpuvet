"""Focused CLI tests for v0.7.0 commands: init, hardware, baseline, and doctor flags."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from gpuvet.cli import main
from gpuvet.models import DiagnosticFinding, Fingerprint


class TestCLIV07(unittest.TestCase):
    def test_init_writes_file_and_prints_pyproject_block(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["init", "--pyproject"])
        self.assertEqual(rc, 0)
        self.assertIn("[tool.gpuvet]", buf.getvalue())

        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / ".gpuvet.toml"
            self.assertEqual(main(["init", "--output", str(target)]), 0)
            self.assertTrue(target.is_file())
            self.assertEqual(main(["init", "--output", str(target)]), 1)
            self.assertEqual(main(["init", "--output", str(target), "--force"]), 0)

    def test_baseline_save_and_compare_with_mock_fingerprint(self) -> None:
        fake_fp = Fingerprint(
            schema_version="1.0",
            timestamp_utc="2026-12-24T00:00:00Z",
            os_name="Windows",
            os_release="11",
            python_version="3.12.10",
            backend="cuda",
            findings=[
                DiagnosticFinding(
                    code="GPUVET007",
                    severity="warn",
                    title="Shadowed CUDA DLL",
                    detail="PATH shadow detected.",
                )
            ],
        )
        with (
            tempfile.TemporaryDirectory() as td,
            patch("gpuvet.cli.collect_fingerprint", return_value=fake_fp),
        ):
            bfile = Path(td) / "baseline.json"
            self.assertEqual(main(["baseline", "--file", str(bfile), "save"]), 0)
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["baseline", "--file", str(bfile), "--json", "compare"])
            self.assertEqual(rc, 0)
            data = json.loads(buf.getvalue())
            self.assertEqual(data["new"], [])
            self.assertEqual(data["suppressed"], ["GPUVET007"])

    def test_hardware_command_json_when_empty(self) -> None:
        buf = io.StringIO()
        with (
            patch("gpuvet.cli.probe_hardware_health", return_value=[]),
            redirect_stdout(buf),
        ):
            rc = main(["hardware", "--json"])
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(buf.getvalue())["gpus"], [])


if __name__ == "__main__":
    unittest.main()
