"""Focused CLI tests for v1.3.0 commands: kv-cache and metrics."""

from __future__ import annotations

import io
import json
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from gpuvet.cli import main
from gpuvet.models import Fingerprint


class TestCLIV13(unittest.TestCase):
    def test_kv_cache_json_llama3_8b(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(
                [
                    "kv-cache",
                    "--layers",
                    "32",
                    "--kv-heads",
                    "8",
                    "--head-dim",
                    "128",
                    "--context",
                    "8192",
                    "--dtype",
                    "fp16",
                    "--budget-mb",
                    "2048",
                    "--json",
                ]
            )
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertAlmostEqual(data["kv_cache_mb"], 1024.0, places=1)
        self.assertEqual(data["max_context_for_budget"], 16384)

    def test_metrics_command_outputs_prometheus_text(self) -> None:
        fake_fp = Fingerprint(
            schema_version="1.0",
            timestamp_utc="2026-12-31T00:00:00Z",
            os_name="Windows",
            os_release="11",
            python_version="3.12.10",
            backend="cuda",
        )
        buf = io.StringIO()
        with patch("gpuvet.cli.collect_fingerprint", return_value=fake_fp), redirect_stdout(buf):
            rc = main(["metrics"])
        self.assertEqual(rc, 0)
        self.assertIn('gpuvet_health_score{backend="cuda"} 100', buf.getvalue())


if __name__ == "__main__":
    unittest.main()
