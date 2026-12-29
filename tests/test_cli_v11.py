"""Focused CLI tests for v1.1.0 commands: power, dist-audit, and ci-template."""

from __future__ import annotations

import io
import json
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

from gpuvet.cli import main
from gpuvet.models import GPUDevice
from gpuvet.power_advisor import GPUPowerSnapshot


class TestCLIV11(unittest.TestCase):
    def test_power_json_reports_capped_verdict(self) -> None:
        snaps = [
            GPUPowerSnapshot(
                index=0,
                name="NVIDIA GeForce RTX 5070 Laptop GPU",
                power_draw_w=42.0,
                power_limit_w=55.0,
                max_limit_w=115.0,
                temperature_c=58,
            )
        ]
        buf = io.StringIO()
        with patch("gpuvet.cli.probe_power_snapshots", return_value=snaps), redirect_stdout(buf):
            rc = main(["power", "--json"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["verdict"], "capped")

    def test_dist_audit_json_and_ci_template(self) -> None:
        fake_hw = SimpleNamespace(
            backend="cuda",
            devices=[GPUDevice(index=0, name="NVIDIA RTX 5070 Laptop GPU", vendor="nvidia")],
        )
        buf = io.StringIO()
        with patch("gpuvet.cli.detect_hardware", return_value=fake_hw), redirect_stdout(buf):
            rc = main(["dist-audit", "--json"])
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(buf.getvalue())["gpu_count"], 1)

        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            rc2 = main(["ci-template", "github-actions"])
        self.assertEqual(rc2, 0)
        self.assertIn("upload-sarif@v3", buf2.getvalue())


if __name__ == "__main__":
    unittest.main()
