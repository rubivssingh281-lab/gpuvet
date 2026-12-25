"""Focused CLI tests for v0.8.0 commands: compat, envs, and bandwidth."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from gpuvet.cli import main
from gpuvet.models import WheelInfo


class TestCLIV08(unittest.TestCase):
    def test_compat_json_detects_numpy_mismatch(self) -> None:
        wheels = [
            WheelInfo(name="torch", version="2.2.0+cu121", local_tag="cu121"),
            WheelInfo(name="numpy", version="2.0.2"),
        ]
        buf = io.StringIO()
        with (
            patch("gpuvet.cli.detect_external_env_site_packages", return_value=[]),
            patch("gpuvet.cli.scan_installed_wheels", return_value=wheels),
            redirect_stdout(buf),
        ):
            rc = main(["compat", "--json"])
        self.assertEqual(rc, 1)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["findings"][0]["code"], "GPUVET017")

    def test_envs_json_handles_empty_root(self) -> None:
        buf = io.StringIO()
        with tempfile.TemporaryDirectory() as td, redirect_stdout(buf):
            rc = main(["envs", "--root", td, "--json"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["environments"], [])

    def test_bandwidth_json_scores_laptop_rtx_5070(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(
                [
                    "bandwidth",
                    "--gpu",
                    "NVIDIA GeForce RTX 5070 Laptop GPU",
                    "--measured-gbps",
                    "320",
                    "--pcie-gen",
                    "5",
                    "--pcie-width",
                    "8",
                    "--json",
                ]
            )
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["rated_vram_gbps"], 384.0)
        self.assertEqual(data["verdict"], "healthy")


if __name__ == "__main__":
    unittest.main()
