"""Focused CLI tests for v0.9.0 commands: explain and install-cmd."""

from __future__ import annotations

import io
import json
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

from gpuvet.cli import main
from gpuvet.models import GPUDevice


class TestCLIV09(unittest.TestCase):
    def test_explain_single_rule_and_unknown_code(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["explain", "GPUVET007", "--json"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["code"], "GPUVET007")
        self.assertEqual(main(["explain", "GPUVET999"]), 1)

    def test_install_cmd_json_for_blackwell(self) -> None:
        fake_hw = SimpleNamespace(
            backend="cuda",
            driver_version="621.47",
            driver_max_cuda="13.5",
            nvcc_version=None,
            devices=[
                GPUDevice(
                    index=0,
                    name="NVIDIA GeForce RTX 5070 Laptop GPU",
                    vendor="nvidia",
                    compute_capability="12.0",
                )
            ],
        )
        buf = io.StringIO()
        with patch("gpuvet.cli.detect_hardware", return_value=fake_hw), redirect_stdout(buf):
            rc = main(["install-cmd", "--uv", "--json"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["wheel_tag"], "cu128")
        self.assertIn("uv pip install", data["command"])


if __name__ == "__main__":
    unittest.main()
