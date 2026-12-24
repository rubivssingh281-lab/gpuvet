"""Unit tests for unified [tool.gpuvet] / .gpuvet.toml configuration loading and validation."""

from __future__ import annotations

import tempfile
import tomllib
import unittest
from pathlib import Path

from gpuvet.config import ConfigValidationError, load_config, render_starter_config


class TestConfig(unittest.TestCase):
    def test_defaults_when_no_config_file_exists(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = load_config(Path(td))
        self.assertIsNone(cfg.source_path)
        self.assertEqual(cfg.lockfile_path, "gpuvet.lock.json")
        self.assertEqual(cfg.ignore_rules, [])
        self.assertAlmostEqual(cfg.max_regression_pct, 10.0)

    def test_loads_pyproject_tool_gpuvet_section(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "pyproject.toml").write_text(
                "[tool.gpuvet]\n"
                'default_python = "C:/ai-env/Scripts/python.exe"\n'
                'ignore_rules = ["gpuvet007", "GPUVET016"]\n'
                "check_nvcc = true\n"
                "max_regression_pct = 15.0\n"
                "min_tflops_pct = 80.0\n",
                encoding="utf-8",
            )
            cfg = load_config(root)
        self.assertEqual(cfg.default_python, "C:/ai-env/Scripts/python.exe")
        self.assertEqual(cfg.ignore_rules, ["GPUVET007", "GPUVET016"])
        self.assertTrue(cfg.check_nvcc)
        self.assertAlmostEqual(cfg.max_regression_pct, 15.0)
        self.assertAlmostEqual(cfg.min_tflops_pct, 80.0)

    def test_dot_gpuvet_toml_precedence_and_validation_errors(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / ".gpuvet.toml").write_text(
                "[gpuvet]\nunknown_option = true\n",
                encoding="utf-8",
            )
            with self.assertRaises(ConfigValidationError):
                load_config(root)

            (root / ".gpuvet.toml").write_text(
                "[gpuvet]\nmin_tflops_pct = 150\n",
                encoding="utf-8",
            )
            with self.assertRaises(ConfigValidationError):
                load_config(root)

    def test_starter_config_is_valid_toml(self) -> None:
        parsed_dot = tomllib.loads(render_starter_config(for_pyproject=False))
        self.assertIn("gpuvet", parsed_dot)
        parsed_py = tomllib.loads(render_starter_config(for_pyproject=True))
        self.assertIn("gpuvet", parsed_py["tool"])


if __name__ == "__main__":
    unittest.main()
