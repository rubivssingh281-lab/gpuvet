"""Unit tests for cross-venv GPU environment matrix scanner."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from gpuvet.env_scanner import discover_venvs, scan_env_matrix
from gpuvet.models import WheelInfo


class TestEnvScanner(unittest.TestCase):
    def test_discover_venvs_finds_python_envs_and_skips_git(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            v1 = root / ".venv"
            v1.mkdir()
            (v1 / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")

            v2 = root / "projects" / "ai-env"
            (v2 / "Scripts").mkdir(parents=True)
            (v2 / "Scripts" / "python.exe").write_text("", encoding="utf-8")

            git_dir = root / ".git" / "fake"
            git_dir.mkdir(parents=True)
            (git_dir / "pyvenv.cfg").write_text("", encoding="utf-8")

            found = {p.name for p in discover_venvs([root], max_depth=2)}
            self.assertEqual(found, {".venv", "ai-env"})

    def test_scan_env_matrix_counts_duplicate_cuda_installs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for name in ("env-a", "env-b"):
                env = root / name
                env.mkdir()
                (env / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")

            fake_wheels = [
                WheelInfo(name="torch", version="2.11.0+cu128", local_tag="cu128"),
                WheelInfo(name="torchvision", version="0.26.0+cu128", local_tag="cu128"),
            ]
            with (
                patch(
                    "gpuvet.env_scanner.detect_external_env_site_packages",
                    return_value=["/fake/site-packages"],
                ),
                patch("gpuvet.env_scanner.scan_installed_wheels", return_value=fake_wheels),
            ):
                report = scan_env_matrix([root], max_depth=1)

            self.assertEqual(len(report.environments), 2)
            self.assertEqual(report.duplicate_cuda_envs, 1)
            self.assertGreater(report.estimated_reclaimable_gb, 2.0)


if __name__ == "__main__":
    unittest.main()
