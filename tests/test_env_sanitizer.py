"""Unit tests for PATH / LD_LIBRARY_PATH sanitizer and launcher script generator."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from gpuvet.env_sanitizer import (
    build_sanitized_env,
    render_launcher_script,
    write_launcher_script,
)


class TestEnvSanitizer(unittest.TestCase):
    def test_windows_path_strips_conflicting_cuda_and_prepends_torch_lib(self) -> None:
        base_env = {
            "PATH": (
                r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8\bin;"
                r"C:\Windows\System32;"
                r"C:\tools\cudnn\bin"
            )
        }
        plan = build_sanitized_env(
            r"C:\ai-env\Scripts\python.exe",
            base_env=base_env,
            platform_name="Windows",
            extra_lib_dirs=[r"C:\ai-env\Lib\site-packages\torch\lib"],
        )
        self.assertEqual(plan.env_var_name, "PATH")
        self.assertEqual(len(plan.removed_dirs), 2)
        self.assertTrue(
            plan.sanitized_path_value.startswith(r"C:\ai-env\Lib\site-packages\torch\lib")
        )
        self.assertIn(r"C:\Windows\System32", plan.sanitized_path_value)
        self.assertNotIn("v11.8", plan.sanitized_path_value)
        self.assertEqual(plan.extra_vars["PYTORCH_CUDA_ALLOC_CONF"], "expandable_segments:True")

    def test_linux_ld_library_path_and_bash_script_generation(self) -> None:
        base_env = {"LD_LIBRARY_PATH": "/usr/local/cuda-11.8/lib64:/usr/lib/x86_64-linux-gnu"}
        plan = build_sanitized_env(
            "/opt/venv/bin/python",
            base_env=base_env,
            platform_name="Linux",
            extra_lib_dirs=["/opt/venv/lib/python3.11/site-packages/torch/lib"],
        )
        self.assertEqual(plan.env_var_name, "LD_LIBRARY_PATH")
        self.assertEqual(plan.removed_dirs, ["/usr/local/cuda-11.8/lib64"])
        script = render_launcher_script(plan, shell="bash")
        self.assertIn("#!/usr/bin/env bash", script)
        self.assertIn("export LD_LIBRARY_PATH=", script)
        self.assertIn('exec "$@"', script)

        with tempfile.TemporaryDirectory() as tmp:
            out = write_launcher_script(plan, Path(tmp) / "launch.ps1", shell="powershell")
            self.assertTrue(out.is_file())
            self.assertIn("$env:LD_LIBRARY_PATH", out.read_text(encoding="utf-8"))
