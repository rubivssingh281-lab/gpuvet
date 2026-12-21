"""Unit tests for GPU process guard, zombie worker detection, safe kill, and cache planner."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from gpuvet.process_guard import (
    clear_gpu_cache_dirs,
    inspect_gpu_processes,
    scan_gpu_caches,
    terminate_gpu_process,
)


class TestProcessGuard(unittest.TestCase):
    def test_detects_stale_python_worker_and_protects_system_apps(self) -> None:
        def fake_runner(cmd: list[str]) -> tuple[int, str, str]:
            if any("utilization.gpu" in arg for arg in cmd):
                return 0, "8151, 5200, 0\n", ""
            if any("query-compute-apps" in arg for arg in cmd):
                return (
                    0,
                    "4210, C:\\ai-env\\Scripts\\python.exe, 4600\n"
                    "1024, C:\\Windows\\System32\\dwm.exe, 300\n"
                    "2048, chrome.exe, 300\n",
                    "",
                )
            return 1, "", ""

        report = inspect_gpu_processes(runner=fake_runner)
        self.assertEqual(report.total_vram_mb, 8151)
        self.assertEqual(report.stale_count, 1)
        self.assertEqual(report.reclaimable_vram_mb, 4600)
        by_pid = {p.pid: p for p in report.processes}
        self.assertTrue(by_pid[4210].suspected_stale)
        self.assertTrue(by_pid[4210].safe_to_terminate)
        self.assertFalse(by_pid[1024].safe_to_terminate)
        self.assertEqual(by_pid[1024].category, "system_protected")
        self.assertFalse(by_pid[2048].safe_to_terminate)
        self.assertEqual(by_pid[2048].category, "desktop_app")

    def test_terminate_gpu_process_dry_run_self_guard_and_windows_exec(self) -> None:
        self_res = terminate_gpu_process(os.getpid(), dry_run=False)
        self.assertFalse(self_res.terminated)
        self.assertIn("Refused", self_res.message)

        dry = terminate_gpu_process(99999, dry_run=True, force=True, platform_name="Windows")
        self.assertTrue(dry.dry_run)
        self.assertFalse(dry.terminated)
        self.assertEqual(dry.command, ["taskkill", "/PID", "99999", "/F"])

        called: list[list[str]] = []

        def fake_kill_runner(cmd: list[str]) -> tuple[int, str, str]:
            called.append(cmd)
            return 0, "SUCCESS: The process with PID 99999 has been terminated.", ""

        live = terminate_gpu_process(
            99999,
            dry_run=False,
            force=True,
            runner=fake_kill_runner,
            platform_name="Windows",
        )
        self.assertTrue(live.terminated)
        self.assertEqual(called, [["taskkill", "/PID", "99999", "/F"]])

    def test_scan_and_clear_gpu_caches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "triton_cache"
            cache_dir.mkdir()
            (cache_dir / "kernel.cubin").write_bytes(b"0" * (1024 * 1024))

            report = scan_gpu_caches({"Triton": cache_dir})
            self.assertGreaterEqual(report.total_reclaimable_mb, 1.0)
            self.assertEqual(report.directories[0].file_count, 1)

            dry_res = clear_gpu_cache_dirs([cache_dir], dry_run=True)
            self.assertTrue(dry_res[0]["dry_run"])
            self.assertTrue(cache_dir.exists())

            real_res = clear_gpu_cache_dirs([cache_dir], dry_run=False)
            self.assertTrue(real_res[0]["cleared"])
            self.assertFalse(cache_dir.exists())
