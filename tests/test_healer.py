"""Tests for transactional self-healing, live smoke verification, and auto-rollback."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from gpuvet.doctor.healer import execute_self_heal
from gpuvet.models import DiagnosticFinding, Fingerprint


def _broken_fp() -> Fingerprint:
    return Fingerprint(
        schema_version="1.0",
        timestamp_utc="2026-12-16T00:00:00Z",
        os_name="Windows",
        os_release="11",
        python_version="3.11.2",
        backend="cuda",
        findings=[
            DiagnosticFinding(
                code="GPUVET002",
                severity="error",
                title="CPU-only torch",
                detail="CPU-only torch installed",
                fix_command="uv pip install --reinstall torch --index-url https://download.pytorch.org/whl/cu124",
                auto_fixable=True,
            )
        ],
    )


class TestHealer(unittest.TestCase):
    def test_heal_succeeds_when_repair_and_smoke_test_pass(self) -> None:
        calls: list[list[str]] = []

        def fake_runner(cmd: list[str]) -> tuple[int, str, str]:
            calls.append(cmd)
            if "freeze" in cmd:
                return 0, "torch==2.6.0\n", ""
            if "-c" in cmd:
                return 0, "GPU_SMOKE_OK:cuda\n", ""
            return 0, "installed\n", ""

        with tempfile.TemporaryDirectory() as tmp:
            res = execute_self_heal(_broken_fp(), snapshot_dir=Path(tmp), runner=fake_runner)
            self.assertTrue(res.healed)
            self.assertFalse(res.rolled_back)
            self.assertEqual(len(res.actions_executed), 1)

    def test_heal_auto_rolls_back_when_smoke_test_fails(self) -> None:
        def fake_runner(cmd: list[str]) -> tuple[int, str, str]:
            if "freeze" in cmd:
                return 0, "torch==2.6.0\n", ""
            if "-c" in cmd:
                return 1, "", "AssertionError: CUDA unavailable"
            return 0, "ok\n", ""

        with tempfile.TemporaryDirectory() as tmp:
            res = execute_self_heal(_broken_fp(), snapshot_dir=Path(tmp), runner=fake_runner)
            self.assertFalse(res.healed)
            self.assertTrue(res.rolled_back)
            self.assertIn("Auto-rollback succeeded", res.message)
