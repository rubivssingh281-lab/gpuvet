"""Tests for transactional self-healing, audit logging, target-env pip, and pre-flight run."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from gpuvet.doctor.healer import (
    execute_self_heal,
    heal_and_run_command,
    load_heal_history,
)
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
    def test_heal_succeeds_and_writes_audit_log_with_target_python(self) -> None:
        calls: list[list[str]] = []

        def fake_runner(cmd: list[str]) -> tuple[int, str, str]:
            calls.append(cmd)
            if "freeze" in cmd:
                return 0, "torch==2.6.0\n", ""
            if "-c" in cmd:
                return 0, "GPU_SMOKE_OK:cuda\n", ""
            return 0, "installed\n", ""

        with tempfile.TemporaryDirectory() as tmp:
            snap_dir = Path(tmp) / "snapshots"
            history_path = Path(tmp) / "heal_history.jsonl"
            target_py = str(Path(tmp) / "custom-python")
            res = execute_self_heal(
                _broken_fp(),
                snapshot_dir=snap_dir,
                runner=fake_runner,
                target_python=target_py,
                history_path=history_path,
            )
            self.assertTrue(res.healed)
            self.assertFalse(res.rolled_back)
            self.assertEqual(len(res.actions_executed), 1)
            self.assertIn("--python", res.actions_executed[0])
            self.assertIn(target_py, res.actions_executed[0])

            history = load_heal_history(history_path)
            self.assertEqual(len(history), 1)
            self.assertTrue(history[0]["healed"])
            self.assertEqual(history[0]["target_python"], target_py)

    def test_heal_auto_rolls_back_when_smoke_test_fails(self) -> None:
        def fake_runner(cmd: list[str]) -> tuple[int, str, str]:
            if "freeze" in cmd:
                return 0, "torch==2.6.0\n", ""
            if "-c" in cmd:
                return 1, "", "AssertionError: CUDA unavailable"
            return 0, "ok\n", ""

        with tempfile.TemporaryDirectory() as tmp:
            history_path = Path(tmp) / "heal_history.jsonl"
            res = execute_self_heal(
                _broken_fp(),
                snapshot_dir=Path(tmp) / "snapshots",
                runner=fake_runner,
                history_path=history_path,
            )
            self.assertFalse(res.healed)
            self.assertTrue(res.rolled_back)
            self.assertIn("Auto-rollback succeeded", res.message)
            history = load_heal_history(history_path)
            self.assertEqual(len(history), 1)
            self.assertTrue(history[0]["rolled_back"])

    def test_heal_and_run_command_heals_then_executes_target_command(self) -> None:
        executed_cmds: list[list[str]] = []

        def fake_runner(cmd: list[str]) -> tuple[int, str, str]:
            executed_cmds.append(cmd)
            if "freeze" in cmd:
                return 0, "torch==2.6.0\n", ""
            if "-c" in cmd:
                return 0, "GPU_SMOKE_OK:cuda\n", ""
            if cmd[0] == "pytest":
                return 0, "3 passed\n", ""
            return 0, "ok\n", ""

        with tempfile.TemporaryDirectory() as tmp:
            run_res = heal_and_run_command(
                ["pytest", "-q"],
                snapshot_dir=Path(tmp) / "snapshots",
                history_path=Path(tmp) / "heal_history.jsonl",
                auto_heal=True,
                runner=fake_runner,
                collect_fn=lambda **_: _broken_fp(),
            )
            self.assertEqual(run_res.exit_code, 0)
            self.assertFalse(run_res.aborted_before_run)
            self.assertIsNotNone(run_res.heal_result)
            assert run_res.heal_result is not None
            self.assertTrue(run_res.heal_result.healed)
            self.assertIn(["pytest", "-q"], executed_cmds)

    def test_heal_and_run_aborts_if_auto_heal_fails(self) -> None:
        def fake_runner(cmd: list[str]) -> tuple[int, str, str]:
            if "freeze" in cmd:
                return 0, "torch==2.6.0\n", ""
            if "-c" in cmd:
                return 1, "", "CUDA init failed"
            return 0, "ok\n", ""

        with tempfile.TemporaryDirectory() as tmp:
            run_res = heal_and_run_command(
                ["python", "train.py"],
                snapshot_dir=Path(tmp) / "snapshots",
                history_path=Path(tmp) / "heal_history.jsonl",
                auto_heal=True,
                runner=fake_runner,
                collect_fn=lambda **_: _broken_fp(),
            )
            self.assertEqual(run_res.exit_code, 2)
            self.assertTrue(run_res.aborted_before_run)
