"""Transactional self-healing engine: snapshot -> apply fix -> live GPU smoke test -> rollback."""

from __future__ import annotations

import shlex
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from gpuvet.backends.base import CommandRunner, default_command_runner
from gpuvet.models import DiagnosticFinding, Fingerprint


@dataclass(slots=True)
class HealResult:
    healed: bool
    rolled_back: bool = False
    actions_executed: list[str] = field(default_factory=list)
    snapshot_name: str | None = None
    smoke_test_output: str = ""
    message: str = ""


def run_live_gpu_smoke_test(
    backend: str,
    runner: CommandRunner | None = None,
    python_exe: str | None = None,
) -> tuple[bool, str]:
    """Run an isolated subprocess 2x2 GPU matmul to prove the runtime actually executes on GPU."""
    run = runner or default_command_runner
    py = python_exe or sys.executable
    if backend == "mps":
        code = (
            "import torch; assert torch.backends.mps.is_available(), 'MPS unavailable'; "
            "a = torch.ones((2, 2), device='mps'); c = (a @ a).sum().item(); "
            "assert c == 8.0, f'bad matmul {c}'; print('GPU_SMOKE_OK:mps')"
        )
    else:
        code = (
            "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; "
            "a = torch.ones((2, 2), device='cuda'); c = (a @ a).sum().item(); "
            "assert c == 8.0, f'bad matmul {c}'; print('GPU_SMOKE_OK:cuda')"
        )
    exit_code, stdout, stderr = run([py, "-c", code])
    output = (stdout + "\n" + stderr).strip()
    return exit_code == 0 and "GPU_SMOKE_OK" in stdout, output


def _freeze_packages(runner: CommandRunner, snapshot_dir: Path, name: str) -> Path:
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    freeze_path = snapshot_dir / f"{name}.requirements.txt"
    code, stdout, _ = runner([sys.executable, "-m", "pip", "freeze"])
    if code == 0:
        freeze_path.write_text(stdout, encoding="utf-8")
    else:
        freeze_path.write_text("", encoding="utf-8")
    return freeze_path


def rollback_from_freeze(
    freeze_file: Path, runner: CommandRunner | None = None
) -> tuple[bool, str]:
    """Restore package versions from a saved pre-heal freeze file."""
    run = runner or default_command_runner
    if not freeze_file.is_file() or not freeze_file.read_text(encoding="utf-8").strip():
        return False, f"Freeze snapshot missing or empty: {freeze_file}"
    code, stdout, stderr = run([sys.executable, "-m", "pip", "install", "-r", str(freeze_file)])
    return code == 0, (stdout + "\n" + stderr).strip()


def execute_self_heal(
    fingerprint: Fingerprint,
    *,
    snapshot_dir: Path,
    dry_run: bool = False,
    runner: CommandRunner | None = None,
    save_snapshot_fn: Callable[[str], Path] | None = None,
) -> HealResult:
    """Apply auto-fixable findings transactionally with live verification and auto-rollback."""
    run = runner or default_command_runner
    fixable: list[DiagnosticFinding] = [
        f for f in fingerprint.findings if f.auto_fixable and f.fix_command
    ]
    reboot_blockers = [f for f in fingerprint.findings if f.requires_reboot]

    if reboot_blockers and not fixable:
        return HealResult(
            healed=False,
            message=(
                "Stopped at kernel-driver boundary: fixing this issue requires a driver "
                "update and system reboot. Please update the GPU driver manually."
            ),
        )

    if not fixable:
        return HealResult(
            healed=True,
            message="No auto-fixable environment issues detected.",
        )

    commands = [f.fix_command for f in fixable if f.fix_command]
    if dry_run:
        return HealResult(
            healed=False,
            actions_executed=commands,
            message="Dry-run plan generated (no changes applied).",
        )

    snap_name = "pre-heal"
    if save_snapshot_fn is not None:
        save_snapshot_fn(snap_name)
    freeze_path = _freeze_packages(run, snapshot_dir, snap_name)

    executed: list[str] = []
    for cmd_str in commands:
        argv = shlex.split(cmd_str)
        executed.append(cmd_str)
        code, _, stderr = run(argv)
        if code != 0:
            rb_ok, rb_out = rollback_from_freeze(freeze_path, runner=run)
            return HealResult(
                healed=False,
                rolled_back=rb_ok,
                actions_executed=executed,
                snapshot_name=snap_name,
                message=(
                    f"Repair command failed (`{cmd_str}`): {stderr.strip()}. "
                    f"Auto-rollback {'succeeded' if rb_ok else 'failed'}: {rb_out}"
                ),
            )

    smoke_ok, smoke_out = run_live_gpu_smoke_test(fingerprint.backend, runner=run)
    if not smoke_ok:
        rb_ok, rb_out = rollback_from_freeze(freeze_path, runner=run)
        return HealResult(
            healed=False,
            rolled_back=rb_ok,
            actions_executed=executed,
            snapshot_name=snap_name,
            smoke_test_output=smoke_out,
            message=(
                f"Live GPU smoke test failed after repair ({smoke_out}). "
                f"Auto-rollback {'succeeded' if rb_ok else 'failed'}: {rb_out}"
            ),
        )

    return HealResult(
        healed=True,
        rolled_back=False,
        actions_executed=executed,
        snapshot_name=snap_name,
        smoke_test_output=smoke_out,
        message="Environment healed and verified with a live GPU matmul smoke test.",
    )
