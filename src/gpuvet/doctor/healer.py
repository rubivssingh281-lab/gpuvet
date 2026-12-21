"""Transactional self-healing engine: snapshot -> apply fix -> live GPU smoke test -> rollback.

Also provides target-environment pip/uv resolution, persistent JSONL audit logging
(``.gpuvet/heal_history.jsonl``), and a pre-flight ``heal_and_run_command`` wrapper.
"""

from __future__ import annotations

import json
import shlex
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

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
    target_python: str | None = None
    audit_log_path: str | None = None


@dataclass(slots=True)
class HealAuditEntry:
    timestamp_utc: str
    backend: str
    target_python: str
    dry_run: bool
    healed: bool
    rolled_back: bool
    actions_executed: list[str]
    snapshot_name: str | None
    message: str


@dataclass(slots=True)
class PreFlightRunResult:
    exit_code: int
    stdout: str
    stderr: str
    preflight_errors: list[str] = field(default_factory=list)
    heal_result: HealResult | None = None
    aborted_before_run: bool = False


def resolve_target_python(target_python: str | None) -> str:
    """Resolve a venv directory or Python path to an executable string."""
    if not target_python:
        return sys.executable
    p = Path(target_python).expanduser()
    if p.is_dir():
        for candidate in (
            p / "Scripts" / "python.exe",
            p / "bin" / "python",
            p / "bin" / "python3",
            p / "python.exe",
        ):
            if candidate.is_file():
                return str(candidate)
    return str(p)


def _inject_target_python(argv: list[str], python_exe: str) -> list[str]:
    """Ensure pip/uv repair commands target the resolved Python interpreter."""
    if not argv:
        return argv
    cmd0 = Path(argv[0]).name.lower()
    if cmd0 in {"pip", "pip3", "pip.exe", "pip3.exe"}:
        return [python_exe, "-m", "pip", *argv[1:]]
    if (
        cmd0 in {"uv", "uv.exe"}
        and len(argv) >= 2
        and argv[1] == "pip"
        and "--python" not in argv
        and "-p" not in argv
    ):
        return (
            [argv[0], argv[1], argv[2], "--python", python_exe, *argv[3:]]
            if len(argv) >= 3
            else [*argv, "--python", python_exe]
        )
    return argv


def record_heal_event(history_path: Path, entry: HealAuditEntry) -> Path:
    """Append a single heal execution entry to the JSONL audit log."""
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with history_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(asdict(entry), sort_keys=True) + "\n")
    return history_path


def load_heal_history(history_path: Path, limit: int = 20) -> list[dict[str, Any]]:
    """Load the most recent self-heal audit entries (newest first)."""
    if not history_path.is_file():
        return []
    entries: list[dict[str, Any]] = []
    for line in history_path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw:
            continue
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            entries.append(parsed)
    entries.reverse()
    return entries[: max(1, limit)]


def run_live_gpu_smoke_test(
    backend: str,
    runner: CommandRunner | None = None,
    python_exe: str | None = None,
) -> tuple[bool, str]:
    """Run an isolated subprocess 2x2 GPU matmul to prove the runtime actually executes on GPU."""
    run = runner or default_command_runner
    py = resolve_target_python(python_exe)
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


def _freeze_packages(
    runner: CommandRunner,
    snapshot_dir: Path,
    name: str,
    python_exe: str | None = None,
) -> Path:
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    freeze_path = snapshot_dir / f"{name}.requirements.txt"
    py = resolve_target_python(python_exe)
    code, stdout, _ = runner([py, "-m", "pip", "freeze"])
    if code == 0:
        freeze_path.write_text(stdout, encoding="utf-8")
    else:
        freeze_path.write_text("", encoding="utf-8")
    return freeze_path


def rollback_from_freeze(
    freeze_file: Path,
    runner: CommandRunner | None = None,
    python_exe: str | None = None,
) -> tuple[bool, str]:
    """Restore package versions from a saved pre-heal freeze file."""
    run = runner or default_command_runner
    py = resolve_target_python(python_exe)
    if not freeze_file.is_file() or not freeze_file.read_text(encoding="utf-8").strip():
        return False, f"Freeze snapshot missing or empty: {freeze_file}"
    code, stdout, stderr = run([py, "-m", "pip", "install", "-r", str(freeze_file)])
    return code == 0, (stdout + "\n" + stderr).strip()


def execute_self_heal(
    fingerprint: Fingerprint,
    *,
    snapshot_dir: Path,
    dry_run: bool = False,
    runner: CommandRunner | None = None,
    save_snapshot_fn: Callable[[str], Path] | None = None,
    target_python: str | None = None,
    history_path: Path | None = None,
) -> HealResult:
    """Apply auto-fixable findings transactionally with live verification and auto-rollback."""
    run = runner or default_command_runner
    py = resolve_target_python(target_python)
    audit_path = history_path or (snapshot_dir.parent / "heal_history.jsonl")

    def _finalize(result: HealResult, *, log_event: bool = True) -> HealResult:
        result.target_python = py
        if log_event:
            entry = HealAuditEntry(
                timestamp_utc=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
                backend=fingerprint.backend,
                target_python=py,
                dry_run=dry_run,
                healed=result.healed,
                rolled_back=result.rolled_back,
                actions_executed=list(result.actions_executed),
                snapshot_name=result.snapshot_name,
                message=result.message,
            )
            recorded = record_heal_event(audit_path, entry)
            result.audit_log_path = str(recorded)
        return result

    fixable: list[DiagnosticFinding] = [
        f for f in fingerprint.findings if f.auto_fixable and f.fix_command
    ]
    reboot_blockers = [f for f in fingerprint.findings if f.requires_reboot]

    if reboot_blockers and not fixable:
        return _finalize(
            HealResult(
                healed=False,
                message=(
                    "Stopped at kernel-driver boundary: fixing this issue requires a driver "
                    "update and system reboot. Please update the GPU driver manually."
                ),
            ),
            log_event=not dry_run,
        )

    if not fixable:
        return _finalize(
            HealResult(
                healed=True,
                message="No auto-fixable environment issues detected.",
            ),
            log_event=False,
        )

    commands = [f.fix_command for f in fixable if f.fix_command]
    if dry_run:
        return _finalize(
            HealResult(
                healed=False,
                actions_executed=commands,
                message="Dry-run plan generated (no changes applied).",
            ),
            log_event=False,
        )

    snap_name = "pre-heal"
    if save_snapshot_fn is not None:
        save_snapshot_fn(snap_name)
    freeze_path = _freeze_packages(run, snapshot_dir, snap_name, python_exe=py)

    executed: list[str] = []
    for cmd_str in commands:
        argv = _inject_target_python(shlex.split(cmd_str), py)
        executed.append(" ".join(argv))
        code, _, stderr = run(argv)
        if code != 0:
            rb_ok, rb_out = rollback_from_freeze(freeze_path, runner=run, python_exe=py)
            return _finalize(
                HealResult(
                    healed=False,
                    rolled_back=rb_ok,
                    actions_executed=executed,
                    snapshot_name=snap_name,
                    message=(
                        f"Repair command failed (`{cmd_str}`): {stderr.strip()}. "
                        f"Auto-rollback {'succeeded' if rb_ok else 'failed'}: {rb_out}"
                    ),
                )
            )

    smoke_ok, smoke_out = run_live_gpu_smoke_test(fingerprint.backend, runner=run, python_exe=py)
    if not smoke_ok:
        rb_ok, rb_out = rollback_from_freeze(freeze_path, runner=run, python_exe=py)
        return _finalize(
            HealResult(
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
        )

    return _finalize(
        HealResult(
            healed=True,
            rolled_back=False,
            actions_executed=executed,
            snapshot_name=snap_name,
            smoke_test_output=smoke_out,
            message="Environment healed and verified with a live GPU matmul smoke test.",
        )
    )


def heal_and_run_command(
    cmd: list[str],
    *,
    target_python: str | None = None,
    snapshot_dir: Path | None = None,
    history_path: Path | None = None,
    auto_heal: bool = False,
    check_nvcc: bool = False,
    runner: CommandRunner | None = None,
    collect_fn: Callable[..., Fingerprint] | None = None,
) -> PreFlightRunResult:
    """Run a GPU doctor pre-flight check, optionally self-heal, then launch ``cmd``."""
    from gpuvet.fingerprint import collect_fingerprint

    run = runner or default_command_runner
    collector = collect_fn or collect_fingerprint
    fp = collector(check_nvcc=check_nvcc, target_python=target_python)
    errors = [f"{f.code}: {f.title}" for f in fp.findings if f.severity == "error"]
    fixable = [f for f in fp.findings if f.auto_fixable and f.fix_command]

    heal_res: HealResult | None = None
    if fixable and auto_heal:
        snap_dir = snapshot_dir or (Path.cwd() / ".gpuvet" / "snapshots")
        heal_res = execute_self_heal(
            fp,
            snapshot_dir=snap_dir,
            dry_run=False,
            runner=run,
            target_python=target_python,
            history_path=history_path,
        )
        if not heal_res.healed:
            return PreFlightRunResult(
                exit_code=2,
                stdout="",
                stderr=heal_res.message,
                preflight_errors=errors,
                heal_result=heal_res,
                aborted_before_run=True,
            )

    exit_code, stdout, stderr = run(cmd)
    return PreFlightRunResult(
        exit_code=exit_code,
        stdout=stdout,
        stderr=stderr,
        preflight_errors=errors,
        heal_result=heal_res,
        aborted_before_run=False,
    )
