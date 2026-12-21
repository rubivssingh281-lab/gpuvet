"""GPU process guard: zombie VRAM worker detector, safe PID termination, and cache planner."""

from __future__ import annotations

import os
import platform
import shutil
import signal
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from gpuvet.backends.base import CommandRunner, default_command_runner

_PROTECTED_SYSTEM_PROCS = {
    "dwm.exe",
    "csrss.exe",
    "winlogon.exe",
    "explorer.exe",
    "lsass.exe",
    "services.exe",
    "xorg",
    "xwayland",
    "gnome-shell",
    "kwin_wayland",
    "kwin_x11",
    "weston",
    "windowserver",
}

_DESKTOP_APP_TOKENS = (
    "chrome",
    "msedge",
    "firefox",
    "brave",
    "opera",
    "discord",
    "slack",
    "teams",
    "code.exe",
    "obs64",
    "steam",
    "spotify",
    "electron",
)

_PYTHON_WORKER_TOKENS = (
    "python",
    "jupyter",
    "ipykernel",
    "uvicorn",
    "gunicorn",
    "celery",
    "ray",
    "vllm",
    "ollama",
    "llama-server",
    "comfyui",
)


@dataclass(slots=True)
class GPUProcessInfo:
    pid: int
    name: str
    vram_mb: int
    category: str  # "python_worker" | "desktop_app" | "system_protected" | "other"
    suspected_stale: bool
    safe_to_terminate: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ProcessAuditReport:
    total_vram_mb: int
    used_vram_mb: int
    free_vram_mb: int
    gpu_utilization_pct: int | None = None
    processes: list[GPUProcessInfo] = field(default_factory=list)
    reclaimable_vram_mb: int = 0
    stale_count: int = 0
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_vram_mb": self.total_vram_mb,
            "used_vram_mb": self.used_vram_mb,
            "free_vram_mb": self.free_vram_mb,
            "gpu_utilization_pct": self.gpu_utilization_pct,
            "processes": [p.to_dict() for p in self.processes],
            "reclaimable_vram_mb": self.reclaimable_vram_mb,
            "stale_count": self.stale_count,
            "warnings": list(self.warnings),
        }


@dataclass(slots=True)
class TerminateResult:
    pid: int
    dry_run: bool
    terminated: bool
    command: list[str]
    message: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class CacheDirInfo:
    label: str
    path: str
    exists: bool
    file_count: int
    size_mb: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class CacheScanReport:
    total_reclaimable_mb: float
    directories: list[CacheDirInfo] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_reclaimable_mb": self.total_reclaimable_mb,
            "directories": [d.to_dict() for d in self.directories],
        }


def classify_gpu_process(
    pid: int,
    name: str,
    vram_mb: int,
    *,
    gpu_utilization_pct: int | None = None,
    stale_vram_threshold_mb: int = 256,
) -> GPUProcessInfo:
    """Classify a GPU compute process and flag suspected stale/zombie VRAM holders."""
    base = Path(name.replace("\\", "/")).name.lower()
    if base in _PROTECTED_SYSTEM_PROCS:
        return GPUProcessInfo(
            pid=pid,
            name=name,
            vram_mb=vram_mb,
            category="system_protected",
            suspected_stale=False,
            safe_to_terminate=False,
            reason="Protected OS display/window-manager process.",
        )

    if any(tok in base for tok in _DESKTOP_APP_TOKENS):
        return GPUProcessInfo(
            pid=pid,
            name=name,
            vram_mb=vram_mb,
            category="desktop_app",
            suspected_stale=False,
            safe_to_terminate=False,
            reason="Desktop/browser application holding GPU context.",
        )

    is_worker = any(tok in base for tok in _PYTHON_WORKER_TOKENS)
    idle_gpu = gpu_utilization_pct is not None and gpu_utilization_pct <= 2
    if is_worker:
        suspected_stale = idle_gpu and vram_mb >= stale_vram_threshold_mb
        reason = (
            f"Idle Python/AI worker holding {vram_mb} MB VRAM while GPU utilization is "
            f"{gpu_utilization_pct}% (suspected zombie kernel/notebook)."
            if suspected_stale
            else f"Active Python/AI compute worker using {vram_mb} MB VRAM."
        )
        return GPUProcessInfo(
            pid=pid,
            name=name,
            vram_mb=vram_mb,
            category="python_worker",
            suspected_stale=suspected_stale,
            safe_to_terminate=True,
            reason=reason,
        )

    return GPUProcessInfo(
        pid=pid,
        name=name,
        vram_mb=vram_mb,
        category="other",
        suspected_stale=idle_gpu and vram_mb >= stale_vram_threshold_mb * 2,
        safe_to_terminate=True,
        reason=f"Compute process using {vram_mb} MB VRAM.",
    )


def inspect_gpu_processes(
    runner: CommandRunner | None = None,
    *,
    stale_vram_threshold_mb: int = 256,
) -> ProcessAuditReport:
    """Inspect active NVIDIA GPU compute processes and identify reclaimable stale VRAM."""
    run = runner or default_command_runner
    total_mb = 0
    used_mb = 0
    gpu_util: int | None = None

    code_mem, out_mem, _ = run(
        [
            "nvidia-smi",
            "--query-gpu=memory.total,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ]
    )
    if code_mem == 0 and out_mem.strip():
        parts = [p.strip() for p in out_mem.strip().splitlines()[0].split(",")]
        if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
            total_mb = int(parts[0])
            used_mb = int(parts[1])
        if len(parts) >= 3 and parts[2].isdigit():
            gpu_util = int(parts[2])

    processes: list[GPUProcessInfo] = []
    code_p, out_p, _ = run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,process_name,used_memory",
            "--format=csv,noheader,nounits",
        ]
    )
    if code_p == 0 and out_p.strip():
        for line in out_p.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3 and parts[0].isdigit():
                pid = int(parts[0])
                proc_name = parts[1]
                vram = int(parts[2]) if parts[2].isdigit() else 0
                processes.append(
                    classify_gpu_process(
                        pid,
                        proc_name,
                        vram,
                        gpu_utilization_pct=gpu_util,
                        stale_vram_threshold_mb=stale_vram_threshold_mb,
                    )
                )

    processes.sort(key=lambda p: (not p.suspected_stale, -p.vram_mb))
    stale_procs = [p for p in processes if p.suspected_stale]
    reclaimable = sum(p.vram_mb for p in stale_procs)
    warnings: list[str] = []
    if stale_procs:
        warnings.append(
            f"{len(stale_procs)} suspected zombie GPU worker(s) holding {reclaimable} MB VRAM "
            f"while GPU utilization is {gpu_util}%."
        )
    if total_mb > 0 and (total_mb - used_mb) < 1024 and processes:
        warnings.append(
            f"Low free VRAM ({max(0, total_mb - used_mb)} MB / {total_mb} MB) with "
            f"{len(processes)} active compute process(es)."
        )

    return ProcessAuditReport(
        total_vram_mb=total_mb,
        used_vram_mb=used_mb,
        free_vram_mb=max(0, total_mb - used_mb),
        gpu_utilization_pct=gpu_util,
        processes=processes,
        reclaimable_vram_mb=reclaimable,
        stale_count=len(stale_procs),
        warnings=warnings,
    )


def terminate_gpu_process(
    pid: int,
    *,
    dry_run: bool = True,
    force: bool = False,
    runner: CommandRunner | None = None,
    platform_name: str | None = None,
) -> TerminateResult:
    """Safely terminate a specific GPU process PID (manual-only; dry_run=True by default)."""
    if pid <= 1 or pid == os.getpid():
        return TerminateResult(
            pid=pid,
            dry_run=dry_run,
            terminated=False,
            command=[],
            message=f"Refused to terminate protected/self PID {pid}.",
        )

    sys_name = (platform_name or platform.system()).lower()
    if sys_name.startswith("win"):
        cmd = ["taskkill", "/PID", str(pid), "/F"] if force else ["taskkill", "/PID", str(pid)]
    else:
        sig_flag = "-KILL" if force else "-TERM"
        cmd = ["kill", sig_flag, str(pid)]

    if dry_run:
        return TerminateResult(
            pid=pid,
            dry_run=True,
            terminated=False,
            command=cmd,
            message=f"Dry-run preview: would run `{' '.join(cmd)}`.",
        )

    if runner is not None or sys_name.startswith("win"):
        run = runner or default_command_runner
        code, stdout, stderr = run(cmd)
        detail = (stdout + "\n" + stderr).strip()
        if code == 0:
            return TerminateResult(
                pid=pid,
                dry_run=False,
                terminated=True,
                command=cmd,
                message=f"Terminated PID {pid}. {detail}".strip(),
            )
        return TerminateResult(
            pid=pid,
            dry_run=False,
            terminated=False,
            command=cmd,
            message=f"Failed to terminate PID {pid} (exit {code}): {detail}",
        )

    # Native POSIX kill when no custom runner is injected
    try:
        sig = getattr(signal, "SIGKILL", signal.SIGTERM) if force else signal.SIGTERM
        os.kill(pid, sig)
        return TerminateResult(
            pid=pid,
            dry_run=False,
            terminated=True,
            command=cmd,
            message=f"Sent {sig.name} to PID {pid}.",
        )
    except OSError as exc:
        return TerminateResult(
            pid=pid,
            dry_run=False,
            terminated=False,
            command=cmd,
            message=f"Failed to signal PID {pid}: {exc}",
        )


def _dir_size_and_count(path: Path) -> tuple[int, int]:
    if not path.exists():
        return 0, 0
    total_bytes = 0
    count = 0
    for root, _, files in os.walk(path):
        for fname in files:
            fpath = Path(root) / fname
            try:
                total_bytes += fpath.stat().st_size
                count += 1
            except OSError:
                continue
    return total_bytes, count


def default_gpu_cache_dirs() -> dict[str, Path]:
    """Return standard PyTorch, Triton, CUDA, and HuggingFace cache paths."""
    home = Path.home()
    tmp_dir = Path(tempfile.gettempdir())
    dirs: dict[str, Path] = {
        "PyTorch Cache": home / ".cache" / "torch",
        "Triton Kernel Cache": home / ".triton" / "cache",
        "NVIDIA ComputeCache": home / ".nv" / "ComputeCache",
        "HuggingFace Hub Cache": home / ".cache" / "huggingface" / "hub",
    }
    user_name = os.environ.get("USERNAME") or os.environ.get("USER") or ""
    if user_name:
        dirs["TorchInductor Temp"] = tmp_dir / f"torchinductor_{user_name}"
    return dirs


def scan_gpu_caches(cache_roots: dict[str, Path] | None = None) -> CacheScanReport:
    """Scan GPU/AI cache directories and report reclaimable disk space (read-only)."""
    roots = cache_roots if cache_roots is not None else default_gpu_cache_dirs()
    entries: list[CacheDirInfo] = []
    total_bytes = 0
    for label, path in roots.items():
        exists = path.exists()
        nbytes, count = _dir_size_and_count(path) if exists else (0, 0)
        total_bytes += nbytes
        entries.append(
            CacheDirInfo(
                label=label,
                path=str(path),
                exists=exists,
                file_count=count,
                size_mb=round(nbytes / (1024 * 1024), 2),
            )
        )
    entries.sort(key=lambda d: -d.size_mb)
    return CacheScanReport(
        total_reclaimable_mb=round(total_bytes / (1024 * 1024), 2),
        directories=entries,
    )


def clear_gpu_cache_dirs(paths: list[Path], *, dry_run: bool = True) -> list[dict[str, Any]]:
    """Preview or clear explicitly selected GPU cache directories."""
    results: list[dict[str, Any]] = []
    for path in paths:
        if not path.exists():
            results.append(
                {
                    "path": str(path),
                    "cleared": False,
                    "dry_run": dry_run,
                    "freed_mb": 0.0,
                    "message": "Does not exist",
                }
            )
            continue
        nbytes, _ = _dir_size_and_count(path)
        size_mb = round(nbytes / (1024 * 1024), 2)
        if dry_run:
            results.append(
                {
                    "path": str(path),
                    "cleared": False,
                    "dry_run": True,
                    "freed_mb": size_mb,
                    "message": f"Dry-run: would reclaim {size_mb} MB from {path}",
                }
            )
            continue
        try:
            shutil.rmtree(path)
            results.append(
                {
                    "path": str(path),
                    "cleared": True,
                    "dry_run": False,
                    "freed_mb": size_mb,
                    "message": f"Cleared {path} ({size_mb} MB reclaimed).",
                }
            )
        except OSError as exc:
            results.append(
                {
                    "path": str(path),
                    "cleared": False,
                    "dry_run": False,
                    "freed_mb": 0.0,
                    "message": f"Failed to clear {path}: {exc}",
                }
            )
    return results
