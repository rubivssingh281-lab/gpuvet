"""Cross-venv GPU environment matrix scanner and duplicate wheel disk estimator."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from gpuvet.doctor.wheels import detect_external_env_site_packages, scan_installed_wheels
from gpuvet.models import WheelInfo

_ESTIMATED_CUDA_TORCH_GB = 2.6


@dataclass(slots=True)
class VenvGPUSummary:
    env_path: str
    torch_version: str | None = None
    torch_local_tag: str | None = None
    wheel_count: int = 0
    wheels: list[WheelInfo] = field(default_factory=list)


@dataclass(slots=True)
class EnvMatrixReport:
    scanned_roots: list[str]
    environments: list[VenvGPUSummary]
    duplicate_cuda_envs: int
    estimated_reclaimable_gb: float


def _looks_like_venv(path: Path) -> bool:
    if not path.is_dir():
        return False
    return (
        (path / "pyvenv.cfg").is_file()
        or (path / "Scripts" / "python.exe").is_file()
        or (path / "bin" / "python").is_file()
        or (path / "conda-meta").is_dir()
    )


def discover_venvs(roots: list[Path], *, max_depth: int = 2) -> list[Path]:
    """Discover Python virtual environments under ``roots`` without activating them."""
    found: list[Path] = []
    seen: set[Path] = set()

    def _walk(current: Path, depth: int) -> None:
        resolved = current.resolve()
        if resolved in seen or not current.is_dir():
            return
        if _looks_like_venv(current):
            seen.add(resolved)
            found.append(current)
            return
        if depth <= 0:
            return
        try:
            children = sorted(p for p in current.iterdir() if p.is_dir())
        except OSError:
            return
        for child in children:
            if child.name in {".git", "node_modules", "__pycache__", ".cache"}:
                continue
            _walk(child, depth - 1)

    for root in roots:
        _walk(root, max_depth)
    return found


def scan_env_matrix(roots: list[Path], *, max_depth: int = 2) -> EnvMatrixReport:
    """Scan local venvs and summarize installed GPU wheels and duplicate CUDA installs."""
    venvs = discover_venvs(roots, max_depth=max_depth)
    summaries: list[VenvGPUSummary] = []
    cuda_count = 0

    for venv in venvs:
        site_pkgs = detect_external_env_site_packages(str(venv))
        if not site_pkgs:
            continue
        wheels = scan_installed_wheels(site_packages=site_pkgs)
        torch_w = next((w for w in wheels if w.name == "torch"), None)
        if torch_w and torch_w.local_tag and torch_w.local_tag != "cpu":
            cuda_count += 1
        summaries.append(
            VenvGPUSummary(
                env_path=str(venv),
                torch_version=torch_w.version if torch_w else None,
                torch_local_tag=torch_w.local_tag if torch_w else None,
                wheel_count=len(wheels),
                wheels=wheels,
            )
        )

    dupes = max(0, cuda_count - 1)
    reclaimable = round(dupes * _ESTIMATED_CUDA_TORCH_GB, 1)
    return EnvMatrixReport(
        scanned_roots=[str(r) for r in roots],
        environments=summaries,
        duplicate_cuda_envs=dupes,
        estimated_reclaimable_gb=reclaimable,
    )
