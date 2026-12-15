"""Inspect installed GPU-related Python wheels without importing broken C extensions."""

from __future__ import annotations

import importlib.metadata as metadata
import os
import re
from pathlib import Path

from gpuvet.models import WheelInfo

TRACKED_PACKAGES = (
    "torch",
    "torchvision",
    "torchaudio",
    "xformers",
    "bitsandbytes",
    "triton",
    "triton-windows",
    "flash-attn",
    "diffusers",
    "nvidia-cudnn-cu12",
    "nvidia-cuda-runtime-cu12",
    "nvidia-cublas-cu12",
)

_CU_TAG_RE = re.compile(r"\+cu(\d{2})(\d)")
_ROCM_TAG_RE = re.compile(r"\+rocm([\d.]+)")
_CPU_TAG_RE = re.compile(r"\+cpu\b")


def parse_wheel_cuda_tag(version: str) -> tuple[str | None, str | None]:
    """Return (local_tag, normalized_cuda_version) from a PEP 440 version string."""
    if m := _CU_TAG_RE.search(version):
        tag = f"cu{m.group(1)}{m.group(2)}"
        return tag, f"{m.group(1)}.{m.group(2)}"
    if m := _ROCM_TAG_RE.search(version):
        return f"rocm{m.group(1)}", None
    if _CPU_TAG_RE.search(version):
        return "cpu", None
    return None, None


def resolve_site_packages_for_python(target: Path) -> list[str]:
    """Resolve site-packages directories from a Python executable or venv root directory."""
    env_root = target
    if target.is_file():
        # Handle <env>/Scripts/python.exe or <env>/bin/python
        parent = target.parent
        env_root = parent.parent if parent.name.lower() in {"scripts", "bin"} else parent

    candidates: list[Path] = [
        env_root / "Lib" / "site-packages",
        env_root / "site-packages",
    ]
    lib_dir = env_root / "lib"
    if lib_dir.is_dir():
        for py_dir in sorted(lib_dir.glob("python*")):
            candidates.append(py_dir / "site-packages")

    return [str(p) for p in candidates if p.is_dir()]


def detect_external_env_site_packages(target_python: str | None = None) -> list[str] | None:
    """Resolve site-packages for --python, or fall back to active VIRTUAL_ENV if set."""
    if target_python:
        return resolve_site_packages_for_python(Path(target_python))
    venv_env = os.environ.get("VIRTUAL_ENV")
    if venv_env:
        paths = resolve_site_packages_for_python(Path(venv_env))
        if paths:
            return paths
    return None


def scan_installed_wheels(
    packages: tuple[str, ...] = TRACKED_PACKAGES,
    site_packages: list[str] | None = None,
) -> list[WheelInfo]:
    """Read wheel versions and local CUDA/ROCm tags purely from dist-info metadata."""
    tracked = {p.lower(): p for p in packages}
    dists = (
        metadata.distributions(path=site_packages)
        if site_packages is not None
        else metadata.distributions()
    )

    found_map: dict[str, WheelInfo] = {}
    for dist in dists:
        raw_name = (dist.metadata.get("Name") or "").lower().replace("_", "-")
        if raw_name not in tracked or raw_name in found_map:
            continue
        ver = dist.version
        local_tag, cuda_ver = parse_wheel_cuda_tag(ver)
        loc = str(Path(dist._path).parent) if hasattr(dist, "_path") else None  # noqa: SLF001
        found_map[raw_name] = WheelInfo(
            name=tracked[raw_name],
            version=ver,
            local_tag=local_tag,
            cuda_version=cuda_ver,
            location=loc,
        )

    return [found_map[p.lower()] for p in packages if p.lower() in found_map]


def find_torch_native_binaries(torch_location: str | None) -> list[Path]:
    """Locate PyTorch's native CUDA/core shared libraries on disk without importing torch."""
    if not torch_location:
        return []
    torch_lib = Path(torch_location) / "torch" / "lib"
    if not torch_lib.is_dir():
        return []
    candidates = [
        "torch_cuda.dll",
        "c10_cuda.dll",
        "torch_python.dll",
        "libtorch_cuda.so",
        "libc10_cuda.so",
    ]
    return [torch_lib / name for name in candidates if (torch_lib / name).is_file()]
