"""Read-only AI/ML GPU cache footprint auditor (Hugging Face, PyTorch, Triton, CUDA)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(slots=True)
class CacheEntry:
    name: str
    path: str
    exists: bool
    size_bytes: int
    file_count: int

    @property
    def size_mb(self) -> float:
        return round(self.size_bytes / (1024 * 1024), 2)


@dataclass(slots=True)
class CacheAuditReport:
    entries: list[CacheEntry] = field(default_factory=list)
    total_bytes: int = 0
    cleanup_hints: list[str] = field(default_factory=list)

    @property
    def total_mb(self) -> float:
        return round(self.total_bytes / (1024 * 1024), 2)


def default_cache_targets(home: Path | None = None) -> list[tuple[str, Path]]:
    """Return standard AI/ML GPU cache directories relative to the user home."""
    base = home or Path.home()
    hf_home = (
        Path(os.environ["HF_HOME"])
        if os.environ.get("HF_HOME")
        else base / ".cache" / "huggingface"
    )
    torch_home = (
        Path(os.environ["TORCH_HOME"])
        if os.environ.get("TORCH_HOME")
        else base / ".cache" / "torch"
    )
    triton_home = (
        Path(os.environ["TRITON_CACHE_DIR"])
        if os.environ.get("TRITON_CACHE_DIR")
        else base / ".triton" / "cache"
    )
    return [
        ("huggingface", hf_home),
        ("torch", torch_home),
        ("triton", triton_home),
        ("cuda_compute", base / ".nv" / "ComputeCache"),
    ]


def _measure_dir(path: Path) -> tuple[int, int]:
    total = 0
    files = 0
    if not path.is_dir():
        return (0, 0)
    for root, _, filenames in os.walk(path):
        for fname in filenames:
            fp = Path(root) / fname
            try:
                if not fp.is_symlink():
                    total += fp.stat().st_size
                    files += 1
            except OSError:
                continue
    return (total, files)


def audit_ai_caches(
    targets: list[tuple[str, Path]] | None = None,
) -> CacheAuditReport:
    """Measure AI/ML cache directories in read-only mode and emit dry-run cleanup hints."""
    items = targets if targets is not None else default_cache_targets()
    entries: list[CacheEntry] = []
    total_bytes = 0
    hints: list[str] = []

    for name, path in items:
        exists = path.is_dir()
        size_b, file_c = _measure_dir(path) if exists else (0, 0)
        total_bytes += size_b
        entry = CacheEntry(
            name=name,
            path=str(path),
            exists=exists,
            size_bytes=size_b,
            file_count=file_c,
        )
        entries.append(entry)
        if size_b >= 500 * 1024 * 1024:
            hints.append(
                f"{name} cache uses {entry.size_mb:.1f} MiB ({path}). "
                "Review unused models/kernels before removing manually."
            )

    entries.sort(key=lambda e: e.size_bytes, reverse=True)
    return CacheAuditReport(entries=entries, total_bytes=total_bytes, cleanup_hints=hints)
