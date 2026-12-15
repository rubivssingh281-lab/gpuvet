"""Save known-good GPU environment snapshots and diff against the current state."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from gpuvet.models import Fingerprint

DEFAULT_SNAPSHOT_DIR = Path(".gpuvet") / "snapshots"
_SAFE_NAME_RE = re.compile(r"[^a-zA-Z0-9._-]+")


@dataclass(slots=True)
class FieldChange:
    field: str
    before: str
    after: str


@dataclass(slots=True)
class SnapshotDiff:
    snapshot_name: str
    changes: list[FieldChange] = field(default_factory=list)

    @property
    def has_changes(self) -> bool:
        return bool(self.changes)

    def format_text(self) -> str:
        if not self.changes:
            return f"No environment drift detected against snapshot '{self.snapshot_name}'."
        lines = [f"Environment drift vs. snapshot '{self.snapshot_name}':"]
        for c in self.changes:
            lines.append(f"  - {c.field}: {c.before} -> {c.after}")
        return "\n".join(lines)


def _sanitize_name(name: str) -> str:
    cleaned = _SAFE_NAME_RE.sub("-", name.strip()).strip("-")
    if not cleaned:
        raise ValueError("Snapshot name cannot be empty.")
    return cleaned


def save_snapshot(
    fp: Fingerprint,
    name: str = "known-good",
    snapshot_dir: Path = DEFAULT_SNAPSHOT_DIR,
) -> Path:
    """Persist a Fingerprint JSON snapshot to disk."""
    safe = _sanitize_name(name)
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    target = snapshot_dir / f"{safe}.json"
    target.write_text(json.dumps(fp.to_dict(), indent=2), encoding="utf-8")
    return target


def load_snapshot(
    name: str = "known-good",
    snapshot_dir: Path = DEFAULT_SNAPSHOT_DIR,
) -> Fingerprint:
    """Load a previously saved Fingerprint snapshot."""
    safe = _sanitize_name(name)
    target = snapshot_dir / f"{safe}.json"
    if not target.is_file():
        raise FileNotFoundError(f"Snapshot '{safe}' not found at {target}")
    data = json.loads(target.read_text(encoding="utf-8"))
    return Fingerprint.from_dict(data)


def list_snapshots(snapshot_dir: Path = DEFAULT_SNAPSHOT_DIR) -> list[str]:
    """Return sorted snapshot names available on disk."""
    if not snapshot_dir.is_dir():
        return []
    return sorted(p.stem for p in snapshot_dir.glob("*.json"))


def diff_fingerprints(
    baseline: Fingerprint,
    current: Fingerprint,
    snapshot_name: str = "known-good",
) -> SnapshotDiff:
    """Compare a baseline known-good snapshot against the current environment."""
    changes: list[FieldChange] = []

    scalar_fields = (
        ("backend", baseline.backend, current.backend),
        ("python_version", baseline.python_version, current.python_version),
        ("driver_version", baseline.driver_version or "none", current.driver_version or "none"),
        ("driver_max_cuda", baseline.driver_max_cuda or "none", current.driver_max_cuda or "none"),
        ("cudnn_version", baseline.cudnn_version or "none", current.cudnn_version or "none"),
        ("nvcc_version", baseline.nvcc_version or "none", current.nvcc_version or "none"),
    )
    for label, old_val, new_val in scalar_fields:
        if old_val != new_val:
            changes.append(FieldChange(field=label, before=str(old_val), after=str(new_val)))

    old_wheels = {w.name: w.version for w in baseline.wheels}
    new_wheels = {w.name: w.version for w in current.wheels}
    for pkg in sorted(set(old_wheels) | set(new_wheels)):
        ov = old_wheels.get(pkg, "<absent>")
        nv = new_wheels.get(pkg, "<absent>")
        if ov != nv:
            changes.append(FieldChange(field=f"wheel:{pkg}", before=ov, after=nv))

    old_missing = sorted({m for c in baseline.dll_checks for m in c.missing})
    new_missing = sorted({m for c in current.dll_checks for m in c.missing})
    if old_missing != new_missing:
        changes.append(
            FieldChange(
                field="missing_native_libs",
                before=", ".join(old_missing) or "none",
                after=", ".join(new_missing) or "none",
            )
        )

    return SnapshotDiff(snapshot_name=snapshot_name, changes=changes)
