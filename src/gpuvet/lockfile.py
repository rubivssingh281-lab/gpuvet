"""Deterministic GPU environment lockfile generator and drift verifier (gpuvet.lock.json)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from gpuvet.models import Fingerprint

DEFAULT_LOCKFILE_PATH = Path("gpuvet.lock.json")
LOCKFILE_SCHEMA_VERSION = "1.0"

TRACKED_GPU_WHEELS = {
    "torch",
    "torchvision",
    "torchaudio",
    "triton",
    "xformers",
    "flash-attn",
    "bitsandbytes",
    "onnxruntime-gpu",
    "cupy-cuda12x",
    "vllm",
}


@dataclass(slots=True)
class LockDriftItem:
    field: str
    severity: str  # "error" | "warn"
    expected: str
    actual: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class LockVerifyReport:
    ok: bool
    lockfile_path: str
    integrity_valid: bool
    drifts: list[LockDriftItem] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "lockfile_path": self.lockfile_path,
            "integrity_valid": self.integrity_valid,
            "drifts": [d.to_dict() for d in self.drifts],
        }

    def format_text(self) -> str:
        header = (
            f"Lockfile Verification ({self.lockfile_path}): "
            f"{'PASS' if self.ok else 'DRIFT DETECTED'}"
        )
        if not self.drifts:
            return f"{header}\n  All locked GPU runtime & wheel pins match."
        lines = [header]
        for d in self.drifts:
            lines.append(
                f"  [{d.severity.upper()}] {d.field}: expected={d.expected} actual={d.actual} "
                f"({d.detail})"
            )
        return "\n".join(lines)


def _compute_integrity(body: dict[str, Any]) -> str:
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return "sha256:" + hashlib.sha256(canonical).hexdigest()


def _driver_branch(version: str | None) -> str:
    if not version:
        return "unknown"
    return version.split(".", 1)[0]


def build_lockfile_payload(fp: Fingerprint) -> dict[str, Any]:
    """Build a deterministic lockfile payload from a collected Fingerprint."""
    pinned_wheels: dict[str, str] = {}
    for w in sorted(fp.wheels, key=lambda x: x.name.lower()):
        norm = w.name.lower().replace("_", "-")
        if norm in TRACKED_GPU_WHEELS or "cuda" in norm or "rocm" in norm or "cudnn" in norm:
            pinned_wheels[norm] = w.version

    body: dict[str, Any] = {
        "schema_version": LOCKFILE_SCHEMA_VERSION,
        "os_name": fp.os_name,
        "python_minor": ".".join(fp.python_version.split(".")[:2]),
        "backend": fp.backend,
        "driver_version": fp.driver_version or "unknown",
        "driver_branch": _driver_branch(fp.driver_version),
        "driver_max_cuda": fp.driver_max_cuda or "unknown",
        "gpu_models": [d.name for d in fp.devices],
        "compute_capabilities": [d.compute_capability or "unknown" for d in fp.devices],
        "wheels": pinned_wheels,
    }
    return {
        **body,
        "integrity": _compute_integrity(body),
    }


def write_lockfile(fp: Fingerprint, output_path: Path = DEFAULT_LOCKFILE_PATH) -> Path:
    """Write a canonical gpuvet.lock.json file to disk."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = build_lockfile_payload(fp)
    output_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return output_path


def verify_lockfile(
    current_fp: Fingerprint,
    lockfile_path: Path = DEFAULT_LOCKFILE_PATH,
) -> LockVerifyReport:
    """Verify the current GPU environment against a saved gpuvet.lock.json."""
    if not lockfile_path.is_file():
        raise FileNotFoundError(f"Lockfile not found: {lockfile_path}")

    raw = json.loads(lockfile_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Malformed lockfile JSON: {lockfile_path}")

    recorded_integrity = str(raw.get("integrity") or "")
    body_without_integrity = {k: v for k, v in raw.items() if k != "integrity"}
    expected_integrity = _compute_integrity(body_without_integrity)
    integrity_valid = recorded_integrity == expected_integrity

    current = build_lockfile_payload(current_fp)
    drifts: list[LockDriftItem] = []

    if not integrity_valid:
        drifts.append(
            LockDriftItem(
                field="integrity",
                severity="warn",
                expected=expected_integrity,
                actual=recorded_integrity or "missing",
                detail="Lockfile contents were edited manually after generation.",
            )
        )

    if raw.get("backend") != current["backend"]:
        drifts.append(
            LockDriftItem(
                field="backend",
                severity="error",
                expected=str(raw.get("backend")),
                actual=str(current["backend"]),
                detail="GPU backend changed (e.g. cuda -> cpu).",
            )
        )

    if raw.get("driver_branch") != current["driver_branch"]:
        drifts.append(
            LockDriftItem(
                field="driver_branch",
                severity="warn",
                expected=str(raw.get("driver_branch")),
                actual=str(current["driver_branch"]),
                detail="Major GPU driver branch drifted since lockfile was created.",
            )
        )

    expected_wheels = raw.get("wheels") or {}
    actual_wheels = current["wheels"]
    if isinstance(expected_wheels, dict):
        for pkg, exp_ver in sorted(expected_wheels.items()):
            act_ver = actual_wheels.get(pkg)
            if act_ver is None:
                drifts.append(
                    LockDriftItem(
                        field=f"wheel:{pkg}",
                        severity="error",
                        expected=str(exp_ver),
                        actual="missing",
                        detail=f"Required GPU wheel `{pkg}` is not installed.",
                    )
                )
            elif str(act_ver) != str(exp_ver):
                drifts.append(
                    LockDriftItem(
                        field=f"wheel:{pkg}",
                        severity="error",
                        expected=str(exp_ver),
                        actual=str(act_ver),
                        detail=f"Wheel version mismatch for `{pkg}`.",
                    )
                )

    has_errors = any(d.severity == "error" for d in drifts)
    return LockVerifyReport(
        ok=not has_errors,
        lockfile_path=str(lockfile_path),
        integrity_valid=integrity_valid,
        drifts=drifts,
    )
