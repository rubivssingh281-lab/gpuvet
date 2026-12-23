"""Redacted diagnostic support bundle exporter (ZIP) for safe GitHub Issue triage."""

from __future__ import annotations

import json
import os
import zipfile
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from gpuvet.backends.base import CommandRunner
from gpuvet.exporters import render_junit_xml, render_sarif
from gpuvet.fingerprint import render_json, render_markdown
from gpuvet.models import Fingerprint
from gpuvet.precision_audit import audit_precision_support
from gpuvet.process_guard import inspect_gpu_processes


@dataclass(slots=True)
class BundleManifest:
    bundle_path: str
    created_utc: str
    redacted: bool
    files: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def redact_sensitive_paths(
    text: str, *, home_dir: str | None = None, username: str | None = None
) -> str:
    """Redact user home paths and OS usernames from diagnostic strings before sharing."""
    out = text
    home = home_dir if home_dir is not None else str(Path.home())
    if home and len(home) > 3:
        out = out.replace(home, "<USER_HOME>")
        out = out.replace(home.replace("\\", "/"), "<USER_HOME>")
        out = out.replace(home.replace("\\", "\\\\"), "<USER_HOME>")
    user = (
        username
        if username is not None
        else (os.environ.get("USERNAME") or os.environ.get("USER") or "")
    )
    if user and len(user) >= 3:
        out = out.replace(f"/Users/{user}", "/Users/<USER>")
        out = out.replace(f"/home/{user}", "/home/<USER>")
        out = out.replace(f"C:\\Users\\{user}", "C:\\Users\\<USER>")
        out = out.replace(f"C:\\\\Users\\\\{user}", "C:\\\\Users\\\\<USER>")
    return out


def create_support_bundle(
    fp: Fingerprint,
    *,
    output_path: Path | None = None,
    heal_history_path: Path | None = None,
    runner: CommandRunner | None = None,
    redact: bool = True,
) -> BundleManifest:
    """Package fingerprint, SARIF, JUnit, precision/process audits, and heal history into a ZIP."""
    now = datetime.now(UTC)
    stamp = now.strftime("%Y%m%dT%H%M%SZ")
    dest = output_path or Path(f"gpuvet-bundle-{stamp}.zip")
    dest.parent.mkdir(parents=True, exist_ok=True)

    cc = fp.devices[0].compute_capability if fp.devices else None
    precision = audit_precision_support(backend=fp.backend, compute_capability=cc)
    proc_audit = inspect_gpu_processes(runner=runner)

    artifacts: dict[str, str] = {
        "fingerprint.json": render_json(fp),
        "fingerprint.md": render_markdown(fp),
        "report.sarif": render_sarif(fp),
        "report.xml": render_junit_xml(fp),
        "precision_audit.json": json.dumps(precision.to_dict(), indent=2),
        "process_audit.json": json.dumps(proc_audit.to_dict(), indent=2),
    }

    if heal_history_path is not None and heal_history_path.is_file():
        artifacts["heal_history.jsonl"] = heal_history_path.read_text(encoding="utf-8")

    with zipfile.ZipFile(dest, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, content in artifacts.items():
            payload = redact_sensitive_paths(content) if redact else content
            zf.writestr(name, payload.encode("utf-8"))

    return BundleManifest(
        bundle_path=str(dest),
        created_utc=now.isoformat().replace("+00:00", "Z"),
        redacted=redact,
        files=sorted(artifacts.keys()),
    )
