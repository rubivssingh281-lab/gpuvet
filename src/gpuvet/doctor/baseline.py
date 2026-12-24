"""Diagnostic baseline persistence, rule suppression, and regression filtering."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from gpuvet.models import DiagnosticFinding


def finding_fingerprint(finding: DiagnosticFinding) -> str:
    """Return a stable SHA-256 prefix identifying a diagnostic finding."""
    payload = f"{finding.code}|{finding.severity}|{finding.title}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


@dataclass(slots=True)
class BaselineComparison:
    new_findings: list[DiagnosticFinding] = field(default_factory=list)
    suppressed_findings: list[DiagnosticFinding] = field(default_factory=list)
    resolved_keys: list[str] = field(default_factory=list)


def save_baseline(
    findings: list[DiagnosticFinding],
    path: Path,
    *,
    note: str | None = None,
) -> dict[str, object]:
    """Write acknowledged diagnostic findings to a JSON baseline file."""
    entries = []
    for finding in findings:
        if finding.severity == "ok":
            continue
        entries.append(
            {
                "key": finding_fingerprint(finding),
                "code": finding.code,
                "severity": finding.severity,
                "title": finding.title,
            }
        )

    payload: dict[str, object] = {
        "schema_version": "1.0",
        "created_utc": datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "note": note or "Acknowledged gpuvet diagnostic baseline.",
        "entries": entries,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def load_baseline_keys(path: Path) -> set[str]:
    """Load acknowledged finding fingerprint keys from a baseline JSON file."""
    if not path.is_file():
        return set()
    data = json.loads(path.read_text(encoding="utf-8"))
    entries = data.get("entries", [])
    keys: set[str] = set()
    if isinstance(entries, list):
        for entry in entries:
            if isinstance(entry, dict) and isinstance(entry.get("key"), str):
                keys.add(entry["key"])
    return keys


def filter_findings(
    findings: list[DiagnosticFinding],
    *,
    baseline_keys: set[str] | None = None,
    ignore_rules: list[str] | None = None,
) -> BaselineComparison:
    """Partition findings into new regressions, suppressed known items, and resolved keys."""
    baseline = baseline_keys or set()
    ignored = {code.strip().upper() for code in (ignore_rules or []) if code.strip()}

    new_findings: list[DiagnosticFinding] = []
    suppressed: list[DiagnosticFinding] = []
    active_keys: set[str] = set()

    for finding in findings:
        if finding.severity == "ok":
            continue
        key = finding_fingerprint(finding)
        active_keys.add(key)
        if finding.code.upper() in ignored or key in baseline:
            suppressed.append(finding)
        else:
            new_findings.append(finding)

    resolved = sorted(baseline - active_keys)
    return BaselineComparison(
        new_findings=new_findings,
        suppressed_findings=suppressed,
        resolved_keys=resolved,
    )
