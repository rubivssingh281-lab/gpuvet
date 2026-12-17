"""Offline-first NVIDIA driver EOL and security patch window checker."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from importlib import resources

from gpuvet.models import DiagnosticFinding


@dataclass(slots=True)
class DriverEOLStatus:
    branch: str
    eol_date: date
    tier: str
    days_remaining: int

    @property
    def is_eol(self) -> bool:
        return self.days_remaining < 0


def _load_eol_db() -> dict[str, dict[str, str]]:
    data_text = (
        resources.files("gpuvet.data").joinpath("driver_eol.json").read_text(encoding="utf-8")
    )
    parsed = json.loads(data_text)
    branches = parsed.get("branches", {})
    return dict(branches) if isinstance(branches, dict) else {}


def _extract_major_branch(driver_version: str | None) -> str | None:
    if not driver_version:
        return None
    head = driver_version.strip().split(".", 1)[0]
    return head if head.isdigit() else None


def check_driver_eol(
    driver_version: str | None,
    *,
    today: date | None = None,
    warn_window_days: int = 90,
) -> DiagnosticFinding | None:
    """Return a GPUVET009 finding if the installed NVIDIA driver branch is EOL or near EOL."""
    major = _extract_major_branch(driver_version)
    if major is None:
        return None

    db = _load_eol_db()
    # Exact match or nearest 5-series branch (e.g. 621 -> 620)
    entry = db.get(major)
    if entry is None:
        major_int = int(major)
        nearest = str((major_int // 5) * 5)
        entry = db.get(nearest)
    if entry is None:
        return None

    eol_dt = date.fromisoformat(entry["eol_date"])
    ref_day = today or date.today()
    days_left = (eol_dt - ref_day).days
    branch = entry["branch"]
    tier = entry.get("tier", "Production")

    if days_left < 0:
        return DiagnosticFinding(
            code="GPUVET009",
            severity="warn",
            title=f"NVIDIA driver branch {branch} ({driver_version}) is past EOL",
            detail=(
                f"{branch} ({tier}) reached End-of-Life on {eol_dt.isoformat()} "
                f"({abs(days_left)} days ago). Upgrade to a supported NVIDIA driver branch "
                "(requires reboot)."
            ),
            auto_fixable=False,
            requires_reboot=True,
        )

    if days_left <= warn_window_days:
        return DiagnosticFinding(
            code="GPUVET009",
            severity="info",
            title=f"NVIDIA driver branch {branch} ({driver_version}) nears EOL",
            detail=(
                f"{branch} ({tier}) security patches end on {eol_dt.isoformat()} "
                f"({days_left} days remaining)."
            ),
            auto_fixable=False,
            requires_reboot=True,
        )

    return None
