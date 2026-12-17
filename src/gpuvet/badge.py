"""Generate shields.io endpoint JSON badges from a gpuvet Fingerprint."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from gpuvet.models import Fingerprint


def build_badge_payload(fp: Fingerprint) -> dict[str, Any]:
    """Build a shields.io dynamic endpoint JSON payload reflecting GPU env health."""
    errors = [f for f in fp.findings if f.severity == "error"]
    warnings = [f for f in fp.findings if f.severity == "warn"]

    if errors:
        message = f"failing ({errors[0].code})"
        color = "red"
    elif warnings:
        message = f"warnings ({len(warnings)})"
        color = "yellow"
    else:
        detail = (
            f"{fp.backend.upper()} {fp.driver_max_cuda}"
            if fp.driver_max_cuda
            else fp.backend.upper()
        )
        message = f"passing ({detail})"
        color = "brightgreen"

    return {
        "schemaVersion": 1,
        "label": "gpu-health",
        "message": message,
        "color": color,
    }


def write_badge_json(fp: Fingerprint, output_path: Path) -> Path:
    """Write shields.io endpoint JSON to disk."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = build_badge_payload(fp)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return output_path
