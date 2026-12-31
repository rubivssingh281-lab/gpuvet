"""Compact Markdown and structured drift summary formatter between two Fingerprints."""

from __future__ import annotations

from dataclasses import dataclass, field

from gpuvet.health_score import compute_health_score
from gpuvet.models import Fingerprint


@dataclass(slots=True)
class EnvDriftSummary:
    score_before: int
    score_after: int
    score_delta: int
    changes: list[str] = field(default_factory=list)


def summarize_env_drift(before: Fingerprint, after: Fingerprint) -> EnvDriftSummary:
    """Summarize driver, backend, wheel, and health-score drift between two snapshots."""
    s_before = compute_health_score(before.findings).score
    s_after = compute_health_score(after.findings).score
    changes: list[str] = []

    if before.backend != after.backend:
        changes.append(f"Backend changed: `{before.backend}` -> `{after.backend}`")
    if before.driver_version != after.driver_version:
        changes.append(
            f"Driver changed: `{before.driver_version or 'N/A'}` -> "
            f"`{after.driver_version or 'N/A'}`"
        )
    if before.driver_max_cuda != after.driver_max_cuda:
        changes.append(
            f"Driver Max CUDA changed: `{before.driver_max_cuda or 'N/A'}` -> "
            f"`{after.driver_max_cuda or 'N/A'}`"
        )

    w_before = {w.name: w.version for w in before.wheels}
    w_after = {w.name: w.version for w in after.wheels}
    for name in sorted(set(w_before) | set(w_after)):
        vb = w_before.get(name)
        va = w_after.get(name)
        if vb != va:
            changes.append(f"Wheel `{name}`: `{vb or 'absent'}` -> `{va or 'absent'}`")

    return EnvDriftSummary(
        score_before=s_before,
        score_after=s_after,
        score_delta=s_after - s_before,
        changes=changes,
    )


def format_drift_markdown(summary: EnvDriftSummary) -> str:
    """Render an EnvDriftSummary as a paste-ready Markdown block."""
    sign = "+" if summary.score_delta >= 0 else ""
    lines = [
        f"### GPU Environment Drift (`{summary.score_before}` -> `{summary.score_after}`, "
        f"`{sign}{summary.score_delta}`)",
        "",
    ]
    if not summary.changes:
        lines.append("- No backend, driver, or wheel drift detected.")
    else:
        for ch in summary.changes:
            lines.append(f"- {ch}")
    return "\n".join(lines) + "\n"
