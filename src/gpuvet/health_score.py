"""Composite GPU environment health score (0-100) and letter grade calculator."""

from __future__ import annotations

from dataclasses import dataclass, field

from gpuvet.models import DiagnosticFinding

_PENALTY_BY_SEVERITY: dict[str, int] = {
    "error": 30,
    "warn": 12,
    "info": 3,
    "ok": 0,
}


@dataclass(slots=True)
class HealthScoreReport:
    score: int
    grade: str
    error_count: int
    warn_count: int
    info_count: int
    deductions: list[dict[str, object]] = field(default_factory=list)
    top_action: str | None = None


def _grade_for_score(score: int) -> str:
    if score >= 92:
        return "A"
    if score >= 80:
        return "B"
    if score >= 65:
        return "C"
    if score >= 50:
        return "D"
    return "F"


def compute_health_score(findings: list[DiagnosticFinding]) -> HealthScoreReport:
    """Compute a deterministic 0-100 health score and grade from diagnostic findings."""
    score = 100
    errors = 0
    warns = 0
    infos = 0
    deductions: list[dict[str, object]] = []
    top_action: str | None = None
    top_weight = -1

    for finding in findings:
        sev = finding.severity
        if sev == "error":
            errors += 1
        elif sev == "warn":
            warns += 1
        elif sev == "info":
            infos += 1

        penalty = _PENALTY_BY_SEVERITY.get(sev, 0)
        if penalty > 0:
            score -= penalty
            deductions.append(
                {
                    "code": finding.code,
                    "severity": sev,
                    "penalty": penalty,
                    "title": finding.title,
                }
            )
            if penalty > top_weight:
                top_weight = penalty
                top_action = finding.fix_command or f"Run `gpuvet explain {finding.code}`"

    bounded = max(0, min(100, score))
    return HealthScoreReport(
        score=bounded,
        grade=_grade_for_score(bounded),
        error_count=errors,
        warn_count=warns,
        info_count=infos,
        deductions=deductions,
        top_action=top_action,
    )
