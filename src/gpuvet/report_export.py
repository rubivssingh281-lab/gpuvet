"""CSV and GitHub-Flavored Markdown table exporters for gpuvet diagnostic findings."""

from __future__ import annotations

import csv
import io
from pathlib import Path

from gpuvet.models import DiagnosticFinding


def format_findings_csv(findings: list[DiagnosticFinding]) -> str:
    """Serialize diagnostic findings as RFC-4180 CSV text."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["code", "severity", "title", "auto_fixable", "requires_reboot", "fix_command"])
    for f in findings:
        writer.writerow(
            [
                f.code,
                f.severity,
                f.title,
                "true" if f.auto_fixable else "false",
                "true" if f.requires_reboot else "false",
                f.fix_command or "",
            ]
        )
    return buf.getvalue()


def format_findings_markdown_table(findings: list[DiagnosticFinding]) -> str:
    """Render diagnostic findings as a compact GitHub-Flavored Markdown table."""
    lines = [
        "| Code | Severity | Title | Auto-Fix | Suggested Fix |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]
    if not findings:
        lines.append("| GPUVET000 | OK | Healthy GPU environment | no | — |")
        return "\n".join(lines) + "\n"

    for f in findings:
        fix = (f.fix_command or "—").replace("|", "\\|")
        title = f.title.replace("|", "\\|")
        auto = "yes" if f.auto_fixable else "no"
        lines.append(f"| {f.code} | {f.severity.upper()} | {title} | {auto} | {fix} |")
    return "\n".join(lines) + "\n"


def export_findings(
    findings: list[DiagnosticFinding],
    *,
    fmt: str,
    output_path: Path | None = None,
) -> str:
    """Format (and optionally write) diagnostic findings as ``csv`` or ``markdown``."""
    target = fmt.strip().lower()
    if target == "csv":
        content = format_findings_csv(findings)
    elif target in {"markdown", "md"}:
        content = format_findings_markdown_table(findings)
    else:
        raise ValueError(f"Unsupported export format: {fmt!r}. Expected 'csv' or 'markdown'.")

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(content, encoding="utf-8")
    return content
