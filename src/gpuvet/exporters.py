"""Enterprise CI exporters: SARIF 2.1.0 (GitHub Code Scanning) and JUnit XML."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from gpuvet import __version__
from gpuvet.models import DiagnosticFinding, Fingerprint

_SARIF_LEVEL = {
    "error": "error",
    "warn": "warning",
    "info": "note",
    "ok": "note",
}


def build_sarif_payload(fp: Fingerprint) -> dict[str, Any]:
    """Build a SARIF 2.1.0 dict from a Fingerprint's diagnostic findings."""
    rules_by_id: dict[str, dict[str, Any]] = {}
    results: list[dict[str, Any]] = []

    for finding in fp.findings:
        if finding.severity == "ok":
            continue
        level = _SARIF_LEVEL.get(finding.severity, "warning")
        if finding.code not in rules_by_id:
            rules_by_id[finding.code] = {
                "id": finding.code,
                "name": finding.title,
                "shortDescription": {"text": finding.title},
                "help": {
                    "text": (
                        f"Suggested fix: {finding.fix_command}"
                        if finding.fix_command
                        else finding.detail
                    )
                },
                "defaultConfiguration": {"level": level},
            }
        message = finding.detail
        if finding.fix_command:
            message = f"{message} Suggested fix: {finding.fix_command}"
        results.append(
            {
                "ruleId": finding.code,
                "level": level,
                "message": {"text": message},
                "locations": [
                    {
                        "physicalLocation": {
                            "artifactLocation": {"uri": "gpu-environment"},
                            "region": {"startLine": 1},
                        }
                    }
                ],
                "properties": {
                    "backend": fp.backend,
                    "driver_version": fp.driver_version or "unknown",
                    "auto_fixable": finding.auto_fixable,
                    "requires_reboot": finding.requires_reboot,
                },
            }
        )

    return {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "gpuvet",
                        "version": __version__,
                        "informationUri": "https://github.com/rubivssingh281-lab/gpuvet",
                        "rules": list(rules_by_id.values()),
                    }
                },
                "results": results,
            }
        ],
    }


def render_sarif(fp: Fingerprint) -> str:
    """Serialize a Fingerprint's findings as formatted SARIF 2.1.0 JSON."""
    return json.dumps(build_sarif_payload(fp), indent=2)


def write_sarif(fp: Fingerprint, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(render_sarif(fp), encoding="utf-8")
    return output_path


def render_junit_xml(fp: Fingerprint) -> str:
    """Render a Fingerprint's findings as a JUnit XML testsuite for CI dashboards."""
    findings: list[DiagnosticFinding] = fp.findings or [
        DiagnosticFinding(
            code="GPUVET000",
            severity="ok",
            title="GPU environment healthy",
            detail=f"Backend={fp.backend}",
        )
    ]
    failures = sum(1 for f in findings if f.severity == "error")
    suite = ET.Element(
        "testsuite",
        attrib={
            "name": "gpuvet.doctor",
            "tests": str(len(findings)),
            "failures": str(failures),
            "errors": "0",
            "timestamp": fp.timestamp_utc,
        },
    )
    for finding in findings:
        tc = ET.SubElement(
            suite,
            "testcase",
            attrib={
                "classname": f"gpuvet.{fp.backend}",
                "name": f"{finding.code}: {finding.title}",
            },
        )
        if finding.severity == "error":
            fail = ET.SubElement(
                tc,
                "failure",
                attrib={"type": finding.code, "message": finding.title},
            )
            fail.text = (
                f"{finding.detail}\nFix: {finding.fix_command}"
                if finding.fix_command
                else finding.detail
            )
        elif finding.severity == "warn":
            sys_out = ET.SubElement(tc, "system-out")
            sys_out.text = f"[WARN] {finding.detail}"

    return ET.tostring(suite, encoding="unicode", xml_declaration=True)


def write_junit_xml(fp: Fingerprint, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(render_junit_xml(fp), encoding="utf-8")
    return output_path
