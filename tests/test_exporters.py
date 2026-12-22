"""Unit tests for SARIF 2.1.0 and JUnit XML CI exporters."""

from __future__ import annotations

import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from gpuvet.exporters import render_junit_xml, render_sarif, write_junit_xml, write_sarif
from gpuvet.models import DiagnosticFinding, Fingerprint


def _sample_fp() -> Fingerprint:
    return Fingerprint(
        schema_version="1.0",
        timestamp_utc="2026-12-22T00:00:00Z",
        os_name="Windows",
        os_release="11",
        python_version="3.12.10",
        backend="cuda",
        driver_version="621.47",
        findings=[
            DiagnosticFinding(
                code="GPUVET007",
                severity="warn",
                title="Shadowed CUDA DLL",
                detail="torch_cuda.dll shadowed on PATH",
            ),
            DiagnosticFinding(
                code="GPUVET008",
                severity="error",
                title="Blackwell requires cu128",
                detail="sm_120 GPU detected with cu124 wheel",
                fix_command="uv pip install torch --index-url https://download.pytorch.org/whl/cu128",
                auto_fixable=True,
            ),
        ],
    )


class TestExporters(unittest.TestCase):
    def test_sarif_contains_rules_and_results(self) -> None:
        raw = render_sarif(_sample_fp())
        data = json.loads(raw)
        self.assertEqual(data["version"], "2.1.0")
        run = data["runs"][0]
        self.assertEqual(run["tool"]["driver"]["name"], "gpuvet")
        self.assertEqual(len(run["results"]), 2)
        levels = {r["ruleId"]: r["level"] for r in run["results"]}
        self.assertEqual(levels["GPUVET007"], "warning")
        self.assertEqual(levels["GPUVET008"], "error")

    def test_junit_xml_parses_and_marks_error_as_failure(self) -> None:
        xml_str = render_junit_xml(_sample_fp())
        root = ET.fromstring(xml_str)
        self.assertEqual(root.tag, "testsuite")
        self.assertEqual(root.attrib["tests"], "2")
        self.assertEqual(root.attrib["failures"], "1")
        failures = root.findall(".//failure")
        self.assertEqual(len(failures), 1)
        self.assertEqual(failures[0].attrib["type"], "GPUVET008")

        with tempfile.TemporaryDirectory() as tmp:
            p1 = write_sarif(_sample_fp(), Path(tmp) / "out.sarif")
            p2 = write_junit_xml(_sample_fp(), Path(tmp) / "out.xml")
            self.assertTrue(p1.is_file())
            self.assertTrue(p2.is_file())
