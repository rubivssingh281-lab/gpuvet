"""Tests for shields.io gpu-health badge JSON generation."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from gpuvet.badge import build_badge_payload, write_badge_json
from gpuvet.models import DiagnosticFinding, Fingerprint


def _fp_with(findings: list[DiagnosticFinding]) -> Fingerprint:
    return Fingerprint(
        schema_version="1.0",
        timestamp_utc="2026-12-17T00:00:00Z",
        os_name="Windows",
        os_release="11",
        python_version="3.11.2",
        backend="cuda",
        driver_version="621.47",
        driver_max_cuda="13.0",
        findings=findings,
    )


class TestBadge(unittest.TestCase):
    def test_healthy_badge_is_brightgreen(self) -> None:
        fp = _fp_with([DiagnosticFinding(code="GPUVET000", severity="ok", title="ok", detail="ok")])
        payload = build_badge_payload(fp)
        self.assertEqual(payload["label"], "gpu-health")
        self.assertEqual(payload["color"], "brightgreen")
        self.assertIn("CUDA 13.0", payload["message"])

    def test_error_badge_is_red_with_code(self) -> None:
        fp = _fp_with(
            [DiagnosticFinding(code="GPUVET002", severity="error", title="bad", detail="bad")]
        )
        with tempfile.TemporaryDirectory() as tmp:
            out = write_badge_json(fp, Path(tmp) / "badges" / "gpu-health.json")
            data = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(data["color"], "red")
            self.assertEqual(data["message"], "failing (GPUVET002)")
