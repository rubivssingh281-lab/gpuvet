"""Unit tests for redacted diagnostic support bundle exporter."""

from __future__ import annotations

import tempfile
import unittest
import zipfile
from pathlib import Path

from gpuvet.models import Fingerprint, GPUDevice
from gpuvet.support_bundle import create_support_bundle, redact_sensitive_paths


class TestSupportBundle(unittest.TestCase):
    def test_redact_sensitive_paths_masks_home_and_username(self) -> None:
        raw = r"Error loading C:\Users\saksham\ai-env\torch.dll and /home/saksham/.cache"
        cleaned = redact_sensitive_paths(
            raw,
            home_dir=r"C:\Users\saksham",
            username="saksham",
        )
        self.assertNotIn("saksham", cleaned)
        self.assertIn("<USER_HOME>", cleaned)
        self.assertIn("/home/<USER>", cleaned)

    def test_create_support_bundle_writes_all_expected_files(self) -> None:
        fp = Fingerprint(
            schema_version="1.0",
            timestamp_utc="2026-12-23T00:00:00Z",
            os_name="Windows",
            os_release="11",
            python_version="3.12.10",
            backend="cuda",
            driver_version="621.47",
            devices=[
                GPUDevice(
                    index=0,
                    name="NVIDIA GeForce RTX 5070 Laptop GPU",
                    vendor="nvidia",
                    compute_capability="12.0",
                )
            ],
        )

        def fake_runner(cmd: list[str]) -> tuple[int, str, str]:
            return 127, "", "mock"

        with tempfile.TemporaryDirectory() as tmp:
            hist = Path(tmp) / "heal_history.jsonl"
            hist.write_text('{"healed": true}\n', encoding="utf-8")
            zip_out = Path(tmp) / "bundle.zip"
            manifest = create_support_bundle(
                fp,
                output_path=zip_out,
                heal_history_path=hist,
                runner=fake_runner,
                redact=True,
            )
            self.assertTrue(zip_out.is_file())
            self.assertIn("fingerprint.json", manifest.files)
            self.assertIn("report.sarif", manifest.files)
            self.assertIn("precision_audit.json", manifest.files)
            self.assertIn("heal_history.jsonl", manifest.files)
            with zipfile.ZipFile(zip_out, "r") as zf:
                names = set(zf.namelist())
                self.assertTrue(
                    {"fingerprint.json", "fingerprint.md", "report.sarif", "report.xml"}.issubset(
                        names
                    )
                )
