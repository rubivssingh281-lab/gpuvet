"""Unit tests for deterministic GPU lockfile generation and drift verification."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from gpuvet.lockfile import verify_lockfile, write_lockfile
from gpuvet.models import Fingerprint, GPUDevice, WheelInfo


def _make_fp(
    *,
    backend: str = "cuda",
    driver: str = "621.47",
    torch_ver: str = "2.11.0+cu128",
) -> Fingerprint:
    return Fingerprint(
        schema_version="1.0",
        timestamp_utc="2026-12-23T00:00:00Z",
        os_name="Windows",
        os_release="11",
        python_version="3.12.10",
        backend=backend,
        driver_version=driver,
        driver_max_cuda="13.5",
        devices=[
            GPUDevice(
                index=0,
                name="NVIDIA GeForce RTX 5070 Laptop GPU",
                vendor="nvidia",
                compute_capability="12.0",
            )
        ],
        wheels=[WheelInfo(name="torch", version=torch_ver, cuda_version="12.8")],
    )


class TestLockfile(unittest.TestCase):
    def test_write_and_verify_matching_environment_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lock_path = Path(tmp) / "gpuvet.lock.json"
            fp = _make_fp()
            write_lockfile(fp, lock_path)
            report = verify_lockfile(fp, lock_path)
            self.assertTrue(report.ok)
            self.assertTrue(report.integrity_valid)
            self.assertEqual(report.drifts, [])

    def test_verify_detects_wheel_and_driver_drift_and_tampering(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lock_path = Path(tmp) / "gpuvet.lock.json"
            write_lockfile(_make_fp(), lock_path)

            # Tamper with lockfile integrity
            data = json.loads(lock_path.read_text(encoding="utf-8"))
            data["integrity"] = "sha256:deadbeef"
            lock_path.write_text(json.dumps(data), encoding="utf-8")

            drifted_fp = _make_fp(driver="590.12", torch_ver="2.9.0+cu124")
            report = verify_lockfile(drifted_fp, lock_path)
            self.assertFalse(report.ok)
            self.assertFalse(report.integrity_valid)
            fields = {d.field for d in report.drifts}
            self.assertIn("wheel:torch", fields)
            self.assertIn("driver_branch", fields)
            self.assertIn("DRIFT DETECTED", report.format_text())
