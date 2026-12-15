"""Tests for GPU environment snapshot save, load, and diff."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from gpuvet.models import Fingerprint, WheelInfo
from gpuvet.snapshot import diff_fingerprints, list_snapshots, load_snapshot, save_snapshot


def _make_fp(driver: str, torch_ver: str) -> Fingerprint:
    return Fingerprint(
        schema_version="1.0",
        timestamp_utc="2026-12-16T00:00:00Z",
        os_name="Windows",
        os_release="11",
        python_version="3.11.2",
        backend="cuda",
        driver_version=driver,
        driver_max_cuda="12.8",
        cudnn_version="9.1.0",
        wheels=[WheelInfo(name="torch", version=torch_ver, local_tag="cu124", cuda_version="12.4")],
    )


class TestSnapshotDiff(unittest.TestCase):
    def test_save_load_and_diff_detects_driver_and_wheel_drift(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            snap_dir = Path(tmp) / "snapshots"
            base = _make_fp("566.14", "2.6.0+cu124")
            save_snapshot(base, name="known-good", snapshot_dir=snap_dir)
            self.assertEqual(list_snapshots(snap_dir), ["known-good"])

            loaded = load_snapshot("known-good", snapshot_dir=snap_dir)
            drifted = _make_fp("572.16", "2.7.0")
            diff = diff_fingerprints(loaded, drifted, snapshot_name="known-good")

            self.assertTrue(diff.has_changes)
            fields = {c.field for c in diff.changes}
            self.assertEqual(fields, {"driver_version", "wheel:torch"})
            self.assertIn("2.6.0+cu124 -> 2.7.0", diff.format_text())
