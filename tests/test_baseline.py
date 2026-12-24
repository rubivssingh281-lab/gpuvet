"""Unit tests for diagnostic baseline persistence and regression filtering."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from gpuvet.doctor.baseline import (
    filter_findings,
    load_baseline_keys,
    save_baseline,
)
from gpuvet.models import DiagnosticFinding


class TestBaseline(unittest.TestCase):
    def test_save_load_and_compare_distinguishes_new_suppressed_and_resolved(self) -> None:
        known = DiagnosticFinding(
            code="GPUVET007",
            severity="warn",
            title="Shadowed CUDA/cuDNN DLLs",
            detail="System CUDA precedes torch\\lib on PATH.",
        )
        old_fixed = DiagnosticFinding(
            code="GPUVET009",
            severity="info",
            title="Driver approaching EOL",
            detail="Driver branch nears end of support.",
        )
        new_err = DiagnosticFinding(
            code="GPUVET015",
            severity="error",
            title="Uncorrected GPU ECC memory errors detected",
            detail="2 uncorrected DRAM ECC errors.",
        )
        ignored_info = DiagnosticFinding(
            code="GPUVET016",
            severity="info",
            title="Resizable BAR (ReBAR) appears disabled",
            detail="BAR1 is 256 MiB.",
        )

        with tempfile.TemporaryDirectory() as td:
            baseline_path = Path(td) / ".gpuvet" / "baseline.json"
            save_baseline([known, old_fixed], baseline_path, note="dev laptop")
            keys = load_baseline_keys(baseline_path)
            self.assertEqual(len(keys), 2)

            result = filter_findings(
                [known, new_err, ignored_info],
                baseline_keys=keys,
                ignore_rules=["gpuvet016"],
            )
            self.assertEqual([f.code for f in result.new_findings], ["GPUVET015"])
            self.assertEqual(
                sorted(f.code for f in result.suppressed_findings),
                ["GPUVET007", "GPUVET016"],
            )
            self.assertEqual(len(result.resolved_keys), 1)

    def test_missing_baseline_returns_empty_keys(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(load_baseline_keys(Path(td) / "missing.json"), set())


if __name__ == "__main__":
    unittest.main()
