"""Unit tests for read-only AI/ML GPU cache footprint auditor."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from gpuvet.cache_audit import audit_ai_caches


class TestCacheAudit(unittest.TestCase):
    def test_measures_and_sorts_caches_read_only(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            small = root / "torch"
            small.mkdir()
            (small / "a.bin").write_bytes(b"x" * 1024)

            large = root / "huggingface"
            large.mkdir()
            (large / "weights.bin").write_bytes(b"y" * 4096)

            missing = root / "triton"
            rep = audit_ai_caches([("torch", small), ("huggingface", large), ("triton", missing)])
            self.assertEqual([e.name for e in rep.entries], ["huggingface", "torch", "triton"])
            self.assertEqual(rep.total_bytes, 5120)
            self.assertTrue(rep.entries[0].exists)
            self.assertFalse(rep.entries[2].exists)
            # Files remain untouched (read-only audit).
            self.assertTrue((large / "weights.bin").is_file())


if __name__ == "__main__":
    unittest.main()
