"""CLI unit tests for v1.4.0 commands (finetune-plan)."""

from __future__ import annotations

import io
import json
import unittest
from contextlib import redirect_stdout

from gpuvet.cli import main


class TestCLIV14(unittest.TestCase):
    def test_finetune_plan_json_qlora_7b_on_8gb(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(
                [
                    "finetune-plan",
                    "--params-b",
                    "7",
                    "--method",
                    "qlora",
                    "--optimizer",
                    "adamw8bit",
                    "--vram-gb",
                    "8",
                    "--json",
                ]
            )
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertTrue(data["fits"])
        self.assertEqual(data["method"], "qlora")
        self.assertLess(data["total_gb"], 8.0)

    def test_finetune_plan_text_full_ft_recommends_qlora(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(
                [
                    "finetune-plan",
                    "--params-b",
                    "7",
                    "--method",
                    "full",
                    "--optimizer",
                    "adamw",
                    "--no-grad-checkpointing",
                    "--vram-gb",
                    "8",
                ]
            )
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("OOM", out)
        self.assertIn("qlora", out)


if __name__ == "__main__":
    unittest.main()
