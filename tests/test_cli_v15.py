"""CLI unit tests for v1.5.0 commands (gguf-offload, schema, fish completion)."""

from __future__ import annotations

import io
import json
import unittest
from contextlib import redirect_stdout

from gpuvet.cli import main


class TestCLIV15(unittest.TestCase):
    def test_gguf_offload_json_8b_q4_km(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(
                [
                    "gguf-offload",
                    "--params-b",
                    "8",
                    "--layers",
                    "32",
                    "--quant",
                    "Q4_K_M",
                    "--vram-gb",
                    "8",
                    "--json",
                ]
            )
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertTrue(data["full_offload"])
        self.assertEqual(data["gpu_layers"], 32)

    def test_schema_config_and_fish_completion(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["schema", "config"])
        self.assertEqual(rc, 0)
        schema = json.loads(buf.getvalue())
        self.assertIn("properties", schema)

        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            rc2 = main(["completion", "fish"])
        self.assertEqual(rc2, 0)
        self.assertIn("complete -c gpuvet -f", buf2.getvalue())


if __name__ == "__main__":
    unittest.main()
