"""Unit tests for JSON Schema generators (.gpuvet.toml and gpuvet.lock.json)."""

from __future__ import annotations

import json
import unittest

from gpuvet.schemas import build_config_schema, build_lockfile_schema, render_schema_json


class TestSchemas(unittest.TestCase):
    def test_config_and_lockfile_schemas_are_valid_draft_2020_12(self) -> None:
        cfg = build_config_schema()
        lock = build_lockfile_schema()
        self.assertEqual(cfg["$schema"], "https://json-schema.org/draft/2020-12/schema")
        self.assertIn("ignore_rules", cfg["properties"])
        self.assertIn("sha256", lock["required"])

        parsed = json.loads(render_schema_json("config"))
        self.assertEqual(parsed["title"], cfg["title"])
        parsed_lock = json.loads(render_schema_json("lockfile"))
        self.assertEqual(parsed_lock["title"], lock["title"])

    def test_rejects_unknown_schema_kind(self) -> None:
        with self.assertRaises(ValueError):
            render_schema_json("unknown")


if __name__ == "__main__":
    unittest.main()
