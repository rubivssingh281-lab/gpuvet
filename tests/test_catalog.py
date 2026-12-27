"""Unit tests for the offline diagnostic rule catalog."""

from __future__ import annotations

import unittest

from gpuvet.doctor.catalog import get_rule, list_rules


class TestRuleCatalog(unittest.TestCase):
    def test_lookup_is_case_insensitive(self) -> None:
        rule = get_rule("gpuvet017")
        self.assertIsNotNone(rule)
        assert rule is not None
        self.assertEqual(rule.code, "GPUVET017")
        self.assertEqual(rule.category, "compat")
        self.assertIsNone(get_rule("GPUVET999"))

    def test_list_rules_filters_by_category_and_has_unique_codes(self) -> None:
        all_rules = list_rules()
        codes = [r.code for r in all_rules]
        self.assertEqual(len(codes), len(set(codes)))
        hw = list_rules(category="hardware")
        self.assertEqual([r.code for r in hw], ["GPUVET014", "GPUVET015", "GPUVET016"])


if __name__ == "__main__":
    unittest.main()
