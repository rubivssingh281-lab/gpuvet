"""Parser and schema validator for declarative gpu-budget.toml files."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from gpuvet.models import BudgetRule

ALLOWED_RULE_KEYS = frozenset(
    {
        "vram_limit_mb",
        "max_leak_mb",
        "frag_max",
        "frag_min_reserved_mb",
        "max_alloc_retries",
        "forbid_cpu_fallback",
    }
)


class BudgetConfigError(ValueError):
    """Raised when gpu-budget.toml contains invalid syntax or unknown/invalid values."""


@dataclass(slots=True)
class BudgetConfig:
    global_rule: BudgetRule = field(default_factory=BudgetRule)
    tests: dict[str, BudgetRule] = field(default_factory=dict)
    source_path: Path | None = None

    def rule_for_test(self, test_name: str) -> BudgetRule:
        """Return the effective BudgetRule for a given pytest item name."""
        override = self.tests.get(test_name)
        if override is None:
            return replace(self.global_rule)
        return BudgetRule(
            vram_limit_mb=(
                override.vram_limit_mb
                if override.vram_limit_mb is not None
                else self.global_rule.vram_limit_mb
            ),
            max_leak_mb=(
                override.max_leak_mb
                if override.max_leak_mb is not None
                else self.global_rule.max_leak_mb
            ),
            frag_max=(
                override.frag_max if override.frag_max is not None else self.global_rule.frag_max
            ),
            frag_min_reserved_mb=(
                override.frag_min_reserved_mb
                if override.frag_min_reserved_mb != 64.0
                else self.global_rule.frag_min_reserved_mb
            ),
            max_alloc_retries=(
                override.max_alloc_retries
                if override.max_alloc_retries is not None
                else self.global_rule.max_alloc_retries
            ),
            forbid_cpu_fallback=(
                override.forbid_cpu_fallback or self.global_rule.forbid_cpu_fallback
            ),
        )


def _parse_rule(section: str, raw: dict[str, Any]) -> BudgetRule:
    unknown = set(raw.keys()) - ALLOWED_RULE_KEYS
    if unknown:
        raise BudgetConfigError(
            f"[{section}] contains unknown key(s): {', '.join(sorted(unknown))}"
        )

    def _positive_float(key: str) -> float | None:
        val = raw.get(key)
        if val is None:
            return None
        if isinstance(val, bool) or not isinstance(val, (int, float)) or val <= 0:
            raise BudgetConfigError(f"[{section}].{key} must be a positive number, got {val!r}")
        return float(val)

    vram_limit_mb = _positive_float("vram_limit_mb")
    max_leak_mb = _positive_float("max_leak_mb")
    frag_min_reserved_mb = _positive_float("frag_min_reserved_mb") or 64.0

    frag_max_raw = raw.get("frag_max")
    frag_max: float | None = None
    if frag_max_raw is not None:
        if (
            isinstance(frag_max_raw, bool)
            or not isinstance(frag_max_raw, (int, float))
            or not (0.0 < float(frag_max_raw) < 1.0)
        ):
            raise BudgetConfigError(
                f"[{section}].frag_max must be strictly between 0 and 1, got {frag_max_raw!r}"
            )
        frag_max = float(frag_max_raw)

    retries_raw = raw.get("max_alloc_retries")
    max_alloc_retries: int | None = None
    if retries_raw is not None:
        if isinstance(retries_raw, bool) or not isinstance(retries_raw, int) or retries_raw < 0:
            raise BudgetConfigError(
                f"[{section}].max_alloc_retries must be a non-negative integer, got {retries_raw!r}"
            )
        max_alloc_retries = retries_raw

    forbid_raw = raw.get("forbid_cpu_fallback", False)
    if not isinstance(forbid_raw, bool):
        raise BudgetConfigError(
            f"[{section}].forbid_cpu_fallback must be a boolean, got {forbid_raw!r}"
        )

    return BudgetRule(
        vram_limit_mb=vram_limit_mb,
        max_leak_mb=max_leak_mb,
        frag_max=frag_max,
        frag_min_reserved_mb=frag_min_reserved_mb,
        max_alloc_retries=max_alloc_retries,
        forbid_cpu_fallback=forbid_raw,
    )


def load_budget_config(path: Path | None = None) -> BudgetConfig:
    """Load and validate gpu-budget.toml if present, returning defaults if absent."""
    target = path or Path("gpu-budget.toml")
    if not target.exists():
        return BudgetConfig(source_path=None)

    try:
        data = tomllib.loads(target.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise BudgetConfigError(f"Invalid TOML in {target}: {exc}") from exc

    allowed_top = {"global", "test"}
    unknown_top = set(data.keys()) - allowed_top
    if unknown_top:
        raise BudgetConfigError(
            f"Unknown top-level section(s) in {target}: {', '.join(sorted(unknown_top))}"
        )

    global_raw = data.get("global", {})
    if not isinstance(global_raw, dict):
        raise BudgetConfigError("[global] must be a TOML table")
    global_rule = _parse_rule("global", global_raw)

    tests_map: dict[str, BudgetRule] = {}
    tests_raw = data.get("test", {})
    if not isinstance(tests_raw, dict):
        raise BudgetConfigError("[test] must be a table of test overrides")
    for test_name, raw_rule in tests_raw.items():
        if not isinstance(raw_rule, dict):
            raise BudgetConfigError(f"[test.{test_name}] must be a TOML table")
        tests_map[test_name] = _parse_rule(f"test.{test_name}", raw_rule)

    return BudgetConfig(global_rule=global_rule, tests=tests_map, source_path=target)
