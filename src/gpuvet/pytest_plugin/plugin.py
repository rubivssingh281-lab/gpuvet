"""Auto-registered pytest11 plugin reading gpu-budget.toml and gpuvet markers."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

from gpuvet.budget import BudgetConfig, load_budget_config
from gpuvet.models import BudgetRule
from gpuvet.pytest_plugin.guards import GPURuntimeGuard, RealTorchAdapter

_BUDGET_KEY = "_gpuvet_budget_config"


def pytest_addoption(parser: Any) -> None:
    group = parser.getgroup("gpuvet")
    group.addoption(
        "--gpu-budget",
        action="store",
        default="gpu-budget.toml",
        help="Path to gpu-budget.toml declarative VRAM budget file.",
    )
    group.addoption(
        "--gpuvet-disable",
        action="store_true",
        default=False,
        help="Disable gpuvet runtime guards for this pytest session.",
    )


def pytest_configure(config: Any) -> None:
    config.addinivalue_line(
        "markers",
        "vram_budget(max_mb=..., max_gb=..., max_leak_mb=..., frag_max=..., "
        "forbid_cpu_fallback=...): enforce live GPU memory and fallback contracts.",
    )
    config.addinivalue_line(
        "markers",
        "vram_frag(max_ratio=0.3, min_reserved_mb=64, max_alloc_retries=0): "
        "fail test if PyTorch CUDA allocator fragmentation exceeds threshold.",
    )
    config.addinivalue_line(
        "markers",
        "forbid_cpu_fallback: fail test if heavy PyTorch compute ops execute on CPU.",
    )
    budget_path = Path(config.getoption("--gpu-budget"))
    setattr(config, _BUDGET_KEY, load_budget_config(budget_path))


def _resolve_rule_for_item(item: Any, budget: BudgetConfig) -> BudgetRule | None:
    rule = budget.rule_for_test(item.name)
    has_marker = False

    if m := item.get_closest_marker("vram_budget"):
        has_marker = True
        kw = m.kwargs
        if "max_gb" in kw:
            rule = replace(rule, vram_limit_mb=float(kw["max_gb"]) * 1024.0)
        if "max_mb" in kw:
            rule = replace(rule, vram_limit_mb=float(kw["max_mb"]))
        if "max_leak_mb" in kw:
            rule = replace(rule, max_leak_mb=float(kw["max_leak_mb"]))
        if "frag_max" in kw:
            rule = replace(rule, frag_max=float(kw["frag_max"]))
        if "forbid_cpu_fallback" in kw:
            rule = replace(rule, forbid_cpu_fallback=bool(kw["forbid_cpu_fallback"]))

    if m := item.get_closest_marker("vram_frag"):
        has_marker = True
        kw = m.kwargs
        rule = replace(
            rule,
            frag_max=float(kw.get("max_ratio", 0.3)),
            frag_min_reserved_mb=float(kw.get("min_reserved_mb", 64.0)),
            max_alloc_retries=int(kw.get("max_alloc_retries", 0)),
        )

    if item.get_closest_marker("forbid_cpu_fallback"):
        has_marker = True
        rule = replace(rule, forbid_cpu_fallback=True)

    has_budget_rule = any(
        (
            rule.vram_limit_mb is not None,
            rule.max_leak_mb is not None,
            rule.frag_max is not None,
            rule.max_alloc_retries is not None,
            rule.forbid_cpu_fallback,
        )
    )
    return rule if (has_marker or has_budget_rule) else None


def pytest_runtest_call(item: Any) -> Any:
    """Wrap guarded tests with GPURuntimeGuard when PyTorch is installed."""
    if item.config.getoption("--gpuvet-disable"):
        return None
    budget: BudgetConfig = getattr(item.config, _BUDGET_KEY, BudgetConfig())
    rule = _resolve_rule_for_item(item, budget)
    if rule is None:
        return None

    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        return None

    adapter = RealTorchAdapter(torch)
    with GPURuntimeGuard(rule=rule, adapter=adapter, torch_module=torch):
        item.runtest()
    return True
