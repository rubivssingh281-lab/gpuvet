"""CPU-safe pre-commit hook checks for gpu-budget.toml and GPU environment drift."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from gpuvet.backends.base import CommandRunner
from gpuvet.budget import BudgetConfigError, load_budget_config
from gpuvet.fingerprint import collect_fingerprint
from gpuvet.snapshot import DEFAULT_SNAPSHOT_DIR, diff_fingerprints, load_snapshot


@dataclass(slots=True)
class PrecommitReport:
    ok: bool
    messages: list[str] = field(default_factory=list)


def run_precommit_checks(
    *,
    budget_path: Path | None = None,
    snapshot_name: str | None = None,
    snapshot_dir: Path = DEFAULT_SNAPSHOT_DIR,
    require_gpu: bool = False,
    runner: CommandRunner | None = None,
) -> PrecommitReport:
    """Validate gpu-budget.toml and optionally diff against a saved snapshot (CPU-safe)."""
    messages: list[str] = []
    target_budget = budget_path or Path("gpu-budget.toml")

    # 1. Always validate gpu-budget.toml if present
    if target_budget.is_file():
        try:
            load_budget_config(target_budget)
            messages.append(f"[PASS] {target_budget} schema is valid.")
        except BudgetConfigError as exc:
            messages.append(f"[FAIL] {exc}")
            return PrecommitReport(ok=False, messages=messages)

    # 2. Live GPU check: skip gracefully on CPU-only machines unless --require-gpu
    fp = collect_fingerprint(runner=runner, budget_path=target_budget)
    if fp.backend == "cpu":
        if require_gpu:
            messages.append("[FAIL] --require-gpu set, but no GPU backend was detected.")
            return PrecommitReport(ok=False, messages=messages)
        messages.append("[SKIP] No GPU detected on this machine; skipped live GPU checks.")
        return PrecommitReport(ok=True, messages=messages)

    # 3. Fail on hard doctor errors
    errors = [f for f in fp.findings if f.severity == "error"]
    if errors:
        for err in errors:
            messages.append(f"[FAIL] {err.code}: {err.title}")
        return PrecommitReport(ok=False, messages=messages)

    # 4. Optional snapshot drift check
    if snapshot_name:
        try:
            baseline = load_snapshot(snapshot_name, snapshot_dir=snapshot_dir)
        except FileNotFoundError:
            messages.append(f"[SKIP] Snapshot '{snapshot_name}' not found; skipping drift check.")
            return PrecommitReport(ok=True, messages=messages)
        diff = diff_fingerprints(baseline, fp, snapshot_name=snapshot_name)
        if diff.has_changes:
            messages.append(f"[FAIL] {diff.format_text()}")
            return PrecommitReport(ok=False, messages=messages)
        messages.append(f"[PASS] Matches snapshot '{snapshot_name}'.")

    messages.append("[PASS] GPU environment pre-commit checks passed.")
    return PrecommitReport(ok=True, messages=messages)
