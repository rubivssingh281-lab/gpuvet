"""Unified project configuration loader for [tool.gpuvet] in pyproject.toml / .gpuvet.toml."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_ALLOWED_KEYS = frozenset(
    {
        "default_python",
        "lockfile_path",
        "baseline_path",
        "ignore_rules",
        "check_nvcc",
        "max_regression_pct",
        "min_tflops_pct",
        "fail_on_warn",
        "redact_paths",
    }
)


class ConfigValidationError(ValueError):
    """Raised when a [tool.gpuvet] or .gpuvet.toml configuration file is invalid."""


@dataclass(slots=True)
class GPUVetConfig:
    source_path: str | None = None
    default_python: str | None = None
    lockfile_path: str = "gpuvet.lock.json"
    baseline_path: str = ".gpuvet/baseline.json"
    ignore_rules: list[str] = field(default_factory=list)
    check_nvcc: bool = False
    max_regression_pct: float = 10.0
    min_tflops_pct: float = 70.0
    fail_on_warn: bool = False
    redact_paths: bool = True


def _validate_and_build(raw: dict[str, Any], source_path: str) -> GPUVetConfig:
    unknown = sorted(set(raw.keys()) - _ALLOWED_KEYS)
    if unknown:
        raise ConfigValidationError(
            f"Unknown key(s) in {source_path}: {', '.join(unknown)}. "
            f"Allowed keys: {', '.join(sorted(_ALLOWED_KEYS))}."
        )

    ignore_raw = raw.get("ignore_rules", [])
    if not isinstance(ignore_raw, list) or not all(isinstance(x, str) for x in ignore_raw):
        raise ConfigValidationError(f"'ignore_rules' in {source_path} must be a list of strings.")

    max_reg = raw.get("max_regression_pct", 10.0)
    if not isinstance(max_reg, (int, float)) or isinstance(max_reg, bool) or max_reg <= 0:
        raise ConfigValidationError(
            f"'max_regression_pct' in {source_path} must be a positive number."
        )

    min_tf = raw.get("min_tflops_pct", 70.0)
    if not isinstance(min_tf, (int, float)) or isinstance(min_tf, bool) or not (0 < min_tf <= 100):
        raise ConfigValidationError(
            f"'min_tflops_pct' in {source_path} must be a number in (0, 100]."
        )

    default_py = raw.get("default_python")
    if default_py is not None and not isinstance(default_py, str):
        raise ConfigValidationError(f"'default_python' in {source_path} must be a string.")

    return GPUVetConfig(
        source_path=source_path,
        default_python=default_py,
        lockfile_path=str(raw.get("lockfile_path", "gpuvet.lock.json")),
        baseline_path=str(raw.get("baseline_path", ".gpuvet/baseline.json")),
        ignore_rules=[code.strip().upper() for code in ignore_raw if code.strip()],
        check_nvcc=bool(raw.get("check_nvcc", False)),
        max_regression_pct=float(max_reg),
        min_tflops_pct=float(min_tf),
        fail_on_warn=bool(raw.get("fail_on_warn", False)),
        redact_paths=bool(raw.get("redact_paths", True)),
    )


def load_config(start_dir: Path | None = None) -> GPUVetConfig:
    """Load [tool.gpuvet] from .gpuvet.toml or pyproject.toml in start_dir (or defaults)."""
    base = start_dir or Path.cwd()
    dot_cfg = base / ".gpuvet.toml"
    if dot_cfg.is_file():
        data = tomllib.loads(dot_cfg.read_text(encoding="utf-8"))
        section = data.get("gpuvet", data)
        if not isinstance(section, dict):
            raise ConfigValidationError(f"Expected a TOML table in {dot_cfg}.")
        return _validate_and_build(section, str(dot_cfg))

    pyproject = base / "pyproject.toml"
    if pyproject.is_file():
        data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        tool = data.get("tool", {})
        if isinstance(tool, dict) and isinstance(tool.get("gpuvet"), dict):
            return _validate_and_build(tool["gpuvet"], str(pyproject))

    return GPUVetConfig()


def render_starter_config(*, for_pyproject: bool = False) -> str:
    """Render a clean, commented starter TOML block for ``gpuvet init``."""
    header = "[tool.gpuvet]" if for_pyproject else "[gpuvet]"
    return (
        f"{header}\n"
        '# default_python = "C:\\\\ai-env\\\\Scripts\\\\python.exe"\n'
        'lockfile_path = "gpuvet.lock.json"\n'
        'baseline_path = ".gpuvet/baseline.json"\n'
        "ignore_rules = []\n"
        "check_nvcc = false\n"
        "max_regression_pct = 10.0\n"
        "min_tflops_pct = 70.0\n"
        "fail_on_warn = false\n"
        "redact_paths = true\n"
    )
