"""JSON Schema (Draft 2020-12) generators for .gpuvet.toml and gpuvet.lock.json."""

from __future__ import annotations

import json
from typing import Any

_SCHEMA_DRAFT = "https://json-schema.org/draft/2020-12/schema"


def build_config_schema() -> dict[str, Any]:
    """Return a JSON Schema describing `.gpuvet.toml` and `[tool.gpuvet]`."""
    return {
        "$schema": _SCHEMA_DRAFT,
        "$id": "https://github.com/rubivssingh281-lab/gpuvet/schemas/gpuvet-config.schema.json",
        "title": "gpuvet Configuration (.gpuvet.toml / [tool.gpuvet])",
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "default_python": {
                "type": ["string", "null"],
                "description": "Default target Python interpreter or venv path for external scans.",
            },
            "ignore_rules": {
                "type": "array",
                "items": {"type": "string", "pattern": "^GPUVET\\d{3}$"},
                "default": [],
                "description": "Diagnostic rule codes to suppress (e.g., GPUVET016).",
            },
            "check_nvcc": {
                "type": "boolean",
                "default": False,
                "description": "Warn when nvcc toolkit version differs from PyTorch CUDA version.",
            },
            "fail_on_warn": {
                "type": "boolean",
                "default": False,
                "description": "Exit non-zero in CI when warning-level findings are present.",
            },
            "baseline_path": {
                "type": ["string", "null"],
                "description": "Path to `.gpuvet/baseline.json` for regression-only CI gating.",
            },
            "regression_threshold_pct": {
                "type": "number",
                "minimum": 0.0,
                "maximum": 100.0,
                "default": 10.0,
                "description": "Percent drop threshold for benchmark regression detection.",
            },
        },
    }


def build_lockfile_schema() -> dict[str, Any]:
    """Return a JSON Schema describing deterministic `gpuvet.lock.json` manifests."""
    return {
        "$schema": _SCHEMA_DRAFT,
        "$id": "https://github.com/rubivssingh281-lab/gpuvet/schemas/gpuvet-lockfile.schema.json",
        "title": "gpuvet Deterministic GPU Lockfile (gpuvet.lock.json)",
        "type": "object",
        "required": ["schema_version", "backend", "sha256", "wheels"],
        "properties": {
            "schema_version": {"type": "string"},
            "generated_at_utc": {"type": "string"},
            "backend": {"type": "string", "enum": ["cuda", "rocm", "mps", "cpu"]},
            "driver_version": {"type": ["string", "null"]},
            "driver_max_cuda": {"type": ["string", "null"]},
            "compute_capabilities": {
                "type": "array",
                "items": {"type": "string"},
            },
            "wheels": {
                "type": "object",
                "additionalProperties": {"type": "string"},
                "description": "Pinned GPU package names mapped to exact versions.",
            },
            "sha256": {
                "type": "string",
                "pattern": "^[a-f0-9]{64}$",
                "description": "Canonical SHA-256 integrity digest of the lockfile payload.",
            },
        },
    }


def render_schema_json(kind: str) -> str:
    """Render either the `config` or `lockfile` JSON Schema as formatted JSON."""
    norm = kind.strip().lower()
    if norm == "config":
        return json.dumps(build_config_schema(), indent=2) + "\n"
    if norm == "lockfile":
        return json.dumps(build_lockfile_schema(), indent=2) + "\n"
    raise ValueError(f"Unsupported schema kind '{kind}'. Choose 'config' or 'lockfile'.")
