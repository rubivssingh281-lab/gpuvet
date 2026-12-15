# gpuvet

**Local GPU environment doctor, snapshot/diff debugger, transactional self-healer, and `pytest` runtime guard** — zero third-party core dependencies, built for NVIDIA CUDA, AMD ROCm, and Apple MPS.

## Why `gpuvet`?

- **Walks native Windows DLLs & Linux `.so` files** (`cudart`, `cublas`, `cudnn`, MSVC runtime) without crashing on a broken `import torch` — pinpoints `WinError 126/127` and `PATH` shadowing.
- **Snapshot + Diff ("what broke?"):** Save a known-good GPU environment and diff against it the next time a `uv sync` or driver update breaks CUDA.
- **Transactional Self-Heal:** `gpuvet heal` snapshots your venv, runs the exact `uv pip` fix, verifies with a live `2×2` GPU matmul, and **auto-rolls back** if the GPU still fails.
- **Runtime `pytest` Guard (`gpu-budget.toml`):** Enforces peak VRAM budgets, memory leak limits, caching-allocator **VRAM fragmentation** (`reserved_bytes` vs `allocated_bytes` + `num_alloc_retries`), and `forbid_cpu_fallback` via `TorchDispatchMode`.

## Quickstart

```bash
# Install with uv (or pip)
uv pip install -e ".[dev]"

# 1. Diagnose driver, PyTorch/CUDA wheels, and Windows DLL / Linux .so dependencies
gpuvet doctor

# 2. Generate a paste-ready Markdown/JSON/HTML fingerprint for GitHub issues
gpuvet fingerprint --format md

# 3. Save a known-good environment snapshot and diff later
gpuvet snapshot save known-good
gpuvet snapshot diff known-good

# 4. Transactionally self-heal broken wheels (with live GPU verify + auto-rollback)
gpuvet heal
```

## Declarative VRAM & Fragmentation Budgets (`gpu-budget.toml`)

```toml
[global]
vram_limit_mb = 8192
max_leak_mb = 16
frag_max = 0.35
frag_min_reserved_mb = 64
max_alloc_retries = 0

[test.test_forward_pass]
vram_limit_mb = 4096
frag_max = 0.25
forbid_cpu_fallback = true
```

Or use markers directly in `pytest`:

```python
import pytest

@pytest.mark.vram_budget(max_gb=4.0, max_leak_mb=8.0, forbid_cpu_fallback=True)
@pytest.mark.vram_frag(max_ratio=0.30, min_reserved_mb=64)
def test_model_step():
    ...
```

## Pre-Commit Hook (CPU-Laptop Safe)

Add to `.pre-commit-config.yaml`:

```yaml
repos:
  - repo: https://github.com/rubivssingh281-lab/gpuvet
    rev: v0.1.0
    hooks:
      - id: gpuvet-env-check
```

## Roadmap

- **v0.1 (Current):** Doctor CLI (Windows PE/DLL + Linux `.so` + wheel matrix), transactional `heal`/`rollback`, `fingerprint` (MD/JSON/HTML), `snapshot save|diff`, `pytest` plugin + `gpu-budget.toml` (VRAM budget, leak, fragmentation, `forbid_cpu_fallback`), `.pre-commit-hooks.yaml`.
- **v0.2:** CI `gpu-health: ✓` badge workflow, deep ROCm 7 Windows/Linux HIP diagnostics, bundled `driver_eol.json` local check, and `gpuvet bench` (FLOPS/Watt efficiency score).
- **v0.3:** `gpuvet monitor` (multi-GPU compute-capability/P2P consistency, live-slope thermal headroom predictor, multi-process VRAM contention).
