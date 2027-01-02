# gpuvet

[![CI](https://github.com/rubivssingh281-lab/gpuvet/actions/workflows/ci.yml/badge.svg)](https://github.com/rubivssingh281-lab/gpuvet/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Zero Dependencies](https://img.shields.io/badge/dependencies-0%20runtime-brightgreen.svg)](pyproject.toml)
[![Release](https://img.shields.io/github/v/release/rubivssingh281-lab/gpuvet?color=orange)](https://github.com/rubivssingh281-lab/gpuvet/releases)

**Local GPU environment doctor, snapshot/diff debugger, transactional self-healer, FLOPS/Watt micro-benchmark, and `pytest` runtime guard** — zero third-party core dependencies, built for NVIDIA CUDA, AMD ROCm 6/7, and Apple MPS.

## Why `gpuvet`?

| Pain Point | Manual Debugging | With `gpuvet` |
|---|---|---|
| `WinError 126` / `libcudart.so` crash | Trial-and-error `pip reinstall` | Static PE/`ldd` binary walker pinpoints missing or shadowed DLLs without importing `torch` |
| Blackwell `sm_120` / CUDA ABI skew | Cryptic runtime kernel failures | Offline rules (`GPUVET001`–`GPUVET025`) catch `torch`, `xformers`, `flash-attn`, `triton`, and ORT/TRT mismatches |
| OOM during QLoRA or long-context LLM | Guessing batch size & context | `gpuvet finetune-plan`, `kv-cache`, and `batch-plan` compute exact VRAM headroom offline |
| Flaky GPU CI tests & VRAM leaks | Silent CPU fallback or OOM in CI | `pytest` plugin (`gpu-budget.toml`) + SARIF 2.1.0, JUnit XML, and Prometheus `/metrics` |

## What `gpuvet` Solves

- **Desktop Utility Interface (`gpuvet ui`):** Zero-dependency, Glary Utilities-style local web app (`127.0.0.1:8765`) with manual checkboxes for 1-Click Maintenance, dry-run/heal/rollback, Snapshot & Diff, FLOPS/Watt bench, Hardware Monitors, and Fingerprint/Badge export.
- **Native DLL & `.so` Dependency Walker (`gpuvet doctor`):** Parses Windows PE import tables (`cudart`, `cublas`, `cudnn`, MSVC runtime) and Linux `ldd` trees without importing a broken `torch`, pinpointing `WinError 126/127`, `PATH` shadowing, Blackwell `sm_120` `cu128` requirements, mixed `cu12x` wheels, and offline NVIDIA driver EOL windows.
- **External Venv Support (`--python`):** Inspect `C:\ai-env` or any target venv from `uvx`/`uv run` without duplicating PyTorch.
- **Known-Good Snapshot & Diff (`gpuvet snapshot save|diff`):** Save a working GPU/env state; when something breaks next week, diff in one command to see the exact driver, cuDNN, or wheel that drifted.
- **Transactional & Runtime Self-Heal (`gpuvet heal` / `run` / `@gpuvet.self_heal`):** Snapshots packages, runs target-env `uv pip`/`pip` fixes with a persistent `.gpuvet/heal_history.jsonl` audit log, verifies with a live `2×2` GPU matmul, auto-rolls back on failure, and offers a 3-tier Python OOM recovery decorator (`@gpuvet.self_heal`).
- **GPU Process Guard & Cache Planner (`gpuvet processes`):** Identifies suspected zombie Python GPU workers holding idle VRAM, protects OS/desktop apps, scans PyTorch/Triton/HF cache size, and supports safe manual PID termination.
- **Isolated PATH Sanitizer (`gpuvet sanitize`):** Eliminates `GPUVET007` DLL shadowing by generating per-project PowerShell/CMD/Bash launcher scripts with clean `PATH`/`LD_LIBRARY_PATH`.
- **VRAM & Model-Fit Planner (`gpuvet estimate`):** Offline calculator for LLM/diffusion weights, KV cache, LoRA/QLoRA training memory, and max safe batch size.
- **CI Exporters & Regression Tracking (`--sarif`, `--junit`, `bench --history`):** Native SARIF 2.1.0 (GitHub Code Scanning), JUnit XML, and persistent JSONL benchmark regression detection.
- **Deterministic Lockfiles & Precision Auditor (`gpuvet lock`, `gpuvet precision`, `gpuvet bundle`):** Pin GPU ABI/wheels in `gpuvet.lock.json`, audit native BF16/FP8/FP4/TF32 & determinism flags, diagnose WSL2/Docker GPU passthrough (`GPUVET012`/`GPUVET013`), and export redacted ZIP support bundles.
- **Shareable Fingerprint & CI Badge (`gpuvet fingerprint`):** Export JSON/Markdown/HTML cards for GitHub issues or emit a shields.io `gpu-health` badge JSON (`--badge-out`).
- **FLOPS/Watt Efficiency Score (`gpuvet bench`):** Fast FP16/BF16 GEMM micro-benchmark comparing achieved TFLOPS against rated spec and live wattage.
- **GPU Monitor (`gpuvet monitor`):** Multi-GPU consistency & DDP non-determinism checks, live-slope ($dT/dt$) thermal headroom prediction, and per-PID VRAM contention analysis.
- **Pytest Runtime Guard (`gpu-budget.toml`):** Enforces live peak VRAM limits, memory leak checks, caching-allocator **VRAM fragmentation** (`reserved_bytes` vs `allocated_bytes` + `num_alloc_retries` above a 64 MB floor), and `forbid_cpu_fallback` via `TorchDispatchMode`.

## Quickstart

```bash
uv pip install -e ".[dev]"

# Launch the Glary Utilities-style local desktop interface
gpuvet ui --python C:\ai-env

# Diagnose active or external Python environment
gpuvet doctor
gpuvet doctor --python C:\ai-env

# Generate shareable fingerprint or shields.io CI badge
gpuvet fingerprint --format md
gpuvet fingerprint --badge-out badges/gpu-health.json

# Snapshot a known-good state and diff later
gpuvet snapshot save known-good
gpuvet snapshot diff known-good

# Transactionally self-heal broken wheels, view audit log, or wrap a command
gpuvet heal --python C:\ai-env
gpuvet heal --history
gpuvet run --python C:\ai-env --auto-heal -- pytest -q

# Inspect zombie GPU workers & reclaimable AI caches (dry-run kill preview by default)
gpuvet processes --caches
gpuvet processes --kill 4210

# Generate an isolated launcher wrapper to bypass shadowed CUDA DLLs
gpuvet sanitize --python C:\ai-env --emit-script gpuvet-launch.ps1

# Check if a model fits in your GPU VRAM before downloading/running
gpuvet estimate --model llama-3.1-8b --quant int4 --vram-gb 8

# Export SARIF 2.1.0 / JUnit XML for CI and track benchmark regressions
gpuvet doctor --sarif gpuvet.sarif --junit gpuvet.xml
gpuvet bench --profile both --save-history && gpuvet bench --history

# Pin & verify deterministic GPU lockfile, audit hardware precision, or export a redacted issue bundle
gpuvet lock save --python C:\ai-env && gpuvet lock verify --python C:\ai-env
gpuvet precision --sm 12.0 --strict-determinism
gpuvet bundle --python C:\ai-env -o gpuvet-bundle.zip

# Run quick FLOPS/Watt or full Heavy AI/ML & Heavy Gaming hardware suites
gpuvet bench --dtype fp16
gpuvet bench --profile ai --python C:\ai-env\Scripts\python.exe
gpuvet bench --profile gaming --python C:\ai-env\Scripts\python.exe
gpuvet bench --profile both --python C:\ai-env\Scripts\python.exe

# Monitor multi-GPU consistency, thermal slope, or VRAM contention
gpuvet monitor multi-gpu
gpuvet monitor thermal --duration 10
gpuvet monitor contention
```

## Declarative Budgets (`gpu-budget.toml`) & Pytest Markers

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

```python
import pytest

@pytest.mark.vram_budget(max_gb=4.0, max_leak_mb=8.0, forbid_cpu_fallback=True)
@pytest.mark.vram_frag(max_ratio=0.30, min_reserved_mb=64)
def test_model_step():
    ...
```

## Pre-Commit Hook (CPU-Safe by Default)

```yaml
repos:
  - repo: https://github.com/rubivssingh281-lab/gpuvet
    rev: v1.5.0
    hooks:
      - id: gpuvet-env-check
```

### v1.2.0 Commands (Hardware Health, Unified Config & Baselines)

```powershell
# Inspect PCIe link gen/width, BAR1 (Resizable BAR), and ECC counters
uv run gpuvet hardware

# Scaffold a .gpuvet.toml (or print a [tool.gpuvet] block for pyproject.toml)
uv run gpuvet init
uv run gpuvet init --pyproject

# Save acknowledged warnings and gate CI only on new regressions
uv run gpuvet baseline save --python C:\ai-env\Scripts\python.exe
uv run gpuvet baseline compare --python C:\ai-env\Scripts\python.exe
uv run gpuvet doctor --baseline .gpuvet/baseline.json --ignore GPUVET016
```

### v1.3.0 Commands (KV-Cache Planning, ONNX/TensorRT Checks & Prometheus Metrics)

```powershell
# Estimate LLM KV-cache VRAM growth and max safe context length on an 8 GB GPU
uv run gpuvet kv-cache --layers 32 --kv-heads 8 --head-dim 128 --context 8192 --dtype fp16 --vram-gb 8 --weights-gb 4.5

# Emit Prometheus textfile metrics to stdout or a node_exporter textfile collector
uv run gpuvet metrics --python C:\ai-env\Scripts\python.exe
uv run gpuvet metrics --out C:\metrics\gpuvet.prom

# Inspect newly registered ONNX Runtime & TensorRT rules offline
uv run gpuvet explain GPUVET020
uv run gpuvet explain GPUVET021
```

### v1.4.0 Commands (Fine-Tuning Memory Planner & Kernel ABI Checks)

```powershell
# Plan QLoRA vs Full FT VRAM breakdown on an 8 GB GPU before launching training
uv run gpuvet finetune-plan --params-b 7 --method qlora --optimizer adamw8bit --vram-gb 8

# Inspect compiled GPU kernel ABI rules offline (flash-attn, triton, xformers, bitsandbytes)
uv run gpuvet explain GPUVET022
uv run gpuvet explain GPUVET023
```


### v1.5.0 Commands (GGUF Layer Offload, JSON Schemas, JAX/CuPy & Fish Completions)

```powershell
# Calculate exact llama.cpp -ngl GPU offload layers for a 14B Q4_K_M model on 8 GB VRAM
uv run gpuvet gguf-offload --params-b 14 --layers 40 --quant Q4_K_M --vram-gb 8 --context 4096

# Emit Draft 2020-12 JSON Schemas for VS Code / JetBrains IDE validation
uv run gpuvet schema config -o .gpuvet/gpuvet-config.schema.json
uv run gpuvet schema lockfile -o .gpuvet/gpuvet-lockfile.schema.json

# Inspect JAX & CuPy CUDA ABI rules offline
uv run gpuvet explain GPUVET024
uv run gpuvet explain GPUVET025
```

See [docs/SHOWCASE.md](docs/SHOWCASE.md) for more copy-paste recipes, and use GitHub's **Cite this repository** button (`CITATION.cff`) for academic or benchmark citations.

## Contributing & Good First Issues

We welcome PRs from ML engineers, systems developers, and first-time open-source contributors!

```bash
git clone https://github.com/rubivssingh281-lab/gpuvet.git
cd gpuvet
uv pip install -e ".[dev]"
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

- Browse starter tasks in [ROADMAP.md](ROADMAP.md) (new GPU specs, `fish` completions, LLM presets, backend probes).
- Read [CONTRIBUTING.md](CONTRIBUTING.md), [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), and [SECURITY.md](SECURITY.md).
- Star the repo if `gpuvet` saved you from a CUDA debugging rabbit hole!
