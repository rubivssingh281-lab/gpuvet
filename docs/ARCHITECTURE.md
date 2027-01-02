# `gpuvet` Architecture

`gpuvet` is designed as a **zero-dependency, local-first GPU reliability toolkit** organized into six decoupled layers:

## 1. Hardware & Backend Probes (`gpuvet.backends`)
- `cuda.py`: Queries `nvidia-smi` (device topology, VRAM, power, clocks, temperature, max CUDA version) and optional `nvcc --version`.
- `rocm.py`: Parses `rocm-smi --json` and `hipconfig --version` for AMD ROCm 6/7 GPUs.
- `mps.py`: Detects Apple Silicon unified memory Metal devices.
- `xpu.py`: Probes Intel Arc / Data Center GPU Max devices via `xpu-smi discovery -j` (with `sycl-ls` fallback).
- All probes use a single `CommandRunner` protocol (`(list[str]) -> tuple[int, str, str]`) so every backend is 100% unit-testable without physical GPUs.

## 2. Diagnostic Engine (`gpuvet.doctor`, `gpuvet.fingerprint`, `gpuvet.exporters`)
- **Native Binary Walker (`dll_walker.py`):** Parses Windows PE import tables and Linux `ldd` outputs *without* importing a broken `torch`, detecting missing MSVC/CUDA/cuDNN DLLs (`GPUVET006`) and `PATH` shadowing (`GPUVET007`).
- **Rule Matrix (`rules.py`, `driver_eol.py`, `container_env.py`, `ep_check.py`):** Evaluates wheel/CUDA compatibility (`GPUVET001`–`GPUVET005`, Blackwell `sm_120` `cu128` `GPUVET008`), offline NVIDIA driver EOL (`GPUVET009`), ROCm mismatches (`GPUVET011`), WSL2/Docker GPU passthrough (`GPUVET012`–`GPUVET013`), PCIe/ReBAR/ECC hardware health (`hardware_health.py`, `GPUVET014`–`GPUVET016`), ML ecosystem ABI compatibility (`ml_compat.py`, `GPUVET017`–`GPUVET019`), ONNX Runtime & TensorRT execution provider compatibility (`ep_check.py`, `GPUVET020`–`GPUVET021`), compiled GPU kernel ABI checks (`kernel_abi.py`, `GPUVET022`–`GPUVET023`), JAX/CuPy CUDA ABI checks (`alt_frameworks.py`, `GPUVET024`–`GPUVET025`), offline rule catalog (`catalog.py`), and install recommender (`installer.py`).
- **Cross-Venv Discovery (`env_scanner.py`):** Maps local virtual environments statically to detect wheel drift and duplicate CUDA wheel disk usage.
- **Config, Baseline Gating & Drift Diff (`gpuvet.config`, `doctor/baseline.py`, `diff_report.py`):** Loads `[tool.gpuvet]` / `.gpuvet.toml` via stdlib `tomllib`, filters acknowledged warnings via SHA-256 fingerprinted baselines, and produces human-readable Markdown environment drift summaries across fingerprints.
- **Exporters (`exporters.py`, `support_bundle.py`, `badge.py`, `metrics_export.py`):** Emits Markdown, JSON, HTML, shields.io badges, SARIF 2.1.0, JUnit XML, redacted ZIP support bundles, and Prometheus text exposition metrics.

## 3. Transactional & Runtime Self-Healing (`gpuvet.doctor.healer`, `gpuvet.runtime_heal`, `gpuvet.env_sanitizer`)
- **Environment Healer:** Snapshots pre-heal packages (`pip freeze`), targets the exact `--python` environment, verifies fixes with an isolated `2x2` live GPU matmul smoke test, auto-rolls back on failure, and appends to `.gpuvet/heal_history.jsonl`.
- **Runtime OOM Ladder (`@gpuvet.self_heal`):** Recovers PyTorch/ROCm OOM errors across 3 tiers (cache clear + `expandable_segments:True` → safe model/diffusers memory knobs → batch-size halving + `grad_accum_steps` doubling).
- **PATH Sanitizer (`env_sanitizer.py`):** Emits isolated `.ps1`/`.bat`/`.sh` wrappers to bypass shadowed system CUDA DLLs without mutating global OS `PATH`.

## 4. Reproducibility & Runtime Guards (`gpuvet.lockfile`, `gpuvet.snapshot`, `gpuvet.precision_audit`, `gpuvet.pytest_plugin`)
- Deterministic `gpuvet.lock.json` pinning with SHA-256 integrity hashing.
- Snapshot save/diff debugging across driver, cuDNN, and wheel changes.
- Precision & determinism auditor (`FP64`/`TF32`/`BF16`/`FP8`/`FP4`/FlashAttention-2/3).
- Declarative `pytest` plugin (`gpu-budget.toml`) enforcing peak VRAM, leaks, caching-allocator fragmentation (`>= 64 MB` floor), and `TorchDispatchMode` `forbid_cpu_fallback`.

## 5. Benchmarking, Planning & Process Guard (`gpuvet.bench`, `gpuvet.bench_suite`, `gpuvet.bench_history`, `gpuvet.vram_estimator`, `gpuvet.kv_cache`, `gpuvet.process_guard`)
- Concurrent wattage-sampled FLOPS/W benchmarks plus Heavy AI/ML & Heavy Gaming hardware suites with JSONL regression detection.
- Offline VRAM & model-fit calculator (`vram_estimator.py`) LLM KV-cache memory growth / max safe context-length calculator (`kv_cache.py`), LoRA/QLoRA fine-tuning memory planner (`finetune_planner.py`), and GGUF / `llama.cpp` GPU layer-offload calculator (`gguf_offload.py`).
- Zombie GPU worker detector, AI cache footprint scanner, and safe manual PID termination.
- Power/TGP throttling advisor (`power_advisor.py`), multi-GPU NCCL/DDP readiness auditor (`distributed_audit.py`), CI/CD workflow/Dockerfile generator (`ci_templates.py`), read-only AI cache auditor (`cache_audit.py`), batch planner (`batch_planner.py`), and CSV/Markdown table exporters (`report_export.py`).

## 6. Interfaces (`gpuvet.cli`, `gpuvet.ui`)
- Standard-library `argparse` CLI (`gpuvet ...`) with native `bash`/`zsh`/`powershell`/`fish` completions (`completions.py`), JSON Schema exporter (`schemas.py`),, composite `0–100` health scoring (`health_score.py`), and Prometheus metrics export (`gpuvet metrics`).
- Localhost-only, zero-dependency `ThreadingHTTPServer` + single-page Glary Utilities-style web interface (`gpuvet ui`) exposing `/api/*` JSON routes and a standard Prometheus `GET /metrics` endpoint.
