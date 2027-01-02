# Changelog

## v1.5.0 — 2027-01-02

- **GGUF / `llama.cpp` GPU Layer-Offload Calculator (`gpuvet gguf-offload`, `GET /api/gguf-offload`, `gpuvet.gguf_offload`):** Computes exact `-ngl` GPU vs CPU layer split, VRAM/RAM usage, and ready-to-run `llama-cli` hints for `Q2_K` through `F16` GGUF models.
- **JAX & CuPy CUDA ABI Checker (`gpuvet.doctor.alt_frameworks`, `GPUVET024`–`GPUVET025`):** Detects CPU-only `jax` on CUDA hosts, `jax-cuda12-plugin` on CUDA 11 drivers, conflicting `cupy-cuda11x`/`cupy-cuda12x` installs, and CUDA CuPy on non-CUDA hosts.
- **Intel XPU / Arc Hardware Probe (`gpuvet.backends.xpu`):** Mockable `probe_xpu` parsing `xpu-smi discovery -j` with a `sycl-ls` fallback.
- **JSON Schema Exporter & `fish` Completions (`gpuvet schema`, `gpuvet completion fish`, `gpuvet.schemas`):** Emits Draft 2020-12 JSON Schemas for `.gpuvet.toml` and `gpuvet.lock.json` plus native `fish` shell completions.
- **Academic & Contributor Discoverability:** Added `CITATION.cff` (GitHub "Cite this repository" widget) and `docs/SHOWCASE.md` copy-paste recipes.

## v1.4.0 — 2027-01-01

- **Compiled GPU Kernel ABI Checker (`gpuvet.doctor.kernel_abi`, `GPUVET022`–`GPUVET023`):** Pure-Python static checks for `flash-attn` on pre-Ampere (`< sm_80`) GPUs, upstream Linux `triton` on Windows (`GPUVET022`), CUDA-only kernels on non-CUDA hosts, and CUDA major-version ABI skew between `torch` and `xformers`/`flash-attn`/`bitsandbytes`/`vllm` (`GPUVET023`).
- **LoRA / QLoRA Fine-Tuning Memory Planner (`gpuvet finetune-plan`, `GET /api/finetune-plan`, `gpuvet.finetune_planner`):** Offline breakdown of base weights, trainable adapter params, gradients, optimizer states (`adamw`, `adamw8bit`, `sgd`), and activation memory with gradient checkpointing plus OOM remediation advice.
- **Open-Source Community & Contributor Kit:** Added GitHub YAML issue templates (`bug_report.yml`, `feature_request.yml`), PR verification template, `SECURITY.md`, `CODE_OF_CONDUCT.md`, and `ROADMAP.md` with curated Good First Issues.

## v1.3.0 — 2026-12-31

- **Environment Drift Diff Formatter (`gpuvet.diff_report`):** Compares two `Fingerprint` snapshots across driver version, CUDA/PyTorch wheels, GPU topology, health score delta, and newly introduced or resolved findings with GitHub-Flavored Markdown output.
- **LLM KV-Cache & Context-Length Planner (`gpuvet kv-cache`, `gpuvet.kv_cache`):** Computes per-token and total KV-cache VRAM growth for GQA/MQA transformer architectures (FP16/BF16/FP8/INT8/INT4) and reports the maximum safe context length inside a target VRAM budget.
- **ONNX Runtime & TensorRT Execution Provider Checker (`gpuvet.doctor.ep_check`, `GPUVET020`–`GPUVET021`):** Detects CPU-only `onnxruntime` installed alongside an NVIDIA GPU (`GPUVET020`) and `tensorrt` / `onnxruntime-gpu` CUDA major-version mismatches (`GPUVET021`), registered in the offline rule catalog and fingerprint evaluator.
- **Prometheus Metrics Exporter (`gpuvet metrics`, `GET /metrics`, `gpuvet.metrics_export`):** Exports GPU health score, diagnostic finding counts, VRAM usage, temperature, and power draw in standard Prometheus text exposition format (`text/plain; version=0.0.4`) for CLI textfile collectors and live scraping from `gpuvet ui`.

## v1.2.0 — 2026-12-30

- **AI/ML Cache Footprint Auditor (`gpuvet cache-audit`, `GET /api/caches`, `gpuvet.cache_audit`):** Read-only size and file-count audit for `HF_HOME`, `TORCH_HOME`, `TRITON_CACHE_DIR`, and `~/.nv/ComputeCache` with non-destructive cleanup hints.
- **Windows TDR & HAGS Display Advisor (`gpuvet.doctor.win_display`):** Pure-Python evaluator flagging short `TdrDelay` (`< 8s`) timeouts, `TdrLevel=0`, and HAGS scheduling trade-offs with safe registry command hints.
- **Batch-Size & Grad-Accum Planner (`gpuvet batch-plan`, `gpuvet.batch_planner`):** Computes the largest safe power-of-two `micro_batch_size` and matching `grad_accum_steps` fitting inside a GPU VRAM budget with safety headroom.
- **CSV & Markdown Table Exporters (`gpuvet export`, `gpuvet.report_export`):** Exports diagnostic findings as RFC-4180 CSV or GitHub-Flavored Markdown tables for PR comments and spreadsheets.

## v1.1.0 — 2026-12-29

- **GPU Power & Laptop TGP Advisor (`gpuvet power`, `GET /api/power`, `gpuvet.power_advisor`):** Queries live `nvidia-smi` wattage, active/max power limits, temperature, `hw_thermal_slowdown`, and `sw_power_cap` to catch Quiet/Battery mode TGP caps and thermal throttling.
- **Distributed Training Readiness Auditor (`gpuvet dist-audit`, `gpuvet.distributed_audit`):** Inspects `nvidia-smi topo -m` for NVLink vs PCIe links, detects Windows NCCL limitations, heterogeneous GPUs, and `CUDA_VISIBLE_DEVICES`/`NCCL_*` misconfigurations, and emits ready-to-run `torchrun` hints.
- **CI/CD Scaffolding (`gpuvet ci-template`, `gpuvet.ci_templates`):** Generates drop-in GitHub Actions GPU-health workflows (with SARIF upload, baseline gating, and lockfile verification) and CUDA Dockerfile `HEALTHCHECK` snippets.

## v1.0.0 — 2026-12-28

- **Stable 1.0 Release (`Development Status :: 5 - Production/Stable`):** Zero third-party core runtime dependencies, 107 unit tests, strict cross-platform `mypy` (`win32` + `linux`), and green CI across Windows/Ubuntu × Python 3.11/3.12.
- **Composite Health Score (`gpuvet score`, `GET /api/score`, `gpuvet.health_score`):** Deterministic `0–100` score and `A`–`F` grade with weighted severity deductions and prioritized `top_action`.
- **Shell Tab Completions (`gpuvet completion bash|zsh|powershell`, `gpuvet.completions`):** Native zero-dependency completion scripts for POSIX shells and Windows PowerShell.

## v0.9.0 — 2026-12-27

- **Offline Diagnostic Rule Catalog (`gpuvet explain`, `gpuvet.doctor.catalog`):** Centralizes `GPUVET000`–`GPUVET019` with severities, categories, summaries, affected platforms, and remediation steps for instant offline lookup.
- **Hardware-Aware PyTorch Install Recommender (`gpuvet install-cmd`, `gpuvet.doctor.installer`):** Recommends exact `pip` / `uv pip` install commands and wheel index URLs tailored to detected GPUs (including Blackwell `sm_120` → `cu128`, older CUDA, ROCm 6.2, MPS, and CPU).

## v0.8.0 — 2026-12-25

- **ML Ecosystem ABI Auditor (`gpuvet compat`, `GPUVET017`–`GPUVET019`, `/api/compat`):** Pure-Python checks for NumPy 2.x vs PyTorch `<2.3` ABI crashes, `torch`/`torchvision`/`torchaudio` CUDA tag skew, GPU-only packages paired with CPU-only wheels, and unofficial Windows `flash-attn` advisories.
- **Cross-Venv GPU Environment Scanner (`gpuvet envs`):** Discovers local venv/conda/uv environments without activating them, reports wheel drift, and estimates reclaimable disk space from duplicate multi-GB CUDA wheel installs.
- **VRAM & PCIe Bandwidth Evaluator (`gpuvet bandwidth`):** Compares measured GB/s against laptop/desktop-aware rated VRAM specs and theoretical PCIe Gen1–Gen6 lane ceilings with `healthy` / `suboptimal` / `throttled` verdicts.
- **Pytest Determinism Contract Auditor (`gpuvet.pytest_plugin.determinism`):** Validates `CUBLAS_WORKSPACE_CONFIG`, `PYTHONHASHSEED`, and `NVIDIA_TF32_OVERRIDE` env contracts and adds actionable VRAM leak message formatting.

## v0.7.0 — 2026-12-24

- **Hardware Link & Reliability Diagnostics (`gpuvet hardware`, `GPUVET014`–`GPUVET016`):** Parses `nvidia-smi -q -x` XML output to flag PCIe link width downgrades (`warn`), idle ASPM gen drops (`info`), uncorrected DRAM ECC errors (`error`), and disabled Resizable BAR (`BAR1 <= 256 MiB` on `>= 4 GiB` GPUs).
- **Unified Project Configuration (`gpuvet init`, `gpuvet.config`):** Loads and strictly validates `[tool.gpuvet]` in `pyproject.toml` or standalone `.gpuvet.toml` (defaults for `default_python`, `ignore_rules`, `check_nvcc`, regression thresholds, and `fail_on_warn`).
- **Diagnostic Baseline & Regression Filtering (`gpuvet baseline save|compare`, `doctor --baseline/--ignore`):** Persists SHA-256 fingerprinted known warnings in `.gpuvet/baseline.json` so CI only gates on newly introduced findings while reporting suppressed and resolved counts.
- **Public API & Architecture Docs:** Re-exported `GPUHardwareHealth`, `GPUVetConfig`, `BaselineComparison`, and helpers from `gpuvet`, and updated `docs/ARCHITECTURE.md` and `README.md`.

## v0.6.0 — 2026-12-23

- **Deterministic GPU Lockfile (`gpuvet lock save|verify`):** Emits and verifies canonical `gpuvet.lock.json` manifests with SHA-256 integrity hashing across backend, driver branch, compute capability, and core GPU wheels.
- **WSL2 & Docker Container Diagnostics (`GPUVET012`, `GPUVET013`):** Detects conflicting native Linux NVIDIA drivers inside WSL2, missing `/usr/lib/wsl/lib/libcuda.so.1`, and containers missing `/dev/nvidia*` despite `NVIDIA_VISIBLE_DEVICES`.
- **Hardware Precision & Determinism Auditor (`gpuvet precision`):** Maps CUDA `sm_70`–`sm_120`, ROCm GFX targets, and Apple MPS to native `FP64`/`TF32`/`BF16`/`FP16`/`FP8`/`FP4` and FlashAttention-2/3 support with strict determinism flags.
- **Redacted Diagnostic Support Bundle (`gpuvet bundle`):** Packages fingerprint, SARIF, JUnit, precision/process audits, and heal history into a single ZIP archive with automatic username and home-path redaction.
- **Open-Source Readiness:** Added `CONTRIBUTING.md`, `docs/ARCHITECTURE.md`, and `.github/workflows/release.yml` (PyPI Trusted Publishing).

## v0.5.0 — 2026-12-22

- **Isolated PATH / LD_LIBRARY_PATH Sanitizer (`gpuvet sanitize`):** Strips conflicting system CUDA/cuDNN entries, prepends the target venv's `torch/lib` and NVIDIA wheel libraries, sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, and generates isolated PowerShell (`.ps1`), CMD (`.bat`), or Bash (`.sh`) launcher wrappers without touching global OS PATH.
- **VRAM & Model-Fit Calculator (`gpuvet estimate`):** Offline VRAM estimator for LLMs (Llama 3.1, Qwen 2.5, Mistral, DeepSeek-R1, Gemma 2) and diffusion models (SDXL, FLUX.1-dev) across `fp32`/`fp16`/`bf16`/`fp8`/`int8`/`int4` and `inference`/`qlora`/`lora`/`full-ft`, computing KV cache, headroom, max safe batch size, and OOM remediation tips.
- **Enterprise CI Exporters (`gpuvet doctor --sarif` / `--junit`):** Emits valid SARIF 2.1.0 JSON for GitHub Code Scanning and JUnit XML for CI dashboards.
- **Benchmark History & Regression Detector (`gpuvet bench --save-history` / `--history`):** Persists benchmark runs in `.gpuvet/bench_history.jsonl` and automatically flags TFLOPS, 1% low FPS, and thermal regressions.
- **Desktop UI & CI Hardening:** Added `/api/sanitize`, `/api/estimate`, and `/api/bench/history` plus cross-platform `mypy` checks in GitHub Actions CI.

## v0.4.0 — 2026-12-21

- **Runtime OOM Self-Healing (`@gpuvet.self_heal`):** 3-tier PyTorch/ROCm OOM recovery ladder (cache clear + `expandable_segments:True` → safe model/diffusers knobs like gradient checkpointing & VAE tiling → batch-size halving with proportional `grad_accum_steps` doubling).
- **Pre-Flight Wrapper & Audit Log (`gpuvet run`, `gpuvet heal --history`):** Target-env `--python` pip/uv resolution, persistent JSONL self-heal audit trail (`.gpuvet/heal_history.jsonl`), and `gpuvet run --auto-heal -- <cmd>` pre-flight execution.
- **GPU Process Guard & Cache Planner (`gpuvet processes`):** Detects suspected zombie Python/AI VRAM workers while GPU utilization is idle, protects OS display and desktop apps, scans PyTorch/Triton/CUDA/HuggingFace cache footprints, and provides safe manual dry-run/confirmed PID termination.
- **Desktop UI Self-Heal Controls:** Added `/api/heal/history`, `/api/processes`, and `/api/processes/kill` plus manual controls in the 1-Click Maintenance tab.

## v0.3.0 — 2026-12-19

- **Desktop Utility Interface (`gpuvet ui`):** Zero-dependency local HTTP server (`127.0.0.1:8765`) and Glary Utilities-inspired single-page interface with 5 tabs (`Overview`, `1-Click Maintenance` with manual module checkboxes, `Snapshots & Diff`, `Bench & Monitor`, and `Fingerprint & Badge`).
- **Concurrent Bench Wattage (`gpuvet bench --seconds`):** Samples `nvidia-smi` power concurrently during a sustained GEMM window so fast GPUs (e.g., RTX 5070/4090) report true loaded wattage and TFLOPS/W.
- **Refined Windows DLL Checks:** Ignores normal Windows MSVC runtime copies in `GPUVET007` shadowing warnings (while keeping missing-DLL detection in `GPUVET006`) and infers bundled cuDNN major versions (`9.x (bundled)`) directly from `cudnn64_*.dll`.

## v0.2.0 — 2026-12-17

- **Driver EOL Local Check (`GPUVET009`):** Bundled `data/driver_eol.json` checking installed NVIDIA driver branches offline against security/EOL windows.
- **FLOPS/Watt Benchmark (`gpuvet bench`):** Fast FP16/BF16 GEMM micro-benchmark with curated `data/gpu_specs.json` rated TFLOPS and live wattage efficiency scoring.
- **ROCm 6/7 Backend Expansion (`GPUVET011`):** Full `rocm-smi` VRAM/temp/power/GFX-arch telemetry, `hipconfig --version` probing, and wrong-vendor wheel checks.
- **GPU Monitor (`gpuvet monitor`):** Multi-GPU consistency & DDP non-determinism checks (`GPUVET010`), live-slope thermal headroom predictor, and per-PID VRAM contention analysis.
- **CI Badge (`--badge-out`):** Shields.io `gpu-health` endpoint JSON generator and `.github/workflows/gpu-health-badge.yml` workflow.

## v0.1.0 — 2026-12-16

- Initial release: `gpuvet doctor` (Windows PE/DLL & Linux `.so` walker, `--python` external venv scanner, Blackwell `sm_120` `cu128` rule), transactional `heal`/`rollback`, `fingerprint` (MD/JSON/HTML), `snapshot save|diff`, `pytest` runtime guard + `gpu-budget.toml` (VRAM budget, leak, fragmentation, `forbid_cpu_fallback`), and `.pre-commit-hooks.yaml`.
