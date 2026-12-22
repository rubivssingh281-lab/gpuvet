# Changelog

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
