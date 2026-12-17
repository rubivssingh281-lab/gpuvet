# Changelog

## v0.2.0 — 2026-12-17

- **Driver EOL Local Check (`GPUVET009`):** Bundled `data/driver_eol.json` checking installed NVIDIA driver branches offline against security/EOL windows.
- **FLOPS/Watt Benchmark (`gpuvet bench`):** Fast FP16/BF16 GEMM micro-benchmark with curated `data/gpu_specs.json` rated TFLOPS and live wattage efficiency scoring.
- **ROCm 6/7 Backend Expansion (`GPUVET011`):** Full `rocm-smi` VRAM/temp/power/GFX-arch telemetry, `hipconfig --version` probing, and wrong-vendor wheel checks.
- **GPU Monitor (`gpuvet monitor`):** Multi-GPU consistency & DDP non-determinism checks (`GPUVET010`), live-slope thermal headroom predictor, and per-PID VRAM contention analysis.
- **CI Badge (`--badge-out`):** Shields.io `gpu-health` endpoint JSON generator and `.github/workflows/gpu-health-badge.yml` workflow.

## v0.1.0 — 2026-12-16

- Initial release: `gpuvet doctor` (Windows PE/DLL & Linux `.so` walker, `--python` external venv scanner, Blackwell `sm_120` `cu128` rule), transactional `heal`/`rollback`, `fingerprint` (MD/JSON/HTML), `snapshot save|diff`, `pytest` runtime guard + `gpu-budget.toml` (VRAM budget, leak, fragmentation, `forbid_cpu_fallback`), and `.pre-commit-hooks.yaml`.
