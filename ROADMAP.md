# `gpuvet` Roadmap & Good First Issues

`gpuvet` is built with **zero third-party runtime dependencies**, pure-Python mockable probes, and strict cross-platform `mypy` (`win32` + `linux`). Contributions of all sizes are welcome!

## Upcoming Milestones

### v1.5 — Multi-Framework & Edge Acceleration (Shipped)
- [x] **Intel XPU / Arc (`ipex`) backend probe** (`src/gpuvet/backends/xpu.py`) using `xpu-smi` / `sycl-ls`.
- [x] **JAX & CuPy wheel ABI compatibility rules** (`GPUVET024`–`GPUVET025`) in `doctor/ml_compat.py`.
- [x] **GGUF / llama.cpp quantization layer-offload calculator** (estimate how many transformer layers fit on GPU vs CPU RAM).

### v1.6 — Deep Telemetry & Visualization
- [ ] **Interactive UI tabs** for `finetune-plan`, `kv-cache`, and live `/metrics` sparklines in `gpuvet ui`.
- [x] **JSON Schema export** for `gpuvet.lock.json` and `.gpuvet.toml` so VS Code / JetBrains provide inline autocomplete.

### v2.0 — Ecosystem Integrations
- [ ] **GitHub Action (`gpuvet-action`)** wrapper for zero-config self-hosted GPU runner health gates.
- [ ] **PyPI & `uvx gpuvet` instant-run distribution** via Trusted Publishing.

## Good First Issues for Contributors

Want to make your first open-source PR? Pick any item below, open an issue to claim it, and run `PYTHONPATH=src python3 -m unittest discover -s tests -v`:

| Area | Starter Task | Files to Touch |
|---|---|---|
| **Benchmarks** | Add rated FP16 TFLOPS & VRAM bandwidth specs for more RTX 40/50 & AMD RX 7000/9000 cards | `src/gpuvet/bench.py`, `src/gpuvet/bench_bandwidth.py` |
| **Diagnostics** | Add offline NVIDIA driver EOL entries for upcoming R575/R580+ branches | `src/gpuvet/doctor/driver_eol.py`, `tests/test_driver_eol.py` |
| **Estimators** | Add preset transformer configs (Qwen 2.5, Mistral, Gemma 3, DeepSeek) to `gpuvet kv-cache` | `src/gpuvet/kv_cache.py`, `tests/test_kv_cache.py` |
| **CLI / UX** | Add `fish` shell completion support alongside `bash`, `zsh`, and `powershell` | `src/gpuvet/completions.py`, `tests/test_completions.py` |
| **Docs** | Add troubleshooting guides for WSL2 CUDA passthrough and ROCm 6/7 Docker containers | `docs/` |
