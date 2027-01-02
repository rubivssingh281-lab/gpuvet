# `gpuvet` Live Showcase & Recipes

Copy-paste recipes showing how `gpuvet` solves everyday GPU, PyTorch, and local LLM headaches with **zero third-party runtime dependencies**.

## 1. Local LLM (`llama.cpp` / Ollama / QLoRA) VRAM Planning

```bash
# Find exact -ngl GPU offload layers for a 14B Q4_K_M GGUF on an 8 GB GPU
gpuvet gguf-offload --params-b 14 --layers 40 --quant Q4_K_M --vram-gb 8 --context 4096

# Check if 7B QLoRA fits on an 8 GB GPU before starting a training run
gpuvet finetune-plan --params-b 7 --method qlora --optimizer adamw8bit --vram-gb 8

# Measure KV-cache VRAM growth for Llama-3 8B GQA at 8K context
gpuvet kv-cache --layers 32 --kv-heads 8 --head-dim 128 --context 8192 --dtype fp16 --budget-mb 2048
```

## 2. Catch Silent CUDA / ABI / Kernel Bugs in 2 Seconds

```bash
# Diagnose an external venv without duplicating PyTorch
gpuvet doctor --python C:\ai-env

# Explain any diagnostic rule offline (GPUVET000 through GPUVET025)
gpuvet explain GPUVET022   # flash-attn sm_80+ / triton-windows
gpuvet explain GPUVET024   # CPU-only JAX on CUDA host
gpuvet explain GPUVET025   # Conflicting cupy-cuda11x / cupy-cuda12x

# Get a composite 0-100 health score & grade
gpuvet score --python C:\ai-env
```

## 3. IDE Schemas, Shell Completions & Prometheus Monitoring

```bash
# Generate Draft 2020-12 JSON Schemas for VS Code / JetBrains autocomplete
gpuvet schema config -o .gpuvet/gpuvet-config.schema.json
gpuvet schema lockfile -o .gpuvet/gpuvet-lockfile.schema.json

# Enable tab completions (bash, zsh, powershell, or fish)
gpuvet completion fish > ~/.config/fish/completions/gpuvet.fish

# Export Prometheus textfile metrics or scrape http://127.0.0.1:8765/metrics
gpuvet metrics -o gpuvet.prom
```
