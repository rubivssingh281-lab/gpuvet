# Contributing to `gpuvet`

Thank you for your interest in contributing to **`gpuvet`**! We welcome bug reports, diagnostic rules, backend telemetry improvements, documentation polish, and pull requests from first-time and seasoned open-source contributors alike.

## Architectural Principles

1. **Zero third-party core runtime dependencies (`dependencies = []`):** Core CLI, doctor, lockfile, estimator, exporters, and local desktop UI rely strictly on Python 3.11+ standard library modules. Optional libraries (`torch`, `pytest`) are always imported lazily.
2. **Injectable command runners for testability:** Every subprocess probe (`nvidia-smi`, `rocm-smi`, `hipconfig`, `ldd`, `pip`, `taskkill`) accepts an optional `CommandRunner` callable so unit tests run deterministically on CPU-only CI runners.
3. **Never silently mutate user environments or kill processes:** All destructive or mutating operations (`heal`, `processes --kill`, `clear_gpu_cache_dirs`) default to dry-run preview or require explicit confirmation (`--yes` / UI confirmation dialog).
4. **Cross-platform static typing:** Code must pass `mypy` for both Windows (`win32`) and Linux (`linux`).

## Local Development Setup

```bash
git clone https://github.com/rubivssingh281-lab/gpuvet.git
cd gpuvet
uv sync --extra dev
```

Run the full verification suite before opening a PR:

```bash
uv run ruff check src tests
uv run ruff format --check src tests
uv run mypy src
uv run mypy --platform win32 src
uv run mypy --platform linux src
uv run pytest -v
```

## Commit Message Convention

We follow [Conventional Commits](https://www.conventionalcommits.org/) with a concise imperative subject line (`<= 72` chars) and an explanatory body describing **why** the change is needed, **what** changed, and **how** it was tested:

```text
feat(doctor): add WSL2 GPU passthrough diagnostics

Explain motivation, key design trade-offs, and test coverage.
```

Common scopes: `doctor`, `heal`, `process`, `bench`, `estimator`, `lockfile`, `torch-guard`, `env`, `diagnostics`, `cli`, `ui`, `docs`, `ci`.
