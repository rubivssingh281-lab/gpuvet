"""Ready-to-use GitHub Actions workflow and Dockerfile GPU-check template generators."""

from __future__ import annotations

SUPPORTED_TEMPLATES: tuple[str, ...] = ("github-actions", "dockerfile")


def render_github_actions_workflow(
    *,
    python_version: str = "3.12",
    runner: str = "self-hosted",
    baseline_path: str = ".gpuvet/baseline.json",
    lockfile_path: str = "gpuvet.lock.json",
) -> str:
    """Render a GitHub Actions workflow that runs gpuvet doctor + SARIF + lockfile checks."""
    return (
        "name: GPU Environment Health\n"
        "\n"
        "on:\n"
        "  push:\n"
        "    branches: [main]\n"
        "  pull_request:\n"
        "\n"
        "permissions:\n"
        "  contents: read\n"
        "  security-events: write\n"
        "\n"
        "jobs:\n"
        "  gpuvet-check:\n"
        f"    runs-on: {runner}\n"
        "    steps:\n"
        "      - uses: actions/checkout@v4\n"
        "      - uses: actions/setup-python@v5\n"
        "        with:\n"
        f'          python-version: "{python_version}"\n'
        "      - name: Install gpuvet\n"
        "        run: pip install gpuvet\n"
        "      - name: Run gpuvet doctor with SARIF & baseline gating\n"
        f"        run: gpuvet doctor --baseline {baseline_path} --sarif gpuvet.sarif\n"
        "      - name: Verify deterministic GPU lockfile (if present)\n"
        "        run: |\n"
        f'          if [ -f "{lockfile_path}" ]; then\n'
        f"            gpuvet lock --file {lockfile_path} verify\n"
        "          fi\n"
        "      - name: Upload SARIF to GitHub Code Scanning\n"
        "        if: always()\n"
        "        uses: github/codeql-action/upload-sarif@v3\n"
        "        with:\n"
        "          sarif_file: gpuvet.sarif\n"
    )


def render_dockerfile_check(
    *,
    base_image: str = "nvidia/cuda:12.8.0-runtime-ubuntu22.04",
) -> str:
    """Render a minimal Dockerfile snippet with a built-in gpuvet healthcheck."""
    return (
        f"FROM {base_image}\n"
        "\n"
        "RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-pip \\\n"
        "    && rm -rf /var/lib/apt/lists/*\n"
        "RUN pip install --no-cache-dir gpuvet\n"
        "\n"
        "HEALTHCHECK --interval=60s --timeout=15s --retries=3 \\\n"
        "    CMD gpuvet doctor --json > /dev/null || exit 1\n"
    )


def render_ci_template(
    kind: str,
    *,
    python_version: str = "3.12",
    runner: str = "self-hosted",
    base_image: str = "nvidia/cuda:12.8.0-runtime-ubuntu22.04",
) -> str:
    """Dispatch CI template rendering by ``kind`` (github-actions or dockerfile)."""
    normalized = kind.strip().lower()
    if normalized == "github-actions":
        return render_github_actions_workflow(
            python_version=python_version,
            runner=runner,
        )
    if normalized == "dockerfile":
        return render_dockerfile_check(base_image=base_image)
    raise ValueError(
        f"Unsupported template kind: {kind!r}. Expected one of: {', '.join(SUPPORTED_TEMPLATES)}."
    )
