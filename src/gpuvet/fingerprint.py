"""GPU environment fingerprint collection and JSON / Markdown / HTML rendering."""

from __future__ import annotations

import html
import json
import platform
import re
import sys
from datetime import UTC, datetime
from pathlib import Path

from gpuvet.backends import detect_hardware
from gpuvet.backends.base import CommandRunner, default_command_runner
from gpuvet.doctor.alt_frameworks import evaluate_alt_frameworks
from gpuvet.doctor.container_env import (
    evaluate_container_environment,
    probe_container_runtime,
)
from gpuvet.doctor.dll_walker import walk_native_dependencies
from gpuvet.doctor.ep_check import evaluate_execution_providers
from gpuvet.doctor.hardware_health import (
    evaluate_hardware_health,
    probe_hardware_health,
)
from gpuvet.doctor.kernel_abi import evaluate_kernel_abi
from gpuvet.doctor.ml_compat import evaluate_ml_compatibility
from gpuvet.doctor.rules import evaluate_environment
from gpuvet.doctor.wheels import (
    detect_external_env_site_packages,
    find_torch_native_binaries,
    scan_installed_wheels,
)
from gpuvet.models import DLLCheckResult, Fingerprint

_CUDNN_DLL_RE = re.compile(r"cudnn(?:64_|\.so\.)(\d+)", re.IGNORECASE)


def _probe_cudnn_version(
    site_packages: list[str] | None = None,
    dll_checks: list[DLLCheckResult] | None = None,
) -> str | None:
    """Read cuDNN version from wheel metadata or infer bundled major version from DLL imports."""
    for wheel in scan_installed_wheels(
        ("nvidia-cudnn-cu12", "nvidia-cudnn-cu11"), site_packages=site_packages
    ):
        return wheel.version
    for check in dll_checks or []:
        resolved = getattr(check, "resolved", {})
        for dll_name in resolved:
            if m := _CUDNN_DLL_RE.search(str(dll_name)):
                return f"{m.group(1)}.x (bundled)"
    return None


def collect_fingerprint(
    *,
    runner: CommandRunner | None = None,
    check_nvcc: bool = False,
    budget_path: Path | None = None,
    target_python: str | None = None,
) -> Fingerprint:
    """Collect a complete, shareable GPU environment fingerprint."""
    run = runner or default_command_runner
    hw = detect_hardware(runner=run)
    site_pkgs = detect_external_env_site_packages(target_python)
    wheels = scan_installed_wheels(site_packages=site_pkgs)
    torch_wheel = next((w for w in wheels if w.name == "torch"), None)
    binaries = find_torch_native_binaries(torch_wheel.location if torch_wheel else None)
    dll_checks = walk_native_dependencies(binaries, runner=run)
    findings = evaluate_environment(
        backend=hw.backend,
        driver_version=hw.driver_version,
        driver_max_cuda=hw.driver_max_cuda,
        nvcc_version=hw.nvcc_version,
        wheels=wheels,
        dll_checks=dll_checks,
        devices=hw.devices,
        check_nvcc=check_nvcc,
    )
    container_findings = evaluate_container_environment(
        probe_container_runtime(),
        backend=hw.backend,
    )
    if container_findings:
        findings = [f for f in findings if f.code != "GPUVET000"] + container_findings
    ml_findings = evaluate_ml_compatibility(wheels, os_name=platform.system())
    ep_findings = evaluate_execution_providers(wheels, backend=hw.backend)
    kernel_findings = evaluate_kernel_abi(
        wheels, backend=hw.backend, devices=hw.devices, os_name=platform.system()
    )
    alt_findings = evaluate_alt_frameworks(
        wheels, backend=hw.backend, driver_max_cuda=hw.driver_max_cuda
    )
    if ml_findings or ep_findings or kernel_findings or alt_findings:
        findings = (
            [f for f in findings if f.code != "GPUVET000"]
            + ml_findings
            + ep_findings
            + kernel_findings
            + alt_findings
        )
    if hw.backend == "cuda":
        hw_findings = evaluate_hardware_health(probe_hardware_health(runner=run))
        if hw_findings:
            findings = [f for f in findings if f.code != "GPUVET000"] + hw_findings
    budget_file = budget_path or Path("gpu-budget.toml")

    return Fingerprint(
        schema_version="1.0",
        timestamp_utc=datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        os_name=platform.system(),
        os_release=platform.release(),
        python_version=f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        backend=hw.backend,
        driver_version=hw.driver_version,
        driver_max_cuda=hw.driver_max_cuda,
        nvcc_version=hw.nvcc_version,
        cudnn_version=_probe_cudnn_version(site_packages=site_pkgs, dll_checks=dll_checks),
        devices=hw.devices,
        wheels=wheels,
        dll_checks=dll_checks,
        findings=findings,
        budget_file_present=budget_file.is_file(),
    )


def render_json(fp: Fingerprint) -> str:
    return json.dumps(fp.to_dict(), indent=2)


def render_markdown(fp: Fingerprint) -> str:
    """Render a compact, paste-ready Markdown card for GitHub issues."""
    status = "HEALTHY"
    if any(f.severity == "error" for f in fp.findings):
        status = "BROKEN"
    elif any(f.severity == "warn" for f in fp.findings):
        status = "WARNINGS"

    lines = [
        f"### `gpuvet` Environment Fingerprint ({status})",
        "",
        f"- **OS / Python:** {fp.os_name} {fp.os_release} · Python {fp.python_version}",
        f"- **Backend / Driver:** `{fp.backend}` · Driver `{fp.driver_version or 'N/A'}` "
        f"(Max CUDA `{fp.driver_max_cuda or 'N/A'}`)",
        f"- **cuDNN / nvcc:** cuDNN `{fp.cudnn_version or 'bundled/unknown'}` · "
        f"nvcc `{fp.nvcc_version or 'not installed'}`",
    ]
    if fp.devices:
        dev_str = ", ".join(
            f"{d.name} ({d.vram_total_mb or '?'} MB, {d.temperature_c or '?'}°C)"
            for d in fp.devices
        )
        lines.append(f"- **GPUs:** {dev_str}")
    if fp.wheels:
        wheel_str = ", ".join(f"`{w.name}=={w.version}`" for w in fp.wheels)
        lines.append(f"- **Wheels:** {wheel_str}")

    lines.append("")
    lines.append("**Findings:**")
    for f in fp.findings:
        icon = {"ok": "PASS", "info": "INFO", "warn": "WARN", "error": "FAIL"}[f.severity]
        lines.append(f"- `[{icon}] {f.code}` — {f.title}")
        if f.fix_command:
            lines.append(f"  - Fix: `{f.fix_command}`")

    return "\n".join(lines)


def render_html(fp: Fingerprint) -> str:
    """Render a self-contained HTML report card with zero external assets."""
    esc = html.escape
    rows = (
        "".join(
            f"<tr><td><code>{esc(w.name)}</code></td><td>{esc(w.version)}</td>"
            f"<td>{esc(w.local_tag or '-')}</td></tr>"
            for w in fp.wheels
        )
        or "<tr><td colspan='3'>No tracked GPU wheels installed</td></tr>"
    )

    findings_html = "".join(
        f"<li class='sev-{esc(f.severity)}'><strong>[{esc(f.code)}]</strong> "
        f"{esc(f.title)}<br><small>{esc(f.detail)}</small>"
        + (f"<pre>{esc(f.fix_command)}</pre>" if f.fix_command else "")
        + "</li>"
        for f in fp.findings
    )
    devices_html = (
        ", ".join(f"{esc(d.name)} ({d.vram_total_mb or '?'} MB)" for d in fp.devices)
        or "None detected"
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>gpuvet Fingerprint</title>
<style>
  body {{ font-family: system-ui, sans-serif; max-width: 780px;
         margin: 2rem auto; padding: 0 1rem; color: #111827; }}
  h1 {{ font-size: 1.4rem; margin-bottom: 0.25rem; }}
  .meta {{ color: #4b5563; font-size: 0.9rem; margin-bottom: 1.25rem; }}
  table {{ width: 100%; border-collapse: collapse; margin: 1rem 0; }}
  th, td {{ text-align: left; border-bottom: 1px solid #e5e7eb; padding: 0.45rem 0.6rem; }}
  pre {{ background: #f3f4f6; padding: 0.5rem; border-radius: 6px; overflow-x: auto; }}
  .sev-error {{ color: #b91c1c; }}
  .sev-warn {{ color: #b45309; }}
  .sev-ok {{ color: #047857; }}
</style>
</head>
<body>
  <h1>gpuvet Environment Fingerprint</h1>
  <div class="meta">
    {esc(fp.timestamp_utc)} · {esc(fp.os_name)} {esc(fp.os_release)}
    · Python {esc(fp.python_version)}
  </div>
  <p>
    <strong>Backend:</strong> {esc(fp.backend)} |
    <strong>Driver:</strong> {esc(fp.driver_version or "N/A")} |
    <strong>Max CUDA:</strong> {esc(fp.driver_max_cuda or "N/A")}
  </p>
  <p><strong>GPUs:</strong> {devices_html}</p>
  <h2>Installed GPU Wheels</h2>
  <table><thead><tr><th>Package</th><th>Version</th><th>Tag</th></tr></thead><tbody>{rows}</tbody></table>
  <h2>Findings</h2>
  <ul>{findings_html}</ul>
</body>
</html>
"""
