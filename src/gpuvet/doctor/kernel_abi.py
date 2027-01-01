"""Static ABI and platform compatibility checker for compiled GPU kernel wheels."""

from __future__ import annotations

import re

from gpuvet.models import BackendKind, DiagnosticFinding, GPUDevice, WheelInfo

_CUDA_TAG_RE = re.compile(r"(?:\+|cu)(\d{2,3})", re.IGNORECASE)
_CUDA_ONLY_KERNELS = ("flash-attn", "vllm", "sageattention")
_ABI_SENSITIVE_KERNELS = ("flash-attn", "xformers", "bitsandbytes", "vllm", "sageattention")


def _extract_cuda_major(version: str, local_tag: str | None) -> int | None:
    """Extract CUDA major version (e.g., 11 or 12) from a wheel tag or version string."""
    candidate = local_tag or ""
    if candidate.lower().startswith("cu") and len(candidate) >= 4 and candidate[2:4].isdigit():
        return int(candidate[2:4])
    if m := _CUDA_TAG_RE.search(version):
        digits = m.group(1)
        if len(digits) >= 2:
            return int(digits[:2])
    return None


def _parse_sm(cc: str | None) -> tuple[int, int] | None:
    """Parse compute capability string like '8.9' or '12.0' into (major, minor)."""
    if not cc:
        return None
    parts = cc.strip().split(".")
    if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
        return (int(parts[0]), int(parts[1]))
    return None


def evaluate_kernel_abi(
    wheels: list[WheelInfo],
    *,
    backend: BackendKind,
    devices: list[GPUDevice] | None = None,
    os_name: str = "Linux",
) -> list[DiagnosticFinding]:
    """Audit Triton, FlashAttention, xFormers, and bitsandbytes wheels for ABI/platform traps."""
    by_name = {w.name.lower().replace("_", "-"): w for w in wheels}
    findings: list[DiagnosticFinding] = []
    dev_list = devices or []

    # 1. FlashAttention requires Ampere (sm_80) or newer
    if "flash-attn" in by_name and backend == "cuda":
        parsed_sms = [sm for d in dev_list if (sm := _parse_sm(d.compute_capability)) is not None]
        if parsed_sms and min(parsed_sms) < (8, 0):
            lowest = min(parsed_sms)
            findings.append(
                DiagnosticFinding(
                    code="GPUVET022",
                    severity="error",
                    title="flash-attn requires Ampere (sm_80) or newer GPU",
                    detail=(
                        f"Detected flash-attn=={by_name['flash-attn'].version} with GPU compute "
                        f"capability sm_{lowest[0]}{lowest[1]}. FlashAttention-2/3 kernels only "
                        "support sm_80+ (Ampere, Ada, Hopper, Blackwell)."
                    ),
                    fix_command="pip uninstall -y flash-attn",
                    auto_fixable=True,
                )
            )

    # 2. Upstream triton on Windows without triton-windows
    if (
        os_name.lower().startswith("win")
        and "triton" in by_name
        and "triton-windows" not in by_name
    ):
        findings.append(
            DiagnosticFinding(
                code="GPUVET022",
                severity="warn",
                title="Upstream Linux `triton` wheel detected on Windows",
                detail=(
                    f"Detected triton=={by_name['triton'].version} on Windows. Official upstream "
                    "Triton does not ship native Windows wheels; `torch.compile` inductor backends "
                    "typically require `triton-windows`."
                ),
                fix_command="pip uninstall -y triton && pip install triton-windows",
                auto_fixable=False,
            )
        )

    # 3. CUDA-only kernel wheels on non-CUDA backends
    if backend != "cuda":
        for pkg in _CUDA_ONLY_KERNELS:
            if pkg in by_name:
                findings.append(
                    DiagnosticFinding(
                        code="GPUVET023",
                        severity="warn",
                        title=f"CUDA kernel package `{pkg}` installed on `{backend}` host",
                        detail=(
                            f"Detected {pkg}=={by_name[pkg].version}, but active backend is "
                            f"`{backend}`. Compiled CUDA extensions will fail to load."
                        ),
                        auto_fixable=False,
                    )
                )

    # 4. CUDA major-version ABI skew between torch and compiled kernel wheels
    torch_wheel = by_name.get("torch")
    if torch_wheel is not None:
        torch_major = _extract_cuda_major(torch_wheel.version, torch_wheel.local_tag)
        if torch_major is not None:
            for pkg in _ABI_SENSITIVE_KERNELS:
                wheel = by_name.get(pkg)
                if wheel is None:
                    continue
                pkg_major = _extract_cuda_major(wheel.version, wheel.local_tag)
                if pkg_major is not None and pkg_major != torch_major:
                    findings.append(
                        DiagnosticFinding(
                            code="GPUVET023",
                            severity="error",
                            title=f"`{pkg}` CUDA major ABI mismatch with PyTorch",
                            detail=(
                                f"Detected {pkg}=={wheel.version} (CUDA {pkg_major}.x) alongside "
                                f"torch=={torch_wheel.version} (CUDA {torch_major}.x). Mixing "
                                "CUDA major ABIs causes undefined symbol or libcudart load crashes."
                            ),
                            fix_command=f"pip install --force-reinstall --no-cache-dir {pkg}",
                            auto_fixable=False,
                        )
                    )

    return findings
