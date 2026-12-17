"""Pure diagnostic rules for GPU environments (unit-testable without hardware)."""

from __future__ import annotations

import shutil

from gpuvet.doctor.driver_eol import check_driver_eol
from gpuvet.models import DiagnosticFinding, DLLCheckResult, GPUDevice, WheelInfo


def _parse_ver_tuple(version: str | None) -> tuple[int, int] | None:
    if not version:
        return None
    parts = version.strip().split(".")
    if len(parts) < 2:
        return None
    try:
        return int(parts[0]), int(parts[1])
    except ValueError:
        return None


def _requires_blackwell_cu128(devices: list[GPUDevice] | None) -> bool:
    """Blackwell GPUs (compute capability >= 10.0 / sm_120, RTX 50-series) require cu128+."""
    if not devices:
        return False
    for dev in devices:
        cc = _parse_ver_tuple(dev.compute_capability)
        if cc is not None and cc >= (10, 0):
            return True
        if "RTX 50" in dev.name.upper() or "BLACKWELL" in dev.name.upper():
            return True
    return False


def _recommended_cuda_tag(
    driver_max_cuda: str | None,
    devices: list[GPUDevice] | None = None,
) -> str:
    """Pick the best official PyTorch CUDA wheel tag supported by the driver and GPU arch."""
    if _requires_blackwell_cu128(devices):
        return "cu128"
    ver = _parse_ver_tuple(driver_max_cuda)
    if ver is None:
        return "cu124"
    if ver >= (12, 8):
        return "cu128"
    if ver >= (12, 6):
        return "cu126"
    if ver >= (12, 4):
        return "cu124"
    if ver >= (12, 1):
        return "cu121"
    return "cu118"


def _pip_prefix() -> str:
    return "uv pip" if shutil.which("uv") else "pip"


def evaluate_environment(
    *,
    backend: str,
    driver_version: str | None,
    driver_max_cuda: str | None,
    nvcc_version: str | None,
    wheels: list[WheelInfo],
    dll_checks: list[DLLCheckResult],
    devices: list[GPUDevice] | None = None,
    check_nvcc: bool = False,
) -> list[DiagnosticFinding]:
    """Evaluate collected facts into structured, actionable findings."""
    findings: list[DiagnosticFinding] = []
    wheel_map = {w.name: w for w in wheels}
    torch_wheel = wheel_map.get("torch")
    pip_cmd = _pip_prefix()
    rec_tag = _recommended_cuda_tag(driver_max_cuda, devices=devices)

    # Rule 1: GPU hardware detected, but PyTorch is missing
    if backend in {"cuda", "rocm"} and torch_wheel is None:
        tag = rec_tag if backend == "cuda" else "rocm6.2"
        findings.append(
            DiagnosticFinding(
                code="GPUVET001",
                severity="warn",
                title="PyTorch is not installed in the active environment",
                detail=(
                    f"Detected {backend.upper()} hardware, but `torch` was not found in this env. "
                    "Tip: pass `--python <path-to-env>` to inspect another venv (e.g. C:\\ai-env)."
                ),
                fix_command=(
                    f"{pip_cmd} install torch torchvision torchaudio "
                    f"--index-url https://download.pytorch.org/whl/{tag}"
                ),
                auto_fixable=True,
            )
        )
        return findings

    # Rule 2: CPU-only torch wheel installed on an NVIDIA CUDA machine
    if backend == "cuda" and torch_wheel is not None:
        is_cpu_only = torch_wheel.local_tag == "cpu" or (
            torch_wheel.local_tag is None and torch_wheel.cuda_version is None
        )
        if is_cpu_only:
            pkgs = [p for p in ("torch", "torchvision", "torchaudio") if p in wheel_map]
            pkg_str = " ".join(pkgs)
            findings.append(
                DiagnosticFinding(
                    code="GPUVET002",
                    severity="error",
                    title="CPU-only PyTorch wheel installed on a CUDA GPU machine",
                    detail=(
                        f"Installed torch=={torch_wheel.version} has no CUDA runtime tag, "
                        f"while NVIDIA driver {driver_version or 'unknown'} supports up to "
                        f"CUDA {driver_max_cuda or 'unknown'}."
                    ),
                    fix_command=(
                        f"{pip_cmd} install --reinstall {pkg_str} "
                        f"--index-url https://download.pytorch.org/whl/{rec_tag}"
                    ),
                    auto_fixable=True,
                )
            )

    # Rule 2b: Blackwell (RTX 50-series / sm_120) paired with pre-cu128 wheel
    if (
        backend == "cuda"
        and _requires_blackwell_cu128(devices)
        and torch_wheel is not None
        and torch_wheel.cuda_version is not None
    ):
        whl_t = _parse_ver_tuple(torch_wheel.cuda_version)
        if whl_t is not None and whl_t < (12, 8):
            pkgs = [p for p in ("torch", "torchvision", "torchaudio") if p in wheel_map]
            findings.append(
                DiagnosticFinding(
                    code="GPUVET008",
                    severity="error",
                    title="Blackwell GPU (sm_120) requires PyTorch built for CUDA 12.8+",
                    detail=(
                        f"Installed torch=={torch_wheel.version} (CUDA {torch_wheel.cuda_version}) "
                        "lacks Blackwell sm_120 kernels."
                    ),
                    fix_command=(
                        f"{pip_cmd} install --reinstall {' '.join(pkgs)} "
                        "--index-url https://download.pytorch.org/whl/cu128"
                    ),
                    auto_fixable=True,
                )
            )

    # Rule 2c: Non-ROCm PyTorch wheel installed on an AMD ROCm machine
    if (
        backend == "rocm"
        and torch_wheel is not None
        and not (torch_wheel.local_tag and torch_wheel.local_tag.startswith("rocm"))
    ):
        pkgs = [p for p in ("torch", "torchvision", "torchaudio") if p in wheel_map]
        findings.append(
            DiagnosticFinding(
                code="GPUVET011",
                severity="error",
                title="Non-ROCm PyTorch wheel installed on an AMD ROCm GPU machine",
                detail=(
                    f"Installed torch=={torch_wheel.version} is not built for ROCm "
                    f"(detected HIP/ROCm {driver_max_cuda or 'unknown'})."
                ),
                fix_command=(
                    f"{pip_cmd} install --reinstall {' '.join(pkgs)} "
                    "--index-url https://download.pytorch.org/whl/rocm6.2"
                ),
                auto_fixable=True,
            )
        )

    # Rule 3: Driver max CUDA < PyTorch wheel CUDA
    if backend == "cuda" and torch_wheel and torch_wheel.cuda_version and driver_max_cuda:
        drv_t = _parse_ver_tuple(driver_max_cuda)
        whl_t = _parse_ver_tuple(torch_wheel.cuda_version)
        if drv_t and whl_t and drv_t < whl_t:
            pkgs = [p for p in ("torch", "torchvision", "torchaudio") if p in wheel_map]
            findings.append(
                DiagnosticFinding(
                    code="GPUVET003",
                    severity="error",
                    title="NVIDIA driver is older than PyTorch's bundled CUDA runtime",
                    detail=(
                        f"torch=={torch_wheel.version} requires CUDA {torch_wheel.cuda_version}, "
                        f"but NVIDIA driver {driver_version} only supports up to CUDA "
                        f"{driver_max_cuda}. Either update your NVIDIA driver (requires reboot) "
                        f"or install {rec_tag} wheels."
                    ),
                    fix_command=(
                        f"{pip_cmd} install --reinstall {' '.join(pkgs)} "
                        f"--index-url https://download.pytorch.org/whl/{rec_tag}"
                    ),
                    auto_fixable=True,
                    requires_reboot=False,
                )
            )

    # Rule 4: Mixed CUDA wheel generations across torch / torchvision / torchaudio / xformers
    cu_tags: dict[str, list[str]] = {}
    for w in wheels:
        if w.local_tag and w.local_tag.startswith("cu"):
            cu_tags.setdefault(w.local_tag, []).append(f"{w.name}=={w.version}")
    if len(cu_tags) > 1:
        mixed_desc = "; ".join(f"{k}: {', '.join(v)}" for k, v in sorted(cu_tags.items()))
        align_pkgs = [w.name for w in wheels if w.local_tag and w.local_tag.startswith("cu")]
        findings.append(
            DiagnosticFinding(
                code="GPUVET004",
                severity="error",
                title="Mixed CUDA wheel generations detected in the same venv",
                detail=f"Conflicting CUDA builds found ({mixed_desc}). This causes ABI crashes.",
                fix_command=(
                    f"{pip_cmd} install --reinstall {' '.join(align_pkgs)} "
                    f"--index-url https://download.pytorch.org/whl/{rec_tag}"
                ),
                auto_fixable=True,
            )
        )

    # Rule 5: Three CUDA versions guardrail — nvcc vs torch.version.cuda
    if check_nvcc and nvcc_version and torch_wheel and torch_wheel.cuda_version:
        nvcc_t = _parse_ver_tuple(nvcc_version)
        whl_t = _parse_ver_tuple(torch_wheel.cuda_version)
        if nvcc_t and whl_t and nvcc_t != whl_t:
            findings.append(
                DiagnosticFinding(
                    code="GPUVET005",
                    severity="warn",
                    title="System nvcc version differs from PyTorch's bundled CUDA runtime",
                    detail=(
                        f"System nvcc ({nvcc_version}) != torch CUDA ({torch_wheel.cuda_version}). "
                        "Pure-Python inference is unaffected, but compiling C++/CUDA extensions "
                        "(e.g., flash-attn) will fail."
                    ),
                    auto_fixable=False,
                )
            )

    # Rule 6: Missing or shadowed native DLLs / .so files (WinError 126 / 127 root cause)
    for check in dll_checks:
        if check.missing:
            missing_list = ", ".join(check.missing)
            is_msvc = any(
                m.lower().startswith(("msvcp140", "vcruntime140", "vcomp140"))
                for m in check.missing
            )
            fix = (
                "Install Microsoft Visual C++ Redistributable 2015-2022 (x64): "
                "winget install Microsoft.VCRedist.2015+.x64"
                if is_msvc
                else f"{pip_cmd} install --reinstall torch --index-url "
                f"https://download.pytorch.org/whl/{rec_tag}"
            )
            findings.append(
                DiagnosticFinding(
                    code="GPUVET006",
                    severity="error",
                    title=f"Missing native GPU library dependencies in {check.binary_path}",
                    detail=(
                        f"Unresolved imports: {missing_list}. "
                        "On Windows this manifests as OSError: [WinError 126/127]."
                    ),
                    fix_command=fix,
                    auto_fixable=not is_msvc,
                )
            )
        if check.shadowed:
            shadow_desc = "; ".join(
                f"{dll} -> {paths[0]} (shadows {', '.join(paths[1:])})"
                for dll, paths in check.shadowed.items()
            )
            findings.append(
                DiagnosticFinding(
                    code="GPUVET007",
                    severity="warn",
                    title=f"Shadowed CUDA/cuDNN DLLs detected on PATH for {check.binary_path}",
                    detail=f"Multiple copies found: {shadow_desc}.",
                    auto_fixable=False,
                )
            )

    # Rule 7: Offline NVIDIA driver EOL / security patch window check
    if backend == "cuda" and driver_version:
        eol_finding = check_driver_eol(driver_version)
        if eol_finding is not None:
            findings.append(eol_finding)

    if not findings:
        findings.append(
            DiagnosticFinding(
                code="GPUVET000",
                severity="ok",
                title="GPU environment looks healthy",
                detail=(
                    f"Backend={backend}, Driver={driver_version or 'N/A'}, "
                    f"MaxCUDA={driver_max_cuda or 'N/A'}."
                ),
            )
        )
    return findings
