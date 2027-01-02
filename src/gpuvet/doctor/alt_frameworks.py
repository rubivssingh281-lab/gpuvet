"""Static CUDA ABI and backend compatibility checker for JAX and CuPy."""

from __future__ import annotations

from gpuvet.models import BackendKind, DiagnosticFinding, WheelInfo


def _parse_major(ver: str | None) -> int | None:
    if not ver:
        return None
    head = ver.strip().split(".")[0]
    return int(head) if head.isdigit() else None


def evaluate_alt_frameworks(
    wheels: list[WheelInfo],
    *,
    backend: BackendKind,
    driver_max_cuda: str | None = None,
) -> list[DiagnosticFinding]:
    """Audit JAX and CuPy wheel installations for CPU fallback and CUDA ABI conflicts."""
    by_name = {w.name.lower().replace("_", "-"): w for w in wheels}
    findings: list[DiagnosticFinding] = []
    driver_major = _parse_major(driver_max_cuda)

    # 1. JAX checks (GPUVET024)
    has_jax = "jax" in by_name
    jaxlib = by_name.get("jaxlib")
    has_jax_cu12 = "jax-cuda12-plugin" in by_name or "jax-cuda12-pjrt" in by_name
    has_jax_cu11 = "jax-cuda11-plugin" in by_name or "jax-cuda11-pjrt" in by_name
    jaxlib_has_cuda = bool(
        jaxlib and ("cuda" in jaxlib.version.lower() or "cuda" in (jaxlib.local_tag or "").lower())
    )

    if has_jax and backend == "cuda" and not (has_jax_cu12 or has_jax_cu11 or jaxlib_has_cuda):
        findings.append(
            DiagnosticFinding(
                code="GPUVET024",
                severity="warn",
                title="CPU-only JAX installed on NVIDIA CUDA machine",
                detail=(
                    f"Detected jax=={by_name['jax'].version} without a CUDA plugin "
                    "(`jax-cuda12-plugin`) or CUDA-tagged `jaxlib`. JAX will silently execute "
                    "on CPU."
                ),
                fix_command='pip install -U "jax[cuda12]"',
                auto_fixable=False,
            )
        )

    if has_jax_cu12 and driver_major is not None and driver_major < 12:
        findings.append(
            DiagnosticFinding(
                code="GPUVET024",
                severity="error",
                title="JAX CUDA 12 plugin requires a CUDA 12+ NVIDIA driver",
                detail=(
                    f"Detected `jax-cuda12-plugin` while the NVIDIA driver supports up to "
                    f"CUDA {driver_max_cuda}. Upgrade the NVIDIA driver or use CUDA 11 wheels."
                ),
                auto_fixable=False,
            )
        )

    # 2. CuPy checks (GPUVET025)
    has_cupy_11 = "cupy-cuda11x" in by_name
    has_cupy_12 = "cupy-cuda12x" in by_name
    if has_cupy_11 and has_cupy_12:
        findings.append(
            DiagnosticFinding(
                code="GPUVET025",
                severity="error",
                title="Conflicting cupy-cuda11x and cupy-cuda12x packages installed",
                detail=(
                    "Both `cupy-cuda11x` and `cupy-cuda12x` are installed in the same "
                    "environment. They share the `cupy` namespace and cause broken NVRTC/CUDA "
                    "imports."
                ),
                fix_command=(
                    "pip uninstall -y cupy-cuda11x cupy-cuda12x && pip install cupy-cuda12x"
                ),
                auto_fixable=True,
            )
        )
    elif (has_cupy_11 or has_cupy_12) and backend != "cuda":
        pkg = "cupy-cuda12x" if has_cupy_12 else "cupy-cuda11x"
        findings.append(
            DiagnosticFinding(
                code="GPUVET025",
                severity="warn",
                title=f"CUDA package `{pkg}` installed on `{backend}` host",
                detail=(
                    f"Detected {pkg}=={by_name[pkg].version}, but active backend is `{backend}`. "
                    "CuPy CUDA wheels require an NVIDIA GPU."
                ),
                auto_fixable=False,
            )
        )

    return findings
