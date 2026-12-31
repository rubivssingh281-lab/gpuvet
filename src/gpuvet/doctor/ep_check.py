"""ONNX Runtime and TensorRT execution provider wheel conflict checker."""

from __future__ import annotations

from gpuvet.models import BackendKind, DiagnosticFinding, WheelInfo


def evaluate_execution_providers(
    wheels: list[WheelInfo],
    *,
    backend: BackendKind,
) -> list[DiagnosticFinding]:
    """Detect conflicting onnxruntime / onnxruntime-gpu installs and backend mismatches."""
    by_name = {w.name.lower().replace("_", "-"): w for w in wheels}
    findings: list[DiagnosticFinding] = []

    has_ort_cpu = "onnxruntime" in by_name
    has_ort_gpu = "onnxruntime-gpu" in by_name
    has_ort_directml = "onnxruntime-directml" in by_name

    if has_ort_cpu and has_ort_gpu:
        findings.append(
            DiagnosticFinding(
                code="GPUVET020",
                severity="error",
                title="Conflicting onnxruntime and onnxruntime-gpu packages",
                detail=(
                    "Both `onnxruntime` (CPU) and `onnxruntime-gpu` (CUDA) are installed in the "
                    "same environment. Their files overwrite each other, silently disabling "
                    "CUDAExecutionProvider."
                ),
                fix_command=(
                    "pip uninstall -y onnxruntime && pip install --force-reinstall onnxruntime-gpu"
                ),
                auto_fixable=True,
            )
        )
    elif has_ort_cpu and not has_ort_gpu and not has_ort_directml and backend == "cuda":
        findings.append(
            DiagnosticFinding(
                code="GPUVET020",
                severity="warn",
                title="CPU-only onnxruntime installed on CUDA machine",
                detail=(
                    f"Detected onnxruntime=={by_name['onnxruntime'].version} without "
                    "`onnxruntime-gpu`. ONNX inference will fall back to CPU unless replaced."
                ),
                fix_command="pip uninstall -y onnxruntime && pip install onnxruntime-gpu",
                auto_fixable=True,
            )
        )

    if "tensorrt" in by_name and backend != "cuda":
        findings.append(
            DiagnosticFinding(
                code="GPUVET021",
                severity="warn",
                title="TensorRT wheel installed without CUDA GPU backend",
                detail=(
                    f"Detected tensorrt=={by_name['tensorrt'].version}, but active backend is "
                    f"`{backend}`. TensorRT requires an NVIDIA CUDA GPU."
                ),
                auto_fixable=False,
            )
        )

    return findings
