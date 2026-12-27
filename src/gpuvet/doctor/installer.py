"""Hardware-aware PyTorch wheel index URL and install command recommender."""

from __future__ import annotations

from dataclasses import dataclass

from gpuvet.models import BackendKind, GPUDevice


@dataclass(slots=True)
class InstallRecommendation:
    backend: BackendKind
    wheel_tag: str
    index_url: str | None
    command: str
    rationale: str


def _is_blackwell(devices: list[GPUDevice]) -> bool:
    for dev in devices:
        name = dev.name.lower()
        if dev.compute_capability and dev.compute_capability.startswith("12."):
            return True
        if any(tok in name for tok in ("rtx 50", "b100", "b200", "gb200")):
            return True
    return False


def _parse_cuda_mm(max_cuda: str | None) -> tuple[int, int] | None:
    if not max_cuda:
        return None
    parts = max_cuda.strip().split(".")
    if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
        return (int(parts[0]), int(parts[1]))
    return None


def recommend_torch_install(
    *,
    backend: BackendKind,
    devices: list[GPUDevice] | None = None,
    driver_max_cuda: str | None = None,
    use_uv: bool = False,
    target_python: str | None = None,
    include_audio: bool = False,
) -> InstallRecommendation:
    """Return an exact pip / uv install command tailored to detected GPU hardware."""
    devs = devices or []
    packages = ["torch", "torchvision"]
    if include_audio:
        packages.append("torchaudio")
    pkg_str = " ".join(packages)

    if backend == "cuda":
        cuda_mm = _parse_cuda_mm(driver_max_cuda)
        if _is_blackwell(devs):
            tag = "cu128"
            rationale = "Blackwell (sm_120) GPUs require cu128+ PyTorch wheels."
        elif cuda_mm is not None and cuda_mm >= (12, 8):
            tag = "cu128"
            rationale = f"Driver supports CUDA {driver_max_cuda}; cu128 maximizes compatibility."
        elif cuda_mm is not None and cuda_mm >= (12, 6):
            tag = "cu126"
            rationale = f"Driver supports CUDA {driver_max_cuda}; selecting cu126."
        elif cuda_mm is not None and cuda_mm >= (12, 4):
            tag = "cu124"
            rationale = f"Driver supports CUDA {driver_max_cuda}; selecting cu124."
        elif cuda_mm is not None and cuda_mm >= (12, 1):
            tag = "cu121"
            rationale = f"Driver supports CUDA {driver_max_cuda}; selecting cu121."
        else:
            tag = "cu118"
            rationale = "Older or unknown CUDA driver max version; defaulting safely to cu118."
        index_url: str | None = f"https://download.pytorch.org/whl/{tag}"
    elif backend == "rocm":
        tag = "rocm6.2"
        index_url = "https://download.pytorch.org/whl/rocm6.2"
        rationale = "AMD ROCm backend detected; targeting ROCm 6.2 PyTorch wheels."
    elif backend == "mps":
        tag = "mps"
        index_url = None
        rationale = "Apple Silicon Metal (MPS) uses standard PyPI PyTorch wheels."
    else:
        tag = "cpu"
        index_url = "https://download.pytorch.org/whl/cpu"
        rationale = "No GPU backend detected; recommending lightweight CPU wheels."

    if use_uv:
        base = "uv pip install"
        if target_python:
            base += f" --python {target_python}"
    elif target_python:
        base = f"{target_python} -m pip install"
    else:
        base = "pip install"

    cmd = f"{base} {pkg_str}"
    if index_url:
        cmd += f" --index-url {index_url}"

    return InstallRecommendation(
        backend=backend,
        wheel_tag=tag,
        index_url=index_url,
        command=cmd,
        rationale=rationale,
    )
