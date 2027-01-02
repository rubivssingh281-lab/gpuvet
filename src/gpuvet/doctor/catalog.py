"""Offline diagnostic rule catalog (GPUVET000-GPUVET019) for explain and docs."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RuleSpec:
    code: str
    category: str
    default_severity: str
    title: str
    summary: str
    remediation: str
    platforms: tuple[str, ...] = ("windows", "linux", "macos")


_RULES: tuple[RuleSpec, ...] = (
    RuleSpec(
        code="GPUVET000",
        category="status",
        default_severity="ok",
        title="Healthy GPU environment",
        summary="No driver, wheel, DLL, container, PCIe, or ABI conflicts were detected.",
        remediation="No action required.",
    ),
    RuleSpec(
        code="GPUVET001",
        category="wheels",
        default_severity="error",
        title="CPU-only PyTorch installed on GPU hardware",
        summary="A CUDA/ROCm GPU is present, but installed torch lacks GPU acceleration.",
        remediation="Reinstall torch using the matching wheel index (`gpuvet install-cmd`).",
        platforms=("windows", "linux"),
    ),
    RuleSpec(
        code="GPUVET002",
        category="wheels",
        default_severity="error",
        title="PyTorch CUDA version exceeds driver max CUDA",
        summary="Installed torch targets a newer CUDA runtime than the GPU driver supports.",
        remediation="Update the GPU driver or install a compatible CUDA wheel tag.",
        platforms=("windows", "linux"),
    ),
    RuleSpec(
        code="GPUVET003",
        category="wheels",
        default_severity="warn",
        title="Mixed CUDA wheel generations detected",
        summary="Multiple NVIDIA runtime wheel families (e.g. cu11 and cu12) coexist in one env.",
        remediation="Align all torch and nvidia-* wheels to a single CUDA major version.",
        platforms=("windows", "linux"),
    ),
    RuleSpec(
        code="GPUVET004",
        category="toolchain",
        default_severity="warn",
        title="System nvcc differs from torch.version.cuda",
        summary="Compiling custom CUDA C++ extensions may fail due to toolkit mismatch.",
        remediation="Align CUDA_HOME/nvcc with torch.version.cuda before building extensions.",
        platforms=("windows", "linux"),
    ),
    RuleSpec(
        code="GPUVET006",
        category="native",
        default_severity="error",
        title="Missing native DLL or shared library dependency",
        summary="A PyTorch native library imports an unresolved MSVC/CUDA/cuDNN binary.",
        remediation="Install the missing VC++ Redistributable or matching CUDA runtime wheel.",
        platforms=("windows", "linux"),
    ),
    RuleSpec(
        code="GPUVET007",
        category="native",
        default_severity="warn",
        title="Shadowed CUDA/cuDNN DLLs on PATH",
        summary="Another CUDA/cuDNN directory appears before torch/lib on PATH or LD_LIBRARY_PATH.",
        remediation="Run `gpuvet sanitize` for an isolated launcher script without global edits.",
        platforms=("windows", "linux"),
    ),
    RuleSpec(
        code="GPUVET008",
        category="architecture",
        default_severity="error",
        title="GPU architecture requires newer PyTorch CUDA wheel",
        summary="Blackwell (sm_120) GPUs require cu128+ PyTorch wheels for native kernels.",
        remediation="Install torch built with `+cu128` (`gpuvet install-cmd --uv`).",
        platforms=("windows", "linux"),
    ),
    RuleSpec(
        code="GPUVET009",
        category="driver",
        default_severity="warn",
        title="GPU driver branch approaching or past EOL",
        summary="Installed driver branch has reached or nears its official end-of-support window.",
        remediation="Plan a driver upgrade to a supported branch (reboot may be required).",
        platforms=("windows", "linux"),
    ),
    RuleSpec(
        code="GPUVET011",
        category="rocm",
        default_severity="error",
        title="ROCm runtime or wheel mismatch",
        summary="AMD GPU detected with CPU-only, CUDA, or mismatched ROCm PyTorch wheel.",
        remediation="Install the matching ROCm PyTorch wheel (`gpuvet install-cmd`).",
        platforms=("linux",),
    ),
    RuleSpec(
        code="GPUVET012",
        category="container",
        default_severity="error",
        title="WSL2 native Linux NVIDIA driver conflict",
        summary="A native Linux driver inside WSL2 overrides the Windows host libcuda.so.1 bridge.",
        remediation="Remove the Linux NVIDIA driver inside WSL2 and keep only the host driver.",
        platforms=("linux",),
    ),
    RuleSpec(
        code="GPUVET013",
        category="container",
        default_severity="error",
        title="Container missing /dev/nvidia* GPU passthrough",
        summary="NVIDIA_VISIBLE_DEVICES is set inside a container, but device nodes are absent.",
        remediation="Launch Docker with `--gpus all` and verify nvidia-container-toolkit.",
        platforms=("linux",),
    ),
    RuleSpec(
        code="GPUVET014",
        category="hardware",
        default_severity="warn",
        title="PCIe link width or generation downgrade",
        summary="Active PCIe width/gen is lower than maximum (width drop warns; idle gen is info).",
        remediation="Reseat GPU/riser or verify BIOS PCIe lane bifurcation and load behavior.",
        platforms=("windows", "linux"),
    ),
    RuleSpec(
        code="GPUVET015",
        category="hardware",
        default_severity="error",
        title="Uncorrected GPU ECC memory errors",
        summary="DRAM reported uncorrected volatile or aggregate ECC faults.",
        remediation="Inspect `nvidia-smi -q -d ECC,PAGE_RETIREMENT` and schedule drain/RMA.",
        platforms=("windows", "linux"),
    ),
    RuleSpec(
        code="GPUVET016",
        category="hardware",
        default_severity="info",
        title="Resizable BAR (ReBAR) appears disabled",
        summary="BAR1 window is <= 256 MiB on a GPU with >= 4 GiB VRAM.",
        remediation="Enable Above 4G Decoding and Resizable BAR in BIOS if supported.",
        platforms=("windows", "linux"),
    ),
    RuleSpec(
        code="GPUVET017",
        category="compat",
        default_severity="error",
        title="NumPy 2.x ABI mismatch with PyTorch < 2.3",
        summary="NumPy 2.x breaks C-API compatibility with PyTorch versions prior to 2.3.",
        remediation='Pin `pip install "numpy<2"` or upgrade PyTorch to >= 2.3.',
    ),
    RuleSpec(
        code="GPUVET018",
        category="compat",
        default_severity="error",
        title="PyTorch companion wheel CUDA tag mismatch",
        summary="torchvision or torchaudio uses a different local CUDA tag than torch.",
        remediation="Reinstall torch, torchvision, and torchaudio from the same index URL.",
        platforms=("windows", "linux"),
    ),
    RuleSpec(
        code="GPUVET019",
        category="compat",
        default_severity="warn",
        title="ML extension platform or backend advisory",
        summary="GPU-only extensions paired with CPU torch or unofficial Windows wheels.",
        remediation="Install GPU-enabled torch or verify matching Python/torch/CUDA wheel ABI.",
    ),
    RuleSpec(
        code="GPUVET020",
        category="compat",
        default_severity="error",
        title="ONNX Runtime CPU/GPU package conflict or CPU fallback",
        summary="Both onnxruntime and onnxruntime-gpu coexist, or CPU-only ORT is on CUDA.",
        remediation="Uninstall onnxruntime and reinstall onnxruntime-gpu cleanly.",
        platforms=("windows", "linux"),
    ),
    RuleSpec(
        code="GPUVET021",
        category="compat",
        default_severity="warn",
        title="TensorRT wheel installed without CUDA GPU backend",
        summary="tensorrt is installed on a host where the active GPU backend is not CUDA.",
        remediation="Remove tensorrt or run on an NVIDIA CUDA host.",
        platforms=("windows", "linux"),
    ),
    RuleSpec(
        code="GPUVET022",
        category="compat",
        default_severity="error",
        title="Compiled GPU kernel architecture or OS incompatibility",
        summary="flash-attn on pre-Ampere (< sm_80) GPUs or Linux-only triton on Windows.",
        remediation="Uninstall incompatible kernel wheels or install triton-windows on Windows.",
        platforms=("windows", "linux"),
    ),
    RuleSpec(
        code="GPUVET023",
        category="compat",
        default_severity="error",
        title="Compiled kernel wheel CUDA ABI mismatch with PyTorch",
        summary="xformers, flash-attn, bitsandbytes, or vllm built for a different CUDA major ABI.",
        remediation="Reinstall the kernel extension matching your installed PyTorch CUDA tag.",
        platforms=("windows", "linux"),
    ),
    RuleSpec(
        code="GPUVET024",
        category="compat",
        default_severity="warn",
        title="JAX CPU fallback or CUDA driver major mismatch",
        summary="CPU-only jax installed on a CUDA host or jax-cuda12-plugin on a CUDA 11 driver.",
        remediation='Install `pip install -U "jax[cuda12]"` or upgrade the NVIDIA driver.',
        platforms=("windows", "linux"),
    ),
    RuleSpec(
        code="GPUVET025",
        category="compat",
        default_severity="error",
        title="CuPy CUDA package conflict or non-CUDA host install",
        summary="Both cupy-cuda11x and cupy-cuda12x coexist, or CuPy CUDA wheel is on non-CUDA.",
        remediation="Uninstall conflicting cupy-cuda* wheels and keep one CUDA tag.",
        platforms=("windows", "linux"),
    ),
)

_BY_CODE: dict[str, RuleSpec] = {r.code: r for r in _RULES}


def list_rules(*, category: str | None = None) -> list[RuleSpec]:
    """Return all registered diagnostic rules, optionally filtered by category."""
    if not category:
        return list(_RULES)
    needle = category.strip().lower()
    return [r for r in _RULES if r.category == needle]


def get_rule(code: str) -> RuleSpec | None:
    """Lookup a diagnostic rule specification by code (case-insensitive)."""
    return _BY_CODE.get(code.strip().upper())
