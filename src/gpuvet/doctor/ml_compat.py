"""Pure-Python ML ecosystem ABI and dependency compatibility auditor."""

from __future__ import annotations

import platform
import re

from gpuvet.models import DiagnosticFinding, WheelInfo

_SEMVER_RE = re.compile(r"^(\d+)\.(\d+)(?:\.(\d+))?")


def _parse_major_minor(version: str) -> tuple[int, int] | None:
    match = _SEMVER_RE.match(version.strip())
    if not match:
        return None
    return (int(match.group(1)), int(match.group(2)))


def evaluate_ml_compatibility(
    wheels: list[WheelInfo],
    *,
    os_name: str | None = None,
) -> list[DiagnosticFinding]:
    """Audit installed ML packages for known ABI crashes and version skew."""
    active_os = os_name or platform.system()
    by_name = {w.name.lower().replace("_", "-"): w for w in wheels}
    findings: list[DiagnosticFinding] = []

    torch_w = by_name.get("torch")
    numpy_w = by_name.get("numpy")
    torch_mm = _parse_major_minor(torch_w.version) if torch_w else None
    numpy_mm = _parse_major_minor(numpy_w.version) if numpy_w else None

    if torch_w and numpy_w and torch_mm and numpy_mm and numpy_mm[0] >= 2 and torch_mm < (2, 3):
        findings.append(
            DiagnosticFinding(
                code="GPUVET017",
                severity="error",
                title="NumPy 2.x ABI mismatch with PyTorch < 2.3",
                detail=(
                    f"Installed numpy=={numpy_w.version} is incompatible with "
                    f"torch=={torch_w.version} (NumPy 2.x support landed in PyTorch 2.3+)."
                ),
                fix_command='pip install "numpy<2"',
                auto_fixable=True,
            )
        )

    if torch_w and torch_w.local_tag:
        for companion_name in ("torchvision", "torchaudio"):
            comp = by_name.get(companion_name)
            if not comp or not comp.local_tag:
                continue
            if comp.local_tag != torch_w.local_tag:
                findings.append(
                    DiagnosticFinding(
                        code="GPUVET018",
                        severity="error",
                        title=f"PyTorch / {companion_name} CUDA tag mismatch",
                        detail=(
                            f"torch=={torch_w.version} uses +{torch_w.local_tag} while "
                            f"{companion_name}=={comp.version} uses +{comp.local_tag}. "
                            "Mixed runtime tags trigger missing symbol or CUDA load errors."
                        ),
                        fix_command=(
                            f"pip install --force-reinstall torch {companion_name} "
                            f"--index-url https://download.pytorch.org/whl/{torch_w.local_tag}"
                        ),
                        auto_fixable=True,
                    )
                )

    if torch_w and torch_w.local_tag == "cpu":
        for gpu_pkg in ("bitsandbytes", "flash-attn", "xformers", "triton"):
            if gpu_pkg in by_name:
                findings.append(
                    DiagnosticFinding(
                        code="GPUVET019",
                        severity="warn",
                        title=f"{gpu_pkg} installed alongside CPU-only PyTorch",
                        detail=(
                            f"{gpu_pkg}=={by_name[gpu_pkg].version} expects a GPU-enabled "
                            f"torch build, but torch=={torch_w.version} is CPU-only."
                        ),
                        auto_fixable=False,
                    )
                )

    if active_os == "Windows" and "flash-attn" in by_name:
        findings.append(
            DiagnosticFinding(
                code="GPUVET019",
                severity="info",
                title="flash-attn on Windows uses unofficial/community wheels",
                detail=(
                    f"Detected flash-attn=={by_name['flash-attn'].version} on Windows. "
                    "Verify the wheel matches your exact Python minor version, torch minor "
                    "version, and CUDA ABI tag if imports fail."
                ),
                auto_fixable=False,
            )
        )

    return findings
