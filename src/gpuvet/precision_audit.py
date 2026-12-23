"""Hardware precision, AMP dtype, FlashAttention, and determinism compatibility auditor."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class PrecisionSupportReport:
    backend: str
    architecture: str
    compute_capability: str
    fp64: bool
    tf32: bool
    bf16: bool
    fp16: bool
    fp8: bool
    fp4: bool
    flash_attn_2: bool
    flash_attn_3: bool
    recommended_amp_dtype: str
    pytorch_flags: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def format_text(self) -> str:
        flags = [
            ("FP64", self.fp64),
            ("TF32", self.tf32),
            ("BF16", self.bf16),
            ("FP16", self.fp16),
            ("FP8", self.fp8),
            ("FP4", self.fp4),
            ("FlashAttn-2", self.flash_attn_2),
            ("FlashAttn-3", self.flash_attn_3),
        ]
        caps = " | ".join(f"{k}: {'YES' if v else 'no'}" for k, v in flags)
        lines = [
            f"Precision Matrix ({self.backend.upper()} · {self.architecture} · "
            f"{self.compute_capability})",
            f"  {caps}",
            f"  Recommended AMP dtype: {self.recommended_amp_dtype}",
        ]
        if self.pytorch_flags:
            lines.append("  Recommended PyTorch setup:")
            for line in self.pytorch_flags:
                lines.append(f"    {line}")
        for w in self.warnings:
            lines.append(f"  WARN: {w}")
        return "\n".join(lines)


def _parse_sm_tuple(cc: str | None) -> tuple[int, int] | None:
    if not cc:
        return None
    cleaned = cc.strip().lower().removeprefix("sm_")
    if "." in cleaned:
        parts = cleaned.split(".", 1)
        if parts[0].isdigit() and parts[1].isdigit():
            return int(parts[0]), int(parts[1])
    if cleaned.isdigit() and len(cleaned) >= 2:
        return int(cleaned[:-1]), int(cleaned[-1])
    return None


def _arch_name_for_sm(major: int, minor: int) -> str:
    if major >= 12:
        return "Blackwell (RTX 50 / B-series)"
    if major == 10:
        return "Blackwell Datacenter"
    if major == 9:
        return "Hopper"
    if major == 8 and minor >= 9:
        return "Ada Lovelace"
    if major == 8:
        return "Ampere"
    if major == 7 and minor >= 5:
        return "Turing"
    if major == 7:
        return "Volta"
    return f"Legacy CUDA sm_{major}{minor}"


def audit_precision_support(
    *,
    backend: str = "cuda",
    compute_capability: str | None = None,
    requested_dtype: str | None = None,
    strict_determinism: bool = False,
) -> PrecisionSupportReport:
    """Audit native tensor precision support and AMP/determinism compatibility."""
    b = backend.lower()
    warnings: list[str] = []
    pytorch_flags: list[str] = []

    if b == "mps":
        fp64, tf32, bf16, fp16, fp8, fp4 = False, False, True, True, False, False
        fa2, fa3 = False, False
        arch = "Apple Silicon (Metal MPS)"
        cc_str = compute_capability or "mps"
        rec_amp = "float16 (or bfloat16 on macOS 14+)"
        warnings.append(
            "Apple MPS does not support float64 tensors; cast to float32 before .to('mps')."
        )
    elif b == "rocm":
        cc_str = (compute_capability or "gfx1100").lower()
        arch = f"AMD ROCm ({cc_str})"
        is_cdna3 = "gfx94" in cc_str
        is_cdna2 = "gfx90a" in cc_str
        fp64 = is_cdna2 or is_cdna3
        tf32 = False
        bf16 = True
        fp16 = True
        fp8 = is_cdna3
        fp4 = False
        fa2 = is_cdna2 or is_cdna3 or "gfx11" in cc_str
        fa3 = False
        rec_amp = "bfloat16"
    elif b == "cpu":
        fp64, tf32, bf16, fp16, fp8, fp4 = True, False, True, False, False, False
        fa2, fa3 = False, False
        arch = "Host CPU"
        cc_str = "cpu"
        rec_amp = "bfloat16"
        warnings.append("No GPU detected; running in CPU-only mode.")
    else:
        sm = _parse_sm_tuple(compute_capability)
        if sm is None:
            sm = (8, 0)
            cc_str = "unknown (assumed sm_80)"
        else:
            cc_str = f"sm_{sm[0]}{sm[1]}"
        major, minor = sm
        arch = _arch_name_for_sm(major, minor)
        fp64 = True
        tf32 = major >= 8
        bf16 = major >= 8
        fp16 = major >= 7
        fp8 = (major, minor) >= (8, 9)
        fp4 = major >= 10
        fa2 = major >= 8
        fa3 = major >= 9
        rec_amp = "bfloat16" if bf16 else "float16"

    if strict_determinism:
        if tf32:
            warnings.append(
                "TF32 is enabled by default on Ampere+ and introduces small numerical variance; "
                "disable TF32 for bit-reproducible runs."
            )
            pytorch_flags.append("torch.backends.cuda.matmul.allow_tf32 = False")
            pytorch_flags.append("torch.backends.cudnn.allow_tf32 = False")
        pytorch_flags.append("torch.use_deterministic_algorithms(True)")
        pytorch_flags.append("CUBLAS_WORKSPACE_CONFIG=:4096:8")
    elif tf32:
        pytorch_flags.append("torch.set_float32_matmul_precision('high')  # enables TF32")

    if requested_dtype:
        req = requested_dtype.lower()
        if req == "bf16" and not bf16:
            warnings.append(
                f"Requested bf16 is not natively accelerated on {arch} ({cc_str}); "
                "use float16 with GradScaler instead."
            )
        elif req == "fp8" and not fp8:
            warnings.append(
                f"Requested fp8 requires Ada/Hopper/Blackwell (sm_89+) or MI300; "
                f"unsupported on {arch} ({cc_str})."
            )
        elif req == "fp4" and not fp4:
            warnings.append(
                f"Requested fp4 requires Blackwell (sm_100+/sm_120); "
                f"unsupported on {arch} ({cc_str})."
            )
        elif req == "fp64" and not fp64:
            warnings.append(f"Requested fp64 is unsupported on {arch} ({cc_str}).")

    return PrecisionSupportReport(
        backend=b,
        architecture=arch,
        compute_capability=cc_str,
        fp64=fp64,
        tf32=tf32,
        bf16=bf16,
        fp16=fp16,
        fp8=fp8,
        fp4=fp4,
        flash_attn_2=fa2,
        flash_attn_3=fa3,
        recommended_amp_dtype=rec_amp,
        pytorch_flags=pytorch_flags,
        warnings=warnings,
    )
