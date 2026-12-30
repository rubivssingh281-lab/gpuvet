"""Windows GPU display TDR timeout and HAGS (HwSchMode) stability advisor."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class WindowsDisplayConfig:
    tdr_delay_seconds: int | None = None
    tdr_level: int | None = None
    hw_sch_mode: int | None = None  # 2 = HAGS enabled, 1 = disabled


@dataclass(slots=True)
class WindowsDisplayReport:
    ok: bool
    advisories: list[str] = field(default_factory=list)
    reg_hint: str | None = None


def evaluate_windows_display(config: WindowsDisplayConfig) -> WindowsDisplayReport:
    """Evaluate Windows TDR timeout and Hardware-Accelerated GPU Scheduling settings."""
    advisories: list[str] = []
    reg_hint: str | None = None

    # Windows default TdrDelay is 2 seconds when unset, which kills heavy CUDA kernels.
    effective_tdr = 2 if config.tdr_delay_seconds is None else config.tdr_delay_seconds
    if effective_tdr < 8:
        advisories.append(
            f"Windows TdrDelay is {effective_tdr}s (recommended >= 10s for long CUDA kernels). "
            "Short TDR timeouts can trigger 'CUDA error: the launch timed out and was terminated' "
            "or nvlddmkm driver resets during large training steps."
        )
        reg_hint = (
            "reg add HKLM\\System\\CurrentControlSet\\Control\\GraphicsDrivers "
            "/v TdrDelay /t REG_DWORD /d 10 /f"
        )

    if config.tdr_level == 0:
        advisories.append(
            "TdrLevel=0 disables Windows GPU hang recovery completely. "
            "Prefer TdrLevel=3 (default recovery) paired with a higher TdrDelay."
        )

    if config.hw_sch_mode == 2:
        advisories.append(
            "Hardware-Accelerated GPU Scheduling (HAGS) is enabled (HwSchMode=2). "
            "Great for gaming frame generation, though some multi-process CUDA workloads "
            "report lower jitter with HAGS disabled."
        )

    return WindowsDisplayReport(ok=effective_tdr >= 8, advisories=advisories, reg_hint=reg_hint)
