"""GPU power limit, laptop TGP mode, and thermal/power throttling advisor."""

from __future__ import annotations

from dataclasses import dataclass, field

from gpuvet.backends.base import CommandRunner, default_command_runner

_POWER_QUERY_FIELDS = (
    "index,name,power.draw,power.limit,power.default_limit,power.max_limit,"
    "temperature.gpu,clocks_throttle_reasons.hw_thermal_slowdown,"
    "clocks_throttle_reasons.sw_power_cap"
)


@dataclass(slots=True)
class GPUPowerSnapshot:
    index: int
    name: str
    power_draw_w: float | None = None
    power_limit_w: float | None = None
    default_limit_w: float | None = None
    max_limit_w: float | None = None
    temperature_c: int | None = None
    hw_thermal_slowdown: bool = False
    sw_power_cap: bool = False


@dataclass(slots=True)
class PowerProfileReport:
    snapshots: list[GPUPowerSnapshot]
    verdict: str
    advisories: list[str] = field(default_factory=list)


def _to_float(raw: str) -> float | None:
    cleaned = raw.strip()
    if cleaned in {"", "N/A", "[N/A]", "[Not Supported]"}:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def _to_int(raw: str) -> int | None:
    val = _to_float(raw)
    return int(round(val)) if val is not None else None


def _to_active(raw: str) -> bool:
    return raw.strip().lower() == "active"


def parse_power_csv(csv_text: str) -> list[GPUPowerSnapshot]:
    """Parse ``nvidia-smi --query-gpu=... --format=csv,noheader,nounits`` output."""
    snapshots: list[GPUPowerSnapshot] = []
    for line in csv_text.splitlines():
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 9:
            continue
        idx = _to_int(parts[0])
        if idx is None:
            continue
        snapshots.append(
            GPUPowerSnapshot(
                index=idx,
                name=parts[1],
                power_draw_w=_to_float(parts[2]),
                power_limit_w=_to_float(parts[3]),
                default_limit_w=_to_float(parts[4]),
                max_limit_w=_to_float(parts[5]),
                temperature_c=_to_int(parts[6]),
                hw_thermal_slowdown=_to_active(parts[7]),
                sw_power_cap=_to_active(parts[8]),
            )
        )
    return snapshots


def probe_power_snapshots(*, runner: CommandRunner | None = None) -> list[GPUPowerSnapshot]:
    """Query live GPU power and throttle telemetry via ``nvidia-smi``."""
    run = runner or default_command_runner
    rc, stdout, _ = run(
        [
            "nvidia-smi",
            f"--query-gpu={_POWER_QUERY_FIELDS}",
            "--format=csv,noheader,nounits",
        ]
    )
    if rc != 0 or not stdout.strip():
        return []
    return parse_power_csv(stdout)


def evaluate_power_profile(snapshots: list[GPUPowerSnapshot]) -> PowerProfileReport:
    """Assess laptop TGP caps, power-limit headroom, and thermal throttling."""
    if not snapshots:
        return PowerProfileReport(
            snapshots=[],
            verdict="unavailable",
            advisories=["No NVIDIA power telemetry available."],
        )

    advisories: list[str] = []
    severe = False
    warn = False

    for snap in snapshots:
        label = f"GPU {snap.index} ({snap.name})"
        if snap.hw_thermal_slowdown or (
            snap.temperature_c is not None and snap.temperature_c >= 87
        ):
            severe = True
            advisories.append(
                f"{label} is thermally throttling ({snap.temperature_c}°C). "
                "Improve airflow, clean vents, or raise fan curve before long runs."
            )

        if (
            snap.power_limit_w is not None
            and snap.max_limit_w is not None
            and snap.max_limit_w > 0
            and (snap.power_limit_w / snap.max_limit_w) < 0.70
        ):
            warn = True
            pct = round((snap.power_limit_w / snap.max_limit_w) * 100.0, 1)
            advisories.append(
                f"{label} power limit is capped at {snap.power_limit_w:.0f}W "
                f"({pct}% of {snap.max_limit_w:.0f}W max). Switch out of Quiet/Battery "
                "mode to Performance/Balanced for full AI & gaming throughput."
            )

        if snap.sw_power_cap:
            warn = True
            advisories.append(
                f"{label} reports active SW Power Cap. Raising the power target or "
                "using AC power will prevent boost clock drops."
            )

    verdict = "throttled" if severe else ("capped" if warn else "optimal")
    return PowerProfileReport(snapshots=snapshots, verdict=verdict, advisories=advisories)
