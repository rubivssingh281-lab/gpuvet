"""Persistent JSONL benchmark history store and driver/thermal regression detector."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

DEFAULT_BENCH_HISTORY_PATH = Path(".gpuvet") / "bench_history.jsonl"


@dataclass(slots=True)
class MetricDelta:
    metric: str
    baseline: float
    current: float
    delta_pct: float
    regressed: bool
    unit: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class BenchRegressionReport:
    baseline_timestamp: str
    current_timestamp: str
    profile: str
    has_regression: bool
    deltas: list[MetricDelta] = field(default_factory=list)
    summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "baseline_timestamp": self.baseline_timestamp,
            "current_timestamp": self.current_timestamp,
            "profile": self.profile,
            "has_regression": self.has_regression,
            "deltas": [d.to_dict() for d in self.deltas],
            "summary": self.summary,
        }

    def format_text(self) -> str:
        lines = [
            f"Benchmark Regression Check ({self.profile}): "
            f"{'REGRESSION DETECTED' if self.has_regression else 'NO REGRESSION'}",
            f"  Baseline: {self.baseline_timestamp} -> Current: {self.current_timestamp}",
        ]
        for d in self.deltas:
            flag = " [REGRESSED]" if d.regressed else ""
            lines.append(
                f"  - {d.metric}: {d.baseline:.2f} -> {d.current:.2f} {d.unit} "
                f"({d.delta_pct:+.1f}%){flag}"
            )
        if self.summary:
            lines.append(f"  Summary: {self.summary}")
        return "\n".join(lines)


def record_bench_run(
    payload: dict[str, Any],
    *,
    profile: str,
    history_path: Path = DEFAULT_BENCH_HISTORY_PATH,
) -> Path:
    """Append a normalized benchmark run record to the JSONL history file."""
    history_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "profile": profile,
        "metrics": _extract_key_metrics(payload),
        "device_name": str(payload.get("device_name") or "Unknown GPU"),
    }
    with history_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")
    return history_path


def load_bench_history(
    history_path: Path = DEFAULT_BENCH_HISTORY_PATH,
    *,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Load recent benchmark history entries (newest first)."""
    if not history_path.is_file():
        return []
    items: list[dict[str, Any]] = []
    for line in history_path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw:
            continue
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            items.append(parsed)
    items.reverse()
    return items[: max(1, limit)]


def _extract_key_metrics(payload: dict[str, Any]) -> dict[str, float]:
    """Pull flat numeric metrics from either a quick bench or hardware suite dict."""
    metrics: dict[str, float] = {}
    for key in ("tflops", "tflops_per_watt", "avg_watts"):
        val = payload.get(key)
        if isinstance(val, (int, float)) and val > 0:
            metrics[key] = float(val)

    ai = payload.get("ai")
    if isinstance(ai, dict):
        for k, out_k in (
            ("fp16_tflops", "ai_fp16_tflops"),
            ("bf16_tflops", "ai_bf16_tflops"),
            ("vram_bandwidth_gbs", "vram_bandwidth_gbs"),
        ):
            v = ai.get(k)
            if isinstance(v, (int, float)) and v > 0:
                metrics[out_k] = float(v)

    gaming = payload.get("gaming")
    if isinstance(gaming, dict):
        for k, out_k in (
            ("avg_fps", "gaming_avg_fps"),
            ("p1_low_fps", "gaming_p1_low_fps"),
        ):
            v = gaming.get(k)
            if isinstance(v, (int, float)) and v > 0:
                metrics[out_k] = float(v)

    tel = payload.get("telemetry")
    if isinstance(tel, dict):
        peak_t = tel.get("peak_temp_c")
        if isinstance(peak_t, (int, float)) and peak_t > 0:
            metrics["peak_temp_c"] = float(peak_t)

    return metrics


_METRIC_SPECS: dict[str, tuple[str, bool]] = {
    # metric_key: (unit, higher_is_better)
    "tflops": ("TFLOPS", True),
    "tflops_per_watt": ("TFLOPS/W", True),
    "ai_fp16_tflops": ("TFLOPS", True),
    "ai_bf16_tflops": ("TFLOPS", True),
    "vram_bandwidth_gbs": ("GB/s", True),
    "gaming_avg_fps": ("FPS", True),
    "gaming_p1_low_fps": ("FPS", True),
    "peak_temp_c": ("°C", False),
}


def compare_bench_runs(
    baseline: dict[str, Any],
    current: dict[str, Any],
    *,
    regression_threshold_pct: float = 10.0,
) -> BenchRegressionReport:
    """Compare two benchmark history records and flag significant performance regressions."""
    b_metrics = baseline.get("metrics") or {}
    c_metrics = current.get("metrics") or {}
    deltas: list[MetricDelta] = []
    regressed_names: list[str] = []

    for key, (unit, higher_is_better) in _METRIC_SPECS.items():
        if key not in b_metrics or key not in c_metrics:
            continue
        b_val = float(b_metrics[key])
        c_val = float(c_metrics[key])
        if b_val <= 0:
            continue
        pct = ((c_val - b_val) / b_val) * 100.0
        regressed = (
            pct <= -regression_threshold_pct
            if higher_is_better
            else pct >= regression_threshold_pct
        )
        if regressed:
            regressed_names.append(key)
        deltas.append(
            MetricDelta(
                metric=key,
                baseline=round(b_val, 3),
                current=round(c_val, 3),
                delta_pct=round(pct, 2),
                regressed=regressed,
                unit=unit,
            )
        )

    has_reg = bool(regressed_names)
    summary = (
        f"Regressed metrics (>={regression_threshold_pct:.0f}%): {', '.join(regressed_names)}."
        if has_reg
        else "All tracked benchmark metrics are within normal variance."
    )
    return BenchRegressionReport(
        baseline_timestamp=str(baseline.get("timestamp_utc") or ""),
        current_timestamp=str(current.get("timestamp_utc") or ""),
        profile=str(current.get("profile") or baseline.get("profile") or "quick"),
        has_regression=has_reg,
        deltas=deltas,
        summary=summary,
    )
