"""Core data models shared across doctor, fingerprint, snapshot, heal, and pytest."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

Severity = Literal["ok", "info", "warn", "error"]
BackendKind = Literal["cuda", "rocm", "mps", "cpu"]


@dataclass(slots=True)
class GPUDevice:
    index: int
    name: str
    vendor: str
    vram_total_mb: int | None = None
    vram_used_mb: int | None = None
    temperature_c: int | None = None
    power_draw_w: float | None = None
    compute_capability: str | None = None


@dataclass(slots=True)
class WheelInfo:
    name: str
    version: str
    local_tag: str | None = None  # e.g. "cu124", "rocm6.2", "cpu"
    cuda_version: str | None = None  # e.g. "12.4"
    location: str | None = None


@dataclass(slots=True)
class DLLCheckResult:
    binary_path: str
    imports: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    resolved: dict[str, str] = field(default_factory=dict)
    shadowed: dict[str, list[str]] = field(default_factory=dict)
    error: str | None = None


@dataclass(slots=True)
class DiagnosticFinding:
    code: str
    severity: Severity
    title: str
    detail: str
    fix_command: str | None = None
    auto_fixable: bool = False
    requires_reboot: bool = False


@dataclass(slots=True)
class Fingerprint:
    schema_version: str
    timestamp_utc: str
    os_name: str
    os_release: str
    python_version: str
    backend: BackendKind
    driver_version: str | None = None
    driver_max_cuda: str | None = None
    nvcc_version: str | None = None
    cudnn_version: str | None = None
    msvc_runtime: str | None = None
    devices: list[GPUDevice] = field(default_factory=list)
    wheels: list[WheelInfo] = field(default_factory=list)
    dll_checks: list[DLLCheckResult] = field(default_factory=list)
    findings: list[DiagnosticFinding] = field(default_factory=list)
    budget_file_present: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Fingerprint:
        return cls(
            schema_version=data.get("schema_version", "1.0"),
            timestamp_utc=data.get("timestamp_utc", ""),
            os_name=data.get("os_name", ""),
            os_release=data.get("os_release", ""),
            python_version=data.get("python_version", ""),
            backend=data.get("backend", "cpu"),
            driver_version=data.get("driver_version"),
            driver_max_cuda=data.get("driver_max_cuda"),
            nvcc_version=data.get("nvcc_version"),
            cudnn_version=data.get("cudnn_version"),
            msvc_runtime=data.get("msvc_runtime"),
            devices=[GPUDevice(**d) for d in data.get("devices", [])],
            wheels=[WheelInfo(**w) for w in data.get("wheels", [])],
            dll_checks=[DLLCheckResult(**c) for c in data.get("dll_checks", [])],
            findings=[DiagnosticFinding(**f) for f in data.get("findings", [])],
            budget_file_present=bool(data.get("budget_file_present", False)),
        )


@dataclass(slots=True)
class BudgetRule:
    vram_limit_mb: float | None = None
    max_leak_mb: float | None = None
    frag_max: float | None = None
    frag_min_reserved_mb: float = 64.0
    max_alloc_retries: int | None = None
    forbid_cpu_fallback: bool = False
