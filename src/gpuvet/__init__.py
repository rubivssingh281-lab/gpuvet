"""gpuvet: Local GPU environment doctor, snapshot/diff debugger, self-healer, and pytest guard."""

__version__ = "0.7.0"

from gpuvet.config import ConfigValidationError, GPUVetConfig, load_config  # noqa: E402
from gpuvet.doctor.baseline import (  # noqa: E402
    BaselineComparison,
    filter_findings,
    load_baseline_keys,
    save_baseline,
)
from gpuvet.doctor.hardware_health import (  # noqa: E402
    GPUHardwareHealth,
    evaluate_hardware_health,
    probe_hardware_health,
)
from gpuvet.env_sanitizer import SanitizedEnvPlan, build_sanitized_env  # noqa: E402
from gpuvet.lockfile import LockVerifyReport, verify_lockfile, write_lockfile  # noqa: E402
from gpuvet.precision_audit import PrecisionSupportReport, audit_precision_support  # noqa: E402
from gpuvet.runtime_heal import (  # noqa: E402
    RecoveryEvent,
    RuntimeHealReport,
    run_with_self_heal,
    self_heal,
)
from gpuvet.support_bundle import BundleManifest, create_support_bundle  # noqa: E402
from gpuvet.vram_estimator import VRAMEstimate, estimate_vram  # noqa: E402

__all__ = [
    "BaselineComparison",
    "BundleManifest",
    "ConfigValidationError",
    "GPUHardwareHealth",
    "GPUVetConfig",
    "LockVerifyReport",
    "PrecisionSupportReport",
    "RecoveryEvent",
    "RuntimeHealReport",
    "SanitizedEnvPlan",
    "VRAMEstimate",
    "__version__",
    "audit_precision_support",
    "build_sanitized_env",
    "create_support_bundle",
    "estimate_vram",
    "evaluate_hardware_health",
    "filter_findings",
    "load_baseline_keys",
    "load_config",
    "probe_hardware_health",
    "run_with_self_heal",
    "save_baseline",
    "self_heal",
    "verify_lockfile",
    "write_lockfile",
]
