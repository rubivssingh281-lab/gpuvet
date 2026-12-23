"""gpuvet: Local GPU environment doctor, snapshot/diff debugger, self-healer, and pytest guard."""

__version__ = "0.6.0"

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
    "BundleManifest",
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
    "run_with_self_heal",
    "self_heal",
    "verify_lockfile",
    "write_lockfile",
]
