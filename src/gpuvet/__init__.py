"""gpuvet: Local GPU environment doctor, snapshot/diff debugger, self-healer, and pytest guard."""

from gpuvet.env_sanitizer import SanitizedEnvPlan, build_sanitized_env
from gpuvet.runtime_heal import RecoveryEvent, RuntimeHealReport, run_with_self_heal, self_heal
from gpuvet.vram_estimator import VRAMEstimate, estimate_vram

__version__ = "0.5.0"

__all__ = [
    "RecoveryEvent",
    "RuntimeHealReport",
    "SanitizedEnvPlan",
    "VRAMEstimate",
    "__version__",
    "build_sanitized_env",
    "estimate_vram",
    "run_with_self_heal",
    "self_heal",
]
