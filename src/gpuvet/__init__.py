"""gpuvet: Local GPU environment doctor, snapshot/diff debugger, self-healer, and pytest guard."""

from gpuvet.runtime_heal import RecoveryEvent, RuntimeHealReport, run_with_self_heal, self_heal

__version__ = "0.4.0"

__all__ = [
    "RecoveryEvent",
    "RuntimeHealReport",
    "__version__",
    "run_with_self_heal",
    "self_heal",
]
