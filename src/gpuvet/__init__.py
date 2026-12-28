"""gpuvet: Local GPU environment doctor, snapshot/diff debugger, self-healer, and pytest guard."""

__version__ = "1.0.0"

from gpuvet.bench_bandwidth import (  # noqa: E402
    BandwidthScore,
    evaluate_bandwidth,
    lookup_rated_vram_bandwidth,
    theoretical_pcie_bandwidth_gbps,
)
from gpuvet.completions import DEFAULT_SUBCOMMANDS, generate_completion  # noqa: E402
from gpuvet.config import ConfigValidationError, GPUVetConfig, load_config  # noqa: E402
from gpuvet.doctor.baseline import (  # noqa: E402
    BaselineComparison,
    filter_findings,
    load_baseline_keys,
    save_baseline,
)
from gpuvet.doctor.catalog import RuleSpec, get_rule, list_rules  # noqa: E402
from gpuvet.doctor.hardware_health import (  # noqa: E402
    GPUHardwareHealth,
    evaluate_hardware_health,
    probe_hardware_health,
)
from gpuvet.doctor.installer import (  # noqa: E402
    InstallRecommendation,
    recommend_torch_install,
)
from gpuvet.doctor.ml_compat import evaluate_ml_compatibility  # noqa: E402
from gpuvet.env_sanitizer import SanitizedEnvPlan, build_sanitized_env  # noqa: E402
from gpuvet.env_scanner import EnvMatrixReport, VenvGPUSummary, scan_env_matrix  # noqa: E402
from gpuvet.health_score import HealthScoreReport, compute_health_score  # noqa: E402
from gpuvet.lockfile import LockVerifyReport, verify_lockfile, write_lockfile  # noqa: E402
from gpuvet.precision_audit import PrecisionSupportReport, audit_precision_support  # noqa: E402
from gpuvet.pytest_plugin.determinism import (  # noqa: E402
    DeterminismCheckReport,
    audit_determinism_env,
    format_vram_leak_message,
)
from gpuvet.runtime_heal import (  # noqa: E402
    RecoveryEvent,
    RuntimeHealReport,
    run_with_self_heal,
    self_heal,
)
from gpuvet.support_bundle import BundleManifest, create_support_bundle  # noqa: E402
from gpuvet.vram_estimator import VRAMEstimate, estimate_vram  # noqa: E402

__all__ = [
    "BandwidthScore",
    "BaselineComparison",
    "BundleManifest",
    "ConfigValidationError",
    "DeterminismCheckReport",
    "EnvMatrixReport",
    "GPUHardwareHealth",
    "DEFAULT_SUBCOMMANDS",
    "GPUVetConfig",
    "HealthScoreReport",
    "InstallRecommendation",
    "LockVerifyReport",
    "PrecisionSupportReport",
    "RecoveryEvent",
    "RuleSpec",
    "RuntimeHealReport",
    "SanitizedEnvPlan",
    "VRAMEstimate",
    "VenvGPUSummary",
    "__version__",
    "audit_determinism_env",
    "audit_precision_support",
    "build_sanitized_env",
    "compute_health_score",
    "create_support_bundle",
    "estimate_vram",
    "evaluate_bandwidth",
    "evaluate_hardware_health",
    "evaluate_ml_compatibility",
    "filter_findings",
    "format_vram_leak_message",
    "generate_completion",
    "get_rule",
    "list_rules",
    "load_baseline_keys",
    "load_config",
    "lookup_rated_vram_bandwidth",
    "probe_hardware_health",
    "recommend_torch_install",
    "run_with_self_heal",
    "save_baseline",
    "scan_env_matrix",
    "self_heal",
    "theoretical_pcie_bandwidth_gbps",
    "verify_lockfile",
    "write_lockfile",
]
