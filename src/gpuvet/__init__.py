"""gpuvet: Local GPU environment doctor, snapshot/diff debugger, self-healer, and pytest guard."""

__version__ = "1.5.0"

from gpuvet.backends.xpu import XpuDeviceSummary, probe_xpu  # noqa: E402
from gpuvet.batch_planner import BatchPlan, plan_batch_size  # noqa: E402
from gpuvet.bench_bandwidth import (  # noqa: E402
    BandwidthScore,
    evaluate_bandwidth,
    lookup_rated_vram_bandwidth,
    theoretical_pcie_bandwidth_gbps,
)
from gpuvet.cache_audit import CacheAuditReport, CacheEntry, audit_ai_caches  # noqa: E402
from gpuvet.ci_templates import SUPPORTED_TEMPLATES, render_ci_template  # noqa: E402
from gpuvet.completions import DEFAULT_SUBCOMMANDS, generate_completion  # noqa: E402
from gpuvet.config import ConfigValidationError, GPUVetConfig, load_config  # noqa: E402
from gpuvet.diff_report import (  # noqa: E402
    EnvDriftSummary,
    format_drift_markdown,
    summarize_env_drift,
)
from gpuvet.distributed_audit import (  # noqa: E402
    DistributedAuditReport,
    audit_distributed_readiness,
    parse_nvlink_from_topo,
)
from gpuvet.doctor.alt_frameworks import evaluate_alt_frameworks  # noqa: E402
from gpuvet.doctor.baseline import (  # noqa: E402
    BaselineComparison,
    filter_findings,
    load_baseline_keys,
    save_baseline,
)
from gpuvet.doctor.catalog import RuleSpec, get_rule, list_rules  # noqa: E402
from gpuvet.doctor.ep_check import evaluate_execution_providers  # noqa: E402
from gpuvet.doctor.hardware_health import (  # noqa: E402
    GPUHardwareHealth,
    evaluate_hardware_health,
    probe_hardware_health,
)
from gpuvet.doctor.installer import (  # noqa: E402
    InstallRecommendation,
    recommend_torch_install,
)
from gpuvet.doctor.kernel_abi import evaluate_kernel_abi  # noqa: E402
from gpuvet.doctor.ml_compat import evaluate_ml_compatibility  # noqa: E402
from gpuvet.doctor.win_display import (  # noqa: E402
    WindowsDisplayConfig,
    WindowsDisplayReport,
    evaluate_windows_display,
)
from gpuvet.env_sanitizer import SanitizedEnvPlan, build_sanitized_env  # noqa: E402
from gpuvet.env_scanner import EnvMatrixReport, VenvGPUSummary, scan_env_matrix  # noqa: E402
from gpuvet.finetune_planner import FineTunePlan, plan_finetune_memory  # noqa: E402
from gpuvet.gguf_offload import GGUFOffloadPlan, plan_gguf_offload  # noqa: E402
from gpuvet.health_score import HealthScoreReport, compute_health_score  # noqa: E402
from gpuvet.kv_cache import KVCacheEstimate, estimate_kv_cache  # noqa: E402
from gpuvet.lockfile import LockVerifyReport, verify_lockfile, write_lockfile  # noqa: E402
from gpuvet.metrics_export import render_prometheus_metrics  # noqa: E402
from gpuvet.power_advisor import (  # noqa: E402
    GPUPowerSnapshot,
    PowerProfileReport,
    evaluate_power_profile,
    probe_power_snapshots,
)
from gpuvet.precision_audit import PrecisionSupportReport, audit_precision_support  # noqa: E402
from gpuvet.pytest_plugin.determinism import (  # noqa: E402
    DeterminismCheckReport,
    audit_determinism_env,
    format_vram_leak_message,
)
from gpuvet.report_export import (  # noqa: E402
    export_findings,
    format_findings_csv,
    format_findings_markdown_table,
)
from gpuvet.runtime_heal import (  # noqa: E402
    RecoveryEvent,
    RuntimeHealReport,
    run_with_self_heal,
    self_heal,
)
from gpuvet.schemas import (  # noqa: E402
    build_config_schema,
    build_lockfile_schema,
    render_schema_json,
)
from gpuvet.support_bundle import BundleManifest, create_support_bundle  # noqa: E402
from gpuvet.vram_estimator import VRAMEstimate, estimate_vram  # noqa: E402

__all__ = [
    "BandwidthScore",
    "BaselineComparison",
    "BatchPlan",
    "BundleManifest",
    "CacheAuditReport",
    "CacheEntry",
    "ConfigValidationError",
    "DEFAULT_SUBCOMMANDS",
    "DeterminismCheckReport",
    "DistributedAuditReport",
    "EnvDriftSummary",
    "EnvMatrixReport",
    "FineTunePlan",
    "GGUFOffloadPlan",
    "GPUHardwareHealth",
    "GPUPowerSnapshot",
    "GPUVetConfig",
    "HealthScoreReport",
    "InstallRecommendation",
    "KVCacheEstimate",
    "LockVerifyReport",
    "PowerProfileReport",
    "PrecisionSupportReport",
    "RecoveryEvent",
    "RuleSpec",
    "RuntimeHealReport",
    "SUPPORTED_TEMPLATES",
    "SanitizedEnvPlan",
    "VRAMEstimate",
    "VenvGPUSummary",
    "WindowsDisplayConfig",
    "WindowsDisplayReport",
    "XpuDeviceSummary",
    "__version__",
    "audit_ai_caches",
    "audit_determinism_env",
    "audit_distributed_readiness",
    "audit_precision_support",
    "build_config_schema",
    "build_lockfile_schema",
    "build_sanitized_env",
    "compute_health_score",
    "create_support_bundle",
    "estimate_kv_cache",
    "estimate_vram",
    "evaluate_alt_frameworks",
    "evaluate_bandwidth",
    "evaluate_execution_providers",
    "evaluate_hardware_health",
    "evaluate_kernel_abi",
    "evaluate_ml_compatibility",
    "evaluate_power_profile",
    "evaluate_windows_display",
    "export_findings",
    "filter_findings",
    "format_drift_markdown",
    "format_findings_csv",
    "format_findings_markdown_table",
    "format_vram_leak_message",
    "generate_completion",
    "get_rule",
    "list_rules",
    "load_baseline_keys",
    "load_config",
    "lookup_rated_vram_bandwidth",
    "parse_nvlink_from_topo",
    "plan_batch_size",
    "plan_finetune_memory",
    "plan_gguf_offload",
    "probe_hardware_health",
    "probe_power_snapshots",
    "probe_xpu",
    "recommend_torch_install",
    "render_ci_template",
    "render_prometheus_metrics",
    "render_schema_json",
    "run_with_self_heal",
    "save_baseline",
    "scan_env_matrix",
    "self_heal",
    "summarize_env_drift",
    "theoretical_pcie_bandwidth_gbps",
    "verify_lockfile",
    "write_lockfile",
]
