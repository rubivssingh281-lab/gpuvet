"""Unified CLI entry point for gpuvet (zero third-party runtime dependencies)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from gpuvet import __version__
from gpuvet.backends import detect_hardware
from gpuvet.backends.base import default_command_runner
from gpuvet.badge import write_badge_json
from gpuvet.batch_planner import plan_batch_size
from gpuvet.bench import run_benchmark
from gpuvet.bench_bandwidth import evaluate_bandwidth
from gpuvet.bench_history import (
    DEFAULT_BENCH_HISTORY_PATH,
    compare_bench_runs,
    load_bench_history,
    record_bench_run,
)
from gpuvet.bench_suite import run_hardware_suite
from gpuvet.cache_audit import audit_ai_caches
from gpuvet.ci_templates import SUPPORTED_TEMPLATES, render_ci_template
from gpuvet.completions import generate_completion
from gpuvet.config import ConfigValidationError, load_config, render_starter_config
from gpuvet.distributed_audit import audit_distributed_readiness
from gpuvet.doctor.baseline import filter_findings, load_baseline_keys, save_baseline
from gpuvet.doctor.catalog import get_rule, list_rules
from gpuvet.doctor.hardware_health import evaluate_hardware_health, probe_hardware_health
from gpuvet.doctor.healer import (
    execute_self_heal,
    heal_and_run_command,
    load_heal_history,
    rollback_from_freeze,
)
from gpuvet.doctor.installer import recommend_torch_install
from gpuvet.doctor.ml_compat import evaluate_ml_compatibility
from gpuvet.doctor.wheels import detect_external_env_site_packages, scan_installed_wheels
from gpuvet.env_sanitizer import (
    build_sanitized_env,
    render_launcher_script,
    write_launcher_script,
)
from gpuvet.env_scanner import scan_env_matrix
from gpuvet.exporters import write_junit_xml, write_sarif
from gpuvet.finetune_planner import plan_finetune_memory
from gpuvet.fingerprint import collect_fingerprint, render_html, render_json, render_markdown
from gpuvet.gguf_offload import plan_gguf_offload
from gpuvet.health_score import compute_health_score
from gpuvet.kv_cache import estimate_kv_cache
from gpuvet.lockfile import DEFAULT_LOCKFILE_PATH, verify_lockfile, write_lockfile
from gpuvet.metrics_export import render_prometheus_metrics
from gpuvet.monitor import (
    check_multi_gpu_consistency,
    probe_vram_contention,
    sample_thermal_headroom,
)
from gpuvet.power_advisor import evaluate_power_profile, probe_power_snapshots
from gpuvet.precision_audit import audit_precision_support
from gpuvet.precommit import run_precommit_checks
from gpuvet.process_guard import (
    inspect_gpu_processes,
    scan_gpu_caches,
    terminate_gpu_process,
)
from gpuvet.report_export import export_findings
from gpuvet.schemas import render_schema_json
from gpuvet.snapshot import (
    DEFAULT_SNAPSHOT_DIR,
    diff_fingerprints,
    list_snapshots,
    load_snapshot,
    save_snapshot,
)
from gpuvet.support_bundle import create_support_bundle
from gpuvet.ui.server import launch_ui
from gpuvet.vram_estimator import MODEL_CATALOG, estimate_vram


def _cmd_doctor(args: argparse.Namespace) -> int:
    try:
        cfg = load_config()
    except ConfigValidationError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    target_py = args.python or cfg.default_python
    check_nvcc = bool(args.check_nvcc or cfg.check_nvcc)
    fp = collect_fingerprint(check_nvcc=check_nvcc, target_python=target_py)

    ignore_rules = list(cfg.ignore_rules)
    if args.ignore:
        ignore_rules.extend(code.strip() for code in args.ignore.split(",") if code.strip())
    baseline_keys = load_baseline_keys(Path(args.baseline)) if args.baseline else set()
    if baseline_keys or ignore_rules:
        comparison = filter_findings(
            fp.findings,
            baseline_keys=baseline_keys,
            ignore_rules=ignore_rules,
        )
        fp.findings = comparison.new_findings
        if comparison.suppressed_findings:
            print(
                f"Suppressed {len(comparison.suppressed_findings)} finding(s) "
                "via baseline/ignore rules.",
                file=sys.stderr,
            )

    if args.sarif:
        out_s = write_sarif(fp, Path(args.sarif))
        print(f"Wrote SARIF 2.1.0 report to {out_s}", file=sys.stderr)
    if args.junit:
        out_j = write_junit_xml(fp, Path(args.junit))
        print(f"Wrote JUnit XML report to {out_j}", file=sys.stderr)
    if args.json:
        print(render_json(fp))
    else:
        print(render_markdown(fp))
    has_errors = any(f.severity == "error" for f in fp.findings)
    has_warns = any(f.severity == "warn" for f in fp.findings)
    if has_errors or (cfg.fail_on_warn and has_warns):
        return 1
    return 0


def _cmd_heal(args: argparse.Namespace) -> int:
    snap_dir = Path(args.snapshot_dir)
    if args.history:
        history = load_heal_history(snap_dir.parent / "heal_history.jsonl", limit=args.limit)
        if args.json:
            print(json.dumps(history, indent=2))
        elif not history:
            print("No self-heal history recorded yet.")
        else:
            for item in history:
                status = (
                    "HEALED"
                    if item.get("healed")
                    else ("ROLLED_BACK" if item.get("rolled_back") else "FAILED")
                )
                print(
                    f"[{item.get('timestamp_utc', '')}] {status} ({item.get('backend', '')}) — "
                    f"{item.get('message', '')}"
                )
        return 0

    fp = collect_fingerprint(check_nvcc=False, target_python=args.python)

    if not args.yes:
        plan = execute_self_heal(
            fp,
            snapshot_dir=snap_dir,
            dry_run=True,
            target_python=args.python,
        )
        if not plan.actions_executed:
            print(plan.message)
            return 0 if plan.healed else 1
        print("Planned transactional self-heal actions:")
        for cmd in plan.actions_executed:
            print(f"  $ {cmd}")
        answer = input("Apply these changes with automatic snapshot & rollback? [y/N]: ").strip()
        if answer.lower() not in {"y", "yes"}:
            print("Aborted (no changes applied).")
            return 0

    result = execute_self_heal(
        fp,
        snapshot_dir=snap_dir,
        dry_run=False,
        target_python=args.python,
        save_snapshot_fn=lambda name: save_snapshot(fp, name=name, snapshot_dir=snap_dir),
    )
    print(result.message)
    return 0 if result.healed else 1


def _cmd_rollback(args: argparse.Namespace) -> int:
    freeze_path = Path(args.snapshot_dir) / f"{args.name}.requirements.txt"
    ok, output = rollback_from_freeze(freeze_path, python_exe=args.python)
    print(output or ("Rollback succeeded." if ok else "Rollback failed."))
    return 0 if ok else 1


def _cmd_run(args: argparse.Namespace) -> int:
    cmd = list(args.cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("Usage: gpuvet run [--auto-heal] -- <command...>", file=sys.stderr)
        return 2
    res = heal_and_run_command(
        cmd,
        target_python=args.python,
        snapshot_dir=Path(args.snapshot_dir),
        auto_heal=args.auto_heal,
    )
    if res.heal_result is not None:
        print(f"[gpuvet pre-flight] {res.heal_result.message}", file=sys.stderr)
    if res.stdout:
        print(res.stdout, end="")
    if res.stderr:
        print(res.stderr, end="", file=sys.stderr)
    return res.exit_code


def _cmd_processes(args: argparse.Namespace) -> int:
    if args.kill is not None:
        res = terminate_gpu_process(args.kill, dry_run=not args.yes, force=args.force)
        print(json.dumps(res.to_dict(), indent=2) if args.json else res.message)
        return 0 if (res.terminated or res.dry_run) else 1

    proc_report = inspect_gpu_processes()
    cache_report = scan_gpu_caches() if args.caches else None
    if args.json:
        payload: dict[str, object] = {"processes": proc_report.to_dict()}
        if cache_report is not None:
            payload["caches"] = cache_report.to_dict()
        print(json.dumps(payload, indent=2))
        return 0

    print(
        f"VRAM: {proc_report.used_vram_mb} / {proc_report.total_vram_mb} MB "
        f"(free: {proc_report.free_vram_mb} MB, GPU util: {proc_report.gpu_utilization_pct}%)"
    )
    if not proc_report.processes:
        print("No active GPU compute processes reported.")
    else:
        for p in proc_report.processes:
            flag = " [STALE]" if p.suspected_stale else ""
            print(f"  PID {p.pid} | {p.vram_mb} MB | {p.category}{flag} | {p.name}")
    for w in proc_report.warnings:
        print(f"WARN: {w}")
    if cache_report is not None:
        print(f"\nGPU/AI Caches (total reclaimable: {cache_report.total_reclaimable_mb:.2f} MB):")
        for d in cache_report.directories:
            if d.exists:
                print(f"  {d.label}: {d.size_mb:.2f} MB ({d.file_count} files) — {d.path}")
    return 0


def _cmd_fingerprint(args: argparse.Namespace) -> int:
    fp = collect_fingerprint(check_nvcc=args.check_nvcc, target_python=args.python)
    if args.format == "json":
        content = render_json(fp)
    elif args.format == "html":
        content = render_html(fp)
    else:
        content = render_markdown(fp)

    if args.badge_out:
        badge_path = write_badge_json(fp, Path(args.badge_out))
        print(f"Wrote shields.io badge JSON to {badge_path}")
    if args.output:
        out_path = Path(args.output)
        out_path.write_text(content, encoding="utf-8")
        print(f"Wrote fingerprint to {out_path}")
    elif not args.badge_out:
        print(content)
    return 0


def _cmd_snapshot(args: argparse.Namespace) -> int:
    snap_dir = Path(args.snapshot_dir)
    if args.snap_action == "save":
        fp = collect_fingerprint(target_python=args.python)
        saved = save_snapshot(fp, name=args.name, snapshot_dir=snap_dir)
        print(f"Saved GPU environment snapshot to {saved}")
        return 0
    if args.snap_action == "list":
        names = list_snapshots(snapshot_dir=snap_dir)
        if not names:
            print("No snapshots found.")
        else:
            for n in names:
                print(f"- {n}")
        return 0
    if args.snap_action == "diff":
        try:
            baseline = load_snapshot(args.name, snapshot_dir=snap_dir)
        except FileNotFoundError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        current = collect_fingerprint(target_python=args.python)
        diff = diff_fingerprints(baseline, current, snapshot_name=args.name)
        print(diff.format_text())
        return 1 if diff.has_changes else 0
    return 2


def _cmd_precommit(args: argparse.Namespace) -> int:
    report = run_precommit_checks(
        budget_path=Path(args.budget),
        snapshot_name=args.snapshot,
        snapshot_dir=Path(args.snapshot_dir),
        require_gpu=args.require_gpu,
    )
    for line in report.messages:
        print(line)
    return 0 if report.ok else 1


def _cmd_bench(args: argparse.Namespace) -> int:
    hist_path = Path(args.history_file)
    if args.history:
        history = load_bench_history(hist_path, limit=15)
        if args.json:
            out: dict[str, object] = {"history": history}
            if len(history) >= 2:
                out["regression"] = compare_bench_runs(history[1], history[0]).to_dict()
            print(json.dumps(out, indent=2))
            return 0
        if not history:
            print("No benchmark history recorded yet. Run `gpuvet bench --save-history`.")
            return 0
        for item in history:
            print(
                f"[{item.get('timestamp_utc', '')}] {item.get('profile', '')} "
                f"({item.get('device_name', '')}) -> {item.get('metrics', {})}"
            )
        if len(history) >= 2:
            print("")
            print(compare_bench_runs(history[1], history[0]).format_text())
        return 0

    try:
        if args.profile in {"ai", "gaming", "both"}:
            suite = run_hardware_suite(
                profile=args.profile,
                duration_sec=args.seconds,
                python_exe=args.python,
            )
            payload = suite.to_dict()
            if args.save_history:
                record_bench_run(payload, profile=args.profile, history_path=hist_path)
            print(json.dumps(payload, indent=2) if args.json else suite.format_report())
            return 0
        res = run_benchmark(
            matrix_size=args.size,
            iterations=args.iters,
            duration_sec=args.seconds,
            dtype=args.dtype,
            python_exe=args.python,
        )
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    payload = res.to_dict()
    if args.save_history:
        record_bench_run(payload, profile="quick", history_path=hist_path)
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(res.format_card())
    return 0


def _cmd_sanitize(args: argparse.Namespace) -> int:
    plan = build_sanitized_env(target_python=args.python)
    if args.emit_script:
        out = write_launcher_script(plan, Path(args.emit_script), shell=args.shell)
        print(f"Wrote isolated GPU launcher script to {out}")
        return 0
    if args.json:
        print(
            json.dumps(
                {
                    "plan": plan.to_dict(),
                    "script": render_launcher_script(plan, shell=args.shell),
                },
                indent=2,
            )
        )
        return 0
    print(f"Sanitized {plan.env_var_name} for {plan.target_python}")
    print(f"  Prepended venv GPU lib dirs ({len(plan.prepended_dirs)}): {plan.prepended_dirs}")
    print(f"  Removed conflicting CUDA dirs ({len(plan.removed_dirs)}): {plan.removed_dirs}")
    print("\nLauncher preview:\n")
    print(render_launcher_script(plan, shell=args.shell))
    return 0


def _cmd_estimate(args: argparse.Namespace) -> int:
    try:
        est = estimate_vram(
            model=args.model,
            params_b=args.params_b,
            quant=args.quant,
            mode=args.mode,
            vram_gb=args.vram_gb,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            gradient_checkpointing=args.grad_checkpoint,
        )
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps(est.to_dict(), indent=2) if args.json else est.format_text())
    return 1 if est.fit_status == "oom" else 0


def _cmd_monitor(args: argparse.Namespace) -> int:
    if args.mon_action == "multi-gpu":
        hw = detect_hardware()
        findings = check_multi_gpu_consistency(hw.devices)
        for f in findings:
            print(f"[{f.severity.upper()}] {f.code}: {f.title} — {f.detail}")
        return 1 if any(f.severity in {"warn", "error"} for f in findings) else 0
    if args.mon_action == "thermal":
        try:
            pred = sample_thermal_headroom(duration_sec=args.duration, interval_sec=args.interval)
        except RuntimeError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        print(json.dumps(pred.to_dict(), indent=2) if args.json else pred.format_text())
        return 1 if pred.status == "throttling" else 0
    if args.mon_action == "contention":
        try:
            rep = probe_vram_contention()
        except RuntimeError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        print(json.dumps(rep.to_dict(), indent=2) if args.json else rep.format_text())
        return 1 if rep.starvation_warning else 0
    return 2


def _cmd_lock(args: argparse.Namespace) -> int:
    fp = collect_fingerprint(target_python=args.python)
    lock_path = Path(args.file)
    if args.lock_action == "save":
        saved = write_lockfile(fp, output_path=lock_path)
        print(f"Wrote GPU environment lockfile to {saved}")
        return 0
    if args.lock_action == "verify":
        try:
            report = verify_lockfile(fp, lockfile_path=lock_path)
        except (FileNotFoundError, ValueError) as exc:
            print(str(exc), file=sys.stderr)
            return 2
        print(json.dumps(report.to_dict(), indent=2) if args.json else report.format_text())
        return 0 if report.ok else 1
    return 2


def _cmd_precision(args: argparse.Namespace) -> int:
    backend = args.backend
    cc = args.sm
    if not backend or (backend == "cuda" and not cc):
        hw = detect_hardware()
        backend = backend or hw.backend
        if not cc and hw.devices:
            cc = hw.devices[0].compute_capability
    report = audit_precision_support(
        backend=backend,
        compute_capability=cc,
        requested_dtype=args.dtype,
        strict_determinism=args.strict_determinism,
    )
    print(json.dumps(report.to_dict(), indent=2) if args.json else report.format_text())
    return 1 if (args.dtype and report.warnings) else 0


def _cmd_bundle(args: argparse.Namespace) -> int:
    fp = collect_fingerprint(check_nvcc=args.check_nvcc, target_python=args.python)
    out = Path(args.output) if args.output else None
    hist = Path(args.snapshot_dir).parent / "heal_history.jsonl"
    manifest = create_support_bundle(
        fp,
        output_path=out,
        heal_history_path=hist,
        redact=not args.no_redact,
    )
    if args.json:
        print(json.dumps(manifest.to_dict(), indent=2))
    else:
        print(
            f"Created {'redacted ' if manifest.redacted else ''}support bundle at "
            f"{manifest.bundle_path} ({len(manifest.files)} files)."
        )
    return 0


def _cmd_hardware(args: argparse.Namespace) -> int:
    records = probe_hardware_health()
    findings = evaluate_hardware_health(records)
    if args.json:
        payload = {
            "gpus": [
                {
                    "index": r.index,
                    "name": r.name,
                    "pcie_gen_current": r.pcie_gen_current,
                    "pcie_gen_max": r.pcie_gen_max,
                    "pcie_width_current": r.pcie_width_current,
                    "pcie_width_max": r.pcie_width_max,
                    "bar1_total_mb": r.bar1_total_mb,
                    "vram_total_mb": r.vram_total_mb,
                    "ecc_enabled": r.ecc_enabled,
                    "ecc_uncorrected_volatile": r.ecc_uncorrected_volatile,
                    "ecc_uncorrected_aggregate": r.ecc_uncorrected_aggregate,
                }
                for r in records
            ],
            "findings": [
                {
                    "code": f.code,
                    "severity": f.severity,
                    "title": f.title,
                    "detail": f.detail,
                }
                for f in findings
            ],
        }
        print(json.dumps(payload, indent=2))
    elif not records:
        print("No NVIDIA hardware telemetry available (nvidia-smi -q -x returned empty).")
    else:
        for r in records:
            gen_s = f"Gen{r.pcie_gen_current}/Gen{r.pcie_gen_max}"
            wid_s = f"x{r.pcie_width_current}/x{r.pcie_width_max}"
            print(
                f"GPU {r.index} ({r.name}): PCIe {gen_s} {wid_s} | "
                f"BAR1 {r.bar1_total_mb or 'N/A'} MiB / VRAM {r.vram_total_mb or 'N/A'} MiB | "
                f"ECC={'on' if r.ecc_enabled else ('off' if r.ecc_enabled is False else 'N/A')}"
            )
        for f in findings:
            print(f"  [{f.severity.upper()}] {f.code} — {f.title}: {f.detail}")
    return 1 if any(f.severity == "error" for f in findings) else 0


def _cmd_init(args: argparse.Namespace) -> int:
    target = Path(args.output)
    if args.pyproject:
        print(render_starter_config(for_pyproject=True))
        return 0
    if target.exists() and not args.force:
        print(f"Config already exists at {target}. Use --force to overwrite.", file=sys.stderr)
        return 1
    target.write_text(render_starter_config(for_pyproject=False), encoding="utf-8")
    print(f"Wrote starter config to {target}")
    return 0


def _cmd_baseline(args: argparse.Namespace) -> int:
    path = Path(args.file)
    fp = collect_fingerprint(check_nvcc=args.check_nvcc, target_python=args.python)
    if args.baseline_action == "save":
        payload = save_baseline(fp.findings, path, note=args.note)
        entries = payload.get("entries", [])
        count = len(entries) if isinstance(entries, list) else 0
        print(f"Saved diagnostic baseline to {path} ({count} finding(s)).")
        return 0
    comparison = filter_findings(fp.findings, baseline_keys=load_baseline_keys(path))
    if args.json:
        print(
            json.dumps(
                {
                    "new": [f.code for f in comparison.new_findings],
                    "suppressed": [f.code for f in comparison.suppressed_findings],
                    "resolved_keys": comparison.resolved_keys,
                },
                indent=2,
            )
        )
    else:
        print(
            f"Baseline compare: {len(comparison.new_findings)} new, "
            f"{len(comparison.suppressed_findings)} suppressed, "
            f"{len(comparison.resolved_keys)} resolved."
        )
        for f in comparison.new_findings:
            print(f"  [NEW {f.severity.upper()}] {f.code} — {f.title}")
    return 1 if any(f.severity == "error" for f in comparison.new_findings) else 0


def _cmd_compat(args: argparse.Namespace) -> int:
    site_pkgs = detect_external_env_site_packages(args.python)
    wheels = scan_installed_wheels(site_packages=site_pkgs)
    findings = evaluate_ml_compatibility(wheels)
    if args.json:
        print(
            json.dumps(
                {
                    "wheel_count": len(wheels),
                    "findings": [
                        {
                            "code": f.code,
                            "severity": f.severity,
                            "title": f.title,
                            "detail": f.detail,
                            "fix_command": f.fix_command,
                        }
                        for f in findings
                    ],
                },
                indent=2,
            )
        )
    elif not findings:
        print(f"ML ecosystem compatibility check OK ({len(wheels)} package(s) inspected).")
    else:
        for f in findings:
            print(f"[{f.severity.upper()}] {f.code} — {f.title}: {f.detail}")
            if f.fix_command:
                print(f"  fix: {f.fix_command}")
    return 1 if any(f.severity == "error" for f in findings) else 0


def _cmd_envs(args: argparse.Namespace) -> int:
    roots = [Path(p) for p in args.root] if args.root else [Path.cwd()]
    report = scan_env_matrix(roots, max_depth=args.max_depth)
    if args.json:
        print(
            json.dumps(
                {
                    "scanned_roots": report.scanned_roots,
                    "duplicate_cuda_envs": report.duplicate_cuda_envs,
                    "estimated_reclaimable_gb": report.estimated_reclaimable_gb,
                    "environments": [
                        {
                            "env_path": e.env_path,
                            "torch_version": e.torch_version,
                            "torch_local_tag": e.torch_local_tag,
                            "wheel_count": e.wheel_count,
                        }
                        for e in report.environments
                    ],
                },
                indent=2,
            )
        )
    elif not report.environments:
        print("No Python virtual environments discovered.")
    else:
        for e in report.environments:
            print(
                f"{e.env_path} — torch={e.torch_version or 'not installed'} "
                f"({e.torch_local_tag or 'n/a'}, {e.wheel_count} GPU/ML wheel(s))"
            )
        if report.duplicate_cuda_envs:
            print(
                f"Duplicate CUDA envs: {report.duplicate_cuda_envs} "
                f"(~{report.estimated_reclaimable_gb} GB potentially reclaimable)."
            )
    return 0


def _cmd_bandwidth(args: argparse.Namespace) -> int:
    hw = detect_hardware()
    gpu_name = args.gpu or (hw.devices[0].name if hw.devices else "Unknown GPU")
    score = evaluate_bandwidth(
        gpu_name,
        measured_vram_gbps=args.measured_gbps,
        pcie_gen=args.pcie_gen,
        pcie_width=args.pcie_width,
    )
    if args.json:
        print(
            json.dumps(
                {
                    "gpu_name": score.gpu_name,
                    "rated_vram_gbps": score.rated_vram_gbps,
                    "measured_vram_gbps": score.measured_vram_gbps,
                    "vram_efficiency_pct": score.vram_efficiency_pct,
                    "pcie_ceiling_gbps": score.pcie_ceiling_gbps,
                    "verdict": score.verdict,
                },
                indent=2,
            )
        )
    else:
        print(
            f"{score.gpu_name}: rated VRAM={score.rated_vram_gbps or 'N/A'} GB/s | "
            f"measured={score.measured_vram_gbps or 'N/A'} GB/s | "
            f"eff={score.vram_efficiency_pct or 'N/A'}% | "
            f"PCIe ceiling={score.pcie_ceiling_gbps or 'N/A'} GB/s | "
            f"verdict={score.verdict}"
        )
    return 0


def _cmd_explain(args: argparse.Namespace) -> int:
    if args.code:
        rule = get_rule(args.code)
        if rule is None:
            print(f"Unknown diagnostic rule code: {args.code}", file=sys.stderr)
            return 1
        if args.json:
            print(
                json.dumps(
                    {
                        "code": rule.code,
                        "category": rule.category,
                        "default_severity": rule.default_severity,
                        "title": rule.title,
                        "summary": rule.summary,
                        "remediation": rule.remediation,
                        "platforms": list(rule.platforms),
                    },
                    indent=2,
                )
            )
        else:
            print(f"{rule.code} [{rule.default_severity.upper()} · {rule.category}] — {rule.title}")
            print(f"  Summary:     {rule.summary}")
            print(f"  Remediation: {rule.remediation}")
            print(f"  Platforms:   {', '.join(rule.platforms)}")
        return 0

    rules = list_rules(category=args.category)
    if args.json:
        print(
            json.dumps(
                [
                    {
                        "code": r.code,
                        "category": r.category,
                        "default_severity": r.default_severity,
                        "title": r.title,
                    }
                    for r in rules
                ],
                indent=2,
            )
        )
    else:
        for r in rules:
            print(f"{r.code}  [{r.default_severity.upper():5}]  {r.category:12}  {r.title}")
    return 0


def _cmd_install_cmd(args: argparse.Namespace) -> int:
    hw = detect_hardware()
    rec = recommend_torch_install(
        backend=hw.backend,
        devices=hw.devices,
        driver_max_cuda=hw.driver_max_cuda,
        use_uv=args.uv,
        target_python=args.python,
        include_audio=args.include_audio,
    )
    if args.json:
        print(
            json.dumps(
                {
                    "backend": rec.backend,
                    "wheel_tag": rec.wheel_tag,
                    "index_url": rec.index_url,
                    "command": rec.command,
                    "rationale": rec.rationale,
                },
                indent=2,
            )
        )
    else:
        print(f"Recommended wheel tag: {rec.wheel_tag} ({rec.rationale})")
        print(rec.command)
    return 0


def _cmd_score(args: argparse.Namespace) -> int:
    fp = collect_fingerprint(check_nvcc=args.check_nvcc, target_python=args.python)
    rep = compute_health_score(fp.findings)
    if args.json:
        print(
            json.dumps(
                {
                    "score": rep.score,
                    "grade": rep.grade,
                    "error_count": rep.error_count,
                    "warn_count": rep.warn_count,
                    "info_count": rep.info_count,
                    "deductions": rep.deductions,
                    "top_action": rep.top_action,
                },
                indent=2,
            )
        )
    else:
        print(
            f"GPU Environment Health: {rep.score}/100 (Grade {rep.grade}) — "
            f"{rep.error_count} error(s), {rep.warn_count} warn(s), {rep.info_count} info"
        )
        if rep.top_action:
            print(f"Top action: {rep.top_action}")
    return 1 if rep.error_count > 0 else 0


def _cmd_completion(args: argparse.Namespace) -> int:
    print(generate_completion(args.shell), end="")
    return 0


def _cmd_power(args: argparse.Namespace) -> int:
    snaps = probe_power_snapshots()
    report = evaluate_power_profile(snaps)
    if args.json:
        print(
            json.dumps(
                {
                    "verdict": report.verdict,
                    "advisories": report.advisories,
                    "snapshots": [
                        {
                            "index": s.index,
                            "name": s.name,
                            "power_draw_w": s.power_draw_w,
                            "power_limit_w": s.power_limit_w,
                            "max_limit_w": s.max_limit_w,
                            "temperature_c": s.temperature_c,
                            "hw_thermal_slowdown": s.hw_thermal_slowdown,
                            "sw_power_cap": s.sw_power_cap,
                        }
                        for s in report.snapshots
                    ],
                },
                indent=2,
            )
        )
    else:
        print(f"Power Profile Verdict: {report.verdict.upper()}")
        for s in report.snapshots:
            print(
                f"  GPU {s.index} ({s.name}): {s.power_draw_w or 'N/A'}W / "
                f"limit {s.power_limit_w or 'N/A'}W (max {s.max_limit_w or 'N/A'}W) · "
                f"{s.temperature_c or 'N/A'}°C"
            )
        for adv in report.advisories:
            print(f"  - {adv}")
    return 1 if report.verdict == "throttled" else 0


def _cmd_dist_audit(args: argparse.Namespace) -> int:
    hw = detect_hardware()
    topo_out = ""
    if hw.backend == "cuda" and len(hw.devices) > 1:
        rc, out, _ = default_command_runner(["nvidia-smi", "topo", "-m"])
        if rc == 0:
            topo_out = out
    rep = audit_distributed_readiness(hw.devices, topo_output=topo_out)
    if args.json:
        print(
            json.dumps(
                {
                    "gpu_count": rep.gpu_count,
                    "recommended_backend": rep.recommended_backend,
                    "nvlink_detected": rep.nvlink_detected,
                    "warnings": rep.warnings,
                    "recommended_env": rep.recommended_env,
                    "torchrun_hint": rep.torchrun_hint,
                },
                indent=2,
            )
        )
    else:
        print(
            f"Distributed Readiness: {rep.gpu_count} GPU(s) | "
            f"backend={rep.recommended_backend} | nvlink={rep.nvlink_detected}"
        )
        print(f"  torchrun: {rep.torchrun_hint}")
        for k, v in rep.recommended_env.items():
            print(f"  env: {k}={v}")
        for w in rep.warnings:
            print(f"  [WARN] {w}")
    return 0


def _cmd_ci_template(args: argparse.Namespace) -> int:
    content = render_ci_template(
        args.kind,
        python_version=args.python_version,
        runner=args.runner,
        base_image=args.base_image,
    )
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(content, encoding="utf-8")
        print(f"Wrote {args.kind} template to {out_path}")
    else:
        print(content, end="")
    return 0


def _cmd_cache_audit(args: argparse.Namespace) -> int:
    rep = audit_ai_caches()
    if args.json:
        print(
            json.dumps(
                {
                    "total_mb": rep.total_mb,
                    "cleanup_hints": rep.cleanup_hints,
                    "entries": [
                        {
                            "name": e.name,
                            "path": e.path,
                            "exists": e.exists,
                            "size_mb": e.size_mb,
                            "file_count": e.file_count,
                        }
                        for e in rep.entries
                    ],
                },
                indent=2,
            )
        )
    else:
        print(f"AI/ML Cache Footprint (read-only): {rep.total_mb:.1f} MiB total")
        for e in rep.entries:
            status = f"{e.size_mb:.1f} MiB ({e.file_count} files)" if e.exists else "not present"
            print(f"  {e.name:14} {status} — {e.path}")
        for hint in rep.cleanup_hints:
            print(f"  [HINT] {hint}")
    return 0


def _cmd_batch_plan(args: argparse.Namespace) -> int:
    plan = plan_batch_size(
        vram_total_mb=args.vram_mb,
        static_memory_mb=args.static_mb,
        per_sample_mb=args.per_sample_mb,
        target_effective_batch=args.effective_batch,
        headroom_pct=args.headroom_pct,
    )
    if args.json:
        print(
            json.dumps(
                {
                    "fits": plan.fits,
                    "micro_batch_size": plan.micro_batch_size,
                    "grad_accum_steps": plan.grad_accum_steps,
                    "effective_batch_size": plan.effective_batch_size,
                    "estimated_peak_mb": plan.estimated_peak_mb,
                    "usable_vram_mb": plan.usable_vram_mb,
                    "note": plan.note,
                },
                indent=2,
            )
        )
    else:
        print(plan.note)
    return 0 if plan.fits else 1


def _cmd_export(args: argparse.Namespace) -> int:
    fp = collect_fingerprint(check_nvcc=args.check_nvcc, target_python=args.python)
    out_path = Path(args.output) if args.output else None
    rendered = export_findings(fp.findings, fmt=args.format, output_path=out_path)
    if out_path is not None:
        print(f"Exported {args.format} diagnostics to {out_path}")
    else:
        print(rendered, end="")
    return 0


def _cmd_kv_cache(args: argparse.Namespace) -> int:
    est = estimate_kv_cache(
        layers=args.layers,
        kv_heads=args.kv_heads,
        head_dim=args.head_dim,
        context_length=args.context,
        batch_size=args.batch_size,
        dtype=args.dtype,
        budget_mb=args.budget_mb,
    )
    if args.json:
        print(
            json.dumps(
                {
                    "layers": est.layers,
                    "kv_heads": est.kv_heads,
                    "head_dim": est.head_dim,
                    "context_length": est.context_length,
                    "batch_size": est.batch_size,
                    "dtype": est.dtype,
                    "kv_cache_mb": est.kv_cache_mb,
                    "kv_cache_gb": est.kv_cache_gb,
                    "max_context_for_budget": est.max_context_for_budget,
                },
                indent=2,
            )
        )
    else:
        msg = (
            f"KV Cache ({est.dtype}, ctx={est.context_length}, batch={est.batch_size}): "
            f"{est.kv_cache_mb:.2f} MiB ({est.kv_cache_gb:.3f} GiB)"
        )
        if est.max_context_for_budget is not None:
            msg += f" | max ctx for budget={est.max_context_for_budget}"
        print(msg)
    return 0


def _cmd_metrics(args: argparse.Namespace) -> int:
    fp = collect_fingerprint(check_nvcc=args.check_nvcc, target_python=args.python)
    text = render_prometheus_metrics(fp)
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print(f"Wrote Prometheus metrics to {out}")
    else:
        print(text, end="")
    return 0


def _cmd_finetune_plan(args: argparse.Namespace) -> int:
    plan = plan_finetune_memory(
        params_b=args.params_b,
        method=args.method,
        optimizer=args.optimizer,
        lora_rank=args.rank,
        seq_len=args.seq_len,
        micro_batch_size=args.micro_batch,
        grad_checkpointing=not args.no_grad_checkpointing,
        vram_gb=args.vram_gb,
    )
    if args.json:
        print(json.dumps(plan.to_dict(), indent=2))
    else:
        status = ""
        if plan.fits is not None:
            status = f" | {'FITS' if plan.fits else 'OOM'} (headroom={plan.headroom_gb:+.2f} GB)"
        print(
            f"Fine-Tune Plan ({plan.method.upper()}, {plan.params_b}B, {plan.optimizer}): "
            f"total={plan.total_gb:.2f} GB "
            f"[weights={plan.weights_gb} GB, opt={plan.optimizer_gb} GB, "
            f"act={plan.activations_gb} GB]{status}"
        )
        for rec in plan.recommendations:
            print(f"  - {rec}")
    return 0


def _cmd_gguf_offload(args: argparse.Namespace) -> int:
    plan = plan_gguf_offload(
        params_b=args.params_b,
        total_layers=args.layers,
        quant=args.quant,
        vram_gb=args.vram_gb,
        context_length=args.context,
        reserve_vram_gb=args.reserve_gb,
    )
    if args.json:
        print(json.dumps(plan.to_dict(), indent=2))
    else:
        mode = "FULL GPU OFFLOAD" if plan.full_offload else "PARTIAL OFFLOAD"
        print(
            f"GGUF Offload ({plan.params_b}B {plan.quant}, {mode}): "
            f"{plan.gpu_layers}/{plan.total_layers} layers on GPU "
            f"(~{plan.estimated_vram_used_gb:.2f} GB VRAM, "
            f"~{plan.estimated_ram_offload_gb:.2f} GB RAM)"
        )
        print(f"  Command: {plan.llama_cli_hint}")
    return 0


def _cmd_schema(args: argparse.Namespace) -> int:
    text = render_schema_json(args.kind)
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print(f"Wrote {args.kind} JSON Schema to {out}")
    else:
        print(text, end="")
    return 0


def _cmd_ui(args: argparse.Namespace) -> int:
    return launch_ui(
        host=args.host,
        port=args.port,
        default_python=args.python,
        open_browser=not args.no_browser,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gpuvet",
        description="Local GPU environment doctor, snapshot/diff debugger, and self-healer.",
    )
    parser.add_argument("--version", action="version", version=f"gpuvet {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="Diagnose GPU driver, CUDA/ROCm wheels, and native DLLs.")
    p_doc.add_argument("--json", action="store_true", help="Output machine-readable JSON.")
    p_doc.add_argument(
        "--python",
        default=None,
        help="Path to another Python executable or venv root (e.g. C:\\ai-env) to inspect.",
    )
    p_doc.add_argument(
        "--check-nvcc",
        action="store_true",
        help="Also warn if system nvcc differs from torch.version.cuda (for compiling extensions).",
    )
    p_doc.add_argument("--sarif", default=None, help="Write SARIF 2.1.0 report to this path.")
    p_doc.add_argument("--junit", default=None, help="Write JUnit XML report to this path.")
    p_doc.add_argument("--baseline", default=None, help="Suppress findings in baseline JSON.")
    p_doc.add_argument("--ignore", default=None, help="Comma-separated rule codes to ignore.")
    p_doc.set_defaults(func=_cmd_doctor)

    p_heal = sub.add_parser(
        "heal",
        help="Transactionally repair broken GPU wheels with live GPU verification & auto-rollback.",
    )
    p_heal.add_argument("--yes", "-y", action="store_true", help="Apply fixes without prompting.")
    p_heal.add_argument("--python", default=None, help="Target Python executable or venv root.")
    p_heal.add_argument("--history", action="store_true", help="Show past self-heal audit entries.")
    p_heal.add_argument("--limit", type=int, default=20, help="Max audit entries to show.")
    p_heal.add_argument("--json", action="store_true", help="Output history as JSON.")
    p_heal.add_argument(
        "--snapshot-dir",
        default=str(DEFAULT_SNAPSHOT_DIR),
        help="Directory for pre-heal rollback snapshots.",
    )
    p_heal.set_defaults(func=_cmd_heal)

    p_rb = sub.add_parser("rollback", help="Restore environment from a saved pre-heal snapshot.")
    p_rb.add_argument(
        "name", nargs="?", default="pre-heal", help="Snapshot name (default: pre-heal)."
    )
    p_rb.add_argument("--python", default=None, help="Target Python executable or venv root.")
    p_rb.add_argument("--snapshot-dir", default=str(DEFAULT_SNAPSHOT_DIR))
    p_rb.set_defaults(func=_cmd_rollback)

    p_run = sub.add_parser(
        "run",
        help="Run a GPU pre-flight check (with optional --auto-heal) before launching a command.",
    )
    p_run.add_argument("--auto-heal", action="store_true", help="Auto-heal fixable errors first.")
    p_run.add_argument("--python", default=None, help="Target Python executable or venv root.")
    p_run.add_argument("--snapshot-dir", default=str(DEFAULT_SNAPSHOT_DIR))
    p_run.add_argument("cmd", nargs=argparse.REMAINDER, help="Command to execute after `--`.")
    p_run.set_defaults(func=_cmd_run)

    p_proc = sub.add_parser(
        "processes",
        help="Inspect zombie GPU workers, scan AI caches, and safely terminate a PID.",
    )
    p_proc.add_argument("--caches", action="store_true", help="Include PyTorch/Triton/HF caches.")
    p_proc.add_argument("--kill", type=int, default=None, help="PID to preview or terminate.")
    p_proc.add_argument(
        "--yes", "-y", action="store_true", help="Execute termination (not dry-run)."
    )
    p_proc.add_argument("--force", action="store_true", help="Use SIGKILL / taskkill /F.")
    p_proc.add_argument("--json", action="store_true", help="Output machine-readable JSON.")
    p_proc.set_defaults(func=_cmd_processes)

    p_fp = sub.add_parser("fingerprint", help="Generate a shareable GPU environment fingerprint.")
    p_fp.add_argument(
        "--format",
        choices=("md", "json", "html"),
        default="md",
        help="Output format (default: md).",
    )
    p_fp.add_argument("--output", "-o", help="Optional output file path.")
    p_fp.add_argument(
        "--badge-out",
        default=None,
        help="Write a shields.io gpu-health endpoint JSON badge to this path.",
    )
    p_fp.add_argument("--python", default=None, help="Target Python executable or venv root.")
    p_fp.add_argument("--check-nvcc", action="store_true")
    p_fp.set_defaults(func=_cmd_fingerprint)

    p_snap = sub.add_parser("snapshot", help="Save, list, or diff known-good GPU env snapshots.")
    p_snap.add_argument("--snapshot-dir", default=str(DEFAULT_SNAPSHOT_DIR))
    p_snap.add_argument("--python", default=None, help="Target Python executable or venv root.")
    snap_sub = p_snap.add_subparsers(dest="snap_action", required=True)

    p_snap_save = snap_sub.add_parser(
        "save", help="Save the current GPU environment as known-good."
    )
    p_snap_save.add_argument("name", nargs="?", default="known-good")

    p_snap_diff = snap_sub.add_parser("diff", help="Diff current environment against a snapshot.")
    p_snap_diff.add_argument("name", nargs="?", default="known-good")

    snap_sub.add_parser("list", help="List saved snapshots.")
    p_snap.set_defaults(func=_cmd_snapshot)

    p_pc = sub.add_parser("precommit", help="Run CPU-safe pre-commit budget & GPU env checks.")
    p_pc.add_argument("--budget", default="gpu-budget.toml")
    p_pc.add_argument("--snapshot", default=None, help="Optional snapshot name to diff against.")
    p_pc.add_argument("--snapshot-dir", default=str(DEFAULT_SNAPSHOT_DIR))
    p_pc.add_argument("--require-gpu", action="store_true")
    p_pc.set_defaults(func=_cmd_precommit)

    p_bench = sub.add_parser(
        "bench",
        help="Run a fast FP16/BF16 GEMM micro-benchmark and report FLOPS/Watt score.",
    )
    p_bench.add_argument("--size", type=int, default=4096, help="Square GEMM size (default: 4096).")
    p_bench.add_argument("--iters", type=int, default=40, help="Min iterations (default: 40).")
    p_bench.add_argument(
        "--seconds", type=float, default=2.0, help="Min duration in seconds (default: 2.0)."
    )
    p_bench.add_argument(
        "--profile",
        choices=("quick", "ai", "gaming", "both"),
        default="quick",
        help="Workload profile: quick FLOPS/W, heavy ai, heavy gaming, or both.",
    )
    p_bench.add_argument("--dtype", choices=("fp16", "bf16"), default="fp16")
    p_bench.add_argument("--python", default=None, help="Target Python executable with torch.")
    p_bench.add_argument("--save-history", action="store_true", help="Record run to bench history.")
    p_bench.add_argument("--history", action="store_true", help="Show past runs & regression diff.")
    p_bench.add_argument("--history-file", default=str(DEFAULT_BENCH_HISTORY_PATH))
    p_bench.add_argument("--json", action="store_true", help="Output machine-readable JSON.")
    p_bench.set_defaults(func=_cmd_bench)

    p_san = sub.add_parser(
        "sanitize",
        help="Build an isolated PATH/LD_LIBRARY_PATH launcher to bypass shadowed CUDA DLLs.",
    )
    p_san.add_argument("--python", default=None, help="Target Python executable or venv root.")
    p_san.add_argument("--shell", choices=("powershell", "cmd", "bash"), default="powershell")
    p_san.add_argument("--emit-script", default=None, help="Write launcher script to this file.")
    p_san.add_argument("--json", action="store_true")
    p_san.set_defaults(func=_cmd_sanitize)

    p_est = sub.add_parser(
        "estimate",
        help="Estimate VRAM fit, KV cache, and safe batch size for LLMs & diffusion models.",
    )
    p_est.add_argument(
        "--model",
        default=None,
        help=f"Named model ({', '.join(sorted(MODEL_CATALOG))}).",
    )
    p_est.add_argument("--params-b", type=float, default=None, help="Custom parameter count (B).")
    p_est.add_argument(
        "--quant",
        choices=("fp32", "fp16", "bf16", "fp8", "int8", "int4"),
        default="int4",
    )
    p_est.add_argument(
        "--mode",
        choices=("inference", "qlora", "lora", "full-ft"),
        default="inference",
    )
    p_est.add_argument("--vram-gb", type=float, default=8.0, help="Target GPU VRAM in GB.")
    p_est.add_argument("--batch-size", type=int, default=1)
    p_est.add_argument("--seq-len", type=int, default=4096)
    p_est.add_argument("--grad-checkpoint", action="store_true")
    p_est.add_argument("--json", action="store_true")
    p_est.set_defaults(func=_cmd_estimate)

    p_mon = sub.add_parser(
        "monitor",
        help="Inspect multi-GPU consistency, thermal headroom, and VRAM contention.",
    )
    mon_sub = p_mon.add_subparsers(dest="mon_action", required=True)
    mon_sub.add_parser("multi-gpu", help="Check for mixed GPU models/compute caps.")
    p_therm = mon_sub.add_parser(
        "thermal", help="Estimate time to thermal throttle from live dT/dt."
    )
    p_therm.add_argument("--duration", type=float, default=6.0, help="Sample window in seconds.")
    p_therm.add_argument("--interval", type=float, default=2.0, help="Sample interval in seconds.")
    p_therm.add_argument("--json", action="store_true")
    p_cont = mon_sub.add_parser(
        "contention", help="Show per-PID VRAM share and starvation warnings."
    )
    p_cont.add_argument("--json", action="store_true")
    p_mon.set_defaults(func=_cmd_monitor)

    p_lock = sub.add_parser(
        "lock",
        help="Generate or verify a deterministic gpuvet.lock.json manifest.",
    )
    p_lock.add_argument("--file", default=str(DEFAULT_LOCKFILE_PATH), help="Lockfile path.")
    p_lock.add_argument("--python", default=None, help="Target Python executable or venv root.")
    p_lock.add_argument("--json", action="store_true")
    lock_sub = p_lock.add_subparsers(dest="lock_action", required=True)
    lock_sub.add_parser("save", help="Write gpuvet.lock.json for the current GPU environment.")
    lock_sub.add_parser("verify", help="Verify current GPU environment against gpuvet.lock.json.")
    p_lock.set_defaults(func=_cmd_lock)

    p_prec = sub.add_parser(
        "precision",
        help="Audit native FP64/TF32/BF16/FP8/FP4, FlashAttention, and determinism support.",
    )
    p_prec.add_argument("--backend", choices=("cuda", "rocm", "mps", "cpu"), default=None)
    p_prec.add_argument("--sm", default=None, help="Compute capability or GFX arch (e.g. 12.0).")
    p_prec.add_argument("--dtype", choices=("fp64", "bf16", "fp16", "fp8", "fp4"), default=None)
    p_prec.add_argument("--strict-determinism", action="store_true")
    p_prec.add_argument("--json", action="store_true")
    p_prec.set_defaults(func=_cmd_precision)

    p_bun = sub.add_parser(
        "bundle",
        help="Create a redacted ZIP diagnostic support bundle for GitHub Issue triage.",
    )
    p_bun.add_argument("--output", "-o", default=None, help="Output ZIP file path.")
    p_bun.add_argument("--python", default=None, help="Target Python executable or venv root.")
    p_bun.add_argument("--snapshot-dir", default=str(DEFAULT_SNAPSHOT_DIR))
    p_bun.add_argument("--check-nvcc", action="store_true")
    p_bun.add_argument("--no-redact", action="store_true", help="Disable username/home redaction.")
    p_bun.add_argument("--json", action="store_true")
    p_bun.set_defaults(func=_cmd_bundle)

    p_hw = sub.add_parser(
        "hardware",
        help="Inspect PCIe link gen/width, BAR1 (Resizable BAR), and ECC error health.",
    )
    p_hw.add_argument("--json", action="store_true")
    p_hw.set_defaults(func=_cmd_hardware)

    p_init = sub.add_parser(
        "init",
        help="Generate a starter .gpuvet.toml (or print a [tool.gpuvet] block).",
    )
    p_init.add_argument("--output", "-o", default=".gpuvet.toml", help="Config output path.")
    p_init.add_argument("--pyproject", action="store_true", help="Print [tool.gpuvet] block.")
    p_init.add_argument("--force", action="store_true", help="Overwrite existing config file.")
    p_init.set_defaults(func=_cmd_init)

    p_base = sub.add_parser(
        "baseline",
        help="Save or compare a diagnostic baseline JSON for CI regression gating.",
    )
    p_base.add_argument("--file", default=".gpuvet/baseline.json", help="Baseline JSON path.")
    p_base.add_argument("--python", default=None, help="Target Python executable or venv root.")
    p_base.add_argument("--check-nvcc", action="store_true")
    p_base.add_argument("--note", default=None, help="Optional note stored in baseline JSON.")
    p_base.add_argument("--json", action="store_true")
    base_sub = p_base.add_subparsers(dest="baseline_action", required=True)
    base_sub.add_parser("save", help="Record current findings as the acknowledged baseline.")
    base_sub.add_parser("compare", help="Show new, suppressed, and resolved findings.")
    p_base.set_defaults(func=_cmd_baseline)

    p_compat = sub.add_parser(
        "compat",
        help="Audit ML ecosystem wheel compatibility (NumPy/PyTorch ABI, tag skew).",
    )
    p_compat.add_argument("--python", default=None, help="Target Python executable or venv root.")
    p_compat.add_argument("--json", action="store_true")
    p_compat.set_defaults(func=_cmd_compat)

    p_envs = sub.add_parser(
        "envs",
        help="Scan local virtual environments for GPU wheel drift and duplicate CUDA installs.",
    )
    p_envs.add_argument("--root", action="append", default=None, help="Root folder to scan.")
    p_envs.add_argument("--max-depth", type=int, default=2, help="Directory traversal depth.")
    p_envs.add_argument("--json", action="store_true")
    p_envs.set_defaults(func=_cmd_envs)

    p_bw = sub.add_parser(
        "bandwidth",
        help="Check rated VRAM bandwidth, PCIe transfer ceilings, and measured efficiency.",
    )
    p_bw.add_argument("--gpu", default=None, help="Override GPU model name.")
    p_bw.add_argument("--measured-gbps", type=float, default=None, help="Measured VRAM GB/s.")
    p_bw.add_argument("--pcie-gen", type=int, default=None, help="PCIe generation (1-6).")
    p_bw.add_argument("--pcie-width", type=int, default=None, help="PCIe link width (e.g. 8, 16).")
    p_bw.add_argument("--json", action="store_true")
    p_bw.set_defaults(func=_cmd_bandwidth)

    p_exp = sub.add_parser(
        "explain",
        help="Explain a GPUVET diagnostic rule code (or list all rules offline).",
    )
    p_exp.add_argument("code", nargs="?", default=None, help="Rule code (e.g. GPUVET007).")
    p_exp.add_argument("--category", default=None, help="Filter rules by category.")
    p_exp.add_argument("--json", action="store_true")
    p_exp.set_defaults(func=_cmd_explain)

    p_inst = sub.add_parser(
        "install-cmd",
        help="Print the exact pip/uv PyTorch install command for this GPU.",
    )
    p_inst.add_argument("--uv", action="store_true", help="Emit a uv pip install command.")
    p_inst.add_argument("--python", default=None, help="Target Python executable or venv path.")
    p_inst.add_argument("--include-audio", action="store_true", help="Include torchaudio.")
    p_inst.add_argument("--json", action="store_true")
    p_inst.set_defaults(func=_cmd_install_cmd)

    p_score = sub.add_parser(
        "score",
        help="Compute a composite 0-100 GPU environment health score and grade.",
    )
    p_score.add_argument("--python", default=None, help="Target Python executable or venv root.")
    p_score.add_argument("--check-nvcc", action="store_true")
    p_score.add_argument("--json", action="store_true")
    p_score.set_defaults(func=_cmd_score)

    p_comp = sub.add_parser(
        "completion",
        help="Emit shell tab-completion script (bash, zsh, or powershell).",
    )
    p_comp.add_argument("shell", choices=("bash", "zsh", "powershell", "fish"))
    p_comp.set_defaults(func=_cmd_completion)

    p_pow = sub.add_parser(
        "power",
        help="Inspect GPU power draw, laptop TGP caps, and thermal/power throttling.",
    )
    p_pow.add_argument("--json", action="store_true")
    p_pow.set_defaults(func=_cmd_power)

    p_dist = sub.add_parser(
        "dist-audit",
        help="Audit multi-GPU NCCL / DDP topology, NVLink, and env readiness.",
    )
    p_dist.add_argument("--json", action="store_true")
    p_dist.set_defaults(func=_cmd_dist_audit)

    p_ci = sub.add_parser(
        "ci-template",
        help="Generate a GitHub Actions GPU-check workflow or CUDA Dockerfile healthcheck.",
    )
    p_ci.add_argument("kind", choices=SUPPORTED_TEMPLATES)
    p_ci.add_argument("--output", "-o", default=None, help="Optional file path to write.")
    p_ci.add_argument("--python-version", default="3.12")
    p_ci.add_argument("--runner", default="self-hosted")
    p_ci.add_argument("--base-image", default="nvidia/cuda:12.8.0-runtime-ubuntu22.04")
    p_ci.set_defaults(func=_cmd_ci_template)

    p_cache = sub.add_parser(
        "cache-audit",
        help="Read-only size audit of Hugging Face, PyTorch, Triton, and CUDA caches.",
    )
    p_cache.add_argument("--json", action="store_true")
    p_cache.set_defaults(func=_cmd_cache_audit)

    p_bp = sub.add_parser(
        "batch-plan",
        help="Compute largest safe power-of-two micro-batch and grad_accum_steps.",
    )
    p_bp.add_argument("--vram-mb", type=float, required=True, help="Total GPU VRAM in MiB.")
    p_bp.add_argument("--static-mb", type=float, required=True, help="Model/optimizer VRAM MiB.")
    p_bp.add_argument("--per-sample-mb", type=float, required=True, help="VRAM per sample MiB.")
    p_bp.add_argument("--effective-batch", type=int, default=32)
    p_bp.add_argument("--headroom-pct", type=float, default=12.0)
    p_bp.add_argument("--json", action="store_true")
    p_bp.set_defaults(func=_cmd_batch_plan)

    p_exp = sub.add_parser(
        "export",
        help="Export diagnostic findings as CSV or GitHub-Flavored Markdown table.",
    )
    p_exp.add_argument("--format", choices=("csv", "markdown"), default="markdown")
    p_exp.add_argument("--output", "-o", default=None)
    p_exp.add_argument("--python", default=None)
    p_exp.add_argument("--check-nvcc", action="store_true")
    p_exp.set_defaults(func=_cmd_export)

    p_kv = sub.add_parser(
        "kv-cache",
        help="Calculate LLM KV-cache memory growth and max context length for a VRAM budget.",
    )
    p_kv.add_argument("--layers", type=int, required=True)
    p_kv.add_argument("--kv-heads", type=int, required=True)
    p_kv.add_argument("--head-dim", type=int, default=128)
    p_kv.add_argument("--context", type=int, default=8192)
    p_kv.add_argument("--batch-size", type=int, default=1)
    p_kv.add_argument("--dtype", default="fp16")
    p_kv.add_argument("--budget-mb", type=float, default=None)
    p_kv.add_argument("--json", action="store_true")
    p_kv.set_defaults(func=_cmd_kv_cache)

    p_met = sub.add_parser(
        "metrics",
        help="Emit Prometheus textfile exposition metrics for GPU health and telemetry.",
    )
    p_met.add_argument("--output", "-o", default=None)
    p_met.add_argument("--python", default=None)
    p_met.add_argument("--check-nvcc", action="store_true")
    p_met.set_defaults(func=_cmd_metrics)

    p_ft = sub.add_parser(
        "finetune-plan",
        help="Plan LoRA, QLoRA, or full fine-tuning VRAM breakdown and recommendations.",
    )
    p_ft.add_argument("--params-b", type=float, required=True, help="Model size in billions.")
    p_ft.add_argument("--method", choices=("full", "lora", "qlora"), default="qlora")
    p_ft.add_argument("--optimizer", choices=("adamw", "adamw8bit", "sgd"), default="adamw8bit")
    p_ft.add_argument("--rank", type=int, default=16, help="LoRA rank (default: 16).")
    p_ft.add_argument("--seq-len", type=int, default=2048, help="Sequence length (default: 2048).")
    p_ft.add_argument("--micro-batch", type=int, default=1, help="Micro-batch size (default: 1).")
    p_ft.add_argument(
        "--no-grad-checkpointing",
        action="store_true",
        help="Disable gradient checkpointing savings.",
    )
    p_ft.add_argument("--vram-gb", type=float, default=None, help="Target GPU VRAM in GB.")
    p_ft.add_argument("--json", action="store_true")
    p_ft.set_defaults(func=_cmd_finetune_plan)

    p_gguf = sub.add_parser(
        "gguf-offload",
        help="Calculate llama.cpp / Ollama GPU offload layers (-ngl) for a GGUF model.",
    )
    p_gguf.add_argument("--params-b", type=float, required=True, help="Model size in billions.")
    p_gguf.add_argument("--layers", type=int, required=True, help="Total transformer layers.")
    p_gguf.add_argument("--quant", default="Q4_K_M", help="GGUF quant (e.g., Q4_K_M, Q6_K, Q8_0).")
    p_gguf.add_argument("--vram-gb", type=float, default=8.0, help="GPU VRAM in GB (default: 8).")
    p_gguf.add_argument("--context", type=int, default=8192, help="Context length (default: 8192).")
    p_gguf.add_argument("--reserve-gb", type=float, default=0.75, help="OS/display VRAM reserve.")
    p_gguf.add_argument("--json", action="store_true")
    p_gguf.set_defaults(func=_cmd_gguf_offload)

    p_schema = sub.add_parser(
        "schema",
        help="Print or write JSON Schema (Draft 2020-12) for .gpuvet.toml or gpuvet.lock.json.",
    )
    p_schema.add_argument("kind", choices=("config", "lockfile"))
    p_schema.add_argument("--output", "-o", default=None)
    p_schema.set_defaults(func=_cmd_schema)

    p_ui = sub.add_parser(
        "ui",
        help="Launch the local Glary Utilities-style desktop web interface.",
    )
    p_ui.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    p_ui.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765).")
    p_ui.add_argument("--python", default=None, help="Default target Python env (e.g. C:\\ai-env).")
    p_ui.add_argument("--no-browser", action="store_true", help="Do not auto-open the browser.")
    p_ui.set_defaults(func=_cmd_ui)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
