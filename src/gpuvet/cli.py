"""Unified CLI entry point for gpuvet (zero third-party runtime dependencies)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from gpuvet import __version__
from gpuvet.backends import detect_hardware
from gpuvet.badge import write_badge_json
from gpuvet.bench import run_benchmark
from gpuvet.bench_suite import run_hardware_suite
from gpuvet.doctor.healer import execute_self_heal, rollback_from_freeze
from gpuvet.fingerprint import collect_fingerprint, render_html, render_json, render_markdown
from gpuvet.monitor import (
    check_multi_gpu_consistency,
    probe_vram_contention,
    sample_thermal_headroom,
)
from gpuvet.precommit import run_precommit_checks
from gpuvet.snapshot import (
    DEFAULT_SNAPSHOT_DIR,
    diff_fingerprints,
    list_snapshots,
    load_snapshot,
    save_snapshot,
)
from gpuvet.ui.server import launch_ui


def _cmd_doctor(args: argparse.Namespace) -> int:
    fp = collect_fingerprint(check_nvcc=args.check_nvcc, target_python=args.python)
    if args.json:
        print(render_json(fp))
    else:
        print(render_markdown(fp))
    has_errors = any(f.severity == "error" for f in fp.findings)
    return 1 if has_errors else 0


def _cmd_heal(args: argparse.Namespace) -> int:
    fp = collect_fingerprint(check_nvcc=False, target_python=args.python)
    snap_dir = Path(args.snapshot_dir)

    if not args.yes:
        plan = execute_self_heal(fp, snapshot_dir=snap_dir, dry_run=True)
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
        save_snapshot_fn=lambda name: save_snapshot(fp, name=name, snapshot_dir=snap_dir),
    )
    print(result.message)
    return 0 if result.healed else 1


def _cmd_rollback(args: argparse.Namespace) -> int:
    freeze_path = Path(args.snapshot_dir) / f"{args.name}.requirements.txt"
    ok, output = rollback_from_freeze(freeze_path)
    print(output or ("Rollback succeeded." if ok else "Rollback failed."))
    return 0 if ok else 1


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
    try:
        if args.profile in {"ai", "gaming", "both"}:
            suite = run_hardware_suite(
                profile=args.profile,
                duration_sec=args.seconds,
                python_exe=args.python,
            )
            print(json.dumps(suite.to_dict(), indent=2) if args.json else suite.format_report())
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
    if args.json:
        print(json.dumps(res.to_dict(), indent=2))
    else:
        print(res.format_card())
    return 0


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
    p_doc.set_defaults(func=_cmd_doctor)

    p_heal = sub.add_parser(
        "heal",
        help="Transactionally repair broken GPU wheels with live GPU verification & auto-rollback.",
    )
    p_heal.add_argument("--yes", "-y", action="store_true", help="Apply fixes without prompting.")
    p_heal.add_argument("--python", default=None, help="Target Python executable or venv root.")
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
    p_rb.add_argument("--snapshot-dir", default=str(DEFAULT_SNAPSHOT_DIR))
    p_rb.set_defaults(func=_cmd_rollback)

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
    p_bench.add_argument("--json", action="store_true", help="Output machine-readable JSON.")
    p_bench.set_defaults(func=_cmd_bench)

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
