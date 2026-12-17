"""Unified CLI entry point for gpuvet (zero third-party runtime dependencies)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from gpuvet import __version__
from gpuvet.bench import run_benchmark
from gpuvet.doctor.healer import execute_self_heal, rollback_from_freeze
from gpuvet.fingerprint import collect_fingerprint, render_html, render_json, render_markdown
from gpuvet.precommit import run_precommit_checks
from gpuvet.snapshot import (
    DEFAULT_SNAPSHOT_DIR,
    diff_fingerprints,
    list_snapshots,
    load_snapshot,
    save_snapshot,
)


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

    if args.output:
        out_path = Path(args.output)
        out_path.write_text(content, encoding="utf-8")
        print(f"Wrote fingerprint to {out_path}")
    else:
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
        res = run_benchmark(
            matrix_size=args.size,
            iterations=args.iters,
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
    p_bench.add_argument("--iters", type=int, default=40, help="Iterations (default: 40).")
    p_bench.add_argument("--dtype", choices=("fp16", "bf16"), default="fp16")
    p_bench.add_argument("--python", default=None, help="Target Python executable with torch.")
    p_bench.add_argument("--json", action="store_true", help="Output machine-readable JSON.")
    p_bench.set_defaults(func=_cmd_bench)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
