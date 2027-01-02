"""Zero-dependency local HTTP API server powering the gpuvet utility interface."""

from __future__ import annotations

import json
import webbrowser
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from gpuvet import __version__
from gpuvet.backends import detect_hardware
from gpuvet.backends.base import CommandRunner, default_command_runner
from gpuvet.badge import build_badge_payload
from gpuvet.bench import run_benchmark
from gpuvet.bench_history import compare_bench_runs, load_bench_history, record_bench_run
from gpuvet.bench_suite import BenchProfile, run_hardware_suite
from gpuvet.budget import BudgetConfigError, load_budget_config
from gpuvet.cache_audit import audit_ai_caches
from gpuvet.doctor.healer import (
    execute_self_heal,
    load_heal_history,
    rollback_from_freeze,
)
from gpuvet.doctor.ml_compat import evaluate_ml_compatibility
from gpuvet.doctor.wheels import detect_external_env_site_packages, scan_installed_wheels
from gpuvet.env_sanitizer import build_sanitized_env, render_launcher_script
from gpuvet.finetune_planner import plan_finetune_memory
from gpuvet.fingerprint import collect_fingerprint, render_html, render_json, render_markdown
from gpuvet.gguf_offload import plan_gguf_offload
from gpuvet.health_score import compute_health_score
from gpuvet.lockfile import verify_lockfile, write_lockfile
from gpuvet.metrics_export import render_prometheus_metrics
from gpuvet.models import DiagnosticFinding
from gpuvet.monitor import (
    check_multi_gpu_consistency,
    probe_vram_contention,
    sample_thermal_headroom,
)
from gpuvet.power_advisor import evaluate_power_profile, probe_power_snapshots
from gpuvet.precision_audit import audit_precision_support
from gpuvet.process_guard import (
    inspect_gpu_processes,
    scan_gpu_caches,
    terminate_gpu_process,
)
from gpuvet.snapshot import (
    DEFAULT_SNAPSHOT_DIR,
    diff_fingerprints,
    list_snapshots,
    load_snapshot,
    save_snapshot,
)
from gpuvet.support_bundle import create_support_bundle
from gpuvet.vram_estimator import MODEL_CATALOG, estimate_vram


def _load_index_html() -> bytes:
    try:
        return resources.files("gpuvet.ui.static").joinpath("index.html").read_bytes()
    except FileNotFoundError:
        return b"<h1>gpuvet UI assets not found</h1>"


def _resolve_python_exe(target_python: str | None) -> str | None:
    if not target_python:
        return None
    p = Path(target_python)
    if p.is_file():
        return str(p)
    win_py = p / "Scripts" / "python.exe"
    if win_py.is_file():
        return str(win_py)
    unix_py = p / "bin" / "python"
    if unix_py.is_file():
        return str(unix_py)
    return target_python


def _run_manual_scan(
    payload: dict[str, Any],
    *,
    runner: CommandRunner,
    budget_path: Path,
) -> dict[str, Any]:
    target_py = payload.get("target_python") or None
    check_wheels = bool(payload.get("check_wheels", True))
    check_dlls = bool(payload.get("check_dlls", True))
    check_eol = bool(payload.get("check_eol", True))
    check_nvcc = bool(payload.get("check_nvcc", False))
    check_multi_gpu = bool(payload.get("check_multi_gpu", True))
    check_budget = bool(payload.get("check_budget", True))

    fp = collect_fingerprint(
        runner=runner,
        check_nvcc=check_nvcc,
        budget_path=budget_path,
        target_python=target_py,
    )

    filtered: list[DiagnosticFinding] = []
    for f in fp.findings:
        if f.code in {"GPUVET001", "GPUVET002", "GPUVET003", "GPUVET004", "GPUVET008", "GPUVET011"}:
            if check_wheels:
                filtered.append(f)
        elif f.code in {"GPUVET006", "GPUVET007"}:
            if check_dlls:
                filtered.append(f)
        elif f.code == "GPUVET009":
            if check_eol:
                filtered.append(f)
        elif f.code == "GPUVET005":
            if check_nvcc:
                filtered.append(f)
        elif f.code != "GPUVET000":
            filtered.append(f)

    if check_multi_gpu and len(fp.devices) > 1:
        mg = check_multi_gpu_consistency(fp.devices)
        filtered.extend(x for x in mg if x.code != "GPUVET000")

    if check_budget and budget_path.is_file():
        try:
            load_budget_config(budget_path)
            filtered.append(
                DiagnosticFinding(
                    code="GPUVET-BUDGET",
                    severity="ok",
                    title="gpu-budget.toml schema is valid",
                    detail=f"Loaded declarative VRAM limits from {budget_path}.",
                )
            )
        except BudgetConfigError as exc:
            filtered.append(
                DiagnosticFinding(
                    code="GPUVET-BUDGET",
                    severity="error",
                    title="Invalid gpu-budget.toml configuration",
                    detail=str(exc),
                )
            )

    if not filtered:
        filtered.append(
            DiagnosticFinding(
                code="GPUVET000",
                severity="ok",
                title="All selected checks passed",
                detail=f"Backend={fp.backend}, Driver={fp.driver_version or 'N/A'}.",
            )
        )

    return {
        "fingerprint": fp.to_dict(),
        "findings": [asdict(f) for f in filtered],
        "badge": build_badge_payload(fp),
    }


class GPUVetUIServer(ThreadingHTTPServer):
    """ThreadingHTTPServer carrying injectable runtime config for testability."""

    def __init__(
        self,
        server_address: tuple[str, int],
        *,
        default_python: str | None = None,
        snapshot_dir: Path = DEFAULT_SNAPSHOT_DIR,
        budget_path: Path | None = None,
        runner: CommandRunner | None = None,
    ) -> None:
        self.default_python = default_python
        self.snapshot_dir = snapshot_dir
        self.budget_path = budget_path or Path("gpu-budget.toml")
        self.runner: CommandRunner = runner or default_command_runner
        super().__init__(server_address, _GPUVetRequestHandler)


class _GPUVetRequestHandler(BaseHTTPRequestHandler):
    server: GPUVetUIServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Keep terminal clean unless debugging
        return

    def _send_json(self, data: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        try:
            parsed = json.loads(raw.decode("utf-8"))
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        if path in {"/", "/index.html"}:
            html_bytes = _load_index_html()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html_bytes)))
            self.end_headers()
            self.wfile.write(html_bytes)
            return

        if path == "/api/overview":
            target_py = qs.get("python", [self.server.default_python or ""])[0] or None
            fp = collect_fingerprint(
                runner=self.server.runner,
                budget_path=self.server.budget_path,
                target_python=target_py,
            )
            self._send_json(
                {
                    "version": __version__,
                    "default_python": self.server.default_python or "",
                    "fingerprint": fp.to_dict(),
                    "badge": build_badge_payload(fp),
                    "snapshots": list_snapshots(self.server.snapshot_dir),
                }
            )
            return

        if path == "/api/snapshots":
            self._send_json({"snapshots": list_snapshots(self.server.snapshot_dir)})
            return

        if path == "/api/heal/history":
            hist_path = self.server.snapshot_dir.parent / "heal_history.jsonl"
            self._send_json({"history": load_heal_history(hist_path, limit=20)})
            return

        if path == "/api/processes":
            proc_rep = inspect_gpu_processes(runner=self.server.runner)
            cache_rep = scan_gpu_caches()
            self._send_json({"processes": proc_rep.to_dict(), "caches": cache_rep.to_dict()})
            return

        if path == "/api/bench/history":
            b_hist = self.server.snapshot_dir.parent / "bench_history.jsonl"
            items = load_bench_history(b_hist, limit=20)
            reg = compare_bench_runs(items[1], items[0]).to_dict() if len(items) >= 2 else None
            self._send_json({"history": items, "regression": reg})
            return

        if path == "/api/precision":
            hw = detect_hardware(runner=self.server.runner)
            cc = hw.devices[0].compute_capability if hw.devices else None
            strict = qs.get("strict", ["0"])[0] in {"1", "true", "yes"}
            rep = audit_precision_support(
                backend=hw.backend,
                compute_capability=cc,
                strict_determinism=strict,
            )
            self._send_json({"precision": rep.to_dict(), "text": rep.format_text()})
            return

        if path == "/api/compat":
            target_py = qs.get("target_python", [None])[0] or self.server.default_python or None
            site_pkgs = detect_external_env_site_packages(target_py)
            wheels = scan_installed_wheels(site_packages=site_pkgs)
            findings = evaluate_ml_compatibility(wheels)
            self._send_json(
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
                }
            )
            return

        if path == "/api/score":
            target_py = qs.get("target_python", [None])[0] or self.server.default_python or None
            fp = collect_fingerprint(runner=self.server.runner, target_python=target_py)
            score_rep = compute_health_score(fp.findings)
            self._send_json(
                {
                    "score": score_rep.score,
                    "grade": score_rep.grade,
                    "error_count": score_rep.error_count,
                    "warn_count": score_rep.warn_count,
                    "info_count": score_rep.info_count,
                    "deductions": score_rep.deductions,
                    "top_action": score_rep.top_action,
                }
            )
            return

        if path == "/api/power":
            power_rep = evaluate_power_profile(probe_power_snapshots(runner=self.server.runner))
            self._send_json(
                {
                    "verdict": power_rep.verdict,
                    "advisories": power_rep.advisories,
                    "snapshots": [asdict(s) for s in power_rep.snapshots],
                }
            )
            return

        if path == "/api/caches":
            audit_rep = audit_ai_caches()
            self._send_json(
                {
                    "total_mb": audit_rep.total_mb,
                    "cleanup_hints": audit_rep.cleanup_hints,
                    "entries": [
                        {
                            "name": e.name,
                            "path": e.path,
                            "exists": e.exists,
                            "size_mb": e.size_mb,
                            "file_count": e.file_count,
                        }
                        for e in audit_rep.entries
                    ],
                }
            )
            return

        if path == "/api/finetune-plan":
            try:
                ft_params_b = float(qs.get("params_b", ["7.0"])[0])
                ft_method = qs.get("method", ["qlora"])[0]
                ft_opt = qs.get("optimizer", ["adamw8bit"])[0]
                ft_rank = int(qs.get("rank", ["16"])[0])
                ft_seq = int(qs.get("seq_len", ["2048"])[0])
                ft_mb = int(qs.get("micro_batch", ["1"])[0])
                ft_gc = qs.get("grad_checkpointing", ["true"])[0].lower() != "false"
                ft_vram_raw = qs.get("vram_gb", [None])[0]
                ft_vram = float(ft_vram_raw) if ft_vram_raw is not None else None
                ft_plan = plan_finetune_memory(
                    params_b=ft_params_b,
                    method=ft_method,
                    optimizer=ft_opt,
                    lora_rank=ft_rank,
                    seq_len=ft_seq,
                    micro_batch_size=ft_mb,
                    grad_checkpointing=ft_gc,
                    vram_gb=ft_vram,
                )
            except ValueError as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return
            self._send_json(ft_plan.to_dict())
            return

        if path == "/api/gguf-offload":
            try:
                gg_params_b = float(qs.get("params_b", ["8.0"])[0])
                gg_layers = int(qs.get("layers", ["32"])[0])
                gg_quant = qs.get("quant", ["Q4_K_M"])[0]
                gg_vram = float(qs.get("vram_gb", ["8.0"])[0])
                gg_ctx = int(qs.get("context", ["8192"])[0])
                gg_plan = plan_gguf_offload(
                    params_b=gg_params_b,
                    total_layers=gg_layers,
                    quant=gg_quant,
                    vram_gb=gg_vram,
                    context_length=gg_ctx,
                )
            except ValueError as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return
            self._send_json(gg_plan.to_dict())
            return

        if path == "/metrics":
            target_py = qs.get("target_python", [None])[0] or self.server.default_python or None
            fp_metrics = collect_fingerprint(runner=self.server.runner, target_python=target_py)
            prom_bytes = render_prometheus_metrics(fp_metrics).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
            self.send_header("Content-Length", str(len(prom_bytes)))
            self.end_headers()
            self.wfile.write(prom_bytes)
            return

        self._send_json({"error": f"Unknown endpoint: {path}"}, HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        payload = self._read_json_body()
        target_py = payload.get("target_python") or self.server.default_python or None

        try:
            if path == "/api/scan":
                data = _run_manual_scan(
                    {**payload, "target_python": target_py},
                    runner=self.server.runner,
                    budget_path=self.server.budget_path,
                )
                self._send_json(data)
                return

            if path == "/api/heal":
                dry_run = bool(payload.get("dry_run", True))
                fp = collect_fingerprint(
                    runner=self.server.runner,
                    budget_path=self.server.budget_path,
                    target_python=target_py,
                )
                res = execute_self_heal(
                    fp,
                    snapshot_dir=self.server.snapshot_dir,
                    dry_run=dry_run,
                    runner=self.server.runner,
                    target_python=target_py,
                    save_snapshot_fn=lambda n: save_snapshot(
                        fp, name=n, snapshot_dir=self.server.snapshot_dir
                    ),
                )
                self._send_json(asdict(res))
                return

            if path == "/api/rollback":
                name = str(payload.get("name") or "pre-heal")
                freeze = self.server.snapshot_dir / f"{name}.requirements.txt"
                ok, out = rollback_from_freeze(
                    freeze,
                    runner=self.server.runner,
                    python_exe=target_py,
                )
                self._send_json({"ok": ok, "output": out})
                return

            if path == "/api/processes/kill":
                pid = int(payload.get("pid") or 0)
                dry_run = bool(payload.get("dry_run", True))
                force = bool(payload.get("force", False))
                term = terminate_gpu_process(
                    pid,
                    dry_run=dry_run,
                    force=force,
                    runner=self.server.runner,
                )
                self._send_json(term.to_dict())
                return

            if path == "/api/snapshots/save":
                name = str(payload.get("name") or "known-good")
                fp = collect_fingerprint(
                    runner=self.server.runner,
                    budget_path=self.server.budget_path,
                    target_python=target_py,
                )
                saved = save_snapshot(fp, name=name, snapshot_dir=self.server.snapshot_dir)
                self._send_json(
                    {
                        "saved": str(saved),
                        "name": saved.stem,
                        "snapshots": list_snapshots(self.server.snapshot_dir),
                    }
                )
                return

            if path == "/api/snapshots/diff":
                name = str(payload.get("name") or "known-good")
                baseline = load_snapshot(name, snapshot_dir=self.server.snapshot_dir)
                current = collect_fingerprint(
                    runner=self.server.runner,
                    budget_path=self.server.budget_path,
                    target_python=target_py,
                )
                diff = diff_fingerprints(baseline, current, snapshot_name=name)
                self._send_json(
                    {
                        "snapshot_name": diff.snapshot_name,
                        "has_changes": diff.has_changes,
                        "changes": [asdict(c) for c in diff.changes],
                        "text": diff.format_text(),
                    }
                )
                return

            if path == "/api/bench/suite":
                raw_prof = str(payload.get("profile") or "both")
                prof: BenchProfile = (
                    raw_prof if raw_prof in {"ai", "gaming", "both"} else "both"  # type: ignore[assignment]
                )
                seconds = float(payload.get("seconds") or 2.0)
                suite = run_hardware_suite(
                    profile=prof,
                    duration_sec=seconds,
                    python_exe=_resolve_python_exe(target_py),
                    runner=self.server.runner,
                )
                suite_dict = suite.to_dict()
                if bool(payload.get("save_history", True)):
                    record_bench_run(
                        suite_dict,
                        profile=prof,
                        history_path=self.server.snapshot_dir.parent / "bench_history.jsonl",
                    )
                self._send_json({"suite": suite_dict, "report": suite.format_report()})
                return

            if path == "/api/bench":
                dtype = str(payload.get("dtype") or "fp16")
                size = int(payload.get("size") or 4096)
                seconds = float(payload.get("seconds") or 2.0)
                bench_res = run_benchmark(
                    matrix_size=size,
                    duration_sec=seconds,
                    dtype=dtype,
                    python_exe=_resolve_python_exe(target_py),
                    runner=self.server.runner,
                )
                self._send_json({"result": bench_res.to_dict(), "card": bench_res.format_card()})
                return

            if path == "/api/monitor/multi-gpu":
                hw = detect_hardware(runner=self.server.runner)
                findings = check_multi_gpu_consistency(hw.devices)
                self._send_json({"findings": [asdict(f) for f in findings]})
                return

            if path == "/api/monitor/thermal":
                duration = float(payload.get("duration") or 4.0)
                interval = float(payload.get("interval") or 2.0)
                pred = sample_thermal_headroom(
                    duration_sec=duration,
                    interval_sec=interval,
                    runner=self.server.runner,
                )
                self._send_json({"prediction": pred.to_dict(), "text": pred.format_text()})
                return

            if path == "/api/monitor/contention":
                rep = probe_vram_contention(runner=self.server.runner)
                self._send_json({"report": rep.to_dict(), "text": rep.format_text()})
                return

            if path == "/api/fingerprint":
                fmt = str(payload.get("format") or "md")
                fp = collect_fingerprint(
                    runner=self.server.runner,
                    budget_path=self.server.budget_path,
                    target_python=target_py,
                )
                if fmt == "json":
                    content = render_json(fp)
                elif fmt == "html":
                    content = render_html(fp)
                else:
                    content = render_markdown(fp)
                self._send_json(
                    {"format": fmt, "content": content, "badge": build_badge_payload(fp)}
                )
                return

            if path == "/api/sanitize":
                shell = str(payload.get("shell") or "powershell")
                plan = build_sanitized_env(target_python=target_py)
                self._send_json(
                    {
                        "plan": plan.to_dict(),
                        "script": render_launcher_script(plan, shell=shell),
                    }
                )
                return

            if path == "/api/estimate":
                est = estimate_vram(
                    model=payload.get("model") or None,
                    params_b=(
                        float(payload["params_b"])
                        if payload.get("params_b") not in (None, "")
                        else None
                    ),
                    quant=str(payload.get("quant") or "int4"),
                    mode=str(payload.get("mode") or "inference"),
                    vram_gb=float(payload.get("vram_gb") or 8.0),
                    batch_size=int(payload.get("batch_size") or 1),
                    seq_len=int(payload.get("seq_len") or 4096),
                    gradient_checkpointing=bool(payload.get("grad_checkpoint", False)),
                )
                self._send_json(
                    {
                        "estimate": est.to_dict(),
                        "text": est.format_text(),
                        "catalog": sorted(MODEL_CATALOG),
                    }
                )
                return

            if path == "/api/lock/save":
                fp = collect_fingerprint(
                    runner=self.server.runner,
                    budget_path=self.server.budget_path,
                    target_python=target_py,
                )
                lock_path = self.server.snapshot_dir.parent / "gpuvet.lock.json"
                saved = write_lockfile(fp, output_path=lock_path)
                self._send_json({"saved": str(saved)})
                return

            if path == "/api/lock/verify":
                fp = collect_fingerprint(
                    runner=self.server.runner,
                    budget_path=self.server.budget_path,
                    target_python=target_py,
                )
                lock_path = self.server.snapshot_dir.parent / "gpuvet.lock.json"
                lock_rep = verify_lockfile(fp, lockfile_path=lock_path)
                self._send_json({"report": lock_rep.to_dict(), "text": lock_rep.format_text()})
                return

            if path == "/api/bundle":
                fp = collect_fingerprint(
                    runner=self.server.runner,
                    budget_path=self.server.budget_path,
                    target_python=target_py,
                )
                out_zip = self.server.snapshot_dir.parent / "gpuvet-support-bundle.zip"
                manifest = create_support_bundle(
                    fp,
                    output_path=out_zip,
                    heal_history_path=self.server.snapshot_dir.parent / "heal_history.jsonl",
                    runner=self.server.runner,
                    redact=bool(payload.get("redact", True)),
                )
                self._send_json({"manifest": manifest.to_dict()})
                return

            self._send_json({"error": f"Unknown endpoint: {path}"}, HTTPStatus.NOT_FOUND)
        except (FileNotFoundError, RuntimeError, ValueError) as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)


def create_ui_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    default_python: str | None = None,
    snapshot_dir: Path = DEFAULT_SNAPSHOT_DIR,
    budget_path: Path | None = None,
    runner: CommandRunner | None = None,
) -> GPUVetUIServer:
    """Create a configured local GPUVetUIServer instance."""
    return GPUVetUIServer(
        (host, port),
        default_python=default_python,
        snapshot_dir=snapshot_dir,
        budget_path=budget_path,
        runner=runner,
    )


def launch_ui(
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    default_python: str | None = None,
    open_browser: bool = True,
) -> int:
    """Start the local gpuvet desktop utility web server and optionally open the browser."""
    server = create_ui_server(host=host, port=port, default_python=default_python)
    actual_port = server.server_address[1]
    url = f"http://{host}:{actual_port}/"
    print(f"gpuvet utility interface running at {url} (Press Ctrl+C to stop)")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down gpuvet UI.")
    finally:
        server.server_close()
    return 0
