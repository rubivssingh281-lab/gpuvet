"""End-to-end tests for the zero-dependency gpuvet local UI HTTP API server."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

from gpuvet.ui.server import create_ui_server


def _http_json(
    url: str,
    method: str = "GET",
    body: dict[str, object] | None = None,
) -> tuple[int, dict[str, object]]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=5) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


class TestUIServer(unittest.TestCase):
    def test_ui_serves_html_and_manual_api_endpoints(self) -> None:
        def fake_runner(cmd: list[str]) -> tuple[int, str, str]:
            # Simulate CPU-only CI machine deterministically
            return 127, "", f"not found: {cmd[0]}"

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            budget = tmp_path / "gpu-budget.toml"
            budget.write_text("[global]\nvram_limit_mb = 8192\n", encoding="utf-8")
            snap_dir = tmp_path / "snapshots"

            server = create_ui_server(
                host="127.0.0.1",
                port=0,
                default_python=r"C:\ai-env",
                snapshot_dir=snap_dir,
                budget_path=budget,
                runner=fake_runner,
            )
            port = server.server_address[1]
            base = f"http://127.0.0.1:{port}"
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                # 1. HTML utility interface loads
                with urllib.request.urlopen(f"{base}/", timeout=5) as resp:
                    html = resp.read().decode("utf-8")
                    self.assertEqual(resp.status, 200)
                    self.assertIn("1-Click Maintenance", html)

                # 2. Overview endpoint
                status, ov = _http_json(f"{base}/api/overview")
                self.assertEqual(status, 200)
                self.assertEqual(ov["default_python"], r"C:\ai-env")
                self.assertIn("badge", ov)

                # 3. Manual scan endpoint with toggles
                status, scan = _http_json(
                    f"{base}/api/scan",
                    method="POST",
                    body={"check_wheels": True, "check_dlls": True, "check_budget": True},
                )
                self.assertEqual(status, 200)
                findings = scan["findings"]
                assert isinstance(findings, list)
                codes = [f["code"] for f in findings]
                self.assertIn("GPUVET-BUDGET", codes)

                # 4. Snapshot save + diff round-trip
                status, saved = _http_json(
                    f"{base}/api/snapshots/save",
                    method="POST",
                    body={"name": "baseline"},
                )
                self.assertEqual(status, 200)
                self.assertEqual(saved["name"], "baseline")

                status, diff = _http_json(
                    f"{base}/api/snapshots/diff",
                    method="POST",
                    body={"name": "baseline"},
                )
                self.assertEqual(status, 200)
                self.assertFalse(diff["has_changes"])

                # 5. Fingerprint endpoint
                status, fp = _http_json(
                    f"{base}/api/fingerprint",
                    method="POST",
                    body={"format": "md"},
                )
                self.assertEqual(status, 200)
                self.assertIn("gpuvet", str(fp["content"]))

                # 6. Self-heal audit history & GPU process guard endpoints
                status, hist = _http_json(f"{base}/api/heal/history")
                self.assertEqual(status, 200)
                self.assertIn("history", hist)

                status, procs = _http_json(f"{base}/api/processes")
                self.assertEqual(status, 200)
                self.assertIn("processes", procs)
                self.assertIn("caches", procs)

                status, kill_preview = _http_json(
                    f"{base}/api/processes/kill",
                    method="POST",
                    body={"pid": 99999, "dry_run": True},
                )
                self.assertEqual(status, 200)
                self.assertTrue(kill_preview["dry_run"])
                self.assertFalse(kill_preview["terminated"])

                # 7. PATH sanitizer, VRAM estimator, and bench history endpoints
                status, san = _http_json(
                    f"{base}/api/sanitize",
                    method="POST",
                    body={"shell": "powershell"},
                )
                self.assertEqual(status, 200)
                self.assertIn("plan", san)
                self.assertIn("script", san)

                status, est = _http_json(
                    f"{base}/api/estimate",
                    method="POST",
                    body={"model": "llama-3.1-8b", "quant": "int4", "vram_gb": 8.0},
                )
                self.assertEqual(status, 200)
                self.assertIn("estimate", est)

                status, bhist = _http_json(f"{base}/api/bench/history")
                self.assertEqual(status, 200)
                self.assertIn("history", bhist)

                # 8. Precision matrix, lockfile save/verify, and redacted support bundle
                status, prec = _http_json(f"{base}/api/precision")
                self.assertEqual(status, 200)
                self.assertIn("precision", prec)

                status, lock_saved = _http_json(f"{base}/api/lock/save", method="POST", body={})
                self.assertEqual(status, 200)
                self.assertIn("saved", lock_saved)

                status, lock_ver = _http_json(f"{base}/api/lock/verify", method="POST", body={})
                self.assertEqual(status, 200)
                rep = lock_ver["report"]
                assert isinstance(rep, dict)
                self.assertTrue(rep["ok"])

                status, bun = _http_json(
                    f"{base}/api/bundle",
                    method="POST",
                    body={"redact": True},
                )
                self.assertEqual(status, 200)
                self.assertIn("manifest", bun)
            finally:
                server.shutdown()
                server.server_close()
                t.join(timeout=2)
