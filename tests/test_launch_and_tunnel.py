"""WebUI launcher, port resolution, console log throttling, Gradio FRP, and TunnelManager tests."""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import re
import shlex
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.gradio_tunnel import GradioTunnel
from core.paths import resolve_paths
from core.tunnel import TunnelManager
from scripts.launch import (
    _build_tunnel_manager,
    _ensure_webui_theme_assets,
    _extract_port_override,
    build_launch_command,
    parse_args as parse_launch_args,
    resolve_launch_port,
    should_emit_console_line,
    should_restart_webui,
)
from scripts.setup import parse_args as parse_setup_args


class LaunchAndTunnelTests(unittest.TestCase):
    def test_setup_and_launch_arg_parsing_with_dashes(self) -> None:
        s_args = parse_setup_args(
            shlex.split("--webui=Forge-Neo '--drive-folder=My AI' --gdrive")
        )
        self.assertEqual(s_args.webui, "Forge-Neo")
        self.assertEqual(s_args.drive_folder, "My AI")
        self.assertTrue(s_args.gdrive)
        self.assertFalse(s_args.no_sdxl_vae)

        l_args = parse_launch_args(
            shlex.split("--tunnel=auto '--args=--sage --fast-fp8' --skip-deps")
        )
        self.assertEqual(l_args.tunnel, "auto")
        self.assertEqual(l_args.args, "--sage --fast-fp8")
        self.assertTrue(l_args.skip_deps)

        cmd = build_launch_command(
            ui="Forge-Neo",
            python_exe="/tmp/NEO/bin/python3",
            extra_args="--sage --fast-fp8",
            use_default_args=True,
            cpu_mode=False,
            port=7860,
        )
        self.assertIn("--xformers --cuda-malloc --cuda-stream", cmd)
        self.assertIn("--sage --fast-fp8", cmd)

    def test_launch_does_not_import_heavy_imaging_libs(self) -> None:
        launch_src = (REPO_ROOT / "scripts" / "launch.py").read_text(encoding="utf-8")
        tree = ast.parse(launch_src)
        imported_modules = {
            node.module
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module
        }
        self.assertNotIn("PIL", imported_modules)
        self.assertNotIn("numpy", imported_modules)

    def test_webui_console_log_throttles_progress_and_duplicate_spam(self) -> None:
        state: dict[str, object] = {}
        self.assertTrue(should_emit_console_line("10%|#         | 2/20 [00:01<00:09, 2.00it/s]\n", state, now=10.0))
        self.assertFalse(should_emit_console_line("20%|##        | 4/20 [00:01<00:08, 2.00it/s]\n", state, now=10.4))
        self.assertTrue(should_emit_console_line("50%|#####     | 10/20 [00:02<00:05, 2.00it/s]\n", state, now=12.0))
        self.assertTrue(should_emit_console_line("100%|##########| 20/20 [00:03<00:00, 6.00it/s]\n", state, now=12.1))
        # Back-to-back duplicate tqdm 100% summary line is suppressed
        self.assertFalse(should_emit_console_line("100%|##########| 20/20 [00:03<00:00, 5.98it/s]\n", state, now=12.2))

        # Consecutive identical lines are capped at 3 until a new message arrives
        for idx in range(1, 6):
            allowed = should_emit_console_line("[WARN] noisy extension message\n", state, now=20.0 + idx)
            self.assertEqual(allowed, idx <= 3)
        self.assertTrue(should_emit_console_line("Model loaded in 4.2s.\n", state, now=30.0))

    def test_fooocus_custom_port_override(self) -> None:
        cmd_default = build_launch_command("Fooocus", "/tmp/PY-310/bin/python3", "", True, False, 7865)
        self.assertEqual(cmd_default.count("--port"), 1)
        self.assertIn("--port 7865", cmd_default)

        cmd_custom = build_launch_command("Fooocus", "/tmp/PY-310/bin/python3", "", True, False, 7870)
        self.assertEqual(cmd_custom.count("--port"), 1)
        self.assertIn("--port 7870", cmd_custom)

    def test_port_override_extraction_and_exact_share_strip(self) -> None:
        self.assertEqual(_extract_port_override("--sage --port 7890 --fast-fp8"), 7890)
        self.assertEqual(_extract_port_override("--port=8190"), 8190)
        self.assertIsNone(_extract_port_override("--sage --fast-fp8"))

        cmd = build_launch_command("Forge-Neo", "/tmp/NEO/bin/python3", "--share --share-preview", True, False, 7860)
        self.assertNotIn(" --share ", f" {cmd} ")
        self.assertIn("--share-preview", cmd)

    def test_resolve_launch_port_handles_explicit_conflict_and_auto_failover(self) -> None:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.bind(("127.0.0.1", 0))
        srv.listen(8)
        srv.settimeout(0.2)
        busy_port = srv.getsockname()[1]
        stop_srv = threading.Event()

        def _accept_loop() -> None:
            while not stop_srv.is_set():
                try:
                    conn, _ = srv.accept()
                    conn.close()
                except socket.timeout:
                    continue
                except OSError:
                    break

        t = threading.Thread(target=_accept_loop, daemon=True)
        t.start()
        try:
            self.assertIsNone(resolve_launch_port(default_port=7860, cli_port=busy_port))
            self.assertIsNone(resolve_launch_port(default_port=busy_port, extra_args=f"--port {busy_port}"))

            fallback = resolve_launch_port(default_port=busy_port)
            self.assertIsNotNone(fallback)
            assert fallback is not None
            self.assertGreater(fallback, busy_port)

            comfy_cmd = build_launch_command("ComfyUI", "python3", "", True, False, fallback)
            self.assertIn(f"--port {fallback}", comfy_cmd)
        finally:
            stop_srv.set()
            srv.close()
            t.join(timeout=2)

    def test_ngrok_and_zrok_require_valid_token(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {"DIFFUSIONLAB_HOME": tmp}, clear=False):
                self.assertIsNone(_build_tunnel_manager(7860, "ngrok", ""))
                self.assertIsNone(_build_tunnel_manager(7860, "zrok", ""))
                self.assertIsNone(_build_tunnel_manager(7860, "none", ""))
                self.assertIsNotNone(_build_tunnel_manager(7860, "auto", ""))
                pinggy_only = _build_tunnel_manager(7860, "pinggy", "")
                self.assertIsNotNone(pinggy_only)
                assert pinggy_only is not None
                self.assertEqual(pinggy_only.tunnel_list[0]["note"], "Auto-renews")

    def test_pinggy_and_ngrok_modern_url_regexes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {"DIFFUSIONLAB_HOME": tmp}, clear=False):
                mgr = _build_tunnel_manager(7860, "auto", "")
                self.assertIsNotNone(mgr)
                assert mgr is not None
                pinggy_spec = next(t for t in mgr.tunnel_list if t["name"] == "Pinggy")
                self.assertIn("UserKnownHostsFile=/dev/null", pinggy_spec["command"])
                self.assertIn("-T -p 443", pinggy_spec["command"])
                self.assertIn("BatchMode=yes", pinggy_spec["command"])
                for sample in (
                    "https://rnxyz.run.pinggy-free.link",
                    "https://abc123.a.free.pinggy.link",
                    "https://xyz999.a.pinggy.link",
                    "https://hoxwy-103-186-58-82.free.pinggy.net",
                ):
                    self.assertIsNotNone(pinggy_spec["pattern"].search(sample), msg=sample)
                self.assertIsNone(pinggy_spec["pattern"].search("https://dashboard.pinggy.io"))

        ngrok_re = re.compile(r"https://[\w.-]+\.ngrok(?:-free)?\.(?:app|io|dev)")
        for sample in (
            "https://abcd-1234.ngrok-free.app",
            "https://abcd-1234.ngrok-free.dev",
            "https://custom-domain.ngrok.app",
        ):
            self.assertIsNotNone(ngrok_re.search(sample), msg=sample)
        self.assertIsNone(ngrok_re.search("https://dashboard.ngrok.com/get-started"))

    def test_gradio_tunnel_wait_and_large_stdout_drain(self) -> None:
        t = GradioTunnel("example.com", 7000, "127.0.0.1", 7860, "tok")
        self.assertEqual(t.wait(), 1)
        fake_proc = mock.MagicMock()
        fake_proc.wait.return_value = 2
        t.proc = fake_proc
        self.assertEqual(t.wait(), 2)

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            done_marker = base / "drained.txt"
            fake_frpc = base / "fake_frpc.py"
            fake_frpc.write_text(
                "import sys, time\n"
                "from pathlib import Path\n"
                "sys.stdout.write('2026/12/26 banner line\\nstart proxy success: https://drain-check.gradio.live\\n')\n"
                "sys.stdout.flush()\n"
                "chunk = ('x' * 120) + '\\n'\n"
                "for _ in range(3000):\n"
                "    sys.stdout.write(chunk)\n"
                "sys.stdout.flush()\n"
                f"Path({str(done_marker)!r}).write_text('ok', encoding='utf-8')\n"
                "time.sleep(5)\n",
                encoding="utf-8",
            )

            real_popen = subprocess.Popen

            def _redirect_popen(_cmd, **kwargs):
                return real_popen([sys.executable, str(fake_frpc)], **kwargs)

            tun = GradioTunnel("example.com", 7000, "127.0.0.1", 7860, "share_tok")
            tun.timeout = 10
            with mock.patch.object(GradioTunnel, "ensure_binary", return_value=fake_frpc), \
                 mock.patch("core.gradio_tunnel.subprocess.Popen", side_effect=_redirect_popen):
                try:
                    url = tun.start()
                    self.assertEqual(url, "https://drain-check.gradio.live")
                    deadline = time.monotonic() + 5.0
                    while time.monotonic() < deadline and not done_marker.exists():
                        time.sleep(0.05)
                    self.assertTrue(done_marker.exists(), "frpc child blocked writing >360 KB to stdout pipe")
                finally:
                    tun.kill()

    def test_tunnel_manager_url_extraction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state_file = Path(tmp) / "tunnels.json"
            mgr = TunnelManager(
                port=7860,
                check_local_port=False,
                timeout=5,
                state_file=state_file,
                auto_restart=True,
            )
            mgr.add_tunnel(command="echo test", name="Cloudflared", pattern=r"https://[\w-]+\.trycloudflare\.com")
            matched = mgr._extract_url(
                "2026-12-26 INF |  https://demo-dl-123.trycloudflare.com  |",
                mgr.tunnel_list[0],
            )
            self.assertTrue(matched)
            self.assertEqual(mgr.active_urls["Cloudflared"], "https://demo-dl-123.trycloudflare.com")
            saved = json.loads(state_file.read_text(encoding="utf-8"))
            self.assertEqual(saved["Cloudflared"], "https://demo-dl-123.trycloudflare.com")

            mgr._extract_url(
                "2026-12-26 INF |  https://demo-dl-456.trycloudflare.com  |",
                mgr.tunnel_list[0],
                announce_reconnect=True,
            )
            self.assertEqual(mgr.active_urls["Cloudflared"], "https://demo-dl-456.trycloudflare.com")
            saved2 = json.loads(state_file.read_text(encoding="utf-8"))
            self.assertEqual(saved2["Cloudflared"], "https://demo-dl-456.trycloudflare.com")

    def test_live_tunnel_manager_end_to_end_reconnect_and_shutdown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            counter_file = base / "runs.txt"
            state_file = base / "tunnels.json"
            mock_tunnel_script = base / "mock_tunnel.py"
            mock_tunnel_script.write_text(
                "import sys, time\n"
                "from pathlib import Path\n"
                f"cf = Path({str(counter_file)!r})\n"
                "n = int(cf.read_text()) + 1 if cf.exists() else 1\n"
                "cf.write_text(str(n))\n"
                "print(f'ready https://e2e-run-{n}.trycloudflare.com', flush=True)\n"
                "if n == 1:\n"
                "    time.sleep(0.2)\n"
                "    sys.exit(1)\n"
                "time.sleep(10)\n",
                encoding="utf-8",
            )

            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind(("127.0.0.1", 0))
            srv.listen(16)
            srv.settimeout(0.2)
            port = srv.getsockname()[1]
            stop_srv = threading.Event()

            def _accept_loop() -> None:
                while not stop_srv.is_set():
                    try:
                        conn, _ = srv.accept()
                        conn.close()
                    except socket.timeout:
                        continue
                    except OSError:
                        break

            srv_thread = threading.Thread(target=_accept_loop, daemon=True)
            srv_thread.start()

            try:
                mgr = TunnelManager(
                    port=port,
                    check_local_port=True,
                    timeout=10,
                    log_dir=base / "logs",
                    state_file=state_file,
                    auto_restart=True,
                    max_restarts=3,
                )
                mgr.add_tunnel(
                    command=f'"{sys.executable}" "{mock_tunnel_script}"',
                    name="Cloudflared",
                    pattern=r"https://[\w-]+\.trycloudflare\.com",
                )
                with mgr:
                    deadline = time.monotonic() + 8.0
                    reconnected = False
                    while time.monotonic() < deadline:
                        if mgr.active_urls.get("Cloudflared") == "https://e2e-run-2.trycloudflare.com":
                            reconnected = True
                            break
                        time.sleep(0.15)
                    self.assertTrue(reconnected, msg=f"Did not auto-reconnect; state={mgr.active_urls}")
                    persisted = json.loads(state_file.read_text(encoding="utf-8"))
                    self.assertEqual(persisted["Cloudflared"], "https://e2e-run-2.trycloudflare.com")
                self.assertFalse(mgr._is_running)
                self.assertEqual(len(mgr.processes), 0)
                self.assertEqual(json.loads(state_file.read_text(encoding="utf-8")), {})
            finally:
                stop_srv.set()
                srv.close()
                srv_thread.join(timeout=2)

    def test_tunnel_manager_clears_persisted_urls_on_individual_disconnect(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            state_file = base / "tunnels.json"
            short_tunnel = base / "short_tunnel.py"
            long_tunnel = base / "long_tunnel.py"
            short_tunnel.write_text(
                "import time\n"
                "print('ready https://short-one.trycloudflare.com', flush=True)\n"
                "time.sleep(0.25)\n",
                encoding="utf-8",
            )
            long_tunnel.write_text(
                "import time\n"
                "print('ready https://long-stay.gradio.live', flush=True)\n"
                "time.sleep(10)\n",
                encoding="utf-8",
            )

            mgr = TunnelManager(
                port=7860,
                check_local_port=False,
                timeout=5,
                log_dir=base / "logs",
                state_file=state_file,
                auto_restart=False,
            )
            mgr.add_tunnel(
                command=f'"{sys.executable}" "{short_tunnel}"',
                name="Cloudflared",
                pattern=r"https://[\w-]+\.trycloudflare\.com",
            )
            mgr.add_tunnel(
                command=f'"{sys.executable}" "{long_tunnel}"',
                name="Gradio",
                pattern=r"https://[\w-]+\.gradio\.live",
            )
            with mgr:
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    if "Gradio" in mgr.active_urls and "Cloudflared" not in mgr.active_urls and len(mgr.urls) >= 2:
                        break
                    time.sleep(0.1)
                mid_saved = json.loads(state_file.read_text(encoding="utf-8"))
                self.assertNotIn("Cloudflared", mid_saved)
                self.assertEqual(mid_saved.get("Gradio"), "https://long-stay.gradio.live")

            self.assertEqual(json.loads(state_file.read_text(encoding="utf-8")), {})

    def test_tunnel_manager_health_probe_restarts_zombie_tunnel(self) -> None:
        def _resp_with_code(code: int) -> mock.MagicMock:
            r = mock.MagicMock()
            r.status_code = code
            r.__enter__.return_value = r
            r.__exit__.return_value = False
            return r

        with mock.patch("core.tunnel.requests.get", return_value=_resp_with_code(200)):
            self.assertTrue(TunnelManager.probe_tunnel_url("https://healthy.trycloudflare.com"))
        with mock.patch("core.tunnel.requests.get", return_value=_resp_with_code(401)):
            self.assertTrue(TunnelManager.probe_tunnel_url("https://auth-protected.gradio.live"))
        for dead_code in (404, 502, 504, 530):
            with mock.patch("core.tunnel.requests.get", return_value=_resp_with_code(dead_code)):
                self.assertFalse(TunnelManager.probe_tunnel_url("https://dead.trycloudflare.com"))
        with mock.patch("core.tunnel.requests.get", side_effect=requests.Timeout("timed out")):
            self.assertFalse(TunnelManager.probe_tunnel_url("https://timeout.trycloudflare.com"))

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            counter_file = base / "zombie_runs.txt"
            zombie_script = base / "zombie_tunnel.py"
            zombie_script.write_text(
                "import time\n"
                "from pathlib import Path\n"
                f"cf = Path({str(counter_file)!r})\n"
                "n = int(cf.read_text()) + 1 if cf.exists() else 1\n"
                "cf.write_text(str(n))\n"
                "print(f'ready https://zombie-run-{n}.trycloudflare.com', flush=True)\n"
                "time.sleep(20)\n",
                encoding="utf-8",
            )

            mgr = TunnelManager(
                port=7860,
                check_local_port=False,
                timeout=5,
                log_dir=base / "logs",
                health_check_interval=0.15,
                max_health_failures=2,
                auto_restart=True,
            )
            mgr.add_tunnel(
                command=f'"{sys.executable}" "{zombie_script}"',
                name="Cloudflared",
                pattern=r"https://[\w-]+\.trycloudflare\.com",
            )

            def _fake_probe(url: str, timeout: float = 8.0) -> bool:
                return "zombie-run-2" in url

            with mock.patch.object(TunnelManager, "probe_tunnel_url", side_effect=_fake_probe):
                with mgr:
                    deadline = time.monotonic() + 8.0
                    healed = False
                    while time.monotonic() < deadline:
                        if mgr.active_urls.get("Cloudflared") == "https://zombie-run-2.trycloudflare.com":
                            healed = True
                            break
                        time.sleep(0.1)
                    self.assertTrue(healed, msg=f"Zombie tunnel was not restarted; active={mgr.active_urls}")

    def test_should_restart_webui_crash_loop_guard(self) -> None:
        self.assertEqual(should_restart_webui(exit_code=0, uptime_seconds=5.0, crash_count=0), (False, 0))
        self.assertEqual(
            should_restart_webui(exit_code=1, uptime_seconds=5.0, crash_count=0, auto_restart=False),
            (False, 0),
        )

        # Rapid startup crashes (<90s) allow up to max_crashes=3 then abort on 4th
        r1, c1 = should_restart_webui(exit_code=1, uptime_seconds=12.0, crash_count=0, max_crashes=3)
        self.assertEqual((r1, c1), (True, 1))
        r2, c2 = should_restart_webui(exit_code=1, uptime_seconds=12.0, crash_count=c1, max_crashes=3)
        self.assertEqual((r2, c2), (True, 2))
        r3, c3 = should_restart_webui(exit_code=1, uptime_seconds=12.0, crash_count=c2, max_crashes=3)
        self.assertEqual((r3, c3), (True, 3))
        r4, c4 = should_restart_webui(exit_code=1, uptime_seconds=12.0, crash_count=c3, max_crashes=3)
        self.assertEqual((r4, c4), (False, 4))

        # Mid-session OOM crash after >=90s healthy uptime resets crash counter back to 1
        r_oom, c_oom = should_restart_webui(exit_code=137, uptime_seconds=600.0, crash_count=3, max_crashes=3)
        self.assertEqual((r_oom, c_oom), (True, 1))

    def test_gradio_allowed_paths_injected_for_drive_and_tmp(self) -> None:
        allowed = [Path("/tmp"), Path("/content/drive")]
        neo_cmd = build_launch_command(
            ui="Forge-Neo",
            python_exe="/tmp/NEO/bin/python3",
            extra_args="",
            use_default_args=True,
            cpu_mode=False,
            port=7860,
            allowed_paths=allowed,
        )
        self.assertIn(f'--gradio-allowed-path="{Path("/tmp")}"', neo_cmd)
        self.assertIn(f'--gradio-allowed-path="{Path("/content/drive")}"', neo_cmd)

        sdnext_cmd = build_launch_command(
            ui="SD.Next",
            python_exe="/tmp/R-F/bin/python3",
            extra_args="",
            use_default_args=True,
            cpu_mode=False,
            port=7860,
            allowed_paths=allowed,
        )
        self.assertIn(f'--allowed-paths "{Path("/tmp")}" "{Path("/content/drive")}"', sdnext_cmd)

    def test_native_env_launch_strips_default_xformers_and_reseeds_theme(self) -> None:
        native_neo = build_launch_command(
            ui="Forge-Neo",
            python_exe="/tmp/NEO/bin/python3",
            extra_args="",
            use_default_args=True,
            cpu_mode=False,
            port=7860,
            native_env=True,
        )
        self.assertNotIn("--xformers", native_neo)
        self.assertIn("--cuda-malloc --cuda-stream", native_neo)
        self.assertIn("--skip-python-version-check", native_neo)

        explicit_xformers = build_launch_command(
            ui="Forge-Neo",
            python_exe="/tmp/NEO/bin/python3",
            extra_args="--xformers",
            use_default_args=True,
            cpu_mode=False,
            port=7860,
            native_env=True,
        )
        self.assertIn("--xformers", explicit_xformers)

        uv_no_xformers = build_launch_command(
            ui="Forge-Neo",
            python_exe="/tmp/NEO/bin/python3",
            extra_args="",
            use_default_args=True,
            cpu_mode=False,
            port=7860,
            native_env=False,
            has_xformers=False,
        )
        self.assertNotIn("--xformers", uv_no_xformers)
        self.assertNotIn("--skip-python-version-check", uv_no_xformers)

        with tempfile.TemporaryDirectory() as tmp:
            paths = resolve_paths("Forge-Neo", home=Path(tmp), repo=REPO_ROOT)
            paths.webui.mkdir(parents=True, exist_ok=True)
            _ensure_webui_theme_assets(paths)
            self.assertTrue((paths.webui / "tmp" / "gradio_themes" / "DiffusionLab_minimal.json").is_file())
            self.assertTrue((paths.webui / "user.css").is_file())
