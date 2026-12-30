"""Unified launcher for all 10 supported Generative AI WebUIs with managed tunnels."""

from __future__ import annotations

from contextlib import ExitStack
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.drive import (
    DRIVE_MOUNT_POINT,
    SettingsSyncWatcher,
    ensure_webui_config_defaults,
    ensure_webui_model_bridges,
    get_drive_root,
    get_settings_drive_dir,
    mount_drive,
    refresh_drive_links,
    restore_webui_settings,
    sync_webui_version_uid,
)
from core.env import (
    activate_python_env,
    build_webui_subprocess_env,
    env_has_xformers,
    get_python_executable,
    install_tunnel_binaries,
    is_native_python_env,
    patch_installed_extensions,
)
from core.logger import log_error, log_info, log_warn
from core.paths import ensure_tmp_dirs, get_state_dir, load_state, resolve_paths
from core.registry import TMP_DIR, TMP_SUBDIRS, WEBUI_REGISTRY, resolve_webui_name
from core.tunnel import TunnelManager

LEGACY_TORCH_LOAD_UIS = frozenset({"A1111", "Forge", "ReForge-old", "Fooocus"})
PROGRESS_LINE_RE = re.compile(r"(?:\b\d{1,3}%\|.*\||(?:\d+/\d+)\s*\[.*?(?:it/s|s/it)\])")


def should_emit_console_line(
    line: str,
    state: dict[str, Any],
    now: float | None = None,
    progress_interval: float = 1.5,
    max_duplicate_repeats: int = 3,
) -> bool:
    """Throttle high-frequency tqdm frames and consecutive duplicate spam lines on notebook stdout."""
    stripped = line.strip()
    if not stripped:
        return True

    ts = time.monotonic() if now is None else now
    if PROGRESS_LINE_RE.search(stripped):
        if "100%" in stripped:
            last_done_ts = float(state.get("last_100_ts", -999.0))
            if (ts - last_done_ts) < progress_interval:
                return False
            state["last_100_ts"] = ts
            return True
        last_prog = float(state.get("last_progress_ts", -999.0))
        if (ts - last_prog) < progress_interval:
            return False
        state["last_progress_ts"] = ts
        return True

    if stripped == state.get("last_line"):
        repeats = int(state.get("repeat_count", 1)) + 1
        state["repeat_count"] = repeats
        return repeats <= max_duplicate_repeats

    state["last_line"] = stripped
    state["repeat_count"] = 1
    return True


def should_restart_webui(
    exit_code: int,
    uptime_seconds: float,
    crash_count: int,
    auto_restart: bool = True,
    max_crashes: int = 3,
    min_healthy_uptime: float = 90.0,
) -> tuple[bool, int]:
    """Decide whether to auto-restart an exited WebUI while preventing rapid startup crash-loops."""
    if not auto_restart or exit_code == 0:
        return False, crash_count
    next_crashes = 1 if uptime_seconds >= min_healthy_uptime else (crash_count + 1)
    if next_crashes > max(0, max_crashes):
        return False, next_crashes
    return True, next_crashes


def _clean_checkpoints(webui_dir: Path) -> None:
    targets = [webui_dir] + [TMP_DIR / sub for sub in TMP_SUBDIRS]
    for root in targets:
        if not root.exists():
            continue
        for cp in root.rglob(".ipynb_checkpoints"):
            if cp.is_dir():
                shutil.rmtree(cp, ignore_errors=True)


def _detect_gpu_info() -> str | None:
    if shutil.which("nvidia-smi") is not None:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip().splitlines()[0]
    if Path("/proc/driver/nvidia").exists():
        return "NVIDIA GPU"
    return None


def _has_nvidia_gpu() -> bool:
    return _detect_gpu_info() is not None


def _configure_ngrok(token: str) -> bool:
    if not token:
        log_error("Ngrok tunnel selected but no token was provided.")
        return False
    cfg = Path.home() / ".config" / "ngrok" / "ngrok.yml"
    current = None
    if cfg.exists():
        try:
            import yaml

            current = (yaml.safe_load(cfg.read_text(encoding="utf-8")) or {}).get("agent", {}).get("authtoken")
        except Exception:
            current = None
    if current != token:
        proc = subprocess.run(["ngrok", "config", "add-authtoken", token], capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            log_error(f"Ngrok authentication failed: {proc.stderr.strip() or proc.stdout.strip()}")
            return False
    return True


def _configure_zrok(token: str) -> bool:
    if not token:
        log_error("Zrok tunnel selected but no token was provided.")
        return False
    env_file = Path.home() / ".zrok2" / "environment.json"
    current = None
    if env_file.exists():
        try:
            current = json.loads(env_file.read_text(encoding="utf-8")).get("zrok_token")
        except Exception:
            current = None
    if current != token:
        if env_file.exists():
            subprocess.run(["zrok2", "disable"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        proc = subprocess.run(["zrok2", "enable", token], capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            log_error(f"Zrok enable failed (check token): {proc.stderr.strip() or proc.stdout.strip()}")
            return False
    return True


def _ensure_pinggy_ssh_key() -> Path | None:
    """Create a session-scoped Ed25519 SSH key so Pinggy authenticates non-interactively without a TTY."""
    if shutil.which("ssh-keygen") is None:
        return None
    key_dir = Path("/tmp/diffusionlab-tunnels") if os.name != "nt" else Path(get_state_dir()) / "ssh"
    key_dir.mkdir(parents=True, exist_ok=True)
    key_path = key_dir / "pinggy_ed25519"
    if not key_path.exists():
        proc = subprocess.run(
            ["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(key_path)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        if proc.returncode != 0 or not key_path.exists():
            return None
        try:
            os.chmod(key_path, 0o600)
        except OSError:
            pass
    return key_path


def _build_tunnel_manager(port: int, mode: str, token: str) -> TunnelManager | None:
    selected = (mode or "auto").strip().lower()
    if selected == "none":
        return None

    manager = TunnelManager(
        port=port,
        timeout=30,
        state_file=get_state_dir() / "tunnels.json",
        auto_restart=True,
    )
    pinggy_key = _ensure_pinggy_ssh_key()
    pinggy_auth = f'-i "{pinggy_key}" -o IdentitiesOnly=yes -o BatchMode=yes ' if pinggy_key else ""
    commands = {
        "cloudflared": (
            f"cl tunnel --url http://127.0.0.1:{port} --no-autoupdate",
            "Cloudflared",
            r"https://[\w-]+\.trycloudflare\.com",
            "Primary - long session",
        ),
        "gradio": (
            f"gradio-tun {port}",
            "Gradio",
            r"https://[\w-]+\.gradio\.live",
            "Backup 1 - long session",
        ),
        "pinggy": (
            f"ssh -T -p 443 {pinggy_auth}-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ServerAliveInterval=20 -o ServerAliveCountMax=3 -o TCPKeepAlive=yes -R0:127.0.0.1:{port} a.pinggy.io",
            "Pinggy",
            r"https://[\w.-]+\.(?:pinggy-free\.link|pinggy\.link|free\.pinggy\.net)",
            "Backup 2 - auto-renews",
        ),
        "ngrok": (
            f"ngrok http http://127.0.0.1:{port} --log stdout",
            "Ngrok",
            r"https://[\w.-]+\.ngrok(?:-free)?\.(?:app|io|dev)",
            "Authenticated",
        ),
        "zrok": (
            f"zrok2 share public http://127.0.0.1:{port} --headless",
            "Zrok",
            r"https://[\w-]+\.shares\.zrok\.io",
            "Authenticated",
        ),
    }

    standalone_notes = {
        "cloudflared": "Long session",
        "gradio": "Long session",
        "pinggy": "Auto-renews",
        "ngrok": "Authenticated",
        "zrok": "Authenticated",
    }

    if selected == "auto":
        for key in ("cloudflared", "gradio", "pinggy"):
            cmd, name, pattern, note = commands[key]
            manager.add_tunnel(command=cmd, name=name, pattern=pattern, note=note)
        return manager

    if selected == "ngrok":
        if not _configure_ngrok(token):
            return None
        cmd, name, pattern, _ = commands["ngrok"]
        manager.add_tunnel(command=cmd, name=name, pattern=pattern, note=standalone_notes["ngrok"])
        return manager

    if selected in ("zrok", "zrok2"):
        if not _configure_zrok(token):
            return None
        cmd, name, pattern, _ = commands["zrok"]
        manager.add_tunnel(command=cmd, name=name, pattern=pattern, note=standalone_notes["zrok"])
        return manager

    if selected in commands:
        cmd, name, pattern, _ = commands[selected]
        manager.add_tunnel(command=cmd, name=name, pattern=pattern, note=standalone_notes.get(selected))
        return manager

    log_warn(f"Unknown tunnel '{mode}'; falling back to auto.")
    for key in ("cloudflared", "gradio", "pinggy"):
        cmd, name, pattern, note = commands[key]
        manager.add_tunnel(command=cmd, name=name, pattern=pattern, note=note)
    return manager


def _prepare_comfyui(paths, python_exe: str, skip_deps: bool, env: dict[str, str] | None = None) -> None:
    was_cfg = paths.extensions / "was-node-suite-comfyui" / "was_suite_config.json"
    ffmpeg_path = shutil.which("ffmpeg")
    if was_cfg.exists() and ffmpeg_path:
        try:
            data = json.loads(was_cfg.read_text(encoding="utf-8"))
            data["ffmpeg_bin_path"] = ffmpeg_path
            was_cfg.write_text(json.dumps(data, indent=2), encoding="utf-8")
        except Exception:
            pass

    if not skip_deps:
        deps_script = REPO_ROOT / "scripts" / "comfy_deps.py"
        if deps_script.exists():
            subprocess.run([python_exe, str(deps_script), str(paths.webui)], env=env, check=False)


def _extract_port_override(extra_args: str) -> int | None:
    """Extract '--port N' or '--port=N' if the user passed a custom port in Extra_Args."""
    if not extra_args:
        return None
    m = re.search(r"(?:^|\s)--port(?:=|\s+)(\d+)(?:\s|$)", extra_args)
    if m:
        val = int(m.group(1))
        if 1 <= val <= 65535:
            return val
    return None


def _is_port_bindable(port: int) -> bool:
    """Return True if 127.0.0.1:port has no active listener and can be bound locally."""
    if TunnelManager.is_port_open(port):
        return False
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            if os.name != "nt":
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", port))
            return True
    except OSError:
        return False


def resolve_launch_port(
    default_port: int,
    cli_port: int = 0,
    extra_args: str = "",
    max_tries: int = 25,
) -> int | None:
    """Resolve local launch port: fail fast on busy explicit port, auto-advance on busy default port."""
    explicit_port = cli_port or _extract_port_override(extra_args)
    if explicit_port:
        if not _is_port_bindable(explicit_port):
            log_error(
                f"Requested port {explicit_port} is already in use. "
                f"Stop the process using port {explicit_port} or choose another --port."
            )
            return None
        return explicit_port

    if _is_port_bindable(default_port):
        return default_port

    upper = min(65536, default_port + max(1, max_tries) + 1)
    for candidate in range(default_port + 1, upper):
        if _is_port_bindable(candidate):
            log_warn(f"Default port {default_port} is busy; switching automatically to port {candidate}.")
            return candidate

    log_error(f"No available local port found in range {default_port}..{upper - 1}.")
    return None


def _cleanup_stale_webui_process(pid_file: Path) -> None:
    """Terminate a leftover DiffusionLab WebUI process group recorded from an interrupted cell run."""
    if not pid_file.exists():
        return
    try:
        data = json.loads(pid_file.read_text(encoding="utf-8"))
        old_pid = int(data.get("pid", 0))
        webui_dir = str(data.get("webui_dir", ""))
    except Exception:
        pid_file.unlink(missing_ok=True)
        return

    try:
        if old_pid <= 1 or old_pid == os.getpid() or os.name == "nt":
            return
        proc_cmdline = Path(f"/proc/{old_pid}/cmdline")
        if proc_cmdline.exists():
            raw_cmd = proc_cmdline.read_bytes().replace(b"\x00", b" ").decode("utf-8", errors="ignore")
            proc_cwd = Path(f"/proc/{old_pid}/cwd")
            same_cwd = False
            try:
                same_cwd = bool(webui_dir) and proc_cwd.exists() and str(proc_cwd.resolve()).startswith(webui_dir)
            except OSError:
                same_cwd = False
            expected_tokens = ("launch.py", "main.py", "launch-linux.sh", "dotnet", webui_dir)
            if not same_cwd and not any(tok and tok in raw_cmd for tok in expected_tokens):
                return

        pgid = os.getpgid(old_pid)
        if pgid == os.getpgid(os.getpid()):
            return
        log_info(f"Stopping previous WebUI process (PID {old_pid})...")
        os.killpg(pgid, signal.SIGTERM)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            try:
                os.kill(old_pid, 0)
            except ProcessLookupError:
                return
            time.sleep(0.2)
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        pass
    finally:
        pid_file.unlink(missing_ok=True)


def _ensure_webui_theme_assets(paths) -> None:
    """Ensure local Gradio theme JSON and user.css exist so Gradio never hits HF Hub 404."""
    spec = WEBUI_REGISTRY[paths.ui]
    if spec["family"] != "a1111_forge":
        return
    shared_dir = REPO_ROOT / "config" / "shared"
    theme_src = shared_dir / "DiffusionLab_minimal.json"
    theme_dst = paths.webui / "tmp" / "gradio_themes" / "DiffusionLab_minimal.json"
    if theme_src.exists() and not theme_dst.exists():
        theme_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(theme_src, theme_dst)
    css_src = shared_dir / "user.css"
    css_dst = paths.webui / "user.css"
    if css_src.exists() and not css_dst.exists():
        shutil.copy2(css_src, css_dst)


def build_launch_command(
    ui: str,
    python_exe: str,
    extra_args: str,
    use_default_args: bool,
    cpu_mode: bool,
    port: int,
    allowed_paths: list[Path] | None = None,
    native_env: bool = False,
    has_xformers: bool = True,
) -> str:
    spec = WEBUI_REGISTRY[ui]
    arg_parts: list[str] = []

    if cpu_mode:
        if spec.get("cpu_args"):
            arg_parts.append(spec["cpu_args"])
    elif use_default_args and spec.get("default_args"):
        default_str = str(spec["default_args"])
        if native_env or not has_xformers:
            default_str = re.sub(r"(?<!\S)--xformers(?!\S)", "", default_str)
            default_str = re.sub(r"\s{2,}", " ", default_str).strip()
        if default_str:
            arg_parts.append(default_str)

    if spec.get("shared_flags"):
        arg_parts.append(spec["shared_flags"])

    if native_env and ui == "Forge-Neo" and "--skip-python-version-check" not in extra_args:
        arg_parts.append("--skip-python-version-check")

    if extra_args.strip():
        arg_parts.append(extra_args.strip())

    joined = " ".join(arg_parts)
    if spec["family"] == "a1111_forge":
        joined = re.sub(r"(?<!\S)--share(?!\S)", "", joined)
        joined = re.sub(r"\s{2,}", " ", joined).strip()
        for ap in allowed_paths or ():
            ap_str = str(ap)
            if ap_str not in joined:
                joined = f'{joined} --gradio-allowed-path="{ap_str}"'.strip()
    elif ui == "SD.Next" and allowed_paths and "--allowed-paths" not in joined:
        quoted = " ".join(f'"{ap}"' for ap in allowed_paths)
        joined = f"{joined} --allowed-paths {quoted}".strip()

    if ui == "SwarmUI" and "--host" not in joined:
        joined = f"{joined} --host 127.0.0.1".strip()

    if (port != spec["port"] or ui == "Fooocus") and not re.search(r"(?:^|\s)--port(?:=|\s+)", joined):
        joined = f"{joined} --port {port}".strip()

    script = spec["launch_script"]
    if script.endswith(".sh"):
        return f"bash ./{script} {joined}".strip()
    return f'"{python_exe}" {script} {joined}'.strip()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DiffusionLab WebUI Launcher")
    parser.add_argument("--webui", default="", help="WebUI to launch (defaults to active installed WebUI)")
    parser.add_argument(
        "--tunnel",
        default="auto",
        help="Tunnel mode: auto, cloudflared, gradio, pinggy, ngrok, zrok, none",
    )
    parser.add_argument("--token", default="", help="Auth token for ngrok or zrok")
    parser.add_argument("--args", default="", help="Extra WebUI launch arguments")
    parser.add_argument("--no-default-args", action="store_true", help="Do not prepend default optimal WebUI args")
    parser.add_argument("--skip-deps", action="store_true", help="Skip ComfyUI custom-node dependency verification")
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution mode")
    parser.add_argument("--port", type=int, default=0, help="Override default local server port")
    parser.add_argument("--no-auto-restart", action="store_true", help="Disable automatic WebUI restart after crashes")
    parser.add_argument("--max-restarts", type=int, default=3, help="Max consecutive startup crashes before aborting")
    args, unknown = parser.parse_known_args(argv)
    if unknown:
        args.args = f"{args.args} {' '.join(unknown)}".strip()
    return args


def run_launch(args: argparse.Namespace) -> int:
    state = load_state()
    requested = args.webui or state.get("ui") or ""
    ui = resolve_webui_name(requested)
    if ui is None:
        log_error("No installed WebUI detected. Run the Setup cell first.")
        return 1

    paths = resolve_paths(ui)
    if not paths.webui.exists():
        log_error(f"WebUI directory not found: {paths.webui}. Run Setup first.")
        return 1

    activate_python_env(ui)
    install_tunnel_binaries(REPO_ROOT)
    ensure_tmp_dirs()
    ensure_webui_model_bridges(paths)
    _clean_checkpoints(paths.webui)

    if state.get("gdrive") and get_drive_root() is None:
        mount_drive()
    drive_root = get_drive_root()
    drive_active = drive_root is not None
    if drive_active:
        linked = refresh_drive_links(paths)
        restored = restore_webui_settings(paths, prefer_drive=False)
        if linked or restored:
            log_info(f"Drive synced ({linked} direct model link(s), {restored} settings item(s))")
    _ensure_webui_theme_assets(paths)
    patch_installed_extensions(paths.extensions)
    settings_drive_dir = get_settings_drive_dir(paths)
    sync_webui_version_uid(paths.webui, drive_settings_dir=settings_drive_dir)
    ensure_webui_config_defaults(paths, drive_settings_dir=settings_drive_dir)

    spec = WEBUI_REGISTRY[ui]
    python_exe = get_python_executable(ui, warn_on_fallback=True)
    pid_file = get_state_dir() / "webui_pid.json"
    _cleanup_stale_webui_process(pid_file)

    gpu_info = _detect_gpu_info()
    cpu_mode = args.cpu or (gpu_info is None and ui != "SwarmUI")

    webui_env = build_webui_subprocess_env(ui)
    webui_env["PYTHONWARNINGS"] = "ignore"
    webui_env["PYTHONUNBUFFERED"] = "1"
    webui_env["MPLBACKEND"] = "agg"
    for k, v in spec.get("env_vars", {}).items():
        if k == "MPLBACKEND":
            webui_env[k] = str(v)
        else:
            webui_env.setdefault(k, str(v))

    if ui in LEGACY_TORCH_LOAD_UIS:
        webui_env.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

    if ui == "SwarmUI":
        webui_env["SWARMPATH"] = str(paths.webui)
        dotnet_root = Path.home() / ".dotnet"
        if dotnet_root.exists():
            webui_env["DOTNET_ROOT"] = str(dotnet_root)
            if str(dotnet_root) not in webui_env.get("PATH", ""):
                webui_env["PATH"] = f"{dotnet_root}:{webui_env.get('PATH', '')}"

    if spec.get("uninstall_transformers_once"):
        marker = paths.webui / ".transformers_cleaned"
        if not marker.exists():
            subprocess.run([python_exe, "-m", "pip", "uninstall", "-qy", "transformers"], env=webui_env, check=False)
            marker.touch()

    if spec["family"] == "a1111_forge":
        timer_file = paths.webui / "asd" / "pinggytimer.txt"
        timer_file.parent.mkdir(parents=True, exist_ok=True)
        timer_file.write_text(str(int(time.time()) + 3600), encoding="utf-8")

    if ui == "ComfyUI":
        _prepare_comfyui(paths, python_exe, skip_deps=args.skip_deps, env=webui_env)

    resolved_port = resolve_launch_port(
        default_port=spec["port"],
        cli_port=args.port,
        extra_args=args.args,
    )
    if resolved_port is None:
        return 1
    port = resolved_port

    extra_allowed: list[Path] = []
    if TMP_DIR.exists():
        extra_allowed.append(TMP_DIR)
    if drive_root is not None:
        extra_allowed.append(DRIVE_MOUNT_POINT if DRIVE_MOUNT_POINT.exists() else drive_root)

    native_env = is_native_python_env(ui)
    cmd = build_launch_command(
        ui=ui,
        python_exe=python_exe,
        extra_args=args.args,
        use_default_args=not args.no_default_args,
        cpu_mode=cpu_mode,
        port=port,
        allowed_paths=extra_allowed,
        native_env=native_env,
        has_xformers=env_has_xformers(ui),
    )

    tunnel_mode = (args.tunnel or "auto").strip().lower()
    tunnel_mgr = _build_tunnel_manager(port=port, mode=tunnel_mode, token=args.token.strip())
    if tunnel_mode != "none" and tunnel_mgr is None:
        log_error("Tunnel initialization failed; aborting launch so the WebUI is not stranded unreachable.")
        return 1
    hw_label = "CPU" if cpu_mode else (gpu_info or "GPU")
    log_info(f"Launching {ui} on port {port} ({hw_label})")
    log_info(f"Command: {cmd}")

    def _terminate_tree(proc: subprocess.Popen) -> None:
        if proc.poll() is not None:
            return
        if os.name != "nt":
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                proc.wait(timeout=10)
                return
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass
                return
            except ProcessLookupError:
                return
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()

    webui_log_dir = Path("/tmp/diffusionlab-tunnels") if os.name != "nt" else (get_state_dir() / "logs")
    webui_log_dir.mkdir(parents=True, exist_ok=True)
    safe_ui_slug = re.sub(r"[^a-z0-9_-]+", "_", ui.lower())
    webui_log_file = webui_log_dir / f"webui_{safe_ui_slug}.log"
    log_info(f"WebUI log file: {webui_log_file}")

    def _run_once(append_log: bool = False) -> tuple[int, bool]:
        popen_kwargs: dict = {
            "shell": True,
            "cwd": str(paths.webui),
            "env": webui_env,
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "bufsize": 1,
        }
        if os.name != "nt":
            popen_kwargs["start_new_session"] = True
        else:
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)

        filter_state: dict[str, Any] = {}
        log_mode = "a" if append_log else "w"
        proc = subprocess.Popen(cmd, **popen_kwargs)
        try:
            pid_file.write_text(
                json.dumps({"pid": proc.pid, "ui": ui, "port": port, "webui_dir": str(paths.webui)}),
                encoding="utf-8",
            )
        except OSError:
            pass
        try:
            assert proc.stdout is not None
            with webui_log_file.open(log_mode, encoding="utf-8", errors="replace") as log_fh:
                if append_log:
                    log_fh.write("\n--- [DiffusionLab] Restarting WebUI process ---\n")
                    log_fh.flush()
                for line in proc.stdout:
                    log_fh.write(line)
                    log_fh.flush()
                    if should_emit_console_line(line, filter_state):
                        sys.stdout.write(line)
                        sys.stdout.flush()
            return proc.wait(), False
        except KeyboardInterrupt:
            print("\n[INFO] Stopping WebUI...")
            _terminate_tree(proc)
            return 0, True
        finally:
            if proc.poll() is None:
                _terminate_tree(proc)
            if proc.stdout:
                try:
                    proc.stdout.close()
                except Exception:
                    pass
            pid_file.unlink(missing_ok=True)

    try:
        with ExitStack() as stack:
            if drive_active:
                stack.enter_context(SettingsSyncWatcher(paths, interval=30))
            if tunnel_mgr is not None:
                stack.enter_context(tunnel_mgr)

            crash_count = 0
            attempt_num = 0
            while True:
                attempt_num += 1
                started_at = time.monotonic()
                rc, interrupted = _run_once(append_log=(attempt_num > 1))
                if interrupted or rc == 0:
                    return 0
                uptime = time.monotonic() - started_at
                restart, crash_count = should_restart_webui(
                    exit_code=rc,
                    uptime_seconds=uptime,
                    crash_count=crash_count,
                    auto_restart=not args.no_auto_restart,
                    max_crashes=args.max_restarts,
                )
                if not restart:
                    if not args.no_auto_restart:
                        log_error(
                            f"{ui} crashed repeatedly (exit {rc}, {crash_count} consecutive startup failure(s)); "
                            f"aborting auto-restart. Inspect log: {webui_log_file}"
                        )
                    return rc
                delay = min(10, 2 * crash_count)
                log_warn(
                    f"{ui} exited unexpectedly (code {rc} after {uptime:.0f}s); "
                    f"restarting in {delay}s on port {port} (public tunnel URLs stay online)..."
                )
                time.sleep(delay)
    except KeyboardInterrupt:
        print("\n[INFO] WebUI stopped.")
        return 0


def main(argv: list[str] | None = None) -> None:
    rc = run_launch(parse_args(argv))
    if rc != 0:
        sys.exit(rc)


if __name__ == "__main__":
    main()
