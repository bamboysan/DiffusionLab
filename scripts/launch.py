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
import subprocess
import sys
import time

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.downloader import log_error, log_info, log_warn
from core.drive import SettingsSyncWatcher, get_drive_root, mount_drive, refresh_drive_links, restore_webui_settings
from core.encryption import DEFAULT_ENCRYPTION_KEY
from core.env import (
    activate_python_env,
    build_webui_subprocess_env,
    get_python_executable,
    install_tunnel_binaries,
)
from core.paths import ensure_tmp_dirs, get_state_dir, is_kaggle, load_state, resolve_paths
from core.registry import TMP_DIR, TMP_SUBDIRS, WEBUI_REGISTRY, resolve_webui_name
from core.tunnel import TunnelManager

LEGACY_TORCH_LOAD_UIS = frozenset({"A1111", "Forge", "ReForge-old", "Fooocus"})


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

    if selected == "auto":
        for key in ("cloudflared", "gradio", "pinggy"):
            cmd, name, pattern, note = commands[key]
            manager.add_tunnel(command=cmd, name=name, pattern=pattern, note=note)
        return manager

    if selected == "ngrok":
        if not _configure_ngrok(token):
            return None
        cmd, name, pattern, note = commands["ngrok"]
        manager.add_tunnel(command=cmd, name=name, pattern=pattern, note=note)
        return manager

    if selected in ("zrok", "zrok2"):
        if not _configure_zrok(token):
            return None
        cmd, name, pattern, note = commands["zrok"]
        manager.add_tunnel(command=cmd, name=name, pattern=pattern, note=note)
        return manager

    if selected in commands:
        cmd, name, pattern, note = commands[selected]
        manager.add_tunnel(command=cmd, name=name, pattern=pattern, note=note)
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


def build_launch_command(
    ui: str,
    python_exe: str,
    extra_args: str,
    use_default_args: bool,
    cpu_mode: bool,
    port: int,
) -> str:
    spec = WEBUI_REGISTRY[ui]
    arg_parts: list[str] = []

    if cpu_mode:
        if spec.get("cpu_args"):
            arg_parts.append(spec["cpu_args"])
    elif use_default_args and spec.get("default_args"):
        arg_parts.append(spec["default_args"])

    if spec.get("shared_flags"):
        arg_parts.append(spec["shared_flags"])

    if extra_args.strip():
        arg_parts.append(extra_args.strip())

    joined = " ".join(arg_parts)
    if spec["family"] == "a1111_forge":
        joined = re.sub(r"(?<!\S)--share(?!\S)", "", joined)
        joined = re.sub(r"\s{2,}", " ", joined).strip()
        if is_kaggle() and "--encrypt-pass" not in joined:
            joined = f"{joined} --encrypt-pass={DEFAULT_ENCRYPTION_KEY}".strip()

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
    _clean_checkpoints(paths.webui)

    if state.get("gdrive") and get_drive_root() is None:
        mount_drive()
    drive_active = get_drive_root() is not None
    if drive_active:
        linked = refresh_drive_links(paths)
        restored = restore_webui_settings(paths, prefer_drive=False)
        if linked or restored:
            log_info(f"Drive synced ({linked} direct model link(s), {restored} settings item(s))")

    spec = WEBUI_REGISTRY[ui]
    python_exe = get_python_executable(ui)
    port = args.port or _extract_port_override(args.args) or spec["port"]
    gpu_info = _detect_gpu_info()
    cpu_mode = args.cpu or (gpu_info is None and ui != "SwarmUI")

    webui_env = build_webui_subprocess_env(ui)
    webui_env["PYTHONWARNINGS"] = "ignore"
    webui_env["PYTHONUNBUFFERED"] = "1"
    for k, v in spec.get("env_vars", {}).items():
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

    if TunnelManager.is_port_open(port):
        log_warn(f"Port {port} is already in use by another process. Stop any previous WebUI or pass --port.")

    cmd = build_launch_command(
        ui=ui,
        python_exe=python_exe,
        extra_args=args.args,
        use_default_args=not args.no_default_args,
        cpu_mode=cpu_mode,
        port=port,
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

    def _run_streamed() -> int:
        popen_kwargs: dict = {
            "shell": True,
            "cwd": str(paths.webui),
            "env": webui_env,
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
            popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP

        proc = subprocess.Popen(cmd, **popen_kwargs)
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
            return proc.wait()
        except KeyboardInterrupt:
            print("\n[INFO] Stopping WebUI...")
            _terminate_tree(proc)
            return 0
        finally:
            if proc.poll() is None:
                _terminate_tree(proc)
            if proc.stdout:
                try:
                    proc.stdout.close()
                except Exception:
                    pass

    try:
        with ExitStack() as stack:
            if drive_active:
                stack.enter_context(SettingsSyncWatcher(paths, interval=30))
            if tunnel_mgr is not None:
                stack.enter_context(tunnel_mgr)
            return _run_streamed()
    except KeyboardInterrupt:
        print("\n[INFO] WebUI stopped.")
        return 0


def main(argv: list[str] | None = None) -> None:
    rc = run_launch(parse_args(argv))
    if rc != 0:
        sys.exit(rc)


if __name__ == "__main__":
    main()
