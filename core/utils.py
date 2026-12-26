"""Interactive IPython utility magics for storage, models, diagnostics, updates, tokens, and backups."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import zipfile

from core.logger import log_error, log_info, log_ok, log_warn
from core.paths import (
    get_home_dir,
    get_state_dir,
    get_tokens,
    is_colab,
    is_kaggle,
    load_state,
    resolve_paths,
    save_state,
)
from core.registry import WEBUI_REGISTRY

WEIGHT_EXTENSIONS = {".safetensors", ".ckpt", ".pt", ".pth", ".bin", ".gguf"}
ZIP_SKIP_EXTENSIONS = WEIGHT_EXTENSIONS | {".zip", ".tar", ".gz", ".lz4", ".py"}


def _format_bytes(num_bytes: float) -> str:
    units = ("B", "KB", "MB", "GB", "TB")
    val = float(num_bytes)
    for unit in units:
        if val < 1024.0:
            return f"{val:.0f} {unit}" if unit in ("B", "KB") else f"{val:.1f} {unit}"
        val /= 1024.0
    return f"{val:.1f} PB"


def show_storage(_line: str = "") -> None:
    """Display free and total disk space for workspace and /tmp."""
    roots = [get_home_dir(), Path("/tmp")]
    seen: set[str] = set()
    print("--- Storage Summary ---")
    for root in roots:
        if not root.exists():
            continue
        key = str(root.resolve())
        if key in seen:
            continue
        seen.add(key)
        usage = shutil.disk_usage(root)
        pct = (usage.used / usage.total * 100.0) if usage.total else 0.0
        print(
            f"{str(root):<20} | Used: {_format_bytes(usage.used):>8} / "
            f"{_format_bytes(usage.total):>8} ({pct:4.1f}%) | Free: {_format_bytes(usage.free)}"
        )


def _walk_files(root: Path) -> list[Path]:
    """Walk all files under root, reliably following symlinked directories across Python 3.10-3.13."""
    results: list[Path] = []
    if not root.exists():
        return results
    visited_dirs: set[tuple[int, int]] = set()
    for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
        try:
            st = os.stat(dirpath)
            key = (st.st_dev, st.st_ino)
            if key in visited_dirs:
                dirnames[:] = []
                continue
            visited_dirs.add(key)
        except OSError:
            continue
        dirnames[:] = sorted(d for d in dirnames if not d.startswith(".") and d != "__pycache__")
        base = Path(dirpath)
        for fname in sorted(filenames):
            if fname.startswith("."):
                continue
            results.append(base / fname)
    return results


def list_models(_line: str = "") -> None:
    """List installed model files across active WebUI model directories (including Drive links)."""
    ui = load_state().get("ui")
    if not ui:
        log_warn("No active WebUI found. Run setup first.")
        return

    paths = resolve_paths(ui)
    sections = [
        ("Checkpoints", paths.ckpt),
        ("LoRAs", paths.lora),
        ("VAE", paths.vae),
        ("Text Encoders", paths.te),
        ("ControlNet", paths.controlnet),
        ("ADetailer", paths.adetailer),
        ("Upscalers", paths.upscalers),
        ("Embeddings", paths.embeddings),
        ("Diffusion Models", paths.diffusion_models),
        ("UNET", paths.unet),
    ]

    print(f"--- Installed Models ({ui}) ---")
    for label, directory in sections:
        if directory is None or not directory.exists():
            continue
        files = [
            f for f in _walk_files(directory)
            if f.suffix.lower() in WEIGHT_EXTENSIONS
        ]
        print(f"{label} ({len(files)}):")
        for f in files:
            rel = f.relative_to(directory)
            try:
                sz = _format_bytes(f.stat().st_size)
            except OSError:
                sz = "?"
            print(f"  - {rel} ({sz})")


def _dir_size_bytes(directory: Path) -> int:
    total = 0
    if not directory.exists():
        return 0
    for f in directory.rglob("*"):
        if f.is_file() and not f.is_symlink():
            try:
                total += f.stat().st_size
            except OSError:
                pass
    return total


def clean_cache(line: str = "") -> None:
    """Remove temporary download/pip/uv caches; pass --hf or --all to also purge HuggingFace cache."""
    try:
        flags = {tok.strip().lower() for tok in shlex.split(line)}
    except ValueError:
        flags = {tok.strip().lower() for tok in line.split()}
    include_hf = bool(flags & {"--hf", "--huggingface", "--all"})

    targets = [
        Path.home() / ".cache" / "pip",
        Path.home() / ".cache" / "uv",
        Path("/tmp/.diffusionlab-dl"),
    ]
    hf_cache = Path.home() / ".cache" / "huggingface"
    if include_hf:
        targets.append(hf_cache)

    freed = 0
    for target in targets:
        if target.exists():
            freed += _dir_size_bytes(target)
            shutil.rmtree(target, ignore_errors=True)
    log_ok(f"Cache cleaned ({_format_bytes(freed)} freed)")

    if not include_hf and hf_cache.exists():
        hf_bytes = _dir_size_bytes(hf_cache)
        if hf_bytes > 0:
            log_info(
                f"Preserved HuggingFace cache ({_format_bytes(hf_bytes)}); "
                "run '%clean_cache --hf' to purge it as well."
            )


def zip_output(line: str = "") -> None:
    """Zip the active WebUI output directory into 200 MB parts."""
    ui = load_state().get("ui")
    if not ui:
        log_warn("No active WebUI found.")
        return

    paths = resolve_paths(ui)
    if not paths.output.exists():
        log_error(f"Output directory not found: {paths.output}")
        return

    name = line.strip() or f"{ui.lower()}_output"
    files = [
        f for f in _walk_files(paths.output)
        if f.suffix.lower() not in ZIP_SKIP_EXTENSIONS
    ]
    if not files:
        log_warn("No output files to archive.")
        return

    out_dir = paths.home
    max_bytes = 200 * 1024 * 1024
    part = 1
    current_size = 0
    zip_path = out_dir / f"{name}_part{part}.zip"
    zf = zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED)

    try:
        for file_path in files:
            size = file_path.stat().st_size
            if current_size > 0 and current_size + size > max_bytes:
                zf.close()
                part += 1
                current_size = 0
                zip_path = out_dir / f"{name}_part{part}.zip"
                zf = zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED)
            zf.write(file_path, file_path.relative_to(paths.output))
            current_size += size
    finally:
        zf.close()

    log_ok(f"Archived {len(files)} files into {part} zip archive(s) in {out_dir}")


def update_webui(_line: str = "") -> None:
    """Pull latest updates for the active WebUI and all git-based extensions."""
    ui = load_state().get("ui")
    if not ui:
        log_warn("No active WebUI found.")
        return

    paths = resolve_paths(ui)
    if (paths.webui / ".git").exists():
        log_info(f"Updating {ui}")
        subprocess.run(["git", "-C", str(paths.webui), "pull", "--ff-only"], check=False)

    if paths.extensions.exists():
        for ext in sorted(paths.extensions.iterdir()):
            if ext.is_dir() and (ext / ".git").exists():
                log_info(f"Updating {ext.name}")
                subprocess.run(["git", "-C", str(ext), "pull", "--ff-only"], check=False)
    log_ok("Update check finished")


def set_tokens(line: str = "") -> None:
    """Update Civitai API key or HuggingFace token live without kernel restart.

    Usage: %set_tokens civitai=YOUR_KEY hf=YOUR_TOKEN
    """
    try:
        tokens = shlex.split(line)
    except ValueError:
        tokens = line.split()
    updates: dict[str, str] = {}
    for item in tokens:
        if "=" not in item:
            continue
        k, v = item.split("=", 1)
        key = k.strip().lower()
        val = v.strip()
        if key in ("civitai", "civitai_key"):
            updates["civitai_key"] = val
            os.environ["CIVITAI_API_KEY"] = val
        elif key in ("hf", "hf_token"):
            updates["hf_token"] = val
            os.environ["HF_TOKEN"] = val

    if not updates:
        log_info("Usage: %set_tokens civitai=YOUR_KEY hf=YOUR_TOKEN")
        return

    save_state(updates)
    log_ok(f"Updated tokens: {', '.join(updates.keys())}")


def sync_drive_magic(_line: str = "") -> None:
    """Refresh Google Drive symlinks so newly uploaded manual files are visible in the WebUI."""
    from core.drive import get_drive_root, refresh_drive_links

    ui = load_state().get("ui")
    if not ui:
        log_warn("No active WebUI found.")
        return
    drive_root = get_drive_root()
    if drive_root is None:
        log_warn("Google Drive is not mounted.")
        return
    paths = resolve_paths(ui)
    linked = refresh_drive_links(paths)
    log_ok(f"Drive synced ({drive_root}, {linked} direct file link(s))")


def backup_settings_magic(_line: str = "") -> None:
    """Back up active WebUI settings files (config.json, ui-config.json, styles.csv) to Google Drive."""
    from core.drive import backup_webui_settings, get_drive_root

    ui = load_state().get("ui")
    if not ui:
        log_warn("No active WebUI found.")
        return
    drive_root = get_drive_root()
    if drive_root is None:
        log_warn("Google Drive is not mounted.")
        return
    paths = resolve_paths(ui)
    saved = backup_webui_settings(paths)
    log_ok(f"Settings backup complete ({saved} file(s) updated in {drive_root / 'settings'})")


def show_tunnels(_line: str = "") -> None:
    """Display the latest recorded public tunnel URLs for the active session."""
    tunnels_file = get_state_dir(create=False) / "tunnels.json"
    if not tunnels_file.exists():
        log_info("No active tunnel URLs recorded yet. Run Launch first.")
        return
    try:
        data = json.loads(tunnels_file.read_text(encoding="utf-8"))
    except Exception:
        log_warn("Could not read tunnel state file.")
        return
    if not data:
        log_info("No active tunnel URLs recorded.")
        return
    print("--- Active Tunnel URLs ---")
    for name, url in data.items():
        print(f"  {name:<11} : {url}")
    print("--------------------------")


def run_doctor(_line: str = "") -> dict[str, object]:
    """Run comprehensive workspace, GPU, runtime, disk, Drive, credential, and tunnel diagnostics."""
    from core.drive import get_drive_root
    from core.env import ENV_READY_MARKER, _verify_python_env, get_python_env_dir
    from core.tunnel import TunnelManager

    platform_name = "Colab" if is_colab() else ("Kaggle" if is_kaggle() else "Local")
    home_dir = get_home_dir()
    state = load_state()
    ui = state.get("ui") if state.get("ui") in WEBUI_REGISTRY else None

    gpu_summary = "None (CPU mode)"
    if shutil.which("nvidia-smi") is not None:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            gpu_summary = proc.stdout.strip().splitlines()[0]

    home_free = shutil.disk_usage(home_dir).free if home_dir.exists() else 0
    drive_root = get_drive_root()
    civitai_key, hf_token = get_tokens()

    runtime_info: dict[str, object] = {"python": sys.version.split()[0], "ready": False}
    webui_installed = False
    port_listening = False
    default_port = 0
    if ui:
        paths = resolve_paths(ui)
        webui_installed = paths.webui.is_dir()
        default_port = int(WEBUI_REGISTRY[ui]["port"])
        port_listening = TunnelManager.is_port_open(default_port)
        env_dir = get_python_env_dir(ui)
        marker = env_dir / ENV_READY_MARKER
        ok, reason, probed = _verify_python_env(env_dir, require_torch=False, require_cuda_if_gpu=False)
        runtime_info = {
            "env_dir": str(env_dir),
            "ready": bool(ok and marker.exists()),
            "status": reason,
            **probed,
        }

    tunnel_bins = {
        name: shutil.which(binary) is not None
        for name, binary in (
            ("cloudflared", "cl"),
            ("gradio-tun", "gradio-tun"),
            ("ssh", "ssh"),
            ("ngrok", "ngrok"),
            ("zrok2", "zrok2"),
        )
    }
    tunnels_file = get_state_dir(create=False) / "tunnels.json"
    active_tunnels: dict[str, str] = {}
    if tunnels_file.exists():
        try:
            active_tunnels = json.loads(tunnels_file.read_text(encoding="utf-8")) or {}
        except Exception:
            active_tunnels = {}

    report: dict[str, object] = {
        "platform": platform_name,
        "home": str(home_dir),
        "ui": ui,
        "webui_installed": webui_installed,
        "gpu": gpu_summary,
        "runtime": runtime_info,
        "free_disk_bytes": home_free,
        "drive_root": str(drive_root) if drive_root is not None else None,
        "has_civitai_key": bool(civitai_key),
        "has_hf_token": bool(hf_token),
        "tunnel_binaries": tunnel_bins,
        "port_listening": port_listening,
        "active_tunnels": active_tunnels,
    }

    print("--- DiffusionLab Doctor ---")
    print(f"  Platform      : {platform_name} ({home_dir})")
    print(f"  Active WebUI  : {ui or 'Not configured'} ({'Installed' if webui_installed else 'Not installed'})")
    print(f"  GPU / Driver  : {gpu_summary}")
    if ui:
        rt_status = "Ready" if runtime_info.get("ready") else f"Fallback/Unverified ({runtime_info.get('status')})"
        print(
            f"  Python Env    : {rt_status} | Python {runtime_info.get('python', '?')} | "
            f"Torch {runtime_info.get('torch') or 'N/A'} | CUDA {runtime_info.get('cuda', False)}"
        )
    print(f"  Workspace Free: {_format_bytes(home_free)}")
    if home_free and home_free < 5 * (1024 ** 3):
        log_warn("Low workspace disk space (< 5 GB free). Run '%clean_cache' or save models to Google Drive.")
    print(f"  Google Drive  : {drive_root if drive_root is not None else 'Not mounted'}")
    print(
        f"  Credentials   : Civitai={'Configured' if civitai_key else 'None'}, "
        f"HuggingFace={'Configured' if hf_token else 'None'}"
    )
    ready_bins = [k for k, present in tunnel_bins.items() if present]
    print(f"  Tunnel Tools  : {', '.join(ready_bins) if ready_bins else 'None installed'}")
    if ui:
        print(f"  WebUI Port    : 127.0.0.1:{default_port} ({'Listening' if port_listening else 'Closed'})")
    if active_tunnels:
        print(f"  Public Tunnels: {', '.join(f'{k}={v}' for k, v in active_tunnels.items())}")
    print("---------------------------")
    return report


def doctor_magic(line: str = "") -> None:
    """IPython %doctor wrapper that prints diagnostics without echoing a dict return value."""
    run_doctor(line)


def register_utility_magics() -> None:
    """Register all DiffusionLab utility line magics in IPython."""
    try:
        from IPython import get_ipython

        ip = get_ipython()
        if ip is None:
            return
        ip.register_magic_function(show_storage, "line", "storage")
        ip.register_magic_function(list_models, "line", "list_models")
        ip.register_magic_function(clean_cache, "line", "clean_cache")
        ip.register_magic_function(zip_output, "line", "zip_output")
        ip.register_magic_function(update_webui, "line", "update_webui")
        ip.register_magic_function(set_tokens, "line", "set_tokens")
        ip.register_magic_function(sync_drive_magic, "line", "sync_drive")
        ip.register_magic_function(backup_settings_magic, "line", "backup_settings")
        ip.register_magic_function(show_tunnels, "line", "tunnels")
        ip.register_magic_function(doctor_magic, "line", "doctor")
    except Exception:
        pass
