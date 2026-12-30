"""Unified Google Colab installer for DiffusionLab."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core import PROJECT_NAME
from core.downloader import (
    clone_repo,
    download_url,
    register_download_magics,
)
from core.drive import (
    DRIVE_MODEL_FOLDERS,
    ensure_webui_config_defaults,
    ensure_webui_model_bridges,
    refresh_drive_links,
    sync_google_drive,
    sync_webui_version_uid,
)
from core.env import (
    ensure_system_packages,
    has_host_nvidia_gpu,
    install_dotnet_for_swarm,
    install_python_env,
    install_tunnel_binaries,
    patch_installed_extensions,
)
from core.logger import log_error, log_info, log_step, log_warn, print_summary
from core.paths import (
    WorkspacePaths,
    ensure_tmp_dirs,
    export_paths_to_ipython,
    get_colab_secret,
    resolve_paths,
    save_state,
)
from core.registry import (
    BASE_UPSCALERS,
    FACERESTORE_MODELS,
    SDXL_VAE_URL,
    TMP_DIR,
    WEBUI_ORDER,
    WEBUI_REGISTRY,
    resolve_webui_name,
)
from core.utils import register_utility_magics


def _install_startup_hook() -> None:
    startup_dir = Path.home() / ".ipython" / "profile_default" / "startup"
    startup_dir.mkdir(parents=True, exist_ok=True)
    src = REPO_ROOT / "scripts" / "startup.py"
    dst = startup_dir / "00-diffusionlab.py"
    if src.exists():
        shutil.copy2(src, dst)


def _setup_symlinks(paths: WorkspacePaths) -> None:
    ensure_tmp_dirs()
    home_tmp = paths.home / "tmp"
    if home_tmp.is_symlink() or home_tmp.exists():
        if home_tmp.is_symlink():
            home_tmp.unlink()
    if not home_tmp.exists():
        try:
            home_tmp.symlink_to(TMP_DIR, target_is_directory=True)
        except OSError:
            pass

    spec = WEBUI_REGISTRY[paths.ui]
    for tmp_sub, rel_target in spec.get("tmp_links", ()):
        source = TMP_DIR / tmp_sub
        source.mkdir(parents=True, exist_ok=True)
        link = paths.models / rel_target
        link.parent.mkdir(parents=True, exist_ok=True)
        if link.is_symlink():
            link.unlink()
        elif link.exists() and link.is_dir():
            if not any(link.iterdir()):
                link.rmdir()
            else:
                continue
        link.symlink_to(source, target_is_directory=True)

    ensure_webui_model_bridges(paths)


def _apply_webui_configs(paths: WorkspacePaths) -> None:
    spec = WEBUI_REGISTRY[paths.ui]
    shared_dir = REPO_ROOT / "config" / "shared"
    ui_cfg_dir = REPO_ROOT / "config" / spec["config_dir"]

    if spec["family"] == "a1111_forge":
        theme_src = shared_dir / "DiffusionLab_minimal.json"
        theme_dst = paths.webui / "tmp" / "gradio_themes" / "DiffusionLab_minimal.json"
        if theme_src.exists():
            theme_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(theme_src, theme_dst)

        css_src = shared_dir / "user.css"
        if css_src.exists():
            shutil.copy2(css_src, paths.webui / "user.css")

        ui_config = ui_cfg_dir / "config.json"
        shared_config = shared_dir / "config.json"
        target_config = paths.webui / "config.json"
        if not target_config.exists():
            if ui_config.exists():
                shutil.copy2(ui_config, target_config)
            elif spec.get("use_shared_config", True) and shared_config.exists():
                shutil.copy2(shared_config, target_config)
        sync_webui_version_uid(paths.webui)
        ensure_webui_config_defaults(paths)


def _install_extensions(paths: WorkspacePaths) -> None:
    spec = WEBUI_REGISTRY[paths.ui]
    ui_cfg_dir = REPO_ROOT / "config" / spec["config_dir"]

    if paths.ui == "ComfyUI":
        manifest = ui_cfg_dir / "custom_nodes.txt"
        if manifest.exists():
            log_info("Installing ComfyUI custom nodes")
            clone_repo(manifest, cwd=paths.extensions)
    else:
        manifest = ui_cfg_dir / "extensions.txt"
        if manifest.exists():
            log_info(f"Installing {paths.ui} extensions")
            clone_repo(manifest, cwd=paths.extensions)
    patch_installed_extensions(paths.extensions)


def _is_complete_file(path: Path, min_bytes: int = 1024) -> bool:
    """Return True only if path is a non-partial file with at least min_bytes."""
    partial = path.with_name(f"{path.name}.aria2")
    return path.is_file() and path.stat().st_size >= min_bytes and not partial.exists()


def _install_upscalers(paths: WorkspacePaths, drive_root: Path | None = None) -> None:
    log_info("Checking base upscalers (ESRGAN / UltraSharp V2 / DAT2 / SPAN)")
    target = (drive_root / "upscalers") if drive_root is not None else paths.upscalers
    target.mkdir(parents=True, exist_ok=True)
    for filename, urls in BASE_UPSCALERS:
        if _is_complete_file(target / filename) or _is_complete_file(paths.upscalers / filename):
            continue
        for url in urls:
            if download_url(url, dest_dir=target, filename=filename):
                break


def _install_default_vae(paths: WorkspacePaths, drive_root: Path | None = None) -> None:
    log_info("Checking default SDXL VAE (fp16-fix)")
    vae_url, vae_name = SDXL_VAE_URL
    target = (drive_root / "vae") if drive_root is not None else paths.vae
    target.mkdir(parents=True, exist_ok=True)
    if not _is_complete_file(target / vae_name) and not _is_complete_file(paths.vae / vae_name):
        download_url(vae_url, dest_dir=target, filename=vae_name)

    if paths.ui == "ComfyUI" and paths.facerestore is not None:
        paths.facerestore.mkdir(parents=True, exist_ok=True)
        for url in FACERESTORE_MODELS:
            fname = Path(url).name
            if not _is_complete_file(paths.facerestore / fname):
                download_url(url, dest_dir=paths.facerestore, filename=fname)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=f"{PROJECT_NAME} Google Colab Installer")
    parser.add_argument(
        "--webui",
        required=True,
        help=f"Target WebUI ({', '.join(WEBUI_ORDER)})",
    )
    parser.add_argument("--civitai-key", "--civitai_key", dest="civitai_key", default="", help="Optional Civitai API key")
    parser.add_argument("--hf-token", "--hf_read_token", dest="hf_token", default="", help="Optional HuggingFace read token")
    parser.add_argument("--gdrive", action="store_true", help="Mount and sync Google Drive folders")
    parser.add_argument("--drive-folder", default="DiffusionLab", help="Folder name inside Google Drive MyDrive")
    parser.add_argument("--no-extensions", action="store_true", help="Skip installing default extensions/custom nodes")
    parser.add_argument("--no-upscalers", action="store_true", help="Skip downloading default upscalers")
    parser.add_argument("--no-sdxl-vae", action="store_true", help="Skip downloading default SDXL VAE fp16-fix")
    parser.add_argument("--native-env", action="store_true", help="Use native uv/venv instead of prebuilt Python runtime archive")
    parser.add_argument("--keep-output", action="store_true", help="Keep full installer log instead of clearing notebook cell")
    args, _ = parser.parse_known_args(argv)
    return args


def run_setup(args: argparse.Namespace) -> int:
    ui = resolve_webui_name(args.webui)
    if ui is None:
        log_error(f"Invalid WebUI '{args.webui}'. Available: {', '.join(WEBUI_ORDER)}")
        return 1

    civitai_key = (args.civitai_key or "").strip()
    hf_token = (args.hf_token or "").strip()
    civitai_source = "form" if civitai_key else ""
    hf_source = "form" if hf_token else ""

    if not civitai_key:
        secret = get_colab_secret("CIVITAI_API_KEY", "CIVITAI_KEY")
        if secret:
            civitai_key = secret
            civitai_source = "Colab Secrets"

    if not hf_token:
        secret = get_colab_secret("HF_TOKEN", "HF_READ_TOKEN", "HUGGINGFACE_TOKEN")
        if secret:
            hf_token = secret
            hf_source = "Colab Secrets"

    if civitai_key and (re.search(r"\s+", civitai_key) or len(civitai_key) < 32):
        log_warn("Civitai API key format looks invalid; ignoring key.")
        civitai_key = ""
        civitai_source = ""
    if hf_token and re.search(r"\s+", hf_token):
        log_warn("HuggingFace token contains whitespace; ignoring token.")
        hf_token = ""
        hf_source = ""

    if civitai_source == "form" or hf_source == "form":
        log_warn(
            "API token passed via notebook form field; prefer Colab Secrets "
            "(CIVITAI_API_KEY / HF_TOKEN) so credentials are never saved inside .ipynb files."
        )

    if civitai_key:
        os.environ["CIVITAI_API_KEY"] = civitai_key
        if civitai_source == "Colab Secrets":
            log_info("Loaded Civitai API key from Colab Secrets")
    else:
        os.environ.pop("CIVITAI_API_KEY", None)
    if hf_token:
        os.environ["HF_TOKEN"] = hf_token
        if hf_source == "Colab Secrets":
            log_info("Loaded HuggingFace token from Colab Secrets")
    else:
        os.environ.pop("HF_TOKEN", None)

    args.drive_folder = (args.drive_folder or "").strip().strip("/") or "DiffusionLab"
    os.environ["DIFFUSIONLAB_REPO_DIR"] = str(REPO_ROOT)

    save_state(
        {
            "ui": ui,
            "repo_dir": str(REPO_ROOT),
            "civitai_key": civitai_key,
            "hf_token": hf_token,
            "gdrive": bool(args.gdrive),
            "drive_folder": args.drive_folder,
        }
    )

    total_steps = 8
    log_info(f"{PROJECT_NAME} -- Setting up {ui}")
    if not has_host_nvidia_gpu():
        log_warn(
            "No NVIDIA GPU detected. In Colab choose Runtime > Change runtime type > T4 GPU "
            "(or better) before running Setup; WebUIs will otherwise run in slow CPU mode."
        )

    log_step(1, total_steps, "Preparing system tools")
    _install_startup_hook()
    ensure_system_packages()

    log_step(2, total_steps, f"Preparing Python runtime for {ui}")
    if not install_python_env(ui, native_fallback=args.native_env):
        return 1

    paths = resolve_paths(ui)
    spec = WEBUI_REGISTRY[ui]

    already_installed = paths.webui.exists() and (paths.webui / ".git").exists()
    if already_installed:
        log_step(3, total_steps, f"Updating {ui} repository")
        subprocess.run(
            ["git", "-C", str(paths.webui), "pull", "--ff-only", "origin", spec["branch"]],
            check=False,
        )
    else:
        log_step(3, total_steps, f"Cloning {ui} ({spec['branch']})")
        clone_cmd = f"-b {spec['branch']} {spec['repo']} {spec['dir_name']}"
        if not clone_repo(clone_cmd, cwd=paths.home, shallow=True):
            log_error(f"Failed to clone {ui} repository.")
            return 1

    log_step(4, total_steps, "Configuring model folders, theme, and settings")
    paths.ensure_dirs()
    _setup_symlinks(paths)
    _apply_webui_configs(paths)

    if spec.get("needs_dotnet"):
        install_dotnet_for_swarm(paths.webui)

    log_step(5, total_steps, "Installing tunnel tools")
    install_tunnel_binaries(REPO_ROOT)

    drive_root = None
    if args.gdrive:
        log_step(6, total_steps, "Syncing Google Drive")
        custom_links = None
        raw_custom = os.environ.get("DIFFUSIONLAB_CUSTOM_LINKS")
        if raw_custom:
            try:
                custom_links = json.loads(raw_custom)
            except Exception:
                log_warn("Could not parse DIFFUSIONLAB_CUSTOM_LINKS JSON; skipping custom links.")
        drive_root = sync_google_drive(
            paths,
            drive_folder=args.drive_folder,
            custom_links=custom_links,
            prefer_drive_settings=not already_installed,
        )
    else:
        log_step(6, total_steps, "Google Drive sync (disabled)")

    log_step(7, total_steps, "Checking default VAE and upscalers")
    if not args.no_sdxl_vae:
        _install_default_vae(paths, drive_root=drive_root)

    if not args.no_upscalers:
        _install_upscalers(paths, drive_root=drive_root)

    if drive_root is not None:
        refresh_drive_links(paths, drive_folder=args.drive_folder)

    if not args.no_extensions:
        log_step(8, total_steps, "Installing extensions")
        _install_extensions(paths)
    else:
        log_step(8, total_steps, "Extensions (skipped)")

    export_paths_to_ipython(ui)
    register_download_magics()
    register_utility_magics()

    if not args.keep_output:
        try:
            from IPython.display import clear_output

            clear_output(wait=True)
        except Exception:
            pass

    summary_rows: list[tuple[str, str]] = [
        ("WebUI", f"{ui} ({spec['branch']})"),
        ("Directory", str(paths.webui)),
        ("Default Port", str(spec["port"])),
        ("Default Args", str(spec["default_args"]) or "-"),
        ("Default VAE", "sdxl_vae.safetensors" if not args.no_sdxl_vae else "Skipped"),
    ]
    if drive_root is not None:
        summary_rows.extend(
            [
                ("Google Drive", str(drive_root)),
                ("Settings Sync", str(drive_root / "settings" / spec["config_dir"])),
                ("Drive Folders", ", ".join(DRIVE_MODEL_FOLDERS)),
            ]
        )
    else:
        summary_rows.append(("Google Drive", "Disabled"))
    print_summary(
        f"{PROJECT_NAME} Ready",
        summary_rows,
    )
    return 0


def main(argv: list[str] | None = None) -> None:
    rc = run_setup(parse_args(argv))
    if rc != 0:
        sys.exit(rc)


if __name__ == "__main__":
    main()
