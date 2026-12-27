"""Unified installer for DiffusionLab (Colab and Kaggle)."""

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

from core import PROJECT_NAME, __version__
from core.downloader import (
    clone_repo,
    download_url,
    register_download_magics,
)
from core.drive import (
    DRIVE_MODEL_FOLDERS,
    ensure_webui_model_bridges,
    refresh_drive_links,
    sync_google_drive,
    sync_webui_version_uid,
)
from core.env import (
    ensure_system_packages,
    install_dotnet_for_swarm,
    install_python_env,
    install_tunnel_binaries,
)
from core.logger import log_error, log_info, log_warn
from core.paths import (
    WorkspacePaths,
    ensure_tmp_dirs,
    export_paths_to_ipython,
    get_colab_secret,
    is_kaggle,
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
        if is_kaggle() and spec["family"] == "a1111_forge":
            clone_repo("https://github.com/gutris1/sd-image-encryption", cwd=paths.extensions)


def _is_complete_file(path: Path, min_bytes: int = 1024) -> bool:
    """Return True only if path is a non-partial file with at least min_bytes."""
    partial = path.with_name(f"{path.name}.aria2")
    return path.is_file() and path.stat().st_size >= min_bytes and not partial.exists()


def _install_upscalers(paths: WorkspacePaths, drive_root: Path | None = None) -> None:
    log_info("Checking base upscalers")
    target = (drive_root / "upscalers") if drive_root is not None else paths.upscalers
    target.mkdir(parents=True, exist_ok=True)
    for url in BASE_UPSCALERS:
        filename = Path(url).name
        if _is_complete_file(target / filename) or _is_complete_file(paths.upscalers / filename):
            continue
        download_url(url, dest_dir=target, filename=filename)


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
    parser = argparse.ArgumentParser(description=f"{PROJECT_NAME} Installer v{__version__}")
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

    log_info(f"{PROJECT_NAME} v{__version__} -- Setting up {ui}")
    _install_startup_hook()
    ensure_system_packages()

    if not install_python_env(ui, native_fallback=args.native_env):
        return 1

    paths = resolve_paths(ui)
    spec = WEBUI_REGISTRY[ui]

    already_installed = paths.webui.exists() and (paths.webui / ".git").exists()
    if already_installed:
        log_info(f"Updating existing {ui} repository")
        subprocess.run(
            ["git", "-C", str(paths.webui), "pull", "--ff-only", "origin", spec["branch"]],
            check=False,
        )
    else:
        log_info(f"Cloning {ui} ({spec['branch']})")
        clone_cmd = f"-b {spec['branch']} {spec['repo']} {spec['dir_name']}"
        if not clone_repo(clone_cmd, cwd=paths.home, shallow=True):
            log_error(f"Failed to clone {ui} repository.")
            return 1

    paths.ensure_dirs()
    _setup_symlinks(paths)
    _apply_webui_configs(paths)

    if spec.get("needs_dotnet"):
        install_dotnet_for_swarm(paths.webui)

    install_tunnel_binaries(REPO_ROOT)

    drive_root = None
    if args.gdrive:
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

    if not args.no_sdxl_vae:
        _install_default_vae(paths, drive_root=drive_root)

    if not args.no_upscalers:
        _install_upscalers(paths, drive_root=drive_root)

    if drive_root is not None:
        refresh_drive_links(paths, drive_folder=args.drive_folder)

    if not args.no_extensions:
        _install_extensions(paths)

    export_paths_to_ipython(ui)
    register_download_magics()
    register_utility_magics()

    if not args.keep_output:
        try:
            from IPython.display import clear_output

            clear_output(wait=True)
        except Exception:
            pass

    print(f"--- {PROJECT_NAME} Ready ---")
    print(f"WebUI        : {ui} ({spec['branch']})")
    print(f"Directory    : {paths.webui}")
    print(f"Default Port : {spec['port']}")
    print(f"Default Args : {spec['default_args']}")
    print(f"Default VAE  : sdxl_vae.safetensors ({'Installed' if not args.no_sdxl_vae else 'Skipped'})")
    if drive_root is not None:
        print(f"Google Drive : {drive_root}")
        print(f"Settings Sync: {drive_root / 'settings' / spec['config_dir']}")
        print(f"Drive Folders: {', '.join(DRIVE_MODEL_FOLDERS)}")
    else:
        print("Google Drive : Disabled")
    print("----------------------------")
    return 0


def main(argv: list[str] | None = None) -> None:
    rc = run_setup(parse_args(argv))
    if rc != 0:
        sys.exit(rc)


if __name__ == "__main__":
    main()
