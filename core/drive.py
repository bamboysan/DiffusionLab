"""Google Drive mounting and persistent model/output synchronization."""

from __future__ import annotations

from pathlib import Path
import shutil

from core.downloader import log_info, log_ok, log_warn
from core.paths import WorkspacePaths, is_colab
from core.registry import WEBUI_REGISTRY

DRIVE_MOUNT_POINT = Path("/content/drive")


def mount_drive(force_remount: bool = False) -> Path | None:
    """Mount Google Drive when running inside Google Colab."""
    if not is_colab():
        log_warn("Google Drive mount is only available in Google Colab.")
        return None

    my_drive = DRIVE_MOUNT_POINT / "MyDrive"
    if my_drive.exists() and not force_remount:
        log_ok(f"Google Drive already mounted at {DRIVE_MOUNT_POINT}")
        return my_drive

    try:
        from google.colab import drive

        drive.mount(str(DRIVE_MOUNT_POINT), force_remount=force_remount)
        if my_drive.exists():
            log_ok("Google Drive mounted")
            return my_drive
    except Exception as exc:
        log_warn(f"Could not mount Google Drive: {exc}")
    return None


def _safe_symlink_dir(link_path: Path, source_dir: Path, replace_existing: bool = False) -> None:
    source_dir.mkdir(parents=True, exist_ok=True)
    link_path.parent.mkdir(parents=True, exist_ok=True)

    if link_path.is_symlink():
        if link_path.resolve() == source_dir.resolve():
            return
        link_path.unlink()
    elif link_path.exists():
        if replace_existing:
            if link_path.is_dir():
                for item in link_path.iterdir():
                    dest = source_dir / item.name
                    if not dest.exists():
                        shutil.move(str(item), str(dest))
                shutil.rmtree(link_path, ignore_errors=True)
            else:
                link_path.unlink()
        else:
            return

    link_path.symlink_to(source_dir, target_is_directory=True)


def sync_google_drive(
    paths: WorkspacePaths,
    drive_folder: str = "BamboyAI",
    custom_links: dict[str, tuple[str | Path, str]] | None = None,
    my_drive_override: Path | None = None,
) -> Path | None:
    """Create persistent Google Drive folders and link them into the active WebUI."""
    my_drive = my_drive_override or mount_drive()
    if my_drive is None:
        return None

    drive_root = my_drive / drive_folder.strip("/")
    drive_root.mkdir(parents=True, exist_ok=True)
    log_info(f"Syncing Drive folder: {drive_root}")

    link_map: dict[str, tuple[Path | None, str]] = {
        "checkpoints": (paths.ckpt, "drive"),
        "loras": (paths.lora, "drive"),
        "vae": (paths.vae, "drive"),
        "embeddings": (paths.embeddings, "drive"),
        "controlnet": (paths.controlnet, "drive"),
        "upscalers": (paths.upscalers, "drive"),
        "text_encoders": (paths.te, "drive"),
        "adetailer": (paths.adetailer, "drive"),
        "unet": (paths.unet, "drive"),
        "diffusion_models": (paths.diffusion_models, "drive"),
    }

    for folder_name, (target_parent, link_name) in link_map.items():
        if target_parent is None:
            continue
        _safe_symlink_dir(target_parent / link_name, drive_root / folder_name, replace_existing=True)

    if custom_links:
        for folder_name, (target_parent, link_name) in custom_links.items():
            if not folder_name or not target_parent or not link_name:
                continue
            source = Path(folder_name)
            if not source.is_absolute():
                source = drive_root / folder_name
            _safe_symlink_dir(Path(target_parent) / link_name, source, replace_existing=True)

    output_bucket = {
        "ComfyUI": "outputs/comfyui",
        "SwarmUI": "outputs/swarmui",
        "Fooocus": "outputs/fooocus",
    }.get(paths.ui, "outputs/webui")
    _safe_symlink_dir(paths.output, drive_root / output_bucket, replace_existing=True)

    spec = WEBUI_REGISTRY[paths.ui]
    if spec.get("has_cache", False):
        _safe_symlink_dir(paths.webui / "cache", drive_root / "cache", replace_existing=True)

    log_ok(f"Google Drive linked ({drive_root})")
    return drive_root
