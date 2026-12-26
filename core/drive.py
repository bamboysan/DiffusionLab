"""Google Drive mounting, full component folder provisioning, and WebUI symlink sync."""

from __future__ import annotations

from pathlib import Path
import shutil

from core.downloader import log_info, log_ok, log_warn
from core.paths import WorkspacePaths, is_colab, load_state
from core.registry import WEBUI_REGISTRY

DRIVE_MOUNT_POINT = Path("/content/drive")

# All component folders created inside MyDrive/<Drive_Folder>/
DRIVE_MODEL_FOLDERS: tuple[str, ...] = (
    "checkpoints",
    "loras",
    "vae",
    "text_encoders",
    "controlnet",
    "adetailer",
    "upscalers",
    "embeddings",
    "unet",
    "diffusion_models",
)

# Hierarchical folders reliably scanned via a single `drive/` directory symlink
DIR_SYMLINK_CATEGORIES: frozenset[str] = frozenset({"checkpoints", "loras", "embeddings"})

# Flat/dropdown folders linked directly per-file so every WebUI and extension reads manual uploads
FILE_SYMLINK_CATEGORIES: frozenset[str] = frozenset(
    {"vae", "text_encoders", "controlnet", "adetailer", "upscalers", "unet", "diffusion_models"}
)


def mount_drive(force_remount: bool = False) -> Path | None:
    """Mount Google Drive when running inside Google Colab."""
    if not is_colab():
        log_warn("Google Drive mount is only available in Google Colab.")
        return None

    my_drive = DRIVE_MOUNT_POINT / "MyDrive"
    if my_drive.exists() and not force_remount:
        log_ok(f"Google Drive mounted at {DRIVE_MOUNT_POINT}")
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


def get_drive_root(drive_folder: str | None = None, my_drive_override: Path | None = None) -> Path | None:
    """Return MyDrive/<drive_folder> if Google Drive is currently mounted."""
    my_drive = my_drive_override or (DRIVE_MOUNT_POINT / "MyDrive")
    if not my_drive.exists():
        return None
    folder = (drive_folder or load_state().get("drive_folder") or "BamboyAI").strip("/")
    return my_drive / folder


def _target_for_category(paths: WorkspacePaths, category: str) -> Path | None:
    mapping: dict[str, Path | None] = {
        "checkpoints": paths.ckpt,
        "loras": paths.lora,
        "vae": paths.vae,
        "text_encoders": paths.te,
        "controlnet": paths.controlnet,
        "adetailer": paths.adetailer,
        "upscalers": paths.upscalers,
        "embeddings": paths.embeddings,
        "unet": paths.unet,
        "diffusion_models": paths.diffusion_models,
    }
    return mapping.get(category)


def _safe_symlink_dir(link_path: Path, source_dir: Path, replace_existing: bool = False) -> None:
    source_dir.mkdir(parents=True, exist_ok=True)
    link_path.parent.mkdir(parents=True, exist_ok=True)

    if link_path.is_symlink():
        try:
            if link_path.resolve() == source_dir.resolve():
                return
        except OSError:
            pass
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


def _sync_flat_file_symlinks(target_dir: Path, source_dir: Path) -> int:
    """Symlink every file placed inside source_dir directly into target_dir without overwriting local files."""
    source_dir.mkdir(parents=True, exist_ok=True)
    target_dir.mkdir(parents=True, exist_ok=True)

    # Remove stale broken symlinks that previously pointed into source_dir
    for existing in list(target_dir.iterdir()):
        if existing.is_symlink() and not existing.exists():
            existing.unlink(missing_ok=True)

    linked = 0
    for item in sorted(source_dir.rglob("*")):
        if not item.is_file() or item.name.startswith("."):
            continue
        link_path = target_dir / item.name
        if link_path.is_symlink():
            try:
                if link_path.resolve() == item.resolve():
                    linked += 1
                    continue
            except OSError:
                pass
            link_path.unlink()
        elif link_path.exists():
            continue
        link_path.symlink_to(item)
        linked += 1
    return linked


def refresh_drive_links(
    paths: WorkspacePaths,
    drive_folder: str | None = None,
    my_drive_override: Path | None = None,
) -> int:
    """Refresh symlinks from Google Drive into the active WebUI so manual uploads are detected."""
    drive_root = get_drive_root(drive_folder=drive_folder, my_drive_override=my_drive_override)
    if drive_root is None or not drive_root.exists():
        return 0

    linked_files = 0
    for category in DRIVE_MODEL_FOLDERS:
        source_dir = drive_root / category
        source_dir.mkdir(parents=True, exist_ok=True)
        target_dir = _target_for_category(paths, category)
        if target_dir is None:
            continue

        if category in DIR_SYMLINK_CATEGORIES:
            _safe_symlink_dir(target_dir / "drive", source_dir, replace_existing=True)
        elif category in FILE_SYMLINK_CATEGORIES:
            linked_files += _sync_flat_file_symlinks(target_dir, source_dir)

    return linked_files


def sync_google_drive(
    paths: WorkspacePaths,
    drive_folder: str = "BamboyAI",
    custom_links: dict[str, tuple[str | Path, str]] | None = None,
    my_drive_override: Path | None = None,
) -> Path | None:
    """Create all Drive component folders and link them into the active WebUI."""
    my_drive = my_drive_override or mount_drive()
    if my_drive is None:
        return None

    drive_root = my_drive / drive_folder.strip("/")
    drive_root.mkdir(parents=True, exist_ok=True)
    log_info(f"Syncing Drive folder: {drive_root}")

    # Ensure every download component folder exists in Drive for manual uploads
    for folder_name in DRIVE_MODEL_FOLDERS:
        (drive_root / folder_name).mkdir(parents=True, exist_ok=True)

    linked_files = refresh_drive_links(paths, drive_folder=drive_folder, my_drive_override=my_drive)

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

    log_ok(f"Google Drive linked ({drive_root}, {linked_files} direct file link(s))")
    return drive_root
