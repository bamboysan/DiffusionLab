"""Google Drive mounting, component folders, model symlinks, and persistent WebUI settings."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
from threading import Event, Thread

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

# WebUIs whose directory scanner (os.walk without followlinks=True) skips symlinked subfolders
FLAT_ONLY_UIS: frozenset[str] = frozenset({"Fooocus"})

# Settings files/directories persisted per WebUI family under MyDrive/<Drive_Folder>/settings/<ui>/
SETTINGS_FILES_BY_FAMILY: dict[str, tuple[str, ...]] = {
    "a1111_forge": ("config.json", "ui-config.json", "styles.csv"),
    "sdnext": ("config.json", "ui-config.json", "styles.csv"),
    "fooocus": ("config.txt",),
}

SETTINGS_DIRS_BY_FAMILY: dict[str, tuple[str, ...]] = {
    "comfyui": ("user",),
    "swarmui": ("Data",),
}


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
    raw_folder = drive_folder if drive_folder is not None else load_state().get("drive_folder")
    folder = str(raw_folder or "").strip().strip("/") or "DiffusionLab"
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


def _merge_dir_no_overwrite(src_dir: Path, dst_dir: Path) -> None:
    """Recursively copy files from src_dir into dst_dir without overwriting existing destination files."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in src_dir.iterdir():
        dest = dst_dir / item.name
        if item.is_symlink() and not item.exists():
            continue
        if item.is_dir():
            if dest.exists() and not dest.is_dir():
                continue
            _merge_dir_no_overwrite(item, dest)
        elif not dest.exists():
            shutil.copy2(item, dest)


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
                _merge_dir_no_overwrite(link_path, source_dir)
                shutil.rmtree(link_path, ignore_errors=True)
            else:
                link_path.unlink()
        else:
            return

    link_path.symlink_to(source_dir, target_is_directory=True)


def _is_valid_settings_file(path: Path) -> bool:
    """Ensure a settings file is non-empty and valid JSON when .json (avoids mid-write corruption)."""
    try:
        if not path.exists() or path.stat().st_size == 0:
            return False
        if path.suffix.lower() == ".json":
            json.loads(path.read_text(encoding="utf-8"))
        return True
    except Exception:
        return False


def _atomic_copy(src: Path, dst: Path) -> None:
    """Copy src to dst atomically via a temporary sibling file."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def _sync_flat_file_symlinks(target_dir: Path, source_dir: Path) -> int:
    """Symlink every file placed inside source_dir directly into target_dir without overwriting local files."""
    source_dir.mkdir(parents=True, exist_ok=True)
    target_dir.mkdir(parents=True, exist_ok=True)

    for existing in list(target_dir.iterdir()):
        if existing.is_symlink() and not existing.exists():
            existing.unlink(missing_ok=True)

    linked = 0
    visited_dirs: set[tuple[int, int]] = set()
    for dirpath, dirnames, filenames in os.walk(source_dir, followlinks=True):
        try:
            st = os.stat(dirpath)
            key = (st.st_dev, st.st_ino)
            if key in visited_dirs:
                dirnames[:] = []
                continue
            visited_dirs.add(key)
        except OSError:
            continue
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        base = Path(dirpath)
        for fname in sorted(filenames):
            if fname.startswith("."):
                continue
            item = base / fname
            if not item.is_file():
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


def get_settings_drive_dir(
    paths: WorkspacePaths,
    drive_folder: str | None = None,
    my_drive_override: Path | None = None,
) -> Path | None:
    drive_root = get_drive_root(drive_folder=drive_folder, my_drive_override=my_drive_override)
    if drive_root is None:
        return None
    ui_key = WEBUI_REGISTRY[paths.ui]["config_dir"]
    return drive_root / "settings" / ui_key


def restore_webui_settings(
    paths: WorkspacePaths,
    drive_folder: str | None = None,
    my_drive_override: Path | None = None,
    prefer_drive: bool = True,
) -> int:
    """Restore or bidirectionally sync persistent WebUI settings with Drive.

    - prefer_drive=True (Setup): Drive copy always wins over freshly seeded default config.
    - prefer_drive=False (Relaunch): Newer mtime wins so unsaved local edits are preserved.
    """
    settings_dir = get_settings_drive_dir(
        paths, drive_folder=drive_folder, my_drive_override=my_drive_override
    )
    if settings_dir is None:
        return 0
    settings_dir.mkdir(parents=True, exist_ok=True)

    family = WEBUI_REGISTRY[paths.ui]["family"]
    synced = 0

    for rel_dir in SETTINGS_DIRS_BY_FAMILY.get(family, ()):
        local_dir = paths.webui / rel_dir
        drive_dir = settings_dir / rel_dir
        _safe_symlink_dir(local_dir, drive_dir, replace_existing=True)
        synced += 1

    for filename in SETTINGS_FILES_BY_FAMILY.get(family, ()):
        local_file = paths.webui / filename
        drive_file = settings_dir / filename
        has_drive = _is_valid_settings_file(drive_file)
        has_local = _is_valid_settings_file(local_file)

        if has_drive and (prefer_drive or not has_local):
            _atomic_copy(drive_file, local_file)
            synced += 1
        elif has_drive and has_local:
            if local_file.stat().st_mtime > drive_file.stat().st_mtime + 0.5:
                _atomic_copy(local_file, drive_file)
                synced += 1
            elif drive_file.stat().st_mtime > local_file.stat().st_mtime + 0.5:
                _atomic_copy(drive_file, local_file)
                synced += 1
        elif has_local:
            _atomic_copy(local_file, drive_file)

    return synced


def backup_webui_settings(
    paths: WorkspacePaths,
    drive_folder: str | None = None,
    my_drive_override: Path | None = None,
) -> int:
    """Copy updated local WebUI settings files back to Google Drive atomically and safely."""
    settings_dir = get_settings_drive_dir(
        paths, drive_folder=drive_folder, my_drive_override=my_drive_override
    )
    if settings_dir is None:
        return 0
    settings_dir.mkdir(parents=True, exist_ok=True)

    family = WEBUI_REGISTRY[paths.ui]["family"]
    saved = 0
    for filename in SETTINGS_FILES_BY_FAMILY.get(family, ()):
        local_file = paths.webui / filename
        drive_file = settings_dir / filename
        if not _is_valid_settings_file(local_file):
            continue
        if local_file.is_symlink():
            try:
                if local_file.resolve() == drive_file.resolve():
                    continue
            except OSError:
                pass
        try:
            if (
                not drive_file.exists()
                or local_file.stat().st_mtime > drive_file.stat().st_mtime + 0.5
                or local_file.stat().st_size != drive_file.stat().st_size
            ):
                _atomic_copy(local_file, drive_file)
                saved += 1
        except OSError:
            pass
    return saved


class SettingsSyncWatcher:
    """Background daemon that periodically backs up WebUI settings files to Google Drive."""

    def __init__(
        self,
        paths: WorkspacePaths,
        interval: int = 30,
        drive_folder: str | None = None,
        my_drive_override: Path | None = None,
    ) -> None:
        self.paths = paths
        self.interval = max(5, interval)
        self.drive_folder = drive_folder
        self.my_drive_override = my_drive_override
        self._stop = Event()
        self._thread: Thread | None = None

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            backup_webui_settings(
                self.paths,
                drive_folder=self.drive_folder,
                my_drive_override=self.my_drive_override,
            )

    def __enter__(self) -> "SettingsSyncWatcher":
        self._stop.clear()
        self._thread = Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3)
        backup_webui_settings(
            self.paths,
            drive_folder=self.drive_folder,
            my_drive_override=self.my_drive_override,
        )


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
    force_flat = paths.ui in FLAT_ONLY_UIS
    for category in DRIVE_MODEL_FOLDERS:
        source_dir = drive_root / category
        source_dir.mkdir(parents=True, exist_ok=True)
        target_dir = _target_for_category(paths, category)
        if target_dir is None:
            continue

        if force_flat:
            stale_dir_link = target_dir / "drive"
            if stale_dir_link.is_symlink():
                stale_dir_link.unlink(missing_ok=True)
            linked_files += _sync_flat_file_symlinks(target_dir, source_dir)
        elif category in DIR_SYMLINK_CATEGORIES:
            _safe_symlink_dir(target_dir / "drive", source_dir, replace_existing=True)
        elif category in FILE_SYMLINK_CATEGORIES:
            linked_files += _sync_flat_file_symlinks(target_dir, source_dir)

    return linked_files


def sync_google_drive(
    paths: WorkspacePaths,
    drive_folder: str = "DiffusionLab",
    custom_links: dict[str, tuple[str | Path, str]] | None = None,
    my_drive_override: Path | None = None,
    prefer_drive_settings: bool = True,
) -> Path | None:
    """Create all Drive component folders, link models/outputs/cache, and restore WebUI settings."""
    my_drive = my_drive_override or mount_drive()
    if my_drive is None:
        return None

    folder = (drive_folder or "").strip().strip("/") or "DiffusionLab"
    drive_root = my_drive / folder
    drive_root.mkdir(parents=True, exist_ok=True)
    log_info(f"Syncing Drive folder: {drive_root}")

    for folder_name in DRIVE_MODEL_FOLDERS:
        (drive_root / folder_name).mkdir(parents=True, exist_ok=True)

    linked_files = refresh_drive_links(paths, drive_folder=drive_folder, my_drive_override=my_drive)
    restored_cfg = restore_webui_settings(
        paths,
        drive_folder=drive_folder,
        my_drive_override=my_drive,
        prefer_drive=prefer_drive_settings,
    )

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

    log_ok(
        f"Google Drive linked ({drive_root}, {linked_files} file link(s), "
        f"{restored_cfg} settings item(s) synced)"
    )
    return drive_root
