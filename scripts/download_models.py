"""Native Colab Form model batch downloader with persistent Google Drive preset support."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.downloader import clone_repo, download_url
from core.drive import get_drive_root, is_segmentation_detector_name, mount_drive, refresh_drive_links
from core.logger import log_error, log_info, log_ok, log_warn
from core.paths import WorkspacePaths, get_state_dir, load_state, resolve_paths

CATEGORY_KEYS: tuple[str, ...] = (
    "checkpoints",
    "loras",
    "vae",
    "text_encoders",
    "controlnet",
    "adetailer",
    "upscalers",
    "embeddings",
    "diffusion_models",
    "extensions",
)

CATEGORY_LABELS: dict[str, str] = {
    "checkpoints": "Checkpoints",
    "loras": "LoRA",
    "vae": "VAE",
    "text_encoders": "Text Encoders",
    "controlnet": "ControlNet",
    "adetailer": "ADetailer",
    "upscalers": "Upscalers",
    "embeddings": "Embeddings",
    "diffusion_models": "Diffusion / UNET",
    "extensions": "Extensions / Custom Nodes",
}


def parse_url_entries(raw_text: str) -> list[tuple[str, str | None]]:
    """Parse one or more URLs separated by commas, semicolons, newlines, or spaces.

    Supports optional custom filename via:
      - 'https://... | custom_name.safetensors'
      - 'https://... custom_name.safetensors'
    """
    if not raw_text or not raw_text.strip():
        return []

    chunks = re.split(r"[\n;]+|,(?=\s*https?://)|\s+(?=https?://)", raw_text.strip())
    entries: list[tuple[str, str | None]] = []

    for chunk in chunks:
        item = chunk.strip().strip(",")
        if not item:
            continue
        if "|" in item:
            url_part, name_part = item.split("|", 1)
            url = url_part.strip()
            custom_name = name_part.strip() or None
        else:
            parts = item.split(None, 1)
            url = parts[0].strip()
            custom_name = parts[1].strip() if len(parts) > 1 and not parts[1].strip().startswith(("http://", "https://")) else None
        if url.startswith(("http://", "https://")):
            entries.append((url, custom_name))
    return entries


def format_entry(url: str, custom_name: str | None) -> str:
    return f"{url} | {custom_name}" if custom_name else url


def get_preset_file(drive_root: Path | None = None) -> Path:
    root = drive_root if drive_root is not None else get_drive_root()
    if root is not None and root.exists():
        return root / "downloads.json"
    return get_state_dir() / "downloads.json"


def load_preset(preset_file: Path) -> dict[str, list[str]]:
    if not preset_file.exists():
        return {k: [] for k in CATEGORY_KEYS}
    try:
        raw = json.loads(preset_file.read_text(encoding="utf-8"))
        return {
            k: [str(x).strip() for x in raw.get(k, []) if str(x).strip()]
            for k in CATEGORY_KEYS
        }
    except Exception:
        return {k: [] for k in CATEGORY_KEYS}


def save_preset(preset_file: Path, merged: dict[str, list[str]]) -> Path:
    preset_file.parent.mkdir(parents=True, exist_ok=True)
    clean = {k: merged.get(k, []) for k in CATEGORY_KEYS if merged.get(k)}
    preset_file.write_text(json.dumps(clean, indent=2), encoding="utf-8")
    return preset_file


def merge_preset_entries(
    existing: dict[str, list[str]],
    incoming: dict[str, list[tuple[str, str | None]]],
) -> dict[str, list[str]]:
    merged: dict[str, list[str]] = {}
    for key in CATEGORY_KEYS:
        seen: list[str] = []
        seen_urls: set[str] = set()
        for raw_item in existing.get(key, []):
            parsed = parse_url_entries(raw_item)
            if not parsed:
                continue
            u, n = parsed[0]
            if u not in seen_urls:
                seen_urls.add(u)
                seen.append(format_entry(u, n))
        for u, n in incoming.get(key, []):
            if u not in seen_urls:
                seen_urls.add(u)
                seen.append(format_entry(u, n))
        merged[key] = seen
    return merged


def _resolve_target_dir(
    paths: WorkspacePaths,
    category: str,
    use_drive: bool,
    drive_root: Path | None,
) -> Path | None:
    if category == "extensions":
        return paths.extensions

    if use_drive and drive_root is not None:
        return drive_root / category

    mapping: dict[str, Path | None] = {
        "checkpoints": paths.ckpt,
        "loras": paths.lora,
        "vae": paths.vae,
        "text_encoders": paths.te,
        "controlnet": paths.controlnet,
        "adetailer": paths.adetailer,
        "upscalers": paths.upscalers,
        "embeddings": paths.embeddings,
        "diffusion_models": paths.diffusion_models or paths.unet,
    }
    return mapping.get(category)


def _normalize_preset_mode(raw_mode: str) -> str:
    m = (raw_mode or "download only").strip().lower()
    if m in ("clear saved preset", "clear", "clear_preset"):
        return "clear"
    if m in ("show saved preset", "show", "show_preset"):
        return "show"
    if m in ("download & save preset", "save", "save_and_download"):
        return "save"
    if m in ("download from saved preset", "from_preset", "load_preset"):
        return "from_preset"
    return "download_only"


def execute_batch(
    payload: dict[str, Any],
    paths: WorkspacePaths,
    drive_root: Path | None = None,
) -> tuple[int, int]:
    """Execute download/preset workflow from a structured Colab form payload."""
    save_to = str(payload.get("save_to", "Local (Session)")).strip().lower()
    mode = _normalize_preset_mode(str(payload.get("preset_mode", "Download Only")))
    drive_available = drive_root is not None and drive_root.exists()
    wants_drive = "drive" in save_to
    use_drive = wants_drive and drive_available

    if wants_drive and not drive_available:
        log_warn("Google Drive is not mounted; saving downloads to Local (Session).")

    # Presets always live in Google Drive whenever Drive is mounted, even if Save_To is Local
    preset_file = get_preset_file(drive_root=drive_root if drive_available else None)

    if mode == "clear":
        if preset_file.exists():
            preset_file.unlink()
            log_ok(f"Preset cleared: {preset_file}")
        else:
            log_info("No saved preset found.")
        return 0, 0

    if mode == "show":
        saved = load_preset(preset_file)
        total = sum(len(v) for v in saved.values())
        print(f"--- Saved Preset ({preset_file}) ---")
        if total == 0:
            print("(empty)")
        else:
            for key in CATEGORY_KEYS:
                if saved.get(key):
                    print(f"{CATEGORY_LABELS[key]} ({len(saved[key])}):")
                    for item in saved[key]:
                        print(f"  - {item}")
        print("------------------------------------")
        return 0, 0

    incoming: dict[str, list[tuple[str, str | None]]] = {
        key: parse_url_entries(str(payload.get(key, "")))
        for key in CATEGORY_KEYS
    }

    if mode == "save":
        if any(incoming.values()):
            merged = merge_preset_entries(load_preset(preset_file), incoming)
            save_preset(preset_file, merged)
            log_ok(f"Preset saved: {preset_file}")
        else:
            log_warn("No new URLs entered to save to preset.")

    if mode == "from_preset":
        saved = load_preset(preset_file)
        merged = merge_preset_entries(saved, incoming)
        work_map: dict[str, list[tuple[str, str | None]]] = {
            key: [parse_url_entries(item)[0] for item in merged.get(key, []) if parse_url_entries(item)]
            for key in CATEGORY_KEYS
        }
    else:
        work_map = incoming

    tasks: list[tuple[str, Path, str, str | None]] = []
    for key in CATEGORY_KEYS:
        entries = work_map.get(key, [])
        if not entries:
            continue
        dest = _resolve_target_dir(paths, key, use_drive=use_drive, drive_root=drive_root)
        if dest is None:
            log_warn(f"Skipping {CATEGORY_LABELS[key]}: not supported by {paths.ui}")
            continue
        for url, name in entries:
            entry_dest = dest
            if not use_drive and paths.ui == "ComfyUI" and key == "adetailer":
                sub = "segm" if is_segmentation_detector_name(name or url) else "bbox"
                entry_dest = dest / sub
            tasks.append((key, entry_dest, url, name))

    if not tasks:
        log_warn("No URLs provided (and no preset entries to download).")
        return 0, 0

    dest_label = f"Google Drive ({drive_root})" if use_drive else f"Local ({paths.webui})"
    log_info(f"Running {len(tasks)} download task(s) -> {dest_label}")

    succeeded = 0
    failed = 0
    for key, dest, url, custom_name in tasks:
        dest.mkdir(parents=True, exist_ok=True)
        if key == "extensions":
            spec = f'{url} "{custom_name}"' if custom_name else url
            ok = clone_repo(spec, cwd=dest)
        else:
            ok = download_url(url, dest_dir=dest, filename=custom_name)
        if ok:
            succeeded += 1
        else:
            failed += 1

    if use_drive and drive_root is not None:
        linked = refresh_drive_links(paths)
        log_info(f"Drive links refreshed ({linked} direct file link(s))")

    if failed == 0:
        log_ok(f"Completed: {succeeded} item(s)")
    else:
        log_warn(f"Completed: {succeeded} succeeded, {failed} failed")
    return succeeded, failed


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="DiffusionLab Batch Model Downloader")
    parser.add_argument("--payload-file", default="", help="Path to JSON payload from Colab form")
    args, _ = parser.parse_known_args(argv)

    state = load_state()
    ui = state.get("ui")
    if not ui:
        log_error("No active WebUI found. Run Cell 1 (Setup) first.")
        sys.exit(1)

    payload: dict[str, Any] = {}
    if args.payload_file and Path(args.payload_file).exists():
        payload = json.loads(Path(args.payload_file).read_text(encoding="utf-8"))
    elif os.environ.get("DIFFUSIONLAB_DL_PAYLOAD"):
        payload = json.loads(os.environ.pop("DIFFUSIONLAB_DL_PAYLOAD"))

    paths = resolve_paths(ui)
    drive_root = get_drive_root()
    if drive_root is None and (state.get("gdrive") or "drive" in str(payload.get("save_to", "")).lower()):
        mount_drive()
        drive_root = get_drive_root()
    _, failed = execute_batch(payload, paths=paths, drive_root=drive_root)
    if failed > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
