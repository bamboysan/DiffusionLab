"""Google Drive provisioning, symlink collision protection, settings sync, and cache utility tests."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.downloader import parse_download_spec
from core.drive import (
    DRIVE_MODEL_FOLDERS,
    SettingsSyncWatcher,
    _merge_dir_no_overwrite,
    backup_webui_settings,
    get_drive_root,
    refresh_drive_links,
    restore_webui_settings,
    sync_google_drive,
)
from core.paths import resolve_paths
from core.utils import clean_cache


class DriveAndCacheTests(unittest.TestCase):
    def test_drive_folder_provisioning_and_manual_file_sync(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            paths = resolve_paths("Forge-Neo", home=base / "home", repo=REPO_ROOT)
            paths.ensure_dirs()
            fake_mydrive = base / "MyDrive"
            fake_mydrive.mkdir(parents=True, exist_ok=True)

            recorded_links: list[tuple[Path, Path]] = []

            def _fake_symlink(self_path: Path, target: Path, target_is_directory: bool = False) -> None:
                recorded_links.append((self_path, Path(target)))

            with mock.patch.object(Path, "symlink_to", _fake_symlink):
                drive_root = sync_google_drive(
                    paths,
                    drive_folder="DiffusionLab",
                    my_drive_override=fake_mydrive,
                )
                self.assertIsNotNone(drive_root)
                assert drive_root is not None
                for folder in DRIVE_MODEL_FOLDERS:
                    self.assertTrue((drive_root / folder).is_dir(), msg=f"Missing Drive folder: {folder}")

                (drive_root / "loras" / "manual_style.safetensors").write_bytes(b"lora")
                (drive_root / "adetailer" / "custom_face.pt").write_bytes(b"ad")
                (drive_root / "upscalers" / "custom_4x.pth").write_bytes(b"up")

                recorded_links.clear()
                linked = refresh_drive_links(paths, drive_folder="DiffusionLab", my_drive_override=fake_mydrive)
                self.assertGreaterEqual(linked, 2)
                link_dict = dict(recorded_links)
                assert paths.adetailer is not None
                self.assertEqual(link_dict[paths.lora / "drive"], drive_root / "loras")
                self.assertEqual(link_dict[paths.adetailer / "custom_face.pt"], drive_root / "adetailer" / "custom_face.pt")
                self.assertEqual(link_dict[paths.upscalers / "custom_4x.pth"], drive_root / "upscalers" / "custom_4x.pth")

    def test_flat_file_symlink_detects_duplicate_names_across_drive_subfolders(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            paths = resolve_paths("Forge-Neo", home=base / "home", repo=REPO_ROOT)
            paths.ensure_dirs()
            fake_mydrive = base / "MyDrive"
            vae_drive = fake_mydrive / "DiffusionLab" / "vae"
            (vae_drive / "sub_a").mkdir(parents=True)
            (vae_drive / "sub_b").mkdir(parents=True)
            (vae_drive / "sub_a" / "shared_vae.safetensors").write_bytes(b"A")
            (vae_drive / "sub_b" / "shared_vae.safetensors").write_bytes(b"B")

            recorded_links: list[tuple[Path, Path]] = []

            def _fake_symlink(self_path: Path, target: Path, target_is_directory: bool = False) -> None:
                recorded_links.append((self_path, Path(target)))

            with mock.patch.object(Path, "symlink_to", _fake_symlink):
                linked = refresh_drive_links(paths, drive_folder="DiffusionLab", my_drive_override=fake_mydrive)
                self.assertEqual(linked, 1)
                vae_links = [target for link, target in recorded_links if link == paths.vae / "shared_vae.safetensors"]
                self.assertEqual(vae_links, [vae_drive / "sub_a" / "shared_vae.safetensors"])

    def test_fooocus_drive_sync_uses_flat_file_symlinks_for_all_categories(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            paths = resolve_paths("Fooocus", home=base / "home", repo=REPO_ROOT)
            paths.ensure_dirs()
            fake_mydrive = base / "MyDrive"
            drive_root = fake_mydrive / "DiffusionLab"
            (drive_root / "checkpoints").mkdir(parents=True, exist_ok=True)
            (drive_root / "loras").mkdir(parents=True, exist_ok=True)
            (drive_root / "checkpoints" / "juggernaut.safetensors").write_bytes(b"ckpt")
            (drive_root / "loras" / "detailer.safetensors").write_bytes(b"lora")

            recorded_links: list[tuple[Path, Path]] = []

            def _fake_symlink(self_path: Path, target: Path, target_is_directory: bool = False) -> None:
                recorded_links.append((self_path, Path(target)))

            with mock.patch.object(Path, "symlink_to", _fake_symlink):
                linked = refresh_drive_links(paths, drive_folder="DiffusionLab", my_drive_override=fake_mydrive)
                self.assertGreaterEqual(linked, 2)
                link_map = dict(recorded_links)
                self.assertEqual(link_map[paths.ckpt / "juggernaut.safetensors"], drive_root / "checkpoints" / "juggernaut.safetensors")
                self.assertEqual(link_map[paths.lora / "detailer.safetensors"], drive_root / "loras" / "detailer.safetensors")
                self.assertNotIn(paths.ckpt / "drive", link_map)

    def test_persistent_webui_settings_backup_and_restore(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            fake_mydrive = base / "MyDrive"
            fake_mydrive.mkdir(parents=True, exist_ok=True)

            paths1 = resolve_paths("Forge-Neo", home=base / "session1", repo=REPO_ROOT)
            paths1.webui.mkdir(parents=True, exist_ok=True)
            (paths1.webui / "config.json").write_text('{"sd_vae": "sdxl_vae.safetensors"}', encoding="utf-8")
            (paths1.webui / "styles.csv").write_text("name,prompt,negative_prompt\nclean,masterpiece,blurry\n", encoding="utf-8")

            with SettingsSyncWatcher(paths1, interval=60, drive_folder="DiffusionLab", my_drive_override=fake_mydrive):
                (paths1.webui / "ui-config.json").write_text('{"txt2img/Steps/value": 28}', encoding="utf-8")

            paths2 = resolve_paths("Forge-Neo", home=base / "session2", repo=REPO_ROOT)
            paths2.webui.mkdir(parents=True, exist_ok=True)
            restored = restore_webui_settings(paths2, drive_folder="DiffusionLab", my_drive_override=fake_mydrive)
            self.assertEqual(restored, 3)
            self.assertEqual(
                json.loads((paths2.webui / "config.json").read_text(encoding="utf-8"))["sd_vae"],
                "sdxl_vae.safetensors",
            )
            self.assertEqual(
                json.loads((paths2.webui / "ui-config.json").read_text(encoding="utf-8"))["txt2img/Steps/value"],
                28,
            )
            self.assertIn("masterpiece", (paths2.webui / "styles.csv").read_text(encoding="utf-8"))
            self.assertEqual(backup_webui_settings(paths2, drive_folder="DiffusionLab", my_drive_override=fake_mydrive), 0)

    def test_bidirectional_settings_sync_preserves_newer_local_edit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            fake_mydrive = base / "MyDrive"
            paths = resolve_paths("Forge-Neo", home=base / "home", repo=REPO_ROOT)
            paths.webui.mkdir(parents=True, exist_ok=True)
            drive_settings = fake_mydrive / "DiffusionLab" / "settings" / "forge-neo"
            drive_settings.mkdir(parents=True, exist_ok=True)

            drive_cfg = drive_settings / "config.json"
            local_cfg = paths.webui / "config.json"
            drive_cfg.write_text('{"steps": 20}', encoding="utf-8")
            local_cfg.write_text('{"steps": 35}', encoding="utf-8")
            os.utime(drive_cfg, (1000, 1000))
            os.utime(local_cfg, (2000, 2000))

            restore_webui_settings(paths, drive_folder="DiffusionLab", my_drive_override=fake_mydrive, prefer_drive=False)
            self.assertEqual(json.loads(local_cfg.read_text(encoding="utf-8"))["steps"], 35)
            self.assertEqual(json.loads(drive_cfg.read_text(encoding="utf-8"))["steps"], 35)

    def test_atomic_settings_backup_skips_corrupted_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            fake_mydrive = base / "MyDrive"
            paths = resolve_paths("Forge-Neo", home=base / "home", repo=REPO_ROOT)
            paths.webui.mkdir(parents=True, exist_ok=True)
            drive_settings = fake_mydrive / "DiffusionLab" / "settings" / "forge-neo"
            drive_settings.mkdir(parents=True, exist_ok=True)

            drive_cfg = drive_settings / "config.json"
            local_cfg = paths.webui / "config.json"
            drive_cfg.write_text('{"good": true}', encoding="utf-8")
            local_cfg.write_text('{"good": tr', encoding="utf-8")

            saved = backup_webui_settings(paths, drive_folder="DiffusionLab", my_drive_override=fake_mydrive)
            self.assertEqual(saved, 0)
            self.assertEqual(json.loads(drive_cfg.read_text(encoding="utf-8"))["good"], True)

    def test_safe_symlink_dir_merge_preserves_existing_drive_settings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            local_dir = base / "local_user"
            drive_dir = base / "drive_user"
            (local_dir / "default").mkdir(parents=True)
            (drive_dir / "default").mkdir(parents=True)
            (drive_dir / "default" / "comfy.settings.json").write_text('{"saved": true}', encoding="utf-8")
            (local_dir / "default" / "comfy.settings.json").write_text('{"saved": false}', encoding="utf-8")
            (local_dir / "default" / "new_file.txt").write_text("fresh", encoding="utf-8")

            _merge_dir_no_overwrite(local_dir, drive_dir)
            self.assertEqual(json.loads((drive_dir / "default" / "comfy.settings.json").read_text(encoding="utf-8"))["saved"], True)
            self.assertEqual((drive_dir / "default" / "new_file.txt").read_text(encoding="utf-8"), "fresh")

    def test_comfyui_and_swarmui_settings_exclude_databases_and_avoid_fuse_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            fake_mydrive = base / "MyDrive"
            fake_mydrive.mkdir(parents=True, exist_ok=True)

            comfy = resolve_paths("ComfyUI", home=base / "s1", repo=REPO_ROOT)
            (comfy.webui / "user" / "default" / "workflows").mkdir(parents=True, exist_ok=True)
            (comfy.webui / "user" / "default" / "ComfyUI-Manager" / "cache").mkdir(parents=True, exist_ok=True)
            (comfy.webui / "user" / "default" / "comfy.settings.json").write_text('{"Comfy.Locale": "en"}', encoding="utf-8")
            (comfy.webui / "user" / "default" / "workflows" / "flux.json").write_text('{"version": 1}', encoding="utf-8")
            (comfy.webui / "user" / "comfyui.db").write_bytes(b"SQLite format 3\x00")
            (comfy.webui / "user" / "comfyui.db-wal").write_bytes(b"wal")
            (comfy.webui / "user" / "comfyui.db-shm").write_bytes(b"shm")
            (comfy.webui / "user" / "server.log").write_text("log", encoding="utf-8")
            (comfy.webui / "user" / "default" / "ComfyUI-Manager" / "cache" / "cached.json").write_text("{}", encoding="utf-8")

            restore_webui_settings(comfy, drive_folder="DiffusionLab", my_drive_override=fake_mydrive)
            self.assertFalse((comfy.webui / "user").is_symlink())
            drive_comfy_user = fake_mydrive / "DiffusionLab" / "settings" / "comfyui" / "user"
            self.assertTrue((drive_comfy_user / "default" / "comfy.settings.json").is_file())
            self.assertTrue((drive_comfy_user / "default" / "workflows" / "flux.json").is_file())
            self.assertFalse((drive_comfy_user / "comfyui.db").exists())
            self.assertFalse((drive_comfy_user / "comfyui.db-wal").exists())
            self.assertFalse((drive_comfy_user / "comfyui.db-shm").exists())
            self.assertFalse((drive_comfy_user / "server.log").exists())
            self.assertFalse((drive_comfy_user / "default" / "ComfyUI-Manager" / "cache").exists())

            wf_local = comfy.webui / "user" / "default" / "workflows" / "flux.json"
            wf_local.write_text('{"version": 2}', encoding="utf-8")
            os.utime(wf_local, (wf_local.stat().st_mtime + 10, wf_local.stat().st_mtime + 10))
            saved = backup_webui_settings(comfy, drive_folder="DiffusionLab", my_drive_override=fake_mydrive)
            self.assertEqual(saved, 1)
            self.assertEqual(
                json.loads((drive_comfy_user / "default" / "workflows" / "flux.json").read_text(encoding="utf-8"))["version"],
                2,
            )

            swarm1 = resolve_paths("SwarmUI", home=base / "s1", repo=REPO_ROOT)
            (swarm1.webui / "Data" / "Logs").mkdir(parents=True, exist_ok=True)
            (swarm1.webui / "Data" / "Settings.fds").write_text("Host: 127.0.0.1\n", encoding="utf-8")
            (swarm1.webui / "Data" / "Users.ldb").write_bytes(b"litedb-binary")
            (swarm1.webui / "Data" / "Logs" / "session.log").write_text("trace", encoding="utf-8")
            backup_webui_settings(swarm1, drive_folder="DiffusionLab", my_drive_override=fake_mydrive)

            drive_swarm_data = fake_mydrive / "DiffusionLab" / "settings" / "swarmui" / "Data"
            self.assertTrue((drive_swarm_data / "Settings.fds").is_file())
            self.assertFalse((drive_swarm_data / "Users.ldb").exists())
            self.assertFalse((drive_swarm_data / "Logs").exists())

            swarm2 = resolve_paths("SwarmUI", home=base / "s2", repo=REPO_ROOT)
            restored_swarm = restore_webui_settings(swarm2, drive_folder="DiffusionLab", my_drive_override=fake_mydrive)
            self.assertEqual(restored_swarm, 1)
            self.assertFalse((swarm2.webui / "Data").is_symlink())
            self.assertIn("127.0.0.1", (swarm2.webui / "Data" / "Settings.fds").read_text(encoding="utf-8"))

    def test_blank_drive_folder_and_url_encoded_filename(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            my_drive = Path(tmp) / "MyDrive"
            my_drive.mkdir()
            self.assertEqual(get_drive_root(drive_folder="   ", my_drive_override=my_drive), my_drive / "DiffusionLab")
            self.assertEqual(get_drive_root(drive_folder="/", my_drive_override=my_drive), my_drive / "DiffusionLab")

            spec = parse_download_spec("https://huggingface.co/org/repo/resolve/main/My%20Model%20v2.safetensors", cwd=my_drive)
            self.assertIsNotNone(spec)
            assert spec is not None
            self.assertEqual(spec[2], "My Model v2.safetensors")

    def test_clean_cache_preserves_huggingface_by_default_and_purges_with_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_home = Path(tmp)
            pip_cache = fake_home / ".cache" / "pip"
            hf_cache = fake_home / ".cache" / "huggingface"
            pip_cache.mkdir(parents=True)
            hf_cache.mkdir(parents=True)
            (pip_cache / "wheel.whl").write_bytes(b"p" * 2048)
            (hf_cache / "hub_model.bin").write_bytes(b"h" * 4096)

            with mock.patch("core.utils.Path.home", return_value=fake_home):
                clean_cache("")
                self.assertFalse(pip_cache.exists())
                self.assertTrue((hf_cache / "hub_model.bin").is_file(), "HF cache was deleted without --hf")

                clean_cache("--hf")
                self.assertFalse(hf_cache.exists())
