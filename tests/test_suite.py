"""Automated verification suite for DiffusionLab."""

from __future__ import annotations

import json
import os
from pathlib import Path
import py_compile
import re
import shlex
import sys
import tempfile
import types
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core import PROJECT_NAME, REPO_SLUG
from core.downloader import (
    CivitaiClient,
    _download_aria2,
    _extract_cd_filename,
    _normalize_git_tokens,
    classify_url,
    download_url,
    parse_download_spec,
)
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
from core.encryption import PreviewEncryptor
from core.env import build_webui_subprocess_env
from core.gradio_tunnel import GradioTunnel
from core.paths import get_colab_secret, get_tokens, load_state, resolve_paths
from core.registry import PYTHON_ENVS, SDXL_VAE_URL, WEBUI_ORDER, WEBUI_REGISTRY, resolve_webui_name
from core.tunnel import TunnelManager
from core.utils import _walk_files
from scripts.comfy_deps import check_comfyui_dependencies, compute_deps_fingerprint, parse_requirement_line
from scripts.download_models import (
    _normalize_preset_mode,
    execute_batch,
    get_preset_file,
    load_preset,
    parse_url_entries,
)
from scripts.launch import (
    LEGACY_TORCH_LOAD_UIS,
    _build_tunnel_manager,
    _extract_port_override,
    build_launch_command,
    parse_args as parse_launch_args,
)
from scripts.setup import _is_complete_file, parse_args as parse_setup_args

EMOJI_PATTERN = re.compile(
    "[\U0001F300-\U0001FAFF\u2600-\u27BF\u2300-\u23FF]",
    flags=re.UNICODE,
)


class ProjectIntegrityTests(unittest.TestCase):
    def test_project_branding_is_diffusionlab(self) -> None:
        self.assertEqual(PROJECT_NAME, "DiffusionLab")
        self.assertEqual(REPO_SLUG, "bamboysan/DiffusionLab")

        # Scan EVERY tracked/workspace file (including .gitignore & LICENSE); only GitHub URL owner 'bamboysan' allowed
        for path in sorted(REPO_ROOT.rglob("*")):
            if not path.is_file() or ".git" in path.parts or "__pycache__" in path.parts:
                continue
            if path == Path(__file__).resolve():
                continue
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            cleaned = text.replace("bamboysan/DiffusionLab", "")
            self.assertNotIn(
                "bamboy",
                cleaned.lower(),
                msg=f"Stale brand reference found in {path.relative_to(REPO_ROOT)}",
            )

    def test_all_python_files_compile(self) -> None:
        py_files = list(REPO_ROOT.rglob("*.py"))
        self.assertGreaterEqual(len(py_files), 13)
        for path in py_files:
            py_compile.compile(str(path), doraise=True)

    def test_all_json_and_notebook_files_valid(self) -> None:
        files = list(REPO_ROOT.rglob("*.json")) + list(REPO_ROOT.rglob("*.ipynb"))
        self.assertGreaterEqual(len(files), 6)
        for path in files:
            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertIsInstance(data, dict)

    def test_notebook_and_code_are_emoji_free(self) -> None:
        checked = [
            REPO_ROOT / "notebook" / "DiffusionLab_Colab.ipynb",
            REPO_ROOT / "README.md",
            *REPO_ROOT.glob("core/**/*.py"),
            *REPO_ROOT.glob("scripts/*.py"),
        ]
        for path in checked:
            text = path.read_text(encoding="utf-8")
            self.assertIsNone(
                EMOJI_PATTERN.search(text),
                msg=f"Found emoji in {path.relative_to(REPO_ROOT)}",
            )

    def test_notebook_header_logos_and_native_forms(self) -> None:
        nb_path = REPO_ROOT / "notebook" / "DiffusionLab_Colab.ipynb"
        nb_text = nb_path.read_text(encoding="utf-8")
        nb = json.loads(nb_text)

        self.assertEqual(len(nb["cells"]), 5)  # 1 header + 4 native form cells
        header = "".join(nb["cells"][0]["source"])
        self.assertIn("https://github.com/bamboysan/DiffusionLab", header)
        self.assertIn("https://civitai.com/user/account", header)
        self.assertIn("https://huggingface.co/settings/tokens", header)
        self.assertIn("logo=github", header)
        self.assertIn("logo=huggingface", header)
        self.assertIn("logo=data:image/svg+xml;base64,", header)

        # Native Colab form downloader (no ipywidgets UI, no stale widgets, no secrets)
        self.assertNotIn("model_downloader_ui", nb_text)
        self.assertNotIn("ControlNet_Widget", nb_text)
        self.assertNotIn("Skip_ComfyUI_Deps", nb_text)
        self.assertNotIn("hf_", nb_text)
        self.assertNotRegex(nb_text, r"[0-9a-f]{32}")
        self.assertIn("https://github.com/bamboysan/DiffusionLab.git", nb_text)
        self.assertIn("download_models.py", "".join(nb["cells"][2]["source"]))

        # Simulate Google Colab's client-side @param parser (quotes bare word: keys before JSON.parse)
        for cell in nb["cells"]:
            if cell["cell_type"] != "code":
                continue
            for line in cell["source"]:
                m = re.search(r"#\s*@param\s+(\{.*\})", line)
                if not m:
                    continue
                raw_obj = m.group(1).strip()
                colab_json = re.sub(r"(\w+)\s*:", r'"\1":', raw_obj)
                parsed = json.loads(colab_json)
                self.assertIn("type", parsed, msg=f"Invalid Colab @param object: {raw_obj}")

    def test_registry_and_paths_for_all_10_webuis(self) -> None:
        self.assertEqual(len(WEBUI_ORDER), 10)
        self.assertEqual(set(WEBUI_ORDER), set(WEBUI_REGISTRY.keys()))
        self.assertEqual(SDXL_VAE_URL[1], "sdxl_vae.safetensors")

        with tempfile.TemporaryDirectory() as tmp:
            fake_home = Path(tmp)
            for ui in WEBUI_ORDER:
                spec = WEBUI_REGISTRY[ui]
                self.assertIn(spec["python_env"], PYTHON_ENVS)
                self.assertEqual(resolve_webui_name(ui.lower()), ui)

                cfg_dir = REPO_ROOT / "config" / spec["config_dir"]
                self.assertTrue(cfg_dir.exists(), msg=f"Missing config dir for {ui}")

                paths = resolve_paths(ui, home=fake_home, repo=REPO_ROOT)
                self.assertEqual(paths.webui, fake_home / spec["dir_name"])

    def test_aliases_resolve_cleanly(self) -> None:
        self.assertEqual(resolve_webui_name("sdnext"), "SD.Next")
        self.assertEqual(resolve_webui_name("SD.Next"), "SD.Next")
        self.assertEqual(resolve_webui_name("forge_neo"), "Forge-Neo")
        self.assertEqual(resolve_webui_name("automatic1111"), "A1111")
        self.assertEqual(resolve_webui_name("comfy"), "ComfyUI")
        self.assertIsNone(resolve_webui_name("nonexistent"))

    def test_colab_secrets_fallback(self) -> None:
        fake_userdata = types.ModuleType("google.colab.userdata")
        fake_userdata.get = lambda k: {
            "CIVITAI_API_KEY": "c" * 32,
            "HF_TOKEN": "hf_secret_token_example",
        }.get(k)
        fake_colab = types.ModuleType("google.colab")
        fake_colab.userdata = fake_userdata
        fake_google = types.ModuleType("google")
        fake_google.colab = fake_colab

        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(
                os.environ,
                {"DIFFUSIONLAB_HOME": tmp, "CIVITAI_API_KEY": "", "HF_TOKEN": "", "HUGGING_FACE_HUB_TOKEN": ""},
                clear=False,
            ), mock.patch.dict(
                sys.modules,
                {"google": fake_google, "google.colab": fake_colab, "google.colab.userdata": fake_userdata},
            ):
                self.assertEqual(get_colab_secret("CIVITAI_API_KEY"), "c" * 32)
                ck, hf = get_tokens()
                self.assertEqual(ck, "c" * 32)
                self.assertEqual(hf, "hf_secret_token_example")

    def test_native_form_url_parsing_and_preset_workflow(self) -> None:
        parsed = parse_url_entries(
            "https://civitai.com/models/111 | custom_a.safetensors, "
            "https://civitai.com/models/222; "
            "https://huggingface.co/org/repo/resolve/main/c.safetensors "
            "https://civitai.com/models/333"
        )
        self.assertEqual(len(parsed), 4)
        self.assertEqual(parsed[0], ("https://civitai.com/models/111", "custom_a.safetensors"))
        self.assertEqual(parsed[1], ("https://civitai.com/models/222", None))
        self.assertEqual(parsed[2][0], "https://huggingface.co/org/repo/resolve/main/c.safetensors")
        self.assertEqual(parsed[3], ("https://civitai.com/models/333", None))

        # Strict mode isolation: 'Download Only' must NOT trigger preset save or preset load
        self.assertEqual(_normalize_preset_mode("Download Only"), "download_only")
        self.assertEqual(_normalize_preset_mode("Download & Save Preset"), "save")
        self.assertEqual(_normalize_preset_mode("Download from Saved Preset"), "from_preset")
        self.assertEqual(_normalize_preset_mode("Show Saved Preset"), "show")
        self.assertEqual(_normalize_preset_mode("Clear Saved Preset"), "clear")

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            paths = resolve_paths("Forge-Neo", home=base / "home", repo=REPO_ROOT)
            paths.ensure_dirs()
            drive_root = base / "MyDrive" / "DiffusionLab"
            drive_root.mkdir(parents=True, exist_ok=True)

            payload = {
                "save_to": "Google Drive",
                "preset_mode": "Download & Save Preset",
                "checkpoints": "https://civitai.com/models/100",
                "loras": "https://civitai.com/models/200 | style.safetensors, https://civitai.com/models/201",
                "extensions": "https://github.com/example/ext",
            }

            with mock.patch("scripts.download_models.download_url", return_value=True) as m_dl, \
                 mock.patch("scripts.download_models.clone_repo", return_value=True) as m_cl, \
                 mock.patch("scripts.download_models.refresh_drive_links", return_value=0):
                ok, fail = execute_batch(payload, paths=paths, drive_root=drive_root)
                self.assertEqual((ok, fail), (4, 0))
                self.assertEqual(m_dl.call_count, 3)
                self.assertEqual(m_cl.call_count, 1)

            preset_path = get_preset_file(drive_root=drive_root)
            self.assertTrue(preset_path.exists())
            saved = load_preset(preset_path)
            self.assertEqual(len(saved["checkpoints"]), 1)
            self.assertEqual(len(saved["loras"]), 2)
            self.assertEqual(len(saved["extensions"]), 1)

            # 'Download Only' with 1 new link must download ONLY that 1 link (not the 4 preset items)
            only_payload = {
                "save_to": "Local (Session)",
                "preset_mode": "Download Only",
                "vae": "https://huggingface.co/org/repo/resolve/main/new_vae.safetensors",
            }
            with mock.patch("scripts.download_models.download_url", return_value=True) as m_dl_only:
                ok_only, fail_only = execute_batch(only_payload, paths=paths, drive_root=drive_root)
                self.assertEqual((ok_only, fail_only), (1, 0))
                self.assertEqual(m_dl_only.call_count, 1)
                self.assertEqual(m_dl_only.call_args.kwargs["dest_dir"], paths.vae)

            # 'Download from Saved Preset' into Local (Session) must still read Drive preset without overwriting it
            mtime_before = preset_path.stat().st_mtime
            local_from_preset = {"save_to": "Local (Session)", "preset_mode": "Download from Saved Preset"}
            with mock.patch("scripts.download_models.download_url", return_value=True) as m_dl2, \
                 mock.patch("scripts.download_models.clone_repo", return_value=True) as m_cl2:
                ok2, fail2 = execute_batch(local_from_preset, paths=paths, drive_root=drive_root)
                self.assertEqual((ok2, fail2), (4, 0))
                self.assertEqual(m_dl2.call_count, 3)
                self.assertEqual(m_cl2.call_count, 1)
                self.assertEqual(preset_path.stat().st_mtime, mtime_before)

            # Clear preset
            execute_batch({"save_to": "Google Drive", "preset_mode": "Clear Saved Preset"}, paths=paths, drive_root=drive_root)
            self.assertFalse(preset_path.exists())

    def test_downloader_parsing_and_classification(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            spec1 = parse_download_spec(
                'https://huggingface.co/org/repo/resolve/main/model.safetensors "my model.safetensors"',
                cwd=base,
            )
            self.assertIsNotNone(spec1)
            assert spec1 is not None
            self.assertEqual(spec1[2], "my model.safetensors")

            spec2 = parse_download_spec(
                "https://civitai.red/api/download/models/12345?fileId=67890 # inline comment",
                cwd=base,
            )
            self.assertIsNotNone(spec2)
            assert spec2 is not None
            self.assertEqual(CivitaiClient.detect_domain(spec2[0]), "civitai.red")
            self.assertTrue(classify_url(spec2[0])["civitai"])

            self.assertIsNone(parse_download_spec("   # comment only", cwd=base))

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
                self.assertEqual(link_dict[paths.lora / "drive"], drive_root / "loras")
                self.assertEqual(link_dict[paths.adetailer / "custom_face.pt"], drive_root / "adetailer" / "custom_face.pt")
                self.assertEqual(link_dict[paths.upscalers / "custom_4x.pth"], drive_root / "upscalers" / "custom_4x.pth")

    def test_comfy_dependency_parser_handles_pep508_and_comments(self) -> None:
        p1 = parse_requirement_line("albumentations[imgaug]>=1.4.0 # inline")
        self.assertEqual(p1["kind"], "pypi")
        self.assertEqual(p1["name"], "albumentations")

        p2 = parse_requirement_line("pywin32>=300; sys_platform == 'win32'")
        if sys.platform != "win32":
            self.assertEqual(p2["kind"], "skip")
        else:
            self.assertEqual(p2["kind"], "pypi")

        p3 = parse_requirement_line("git+https://github.com/org/custom-pkg.git")
        self.assertEqual(p3["kind"], "git")
        self.assertEqual(p3["name"], "custom-pkg")

        p4 = parse_requirement_line("--extra-index-url https://download.pytorch.org/whl/cu130")
        self.assertEqual(p4["kind"], "pip_flag")

    def test_setup_and_launch_arg_parsing_with_dashes(self) -> None:
        s_args = parse_setup_args(
            shlex.split("--webui=Forge-Neo '--drive-folder=My AI' --gdrive")
        )
        self.assertEqual(s_args.webui, "Forge-Neo")
        self.assertEqual(s_args.drive_folder, "My AI")
        self.assertTrue(s_args.gdrive)
        self.assertFalse(s_args.no_sdxl_vae)

        l_args = parse_launch_args(
            shlex.split("--tunnel=auto '--args=--sage --fast-fp8' --skip-deps")
        )
        self.assertEqual(l_args.tunnel, "auto")
        self.assertEqual(l_args.args, "--sage --fast-fp8")
        self.assertTrue(l_args.skip_deps)

        cmd = build_launch_command(
            ui="Forge-Neo",
            python_exe="/tmp/NEO/bin/python3",
            extra_args="--sage --fast-fp8",
            use_default_args=True,
            cpu_mode=False,
            port=7860,
        )
        self.assertIn("--xformers --cuda-malloc --cuda-stream", cmd)
        self.assertIn("--sage --fast-fp8", cmd)

    def test_tunnel_manager_url_extraction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state_file = Path(tmp) / "tunnels.json"
            mgr = TunnelManager(
                port=7860,
                check_local_port=False,
                timeout=5,
                state_file=state_file,
                auto_restart=True,
            )
            mgr.add_tunnel(command="echo test", name="Cloudflared", pattern=r"https://[\w-]+\.trycloudflare\.com")
            matched = mgr._extract_url(
                "2026-12-26 INF |  https://demo-dl-123.trycloudflare.com  |",
                mgr.tunnel_list[0],
            )
            self.assertTrue(matched)
            self.assertEqual(mgr.active_urls["Cloudflared"], "https://demo-dl-123.trycloudflare.com")
            saved = json.loads(state_file.read_text(encoding="utf-8"))
            self.assertEqual(saved["Cloudflared"], "https://demo-dl-123.trycloudflare.com")

            mgr._extract_url(
                "2026-12-26 INF |  https://demo-dl-456.trycloudflare.com  |",
                mgr.tunnel_list[0],
                announce_reconnect=True,
            )
            self.assertEqual(mgr.active_urls["Cloudflared"], "https://demo-dl-456.trycloudflare.com")
            saved2 = json.loads(state_file.read_text(encoding="utf-8"))
            self.assertEqual(saved2["Cloudflared"], "https://demo-dl-456.trycloudflare.com")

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

    def test_comfy_deps_fingerprint_detects_changes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "requirements.txt").write_text("einops\n", encoding="utf-8")
            (root / "custom_nodes" / "nodeA").mkdir(parents=True, exist_ok=True)
            (root / "custom_nodes" / "nodeA" / "requirements.txt").write_text("scipy\n", encoding="utf-8")

            fp1 = compute_deps_fingerprint(root)
            self.assertEqual(fp1, compute_deps_fingerprint(root))

            (root / "custom_nodes" / "nodeB").mkdir(parents=True, exist_ok=True)
            self.assertNotEqual(fp1, compute_deps_fingerprint(root))

    def test_downloader_skips_existing_complete_file_and_handles_spaces(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            existing = dest / "existing_model.safetensors"
            existing.write_bytes(b"0" * 20480)

            with mock.patch("core.downloader.subprocess.Popen") as mocked_popen:
                ok = _download_aria2(
                    "https://huggingface.co/org/repo/resolve/main/existing_model.safetensors",
                    dest,
                    "existing_model.safetensors",
                )
                self.assertTrue(ok)
                mocked_popen.assert_not_called()

            spaced_dir = dest / "My Drive Folder With Spaces" / "vae"
            with mock.patch("core.downloader._download_aria2", return_value=True) as mocked_dl:
                ok2 = download_url(
                    "https://huggingface.co/madebyollin/sdxl-vae-fp16-fix/resolve/main/sdxl.vae.safetensors",
                    dest_dir=spaced_dir,
                    filename="sdxl_vae.safetensors",
                )
                self.assertTrue(ok2)
                _, passed_dir, passed_name = mocked_dl.call_args[0]
                self.assertEqual(passed_dir, spaced_dir.resolve())
                self.assertEqual(passed_name, "sdxl_vae.safetensors")

    def test_env_isolation_and_legacy_torch_flags(self) -> None:
        sep = os.pathsep
        polluted_root = str(PYTHON_ENVS["py313_fn"]["path"])
        fake_env = {
            "PATH": f"{polluted_root}/bin{sep}/usr/bin",
            "PYTHONPATH": f"{polluted_root}/lib/python3.13/site-packages{sep}/custom/lib",
        }
        cleaned = build_webui_subprocess_env("ComfyUI", base_env=fake_env)
        self.assertNotIn("python3.13", cleaned.get("PYTHONPATH", ""))
        self.assertIn("/custom/lib", cleaned.get("PYTHONPATH", ""))

        for ui in ("A1111", "Forge", "ReForge-old", "Fooocus"):
            self.assertIn(ui, LEGACY_TORCH_LOAD_UIS)
        swarm_cmd = build_launch_command(
            ui="SwarmUI",
            python_exe="/tmp/Comfy-Swarm/bin/python3",
            extra_args="",
            use_default_args=True,
            cpu_mode=False,
            port=7801,
        )
        self.assertIn("--host 127.0.0.1", swarm_cmd)

    def test_aria2_falls_back_to_curl_and_walk_files_skips_hidden(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            (dest / "nested").mkdir()
            (dest / "nested" / "model.safetensors").write_bytes(b"123")
            (dest / ".hidden").mkdir()
            (dest / ".hidden" / "secret.safetensors").write_bytes(b"456")

            walked = _walk_files(dest)
            self.assertEqual([p.name for p in walked], ["model.safetensors"])

            fake_resp = mock.MagicMock()
            fake_resp.status_code = 200
            fake_resp.url = "https://us.aws.cdn.hf.co/xet-bridge-us/signed-model"
            fake_resp.__enter__.return_value = fake_resp
            fake_resp.__exit__.return_value = False

            with mock.patch("core.downloader.requests.get", return_value=fake_resp), \
                 mock.patch("core.downloader.shutil.which", return_value=None), \
                 mock.patch("core.downloader._download_curl", return_value=True) as m_curl:
                ok = _download_aria2(
                    "https://huggingface.co/org/repo/resolve/main/test.safetensors",
                    dest,
                    "test.safetensors",
                )
                self.assertTrue(ok)
                m_curl.assert_called_once()

    def test_gradio_tunnel_wait_returns_exit_code(self) -> None:
        t = GradioTunnel("example.com", 7000, "127.0.0.1", 7860, "tok")
        self.assertEqual(t.wait(), 1)
        fake_proc = mock.MagicMock()
        fake_proc.wait.return_value = 2
        t.proc = fake_proc
        self.assertEqual(t.wait(), 2)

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
            # Simulate truncated mid-write local JSON
            local_cfg.write_text('{"good": tr', encoding="utf-8")

            saved = backup_webui_settings(paths, drive_folder="DiffusionLab", my_drive_override=fake_mydrive)
            self.assertEqual(saved, 0)
            self.assertEqual(json.loads(drive_cfg.read_text(encoding="utf-8"))["good"], True)

    def test_civitai_client_prefers_primary_matches_query_and_preserves_domain(self) -> None:
        sample = {
            "id": 100,
            "modelVersions": [
                {
                    "id": 200,
                    "name": "v1",
                    "baseModel": "SDXL 1.0",
                    "files": [
                        {
                            "id": 1,
                            "name": "training.zip",
                            "primary": False,
                            "downloadUrl": "https://civitai.com/api/download/models/200?type=Training+Data",
                            "hashes": {"SHA256": "aaa"},
                        },
                        {
                            "id": 2,
                            "name": "model_fp16.safetensors",
                            "primary": True,
                            "downloadUrl": "https://civitai.com/api/download/models/200?type=Model&fp=fp16",
                            "hashes": {"SHA256": "bbb"},
                        },
                    ],
                }
            ],
        }
        c1 = CivitaiClient(sample, version_id="200", domain="civitai.red")
        self.assertEqual(c1.filename, "model_fp16.safetensors")
        self.assertTrue(c1.download_url.startswith("https://civitai.red/"))

        c2 = CivitaiClient(
            sample,
            version_id="200",
            domain="civitai.com",
            url="https://civitai.com/api/download/models/200?fp=fp16&type=Model",
        )
        self.assertEqual(c2.filename, "model_fp16.safetensors")

    def test_fooocus_custom_port_override(self) -> None:
        cmd_default = build_launch_command("Fooocus", "/tmp/PY-310/bin/python3", "", True, False, 7865)
        self.assertEqual(cmd_default.count("--port"), 1)
        self.assertIn("--port 7865", cmd_default)

        cmd_custom = build_launch_command("Fooocus", "/tmp/PY-310/bin/python3", "", True, False, 7870)
        self.assertEqual(cmd_custom.count("--port"), 1)
        self.assertIn("--port 7870", cmd_custom)

    def test_ast_zero_unused_imports_or_bare_excepts(self) -> None:
        import ast

        for py in sorted(REPO_ROOT.rglob("*.py")):
            if py.parent.name == "tests":
                continue
            tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
            for node in ast.walk(tree):
                self.assertFalse(
                    isinstance(node, ast.ExceptHandler) and node.type is None,
                    msg=f"Bare except in {py.relative_to(REPO_ROOT)}:{getattr(node, 'lineno', '?')}",
                )
            imported: dict[str, int] = {}
            for node in tree.body:
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        imported[alias.asname or alias.name.split(".")[0]] = node.lineno
                elif isinstance(node, ast.ImportFrom) and node.module != "__future__":
                    for alias in node.names:
                        imported[alias.asname or alias.name] = node.lineno
            used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
            for name, lineno in imported.items():
                if not name.startswith("_"):
                    self.assertIn(name, used, msg=f"Unused import '{name}' in {py.relative_to(REPO_ROOT)}:{lineno}")

    def test_content_disposition_and_github_tree_url_normalization(self) -> None:
        self.assertEqual(
            _extract_cd_filename('attachment; filename="my_model.safetensors"'),
            "my_model.safetensors",
        )
        self.assertEqual(
            _extract_cd_filename("attachment; filename*=UTF-8''my%20model%20v2.safetensors"),
            "my model v2.safetensors",
        )
        self.assertEqual(
            _normalize_git_tokens(["https://github.com/owner/repo/tree/dev"]),
            ["-b", "dev", "https://github.com/owner/repo"],
        )

    def test_ngrok_and_zrok_require_valid_token(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {"DIFFUSIONLAB_HOME": tmp}, clear=False):
                self.assertIsNone(_build_tunnel_manager(7860, "ngrok", ""))
                self.assertIsNone(_build_tunnel_manager(7860, "zrok", ""))
                self.assertIsNone(_build_tunnel_manager(7860, "none", ""))
                self.assertIsNotNone(_build_tunnel_manager(7860, "auto", ""))

    def test_port_override_extraction_and_exact_share_strip(self) -> None:
        self.assertEqual(_extract_port_override("--sage --port 7890 --fast-fp8"), 7890)
        self.assertEqual(_extract_port_override("--port=8190"), 8190)
        self.assertIsNone(_extract_port_override("--sage --fast-fp8"))

        cmd = build_launch_command("Forge-Neo", "/tmp/NEO/bin/python3", "--share --share-preview", True, False, 7860)
        self.assertNotIn(" --share ", f" {cmd} ")
        self.assertIn("--share-preview", cmd)

    def test_live_tunnel_manager_end_to_end_reconnect_and_shutdown(self) -> None:
        import socket
        import threading
        import time

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            counter_file = base / "runs.txt"
            state_file = base / "tunnels.json"
            mock_tunnel_script = base / "mock_tunnel.py"
            mock_tunnel_script.write_text(
                "import sys, time\n"
                "from pathlib import Path\n"
                f"cf = Path({str(counter_file)!r})\n"
                "n = int(cf.read_text()) + 1 if cf.exists() else 1\n"
                "cf.write_text(str(n))\n"
                "print(f'ready https://e2e-run-{n}.trycloudflare.com', flush=True)\n"
                "if n == 1:\n"
                "    time.sleep(0.2)\n"
                "    sys.exit(1)\n"
                "time.sleep(10)\n",
                encoding="utf-8",
            )

            # Real local TCP server accepting connections like a live WebUI
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind(("127.0.0.1", 0))
            srv.listen(16)
            srv.settimeout(0.2)
            port = srv.getsockname()[1]
            stop_srv = threading.Event()

            def _accept_loop() -> None:
                while not stop_srv.is_set():
                    try:
                        conn, _ = srv.accept()
                        conn.close()
                    except socket.timeout:
                        continue
                    except OSError:
                        break

            srv_thread = threading.Thread(target=_accept_loop, daemon=True)
            srv_thread.start()

            try:
                mgr = TunnelManager(
                    port=port,
                    check_local_port=True,
                    timeout=10,
                    log_dir=base / "logs",
                    state_file=state_file,
                    auto_restart=True,
                    max_restarts=3,
                )
                mgr.add_tunnel(
                    command=f'"{sys.executable}" "{mock_tunnel_script}"',
                    name="Cloudflared",
                    pattern=r"https://[\w-]+\.trycloudflare\.com",
                )
                with mgr:
                    deadline = time.monotonic() + 8.0
                    reconnected = False
                    while time.monotonic() < deadline:
                        if mgr.active_urls.get("Cloudflared") == "https://e2e-run-2.trycloudflare.com":
                            reconnected = True
                            break
                        time.sleep(0.15)
                    self.assertTrue(reconnected, msg=f"Did not auto-reconnect; state={mgr.active_urls}")
                    persisted = json.loads(state_file.read_text(encoding="utf-8"))
                    self.assertEqual(persisted["Cloudflared"], "https://e2e-run-2.trycloudflare.com")
                self.assertFalse(mgr._is_running)
                self.assertEqual(len(mgr.processes), 0)
            finally:
                stop_srv.set()
                srv.close()
                srv_thread.join(timeout=2)

    def test_load_state_is_read_only_and_creates_no_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {"DIFFUSIONLAB_HOME": tmp}, clear=False):
                self.assertEqual(load_state(), {})
                self.assertFalse((Path(tmp) / ".diffusionlab-state").exists())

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

    def test_huggingface_preflight_strips_auth_on_xet_redirect_and_catches_403(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            # Case 1: Redirect to AWS/Xet CDN must strip Authorization header from aria2c
            ok_resp = mock.MagicMock()
            ok_resp.status_code = 200
            ok_resp.url = "https://us.aws.cdn.hf.co/xet-bridge-us/abc/def?sig=123"
            ok_resp.__enter__.return_value = ok_resp
            ok_resp.__exit__.return_value = False

            fake_proc = mock.MagicMock()
            fake_proc.stderr = iter([])
            fake_proc.wait.return_value = 0
            fake_proc.returncode = 0

            with mock.patch.dict(os.environ, {"DIFFUSIONLAB_HOME": tmp, "HF_TOKEN": "hf_test_secret"}, clear=False), \
                 mock.patch("core.downloader.requests.get", return_value=ok_resp), \
                 mock.patch("core.downloader.shutil.which", return_value="/usr/bin/aria2c"), \
                 mock.patch("core.downloader.subprocess.Popen", return_value=fake_proc) as m_popen:
                ok = _download_aria2(
                    "https://huggingface.co/org/gated-repo/resolve/main/model.safetensors",
                    dest,
                    "model.safetensors",
                )
                self.assertTrue(ok)
                called_cmd = m_popen.call_args[0][0]
                self.assertTrue(any("xet-bridge-us" in arg for arg in called_cmd))
                self.assertFalse(any("Authorization:" in arg for arg in called_cmd))

            # Case 2: 403 gated error fails cleanly without spawning aria2c
            denied_resp = mock.MagicMock()
            denied_resp.status_code = 403
            denied_resp.url = "https://huggingface.co/org/gated-repo/resolve/main/model.safetensors"
            denied_resp.__enter__.return_value = denied_resp
            denied_resp.__exit__.return_value = False

            with mock.patch.dict(os.environ, {"DIFFUSIONLAB_HOME": tmp, "HF_TOKEN": "hf_test_secret"}, clear=False), \
                 mock.patch("core.downloader.requests.get", return_value=denied_resp), \
                 mock.patch("core.downloader.subprocess.Popen") as m_popen2:
                ok2 = _download_aria2(
                    "https://huggingface.co/org/gated-repo/resolve/main/model.safetensors",
                    dest,
                    "model.safetensors",
                )
                self.assertFalse(ok2)
                m_popen2.assert_not_called()

    def test_pinggy_and_ngrok_modern_url_regexes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {"DIFFUSIONLAB_HOME": tmp}, clear=False):
                mgr = _build_tunnel_manager(7860, "auto", "")
                self.assertIsNotNone(mgr)
                assert mgr is not None
                pinggy_spec = next(t for t in mgr.tunnel_list if t["name"] == "Pinggy")
                self.assertIn("UserKnownHostsFile=/dev/null", pinggy_spec["command"])
                self.assertIn("-T -p 443", pinggy_spec["command"])
                self.assertIn("BatchMode=yes", pinggy_spec["command"])
                for sample in (
                    "https://rnxyz.run.pinggy-free.link",
                    "https://abc123.a.free.pinggy.link",
                    "https://xyz999.a.pinggy.link",
                    "https://hoxwy-103-186-58-82.free.pinggy.net",
                ):
                    self.assertIsNotNone(pinggy_spec["pattern"].search(sample), msg=sample)
                self.assertIsNone(pinggy_spec["pattern"].search("https://dashboard.pinggy.io"))

        ngrok_re = re.compile(r"https://[\w.-]+\.ngrok(?:-free)?\.(?:app|io|dev)")
        for sample in (
            "https://abcd-1234.ngrok-free.app",
            "https://abcd-1234.ngrok-free.dev",
            "https://custom-domain.ngrok.app",
        ):
            self.assertIsNotNone(ngrok_re.search(sample), msg=sample)
        self.assertIsNone(ngrok_re.search("https://dashboard.ngrok.com/get-started"))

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

    def test_setup_partial_aria2_file_not_skipped_and_reforge_old_branch(self) -> None:
        self.assertEqual(WEBUI_REGISTRY["ReForge-old"]["branch"], "main-pre-newbackend")
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "sdxl_vae.safetensors"
            f.write_bytes(b"x" * 4096)
            self.assertTrue(_is_complete_file(f))
            (Path(tmp) / "sdxl_vae.safetensors.aria2").write_bytes(b"partial")
            self.assertFalse(_is_complete_file(f))

    def test_comfy_deps_end_to_end_caching(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "requirements.txt").write_text("# already satisfied\n", encoding="utf-8")
            (root / "custom_nodes" / "dummy_node").mkdir(parents=True)
            (root / "custom_nodes" / "dummy_node" / "requirements.txt").write_text("\n", encoding="utf-8")

            check_comfyui_dependencies(root)
            hash_file = root / ".diffusionlab_deps.hash"
            self.assertTrue(hash_file.exists())
            first_hash = hash_file.read_text(encoding="utf-8").strip()

            # Second call hits cache without modifying hash
            check_comfyui_dependencies(root)
            self.assertEqual(hash_file.read_text(encoding="utf-8").strip(), first_hash)

    def test_encryption_preserves_metadata_across_rgb_conversion(self) -> None:
        import io
        from PIL import Image, PngImagePlugin

        buf = io.BytesIO()
        img = Image.new("RGB", (8, 8), color=(10, 20, 30))
        meta = PngImagePlugin.PngInfo()
        meta.add_text("parameters", "masterpiece, best quality")
        img.save(buf, format="PNG", pnginfo=meta)
        buf.seek(0)

        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "enc.png"
            PreviewEncryptor().save(buf, out_path)
            with Image.open(out_path) as enc:
                self.assertEqual(enc.info.get("Encrypt"), "pixel_shuffle_3")
                self.assertTrue(enc.info.get("parameters", "").startswith("ENC:"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
