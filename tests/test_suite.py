"""Automated verification suite for Bamboy Generative AI Web UI."""

from __future__ import annotations

import json
from pathlib import Path
import py_compile
import re
import shlex
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.downloader import CivitaiClient, classify_url, parse_download_spec
from core.drive import DRIVE_MODEL_FOLDERS, refresh_drive_links, sync_google_drive
from core.model_downloader_ui import build_sections, collect_jobs
from core.paths import resolve_paths
from core.registry import PYTHON_ENVS, SDXL_VAE_URL, WEBUI_ORDER, WEBUI_REGISTRY, resolve_webui_name
from core.tunnel import TunnelManager
from scripts.comfy_deps import parse_requirement_line
from scripts.launch import build_launch_command, parse_args as parse_launch_args
from scripts.setup import parse_args as parse_setup_args

EMOJI_PATTERN = re.compile(
    "[\U0001F300-\U0001FAFF\u2600-\u27BF\u2300-\u23FF]",
    flags=re.UNICODE,
)


class ProjectIntegrityTests(unittest.TestCase):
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

    def test_notebook_and_code_are_icon_free(self) -> None:
        checked = [
            REPO_ROOT / "notebook" / "Bamboy_Generative_AI_Colab.ipynb",
            REPO_ROOT / "README.md",
            *REPO_ROOT.glob("core/**/*.py"),
            *REPO_ROOT.glob("scripts/*.py"),
        ]
        for path in checked:
            text = path.read_text(encoding="utf-8")
            self.assertIsNone(
                EMOJI_PATTERN.search(text),
                msg=f"Found icon/emoji in {path.relative_to(REPO_ROOT)}",
            )

    def test_notebook_clean_default_no_controlnet_widget_or_old_links(self) -> None:
        nb_path = REPO_ROOT / "notebook" / "Bamboy_Generative_AI_Colab.ipynb"
        nb_text = nb_path.read_text(encoding="utf-8")
        nb = json.loads(nb_text)

        self.assertEqual(len(nb["cells"]), 5)  # 1 header + 4 code cells
        self.assertNotIn("ControlNet_Widget", nb_text)
        self.assertNotIn("Install_Upscalers", nb_text)
        self.assertNotIn("Install_Base_Assets", nb_text)
        self.assertNotIn("civitai.red/api/download", nb_text)
        self.assertNotIn("bigblu25dmix", nb_text)
        self.assertNotIn("hf_", nb_text)
        self.assertNotRegex(nb_text, r"[0-9a-f]{32}")
        self.assertIn("https://github.com/bamboysan/Bamboy-Generative-AI-WebUI.git", nb_text)
        self.assertIn("model_downloader_ui.py", nb_text)
        self.assertFalse((REPO_ROOT / "core" / "controlnet").exists())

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
                self.assertTrue(paths.download_ui.exists())

    def test_aliases_resolve_cleanly(self) -> None:
        self.assertEqual(resolve_webui_name("sdnext"), "SD.Next")
        self.assertEqual(resolve_webui_name("SD.Next"), "SD.Next")
        self.assertEqual(resolve_webui_name("forge_neo"), "Forge-Neo")
        self.assertEqual(resolve_webui_name("automatic1111"), "A1111")
        self.assertEqual(resolve_webui_name("comfy"), "ComfyUI")
        self.assertIsNone(resolve_webui_name("nonexistent"))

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

    def test_model_downloader_ui_sections_and_multi_row_jobs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            paths = resolve_paths("Forge-Neo", home=base / "home", repo=REPO_ROOT)
            drive_root = base / "MyDrive" / "BamboyAI"
            sections = build_sections(paths)
            sec_keys = [s.key for s in sections]

            for expected in ("checkpoints", "loras", "vae", "text_encoders", "controlnet", "adetailer", "upscalers", "embeddings", "extensions"):
                self.assertIn(expected, sec_keys)

            raw_rows = {
                "checkpoints": [("https://civitai.com/models/111", "")],
                "loras": [
                    ("https://civitai.com/models/222", "lora_a.safetensors"),
                    ("   ", ""),
                    ("https://civitai.com/models/333", "lora_b.safetensors"),
                ],
                "extensions": [("https://github.com/example/ext", "")],
            }

            jobs_drive = collect_jobs(sections, raw_rows, use_drive=True, drive_root=drive_root)
            self.assertEqual(len(jobs_drive), 4)
            self.assertEqual(jobs_drive[0][1], drive_root / "checkpoints")
            self.assertEqual(jobs_drive[1][1], drive_root / "loras")
            self.assertEqual(jobs_drive[2][1], drive_root / "loras")
            self.assertEqual(jobs_drive[3][1], paths.extensions)  # Extensions always local

            jobs_local = collect_jobs(sections, raw_rows, use_drive=False, drive_root=drive_root)
            self.assertEqual(jobs_local[0][1], paths.ckpt)
            self.assertEqual(jobs_local[1][1], paths.lora)

    def test_drive_folder_provisioning_and_manual_file_sync(self) -> None:
        from unittest import mock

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
                    drive_folder="BamboyAI",
                    my_drive_override=fake_mydrive,
                )
                self.assertIsNotNone(drive_root)
                assert drive_root is not None
                for folder in DRIVE_MODEL_FOLDERS:
                    self.assertTrue((drive_root / folder).is_dir(), msg=f"Missing Drive folder: {folder}")

                # Simulate user manually uploading local files into Drive folders
                (drive_root / "loras" / "manual_style.safetensors").write_bytes(b"lora")
                (drive_root / "adetailer" / "custom_face.pt").write_bytes(b"ad")
                (drive_root / "upscalers" / "custom_4x.pth").write_bytes(b"up")

                recorded_links.clear()
                linked = refresh_drive_links(paths, drive_folder="BamboyAI", my_drive_override=fake_mydrive)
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
        self.assertFalse(s_args.no_sdxl_vae)  # SDXL VAE installed by default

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
        mgr = TunnelManager(port=7860, check_local_port=False, timeout=5)
        mgr.add_tunnel(command="echo test", name="Cloudflared", pattern=r"https://[\w-]+\.trycloudflare\.com")
        matched = mgr._extract_url(
            "2026-12-26 INF |  https://demo-bamboy-123.trycloudflare.com  |",
            mgr.tunnel_list[0],
        )
        self.assertTrue(matched)
        self.assertEqual(mgr.urls[0][0], "https://demo-bamboy-123.trycloudflare.com")
        self.assertEqual(mgr.urls[0][2], "Cloudflared")


if __name__ == "__main__":
    unittest.main(verbosity=2)
