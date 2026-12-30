"""Project integrity, AST quality, registry, secrets, and notebook structure tests."""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import py_compile
import re
import sys
import tempfile
import types
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core import PROJECT_NAME, REPO_SLUG
from core.logger import get_logger, log_info
from core.paths import get_colab_secret, get_tokens, load_state, resolve_paths
from core.registry import PYTHON_ENVS, SDXL_VAE_URL, WEBUI_ORDER, WEBUI_REGISTRY, resolve_webui_name

EMOJI_PATTERN = re.compile(
    "[\U0001F300-\U0001FAFF\u2600-\u27BF\u2300-\u23FF]",
    flags=re.UNICODE,
)


class ProjectIntegrityTests(unittest.TestCase):
    def test_project_branding_is_diffusionlab(self) -> None:
        self.assertEqual(PROJECT_NAME, "DiffusionLab")
        self.assertEqual(REPO_SLUG, "bamboysan/DiffusionLab")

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
        self.assertGreaterEqual(len(py_files), 17)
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
            REPO_ROOT / "CONTRIBUTING.md",
            *REPO_ROOT.glob("core/**/*.py"),
            *REPO_ROOT.glob("scripts/*.py"),
            *REPO_ROOT.glob(".github/ISSUE_TEMPLATE/*.yml"),
        ]
        for path in checked:
            text = path.read_text(encoding="utf-8")
            self.assertIsNone(
                EMOJI_PATTERN.search(text),
                msg=f"Found emoji in {path.relative_to(REPO_ROOT)}",
            )

    def test_colab_only_and_no_version_exposure(self) -> None:
        import core

        self.assertFalse(hasattr(core, "__version__"))
        self.assertFalse((REPO_ROOT / "core" / "encryption.py").exists())
        for path in (
            REPO_ROOT / "README.md",
            REPO_ROOT / "CONTRIBUTING.md",
            REPO_ROOT / "pyproject.toml",
            REPO_ROOT / "notebook" / "DiffusionLab_Colab.ipynb",
            *REPO_ROOT.glob("core/**/*.py"),
            *REPO_ROOT.glob("scripts/*.py"),
        ):
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("kaggle", text.lower(), msg=f"Unexpected Kaggle reference in {path.relative_to(REPO_ROOT)}")

        readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("## Troubleshooting & FAQ", readme_text)
        self.assertIn("## Credits & Acknowledgments", readme_text)
        self.assertIn("gutris1/segsmaker", readme_text)
        self.assertIn("CONTRIBUTING.md", readme_text)
        self.assertNotIn("github/stars/", readme_text)
        self.assertTrue((REPO_ROOT / ".github" / "ISSUE_TEMPLATE" / "bug_report.yml").is_file())

        # Zero third-party gutris1/webui runtime or upscaler URL dependencies
        for py in (*REPO_ROOT.glob("core/**/*.py"), *REPO_ROOT.glob("scripts/*.py")):
            self.assertNotIn(
                "huggingface.co/gutris1/webui",
                py.read_text(encoding="utf-8"),
                msg=f"Found gutris1/webui dependency in {py.relative_to(REPO_ROOT)}",
            )

        # Verify DAT2 upscaler is included and non-extension DWPose is removed
        from core.registry import BASE_UPSCALERS

        upscaler_names = {name for name, _ in BASE_UPSCALERS}
        self.assertIn("4xNomos2_hq_dat2.safetensors", upscaler_names)
        self.assertIn("4x-UltraSharpV2.pth", upscaler_names)
        for ext_file in REPO_ROOT.glob("config/*/extensions.txt"):
            self.assertNotIn("IDEA-Research/DWPose", ext_file.read_text(encoding="utf-8"))

    def test_notebook_header_logos_and_native_forms(self) -> None:
        nb_path = REPO_ROOT / "notebook" / "DiffusionLab_Colab.ipynb"
        nb_text = nb_path.read_text(encoding="utf-8")
        nb = json.loads(nb_text)

        self.assertEqual(len(nb["cells"]), 5)
        header = "".join(nb["cells"][0]["source"])
        self.assertIn("https://github.com/bamboysan/DiffusionLab", header)
        self.assertIn("https://civitai.com/user/account", header)
        self.assertIn("https://huggingface.co/settings/tokens", header)
        self.assertIn("logo=github", header)
        self.assertIn("logo=huggingface", header)
        self.assertIn("logo=data:image/svg+xml;base64,", header)
        self.assertIn("style=flat-square", header)
        self.assertNotIn("for-the-badge", header)
        self.assertNotIn("Before you start", header)
        self.assertIn('<div align="center">', header)
        self.assertIn("assets/header.svg", header)
        self.assertNotIn('style="', header)
        self.assertTrue((REPO_ROOT / "assets" / "header.svg").is_file())

        models_cell = "".join(nb["cells"][2]["source"])
        self.assertIn('Save_To = "Local (Session)" # @param ["Local (Session)", "Google Drive"]', models_cell)
        self.assertNotIn("# @markdown ---", nb_text)
        self.assertNotIn("URL1, URL2", nb_text)
        self.assertEqual(models_cell.count('placeholder:"Civitai / HF / direct URL (comma-separated)"'), 9)
        self.assertIn('placeholder:"GitHub repo URL (comma-separated)"', models_cell)

        self.assertNotIn("model_downloader_ui", nb_text)
        self.assertNotIn("ControlNet_Widget", nb_text)
        self.assertNotIn("Skip_ComfyUI_Deps", nb_text)
        self.assertNotIn("hf_", nb_text)
        self.assertNotRegex(nb_text, r"[0-9a-f]{32}")
        self.assertIn("https://github.com/bamboysan/DiffusionLab.git", nb_text)
        self.assertIn("download_models.py", "".join(nb["cells"][2]["source"]))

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

    def test_notebook_cells_evict_cached_project_modules_before_run(self) -> None:
        nb_path = REPO_ROOT / "notebook" / "DiffusionLab_Colab.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertEqual(len(code_cells), 4)
        for idx, cell in enumerate(code_cells, start=1):
            src = "".join(cell["source"])
            self.assertIn("importlib.invalidate_caches()", src, msg=f"Missing invalidate_caches in cell {idx}")
            self.assertIn("sys.modules.pop(", src, msg=f"Missing sys.modules eviction in cell {idx}")

        sys.modules["core._stale_test_mod"] = types.ModuleType("core._stale_test_mod")
        sys.modules["scripts._stale_test_mod"] = types.ModuleType("scripts._stale_test_mod")
        for mod_name in [
            m for m in list(sys.modules)
            if m in ("core", "scripts") or m.startswith(("core.", "scripts."))
        ]:
            if mod_name.endswith("._stale_test_mod"):
                sys.modules.pop(mod_name, None)
        self.assertNotIn("core._stale_test_mod", sys.modules)
        self.assertNotIn("scripts._stale_test_mod", sys.modules)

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
        fake_userdata.get = lambda k: {  # type: ignore[attr-defined]
            "CIVITAI_API_KEY": "c" * 32,
            "HF_TOKEN": "hf_secret_token_example",
        }.get(k)
        fake_colab = types.ModuleType("google.colab")
        fake_colab.userdata = fake_userdata  # type: ignore[attr-defined]
        fake_google = types.ModuleType("google")
        fake_google.colab = fake_colab  # type: ignore[attr-defined]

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

    def test_load_state_is_read_only_and_creates_no_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {"DIFFUSIONLAB_HOME": tmp}, clear=False):
                self.assertEqual(load_state(), {})
                self.assertFalse((Path(tmp) / ".diffusionlab-state").exists())

    def test_ast_zero_unused_imports_bare_excepts_or_lambdas(self) -> None:
        for py in sorted(REPO_ROOT.rglob("*.py")):
            if ".git" in py.parts or "__pycache__" in py.parts:
                continue
            tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
            for node in ast.walk(tree):
                self.assertFalse(
                    isinstance(node, ast.ExceptHandler) and node.type is None,
                    msg=f"Bare except in {py.relative_to(REPO_ROOT)}:{getattr(node, 'lineno', '?')}",
                )
                if py.parent.name != "tests" and isinstance(node, ast.Assign):
                    self.assertFalse(
                        isinstance(node.value, ast.Lambda),
                        msg=f"Assigned lambda (E731) in {py.relative_to(REPO_ROOT)}:{getattr(node, 'lineno', '?')}",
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

    def test_centralized_logger_and_comfy_custom_nodes_manifest(self) -> None:
        logger = get_logger("diffusionlab.test")
        self.assertEqual(len(logger.handlers), 1)
        self.assertIs(get_logger("diffusionlab.test"), logger)
        self.assertTrue(callable(log_info))

        custom_nodes = (REPO_ROOT / "config" / "comfyui" / "custom_nodes.txt").read_text(encoding="utf-8")
        self.assertNotIn("comfy-aimdo", custom_nodes)

        pyproject = REPO_ROOT / "pyproject.toml"
        self.assertTrue(pyproject.is_file())
        ci_text = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        for py_ver in ("3.10", "3.11", "3.12", "3.13"):
            self.assertIn(py_ver, ci_text)
