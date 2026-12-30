"""Python runtime isolation, streaming progress, ready-marker verification, and ComfyUI deps tests."""

from __future__ import annotations

import contextlib
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.env import (
    ENV_READY_MARKER,
    _install_native_venv,
    _stream_extract_lz4_tar,
    _verify_python_env,
    build_webui_subprocess_env,
    env_has_xformers,
    install_python_env,
    install_tunnel_binaries,
    is_native_python_env,
    patch_installed_extensions,
    resolve_pytorch_index_url,
)
from core.logger import (
    format_transfer_progress,
    print_summary,
    print_tunnel_reconnect,
    print_tunnel_urls,
)
from core.paths import save_state
from core.registry import PYTHON_ENVS, WEBUI_REGISTRY
from core.utils import run_doctor
from scripts.comfy_deps import check_comfyui_dependencies, compute_deps_fingerprint, parse_requirement_line
from scripts.launch import LEGACY_TORCH_LOAD_UIS, build_launch_command
from scripts.setup import _is_complete_file


class EnvAndDepsTests(unittest.TestCase):
    def test_env_isolation_and_legacy_torch_flags(self) -> None:
        sep = os.pathsep
        polluted_root = str(PYTHON_ENVS["py313_fn"]["path"])
        fake_env = {
            "PATH": f"{polluted_root}/bin{sep}/usr/bin",
            "PYTHONPATH": f"{polluted_root}/lib/python3.13/site-packages{sep}/custom/lib",
            "MPLBACKEND": "module://matplotlib_inline.backend_inline",
        }
        cleaned = build_webui_subprocess_env("ComfyUI", base_env=fake_env)
        self.assertNotIn("python3.13", cleaned.get("PYTHONPATH", ""))
        self.assertIn("/custom/lib", cleaned.get("PYTHONPATH", ""))
        self.assertEqual(cleaned.get("MPLBACKEND"), "agg")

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

    def test_python_env_ready_marker_recovery_and_cuda_verification(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_dir = Path(tmp) / "FAKE_ENV"
            bin_sub = "Scripts" if os.name == "nt" else "bin"
            py_name = "python.exe" if os.name == "nt" else "python3"
            (env_dir / bin_sub).mkdir(parents=True, exist_ok=True)
            stale_marker = env_dir / "partial_leftover.txt"
            stale_marker.write_text("interrupted", encoding="utf-8")
            (env_dir / bin_sub / py_name).write_bytes(b"broken")

            fake_spec = {
                "version": "3.10",
                "path": env_dir,
                "torch_packages": ("torch", "torchvision", "torchaudio"),
                "archives": [],
            }

            def _fake_native_install(target_dir: Path, target_version: str | None = None) -> bool:
                self.assertEqual(target_version, "3.10")
                self.assertFalse((target_dir / "partial_leftover.txt").exists(), "Incomplete runtime was not cleaned")
                target_dir.mkdir(parents=True, exist_ok=True)
                (target_dir / ENV_READY_MARKER).write_text('{"mode": "native", "has_xformers": false}', encoding="utf-8")
                return True

            with mock.patch.dict(PYTHON_ENVS, {"py310": fake_spec}), \
                 mock.patch("core.env.ensure_system_packages"), \
                 mock.patch("core.env.activate_python_env"), \
                 mock.patch("core.env._cleanup_unused_python_envs"), \
                 mock.patch("core.env._install_uv_managed_env", return_value=(False, {})) as m_uv_fail, \
                 mock.patch("core.env._install_native_venv", side_effect=_fake_native_install) as m_native:
                ok = install_python_env("Fooocus", native_fallback=False)
                self.assertTrue(ok)
                m_uv_fail.assert_called_once()
                m_native.assert_called_once_with(env_dir, target_version="3.10")
                self.assertTrue((env_dir / ENV_READY_MARKER).exists())

            # Default official uv managed runtime path skips archive streaming and native fallback
            uv_env_dir = Path(tmp) / "UV_ENV"
            uv_spec = {
                "version": "3.13",
                "path": uv_env_dir,
                "torch_packages": ("torch", "torchvision", "torchaudio"),
                "archives": [],
            }

            def _fake_uv_ok(_ui: str, target_dir: Path, **_kwargs) -> tuple[bool, dict[str, object]]:
                target_dir.mkdir(parents=True, exist_ok=True)
                (target_dir / ENV_READY_MARKER).write_text(
                    '{"mode": "uv", "python": "3.13.12", "torch": "2.14.1+cu130", "cuda": true, "has_xformers": true}',
                    encoding="utf-8",
                )
                return True, {"python": "3.13.12", "torch": "2.14.1+cu130", "cuda": True, "has_xformers": True}

            with mock.patch.dict(PYTHON_ENVS, {"py313_fn": uv_spec}), \
                 mock.patch("core.env.ensure_system_packages"), \
                 mock.patch("core.env.activate_python_env"), \
                 mock.patch("core.env._cleanup_unused_python_envs"), \
                 mock.patch("core.env._install_uv_managed_env", side_effect=_fake_uv_ok) as m_uv_ok, \
                 mock.patch("core.env._install_native_venv") as m_native_unused:
                self.assertTrue(install_python_env("Forge-Neo", native_fallback=False))
                m_uv_ok.assert_called_once()
                m_native_unused.assert_not_called()
                self.assertTrue(env_has_xformers("Forge-Neo"))

            # Official PyTorch CUDA index resolver maps driver versions cleanly
            self.assertEqual(resolve_pytorch_index_url((13, 0)), ("cu130", "https://download.pytorch.org/whl/cu130"))
            self.assertEqual(resolve_pytorch_index_url((12, 8)), ("cu128", "https://download.pytorch.org/whl/cu128"))
            self.assertEqual(resolve_pytorch_index_url((12, 6)), ("cu126", "https://download.pytorch.org/whl/cu126"))
            self.assertEqual(resolve_pytorch_index_url((12, 4)), ("cu124", "https://download.pytorch.org/whl/cu124"))
            with mock.patch.dict(os.environ, {"DIFFUSIONLAB_TORCH_INDEX_URL": "https://mirror.example/cu134"}, clear=False):
                self.assertEqual(resolve_pytorch_index_url((12, 4)), ("cu134", "https://mirror.example/cu134"))

            # Broken uv runtime missing xFormers/mslk is automatically replaced by prebuilt runtime on re-setup
            stale_uv_dir = Path(tmp) / "STALE_UV_NEO"
            (stale_uv_dir / bin_sub).mkdir(parents=True, exist_ok=True)
            (stale_uv_dir / bin_sub / py_name).write_bytes(b"py")
            (stale_uv_dir / ENV_READY_MARKER).write_text(
                '{"mode": "uv", "python": "3.13.18", "torch": "2.16.0+cu132", "cuda": true, "has_xformers": true}',
                encoding="utf-8",
            )
            stale_spec = {
                "version": "3.13.12",
                "path": stale_uv_dir,
                "archives": ["https://example.com/fn-1.tar.lz4"],
            }

            def _fake_stream_replace(_url: str, _dest: Path) -> bool:
                (stale_uv_dir / bin_sub).mkdir(parents=True, exist_ok=True)
                (stale_uv_dir / bin_sub / py_name).write_bytes(b"py")
                return True

            probe_results = [
                (True, "ok", {"python": "3.13.18", "torch": "2.16.0+cu132", "cuda": True, "has_xformers": False}),
                (True, "ok", {"python": "3.13.12", "torch": "2.12.1+cu130", "cuda": True, "has_xformers": True}),
            ]
            with mock.patch.dict(PYTHON_ENVS, {"py313_fn": stale_spec}), \
                 mock.patch("core.env.ensure_system_packages"), \
                 mock.patch("core.env.activate_python_env"), \
                 mock.patch("core.env._cleanup_unused_python_envs"), \
                 mock.patch("core.env._stream_extract_lz4_tar", side_effect=_fake_stream_replace) as m_reinstall, \
                 mock.patch("core.env._verify_python_env", side_effect=probe_results):
                self.assertTrue(install_python_env("Forge-Neo", native_fallback=False))
                m_reinstall.assert_called_once()
                self.assertTrue(env_has_xformers("Forge-Neo"))

            # Optional custom mirror streaming path still works when archives are configured
            stream_env_dir = Path(tmp) / "STREAM_ENV"
            stream_spec = {
                "version": "3.10",
                "path": stream_env_dir,
                "archives": ["https://example.com/env-1.tar.lz4", "https://example.com/env-2.tar.lz4"],
            }

            def _fake_stream(_url: str, _dest: Path) -> bool:
                stream_env_dir.mkdir(parents=True, exist_ok=True)
                return True

            with mock.patch.dict(PYTHON_ENVS, {"py310": stream_spec}), \
                 mock.patch("core.env.ensure_system_packages"), \
                 mock.patch("core.env.activate_python_env"), \
                 mock.patch("core.env._cleanup_unused_python_envs"), \
                 mock.patch("core.env._stream_extract_lz4_tar", side_effect=_fake_stream) as m_stream, \
                 mock.patch("core.env.download_url") as m_dl_unused, \
                 mock.patch("core.env._verify_python_env", return_value=(True, "ok", {"python": "3.10.20", "torch": "2.12.1", "cuda": True})):
                self.assertTrue(install_python_env("Fooocus", native_fallback=False))
                self.assertEqual(m_stream.call_count, 2)
                m_dl_unused.assert_not_called()
                self.assertTrue((stream_env_dir / ENV_READY_MARKER).is_file())

            real_dir = Path(tmp) / "REAL_PROBE"
            (real_dir / bin_sub).mkdir(parents=True, exist_ok=True)
            with mock.patch("core.env._env_python_bin", return_value=Path(sys.executable)):
                ok_basic, reason_basic, info_basic = _verify_python_env(
                    real_dir,
                    require_torch=False,
                    require_cuda_if_gpu=False,
                )
                self.assertTrue(ok_basic, msg=reason_basic)
                self.assertTrue(str(info_basic.get("python", "")).startswith("3."))

            # Verify CUDA kernel-error reporting and is_native_python_env detection
            fake_proc = mock.MagicMock()
            fake_proc.returncode = 0
            fake_proc.stdout = '{"python":"3.13.12","torch":"2.12.1+cu130","cuda":false,"cuda_error":"no kernel image"}\n'
            fake_proc.stderr = ""
            with mock.patch("core.env._env_python_bin", return_value=Path(sys.executable)), \
                 mock.patch("core.env.subprocess.run", return_value=fake_proc), \
                 mock.patch("core.env._has_host_nvidia_gpu", return_value=True):
                ok_cuda, reason_cuda, _ = _verify_python_env(
                    real_dir,
                    require_torch=True,
                    require_cuda_if_gpu=True,
                )
                self.assertFalse(ok_cuda)
                self.assertIn("no kernel image", reason_cuda)

            with mock.patch.dict(PYTHON_ENVS, {"py313_fn": {"version": "3.13.12", "path": env_dir, "archives": []}}):
                self.assertTrue(is_native_python_env("Forge-Neo"))
                (env_dir / ENV_READY_MARKER).write_text('{"mode": "prebuilt"}', encoding="utf-8")
                self.assertFalse(is_native_python_env("Forge-Neo"))

    def test_native_venv_warns_on_version_mismatch_and_tunnel_binary_rejects_truncated(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            venv_dir = base / "native_env"

            def _fake_create_venv(_cmd: str) -> int:
                venv_dir.mkdir(parents=True, exist_ok=True)
                return 0

            with mock.patch("core.env._run_quiet", side_effect=_fake_create_venv), \
                 mock.patch("core.env._verify_python_env", return_value=(True, "ok", {"python": "3.12.7", "torch": None, "cuda": False})), \
                 mock.patch("core.env.log_warn") as m_warn:
                ok = _install_native_venv(venv_dir, target_version="3.10.20")
                self.assertTrue(ok)
                warned_texts = " ".join(str(c.args[0]) for c in m_warn.call_args_list)
                self.assertIn("3.12", warned_texts)
                self.assertIn("3.10", warned_texts)

            # Truncated 10-byte tunnel binary must be rejected and not cached behind a marker
            bin_dir = base / "bin"
            bin_dir.mkdir()
            (bin_dir / "cl").write_bytes(b"tiny")
            (bin_dir / ".cloudflared-latest").touch()

            def _fake_bad_curl(cmd: str) -> int:
                if "cloudflared" in cmd:
                    (bin_dir / "cl").write_bytes(b"still-tiny")
                return 0

            old_path = os.environ.get("PATH", "")
            try:
                with mock.patch("core.env._run_quiet", side_effect=_fake_bad_curl):
                    install_tunnel_binaries(REPO_ROOT, bin_dir=bin_dir)
                    self.assertFalse((bin_dir / ".cloudflared-latest").exists())
                    self.assertFalse((bin_dir / "cl").exists())
            finally:
                os.environ["PATH"] = old_path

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

    def test_comfy_deps_preserves_git_fragments_pep508_direct_urls_and_wheels(self) -> None:
        r1 = parse_requirement_line("git+https://github.com/a/repo.git#subdirectory=python&egg=real_pkg")
        self.assertEqual(r1["kind"], "git")
        self.assertEqual(r1["raw"], "git+https://github.com/a/repo.git#subdirectory=python&egg=real_pkg")
        self.assertEqual(r1["name"], "real_pkg")

        r2 = parse_requirement_line("git+https://github.com/a/repo.git#egg=my_pkg  # inline comment")
        self.assertEqual(r2["kind"], "git")
        self.assertEqual(r2["raw"], "git+https://github.com/a/repo.git#egg=my_pkg")
        self.assertEqual(r2["name"], "my_pkg")

        r3 = parse_requirement_line("pep508-pkg @ git+https://github.com/a/other-repo.git@main#egg=ignored")
        self.assertEqual(r3["kind"], "git")
        self.assertEqual(r3["name"], "pep508-pkg")

        r4 = parse_requirement_line(
            "https://github.com/org/repo/releases/download/v1.0/nvdiffrast-0.3.3-cp312-cp312-linux_x86_64.whl"
        )
        self.assertEqual(r4["kind"], "git")
        self.assertEqual(r4["name"], "nvdiffrast")

        r5 = parse_requirement_line(
            "skip_me @ git+https://github.com/a/skip.git ; sys_platform == 'nonexistent_platform'"
        )
        self.assertEqual(r5["kind"], "skip")

    def test_comfy_deps_fingerprint_detects_changes_and_caches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "requirements.txt").write_text("# already satisfied\n", encoding="utf-8")
            (root / "custom_nodes" / "nodeA").mkdir(parents=True, exist_ok=True)
            (root / "custom_nodes" / "nodeA" / "requirements.txt").write_text("\n", encoding="utf-8")

            fp1 = compute_deps_fingerprint(root)
            self.assertEqual(fp1, compute_deps_fingerprint(root))

            check_comfyui_dependencies(root)
            hash_file = root / ".diffusionlab_deps.hash"
            self.assertTrue(hash_file.exists())
            first_hash = hash_file.read_text(encoding="utf-8").strip()

            check_comfyui_dependencies(root)
            self.assertEqual(hash_file.read_text(encoding="utf-8").strip(), first_hash)

            (root / "custom_nodes" / "nodeB").mkdir(parents=True, exist_ok=True)
            self.assertNotEqual(fp1, compute_deps_fingerprint(root))

    def test_setup_partial_aria2_file_not_skipped_and_reforge_old_branch(self) -> None:
        self.assertEqual(WEBUI_REGISTRY["ReForge-old"]["branch"], "main-pre-newbackend")
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "sdxl_vae.safetensors"
            f.write_bytes(b"x" * 4096)
            self.assertTrue(_is_complete_file(f))
            (Path(tmp) / "sdxl_vae.safetensors.aria2").write_bytes(b"partial")
            self.assertFalse(_is_complete_file(f))

    def test_transfer_progress_colored_text_and_extension_patches(self) -> None:
        line_known = format_transfer_progress(
            "FN-Torch2121-cu130-1.tar.lz4",
            done_bytes=500 * 1024 * 1024,
            total_bytes=1000 * 1024 * 1024,
            elapsed=10.0,
        )
        self.assertIn("50%", line_known)
        self.assertIn("50.0 MB/s", line_known)
        self.assertIn("ETA 0m10s", line_known)

        line_unknown = format_transfer_progress(
            "archive.tar.lz4",
            done_bytes=200 * 1024 * 1024,
            total_bytes=None,
            elapsed=4.0,
        )
        self.assertIn("200 MB", line_unknown)
        self.assertIn("50.0 MB/s", line_unknown)

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            print_summary("DiffusionLab Ready", [("WebUI", "Forge-Neo (neo)")])
            print_tunnel_urls([("Cloudflared", "https://demo.trycloudflare.com", "Primary - long session")])
            print_tunnel_reconnect("Pinggy", "https://new.free.pinggy.net", note="Reconnected")
        out = buf.getvalue()
        self.assertIn("DiffusionLab Ready", out)
        self.assertIn("Forge-Neo (neo)", out)
        self.assertIn("https://demo.trycloudflare.com", out)
        self.assertIn("https://new.free.pinggy.net", out)
        self.assertNotIn("<div", out)
        self.assertNotIn("<table", out)

        with tempfile.TemporaryDirectory() as tmp:
            ext_dir = Path(tmp) / "extensions"
            civ_lib = ext_dir / "sd_civitai_extension" / "civitai" / "lib.py"
            civ_lib.parent.mkdir(parents=True, exist_ok=True)
            civ_lib.write_text(
                "try: fullname = path.relative_to(folder_path)\n"
                "except ValueError: fullname = path.name\n"
                "return str(fullname.with_suffix(''))\n",
                encoding="utf-8",
            )
            sm_inst = ext_dir / "sd-webui-supermerger-forgeneo-anima" / "install.py"
            sm_inst.parent.mkdir(parents=True, exist_ok=True)
            sm_inst.write_text('requirements = [\n"diffusers==0.31.0",\n"scikit-learn"\n]\n', encoding="utf-8")
            ad_neo = ext_dir / "ADetailer-Neo" / "scripts" / "adetailer.py"
            ad_neo.parent.mkdir(parents=True, exist_ok=True)
            ad_neo.write_text(
                'num_models = opts.data.get("ad_max_models", 2)\n'
                'shared.opts.add_option(\n'
                '    "ad_max_models",\n'
                '    shared.OptionInfo(\n'
                '        default=4,\n'
                '        label="Max Tabs",\n'
                '    ),\n'
                ')\n',
                encoding="utf-8",
            )

            self.assertEqual(patch_installed_extensions(ext_dir), 3)
            self.assertIn("except ValueError: fullname = Path(path.name)", civ_lib.read_text(encoding="utf-8"))
            self.assertIn('"diffusers>=0.31.0"', sm_inst.read_text(encoding="utf-8"))
            ad_patched = ad_neo.read_text(encoding="utf-8")
            self.assertIn('opts.data.get("ad_max_models", 8)', ad_patched)
            self.assertIn("default=8,", ad_patched)
            # Idempotent on second run
            self.assertEqual(patch_installed_extensions(ext_dir), 0)

    def test_stream_extract_missing_tool_fallback_and_doctor_masks_credentials(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            with mock.patch("core.env.shutil.which", return_value=None):
                self.assertFalse(_stream_extract_lz4_tar("https://example.com/archive.tar.lz4", base))

            civitai_secret = "SECRET_CIVITAI_KEY_VALUE_1234567890"
            hf_secret = "SECRET_HF_TOKEN_VALUE_1234567890"
            with mock.patch.dict(
                os.environ,
                {
                    "DIFFUSIONLAB_HOME": str(base),
                    "CIVITAI_API_KEY": civitai_secret,
                    "HF_TOKEN": hf_secret,
                },
                clear=False,
            ):
                save_state({"ui": "ComfyUI", "gdrive": False})
                (base / "ComfyUI").mkdir(parents=True, exist_ok=True)
                captured = io.StringIO()
                with contextlib.redirect_stdout(captured):
                    report = run_doctor()
                printed = captured.getvalue()
                self.assertEqual(report["ui"], "ComfyUI")
                self.assertEqual(report["webui_installed"], True)
                self.assertEqual(report["has_civitai_key"], True)
                self.assertEqual(report["has_hf_token"], True)
                self.assertGreater(int(report["free_disk_bytes"]), 0)  # type: ignore[arg-type]
                self.assertIn("DiffusionLab Doctor", printed)
                self.assertNotIn(civitai_secret, printed)
                self.assertNotIn(hf_secret, printed)
