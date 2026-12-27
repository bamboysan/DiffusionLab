"""Downloader, Civitai client, SHA-256 verification, retry backoff, and batch preset tests."""

from __future__ import annotations

import hashlib
import io
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.downloader import (
    DEFAULT_USER_AGENT,
    CivitaiClient,
    _download_aria2,
    _download_curl,
    _extract_cd_filename,
    _normalize_git_tokens,
    classify_url,
    clone_repo,
    compute_file_sha256,
    download_url,
    has_sufficient_disk_space,
    parse_download_spec,
    verify_file_sha256,
)
from core.paths import resolve_paths
from core.utils import _walk_files
from scripts.download_models import (
    _normalize_preset_mode,
    execute_batch,
    get_preset_file,
    load_preset,
    parse_url_entries,
)


class DownloaderTests(unittest.TestCase):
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

            mtime_before = preset_path.stat().st_mtime
            local_from_preset = {"save_to": "Local (Session)", "preset_mode": "Download from Saved Preset"}
            with mock.patch("scripts.download_models.download_url", return_value=True) as m_dl2, \
                 mock.patch("scripts.download_models.clone_repo", return_value=True) as m_cl2:
                ok2, fail2 = execute_batch(local_from_preset, paths=paths, drive_root=drive_root)
                self.assertEqual((ok2, fail2), (4, 0))
                self.assertEqual(m_dl2.call_count, 3)
                self.assertEqual(m_cl2.call_count, 1)
                self.assertEqual(preset_path.stat().st_mtime, mtime_before)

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

    def test_civitai_client_prefers_primary_matches_query_and_preserves_domain(self) -> None:
        self.assertIn("DiffusionLab;", DEFAULT_USER_AGENT)
        self.assertIn("https://github.com/bamboysan/DiffusionLab", DEFAULT_USER_AGENT)
        self.assertNotIn("Automatic1111", CivitaiClient.headers(include_auth=False)["User-Agent"])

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
        assert c1.download_url is not None
        self.assertTrue(c1.download_url.startswith("https://civitai.red/"))

        c2 = CivitaiClient(
            sample,
            version_id="200",
            domain="civitai.com",
            url="https://civitai.com/api/download/models/200?fp=fp16&type=Model",
        )
        self.assertEqual(c2.filename, "model_fp16.safetensors")

        raw_img = io.BytesIO()
        src_img = Image.new("RGB", (800, 400), color=(40, 80, 120))
        try:
            src_img.save(raw_img, format="PNG")
        finally:
            src_img.close()
        resized_buf = CivitaiClient._resize_preview(raw_img.getvalue(), max_dim=256)
        with Image.open(resized_buf) as out_img:
            self.assertEqual(out_img.size, (256, 128))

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

    def test_huggingface_preflight_strips_auth_on_xet_redirect_and_catches_403(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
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

    def test_sha256_verification_and_transient_retry_with_curl_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            payload = b"verified-model-weights" * 128
            good_hash = hashlib.sha256(payload).hexdigest()
            wrong_hash = "0" * 64

            sample_file = dest / "verified.safetensors"
            sample_file.write_bytes(payload)
            self.assertEqual(compute_file_sha256(sample_file), good_hash)
            self.assertTrue(verify_file_sha256(sample_file, good_hash))
            self.assertFalse(verify_file_sha256(sample_file, wrong_hash))

            # Transient aria2 failure on attempt 1 followed by success on attempt 2
            fail_proc = mock.MagicMock()
            fail_proc.stderr = iter(["errorCode=2 network timeout\n"])
            fail_proc.wait.return_value = 2
            fail_proc.returncode = 2

            ok_proc = mock.MagicMock()
            ok_proc.stderr = iter([])
            ok_proc.wait.return_value = 0
            ok_proc.returncode = 0

            with mock.patch("core.downloader.shutil.which", return_value="/usr/bin/aria2c"), \
                 mock.patch("core.downloader.time.sleep") as m_sleep, \
                 mock.patch("core.downloader.subprocess.Popen", side_effect=[fail_proc, ok_proc]) as m_popen:
                ok = _download_aria2("https://github.com/org/repo/releases/download/v1/asset.pth", dest, "asset.pth")
                self.assertTrue(ok)
                self.assertEqual(m_popen.call_count, 2)
                m_sleep.assert_called_once()

            # curl resume (-C -) when partial file <1 KB exists + retry on transient failure
            partial = dest / "partial.bin"
            partial.write_bytes(b"half")
            curl_fail = mock.MagicMock()
            curl_fail.communicate.return_value = ("", "curl: (18) transfer closed")
            curl_fail.returncode = 18

            curl_ok = mock.MagicMock()
            curl_ok.communicate.return_value = ("", "")
            curl_ok.returncode = 0

            with mock.patch("core.downloader.time.sleep"), \
                 mock.patch("core.downloader.subprocess.Popen", side_effect=[curl_fail, curl_ok]) as m_curl_popen:
                ok_curl = _download_curl("https://example.com/partial.bin", dest, "partial.bin")
                self.assertTrue(ok_curl)
                self.assertEqual(m_curl_popen.call_count, 2)
                first_cmd = m_curl_popen.call_args_list[0][0][0]
                self.assertIn("-C", first_cmd)

    def test_parallel_clone_repo_and_pre_download_disk_space_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            manifest = base / "extensions.txt"
            manifest.write_text(
                "https://github.com/org/ext-one\n"
                "https://github.com/org/ext-two\n"
                "https://github.com/org/ext-three\n"
                "https://github.com/org/ext-four\n"
                "https://github.com/org/ext-one\n",  # duplicate folder must be deduplicated
                encoding="utf-8",
            )

            seen_threads: set[int] = set()
            seen_envs: list[str] = []
            lock = threading.Lock()

            def _fake_git_run(cmd, **kwargs):
                with lock:
                    seen_threads.add(threading.get_ident())
                    seen_envs.append(kwargs.get("env", {}).get("GIT_TERMINAL_PROMPT", ""))
                time.sleep(0.06)
                res = mock.MagicMock()
                res.returncode = 0
                res.stdout = ""
                return res

            with mock.patch("core.downloader.subprocess.run", side_effect=_fake_git_run) as m_run:
                self.assertTrue(clone_repo(manifest, cwd=base / "exts", max_workers=4))
                self.assertEqual(m_run.call_count, 4)
                self.assertGreaterEqual(len(seen_threads), 2)
                self.assertTrue(all(v == "0" for v in seen_envs))

            # Disk space guard blocks download before spawning aria2c when Content-Length exceeds free bytes
            fake_usage = mock.MagicMock(total=10_000_000_000, used=9_950_000_000, free=50_000_000)
            with mock.patch("core.downloader.shutil.disk_usage", return_value=fake_usage):
                self.assertFalse(has_sufficient_disk_space(base, required_bytes=200_000_000))
                self.assertTrue(has_sufficient_disk_space(base, required_bytes=1_000_000, reserve_bytes=1_000_000))

            big_resp = mock.MagicMock()
            big_resp.status_code = 200
            big_resp.url = "https://us.aws.cdn.hf.co/xet-bridge-us/giant-model"
            big_resp.headers = {"Content-Length": str(5 * 1024 * 1024 * 1024)}
            big_resp.__enter__.return_value = big_resp
            big_resp.__exit__.return_value = False

            with mock.patch("core.downloader.requests.get", return_value=big_resp), \
                 mock.patch("core.downloader.shutil.disk_usage", return_value=fake_usage), \
                 mock.patch("core.downloader.subprocess.Popen") as m_aria_popen:
                self.assertFalse(
                    _download_aria2(
                        "https://huggingface.co/org/repo/resolve/main/giant.safetensors",
                        base,
                        "giant.safetensors",
                    )
                )
                m_aria_popen.assert_not_called()
