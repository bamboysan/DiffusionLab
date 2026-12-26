"""High-speed model, asset, and repository downloader with IPython magics."""

from __future__ import annotations

from datetime import datetime
import io
import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

import requests

from core.paths import get_tokens, is_kaggle

RESET = "\033[0m"
RED = "\033[31m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
CYAN = "\033[36m"
DIM = "\033[2m"

MODEL_EXTENSIONS = {".safetensors", ".ckpt", ".pt", ".pth", ".bin", ".gguf"}


def log_info(msg: str) -> None:
    print(f"[INFO] {msg}")


def log_ok(msg: str) -> None:
    print(f"{GREEN}[OK]{RESET} {msg}")


def log_warn(msg: str) -> None:
    print(f"{YELLOW}[WARN]{RESET} {msg}")


def log_error(msg: str) -> None:
    print(f"{RED}[ERROR]{RESET} {msg}")


CLEAR_LINE = "\r\033[K"


class CivitaiClient:
    """Civitai metadata, URL resolver, and preview fetcher (civitai.com & civitai.red)."""

    DOMAINS = ("civitai.com", "civitai.red")

    BASE_MODEL_MAP = {
        "SD 1": "SD1",
        "SD 1.5": "SD1",
        "SD 2": "SD2",
        "SD 3": "SD3",
        "SDXL": "SDXL",
        "Pony": "SDXL",
        "Illustrious": "SDXL",
        "NoobAI": "SDXL",
        "Flux.1": "Flux",
        "Flux.2": "Flux2",
        "Anima": "Anima",
        "ZImageBase": "ZImageBase",
        "ZImageTurbo": "ZImageTurbo",
        "Wan": "Wan",
        "Qwen": "Qwen",
        "Lumina": "Lumina",
        "Chroma": "Chroma",
    }

    @classmethod
    def detect_domain(cls, url: str) -> str | None:
        try:
            host = urlparse(url).netloc.lower()
            return next((d for d in cls.DOMAINS if d in host), None)
        except Exception:
            return None

    @staticmethod
    def headers(include_auth: bool = True) -> dict[str, str]:
        hdrs = {"User-Agent": "CivitaiLink:Automatic1111"}
        if include_auth:
            civitai_key, _ = get_tokens()
            if civitai_key:
                hdrs["Authorization"] = f"Bearer {civitai_key}"
        return hdrs

    @classmethod
    def get_json(cls, api_url: str) -> dict[str, Any] | None:
        try:
            resp = requests.get(api_url, headers=cls.headers(include_auth=True), timeout=20)
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code in (401, 403):
                resp2 = requests.get(api_url, headers=cls.headers(include_auth=False), timeout=20)
                if resp2.status_code == 200:
                    return resp2.json()
        except Exception:
            pass
        return None

    @classmethod
    def from_url(cls, url: str) -> "CivitaiClient | None":
        clean_url = re.sub(r"([?&])token=[^&]+", "", url).rstrip("?&")
        domain = cls.detect_domain(clean_url)
        if not domain:
            return None

        parsed = urlparse(clean_url)
        query = parse_qs(parsed.query)
        file_id = query.get("fileId", [None])[0]
        is_direct = f"{domain}/api/download/models/" in clean_url

        version_id: str | None = None
        if is_direct:
            version_id = clean_url.split("models/")[1].split("/")[0].split("?")[0]
            api_url = f"https://{domain}/api/v1/model-versions/{version_id}"
        elif f"{domain}/models/" in clean_url:
            version_id = query.get("modelVersionId", [None])[0]
            model_id = clean_url.split("models/")[1].split("/")[0].split("?")[0]
            api_url = (
                f"https://{domain}/api/v1/model-versions/{version_id}"
                if version_id
                else f"https://{domain}/api/v1/models/{model_id}"
            )
        else:
            return None

        data = cls.get_json(api_url)
        if not data:
            return None

        obj = cls(data, version_id=version_id, file_id=file_id, domain=domain, url=clean_url)
        obj.direct_link = is_direct
        return obj

    @classmethod
    def from_sha256(cls, sha256: str) -> "CivitaiClient | None":
        for domain in cls.DOMAINS:
            data = cls.get_json(f"https://{domain}/api/v1/model-versions/by-hash/{sha256}")
            if data:
                obj = cls(data, domain=domain, sha256=sha256)
                if obj.exists:
                    return obj
        return None

    def __init__(
        self,
        data: dict[str, Any],
        version_id: str | None = None,
        file_id: str | None = None,
        domain: str | None = None,
        sha256: str | None = None,
        url: str | None = None,
    ) -> None:
        self.data = data
        self.domain_name = domain or "civitai.com"
        self.version = self._select_version(version_id)
        self.direct_link = False
        self._file: dict[str, Any] | None = None
        self._resolve_file(file_id=file_id, sha256=sha256, url=url)

    def _select_version(self, version_id: str | None) -> dict[str, Any]:
        versions = self.data.get("modelVersions")
        if not versions:
            return self.data
        if version_id:
            for mv in versions:
                if str(mv.get("id")) == str(version_id):
                    return mv
        return versions[0]

    def _find_file(self, file_id: str | None = None, url: str | None = None) -> dict[str, Any] | None:
        files = self.version.get("files", [])
        if file_id:
            match = next((f for f in files if str(f.get("id")) == str(file_id)), None)
            if match:
                return match
        if url:
            target_q = parse_qs(urlparse(url).query)
            match = next((f for f in files if f.get("downloadUrl") == url), None)
            if match:
                return match
            if target_q:
                for f in files:
                    dl_url = f.get("downloadUrl") or ""
                    if dl_url and parse_qs(urlparse(dl_url).query) == target_q:
                        return f
        primary = next((f for f in files if f.get("primary") and f.get("downloadUrl")), None)
        if primary:
            return primary
        return next((f for f in files if f.get("downloadUrl")), None)

    def _resolve_file(
        self,
        file_id: str | None = None,
        sha256: str | None = None,
        url: str | None = None,
    ) -> None:
        self._file = self._find_file(file_id=file_id, url=url)
        if not sha256 and self._file:
            sha256 = self._file.get("hashes", {}).get("SHA256")
        if not sha256 and self.version_id:
            mini = self.get_json(f"https://{self.domain_name}/api/v1/model-versions/mini/{self.version_id}")
            if mini:
                sha256 = mini.get("hashes", {}).get("SHA256")
        if sha256 and not self._file:
            files = self.version.get("files", [])
            self._file = next(
                (f for f in files if f.get("hashes", {}).get("SHA256", "").lower() == sha256.lower()),
                self._find_file(),
            )

    @property
    def exists(self) -> bool:
        return self._file is not None

    @property
    def model_id(self) -> Any:
        return self.data.get("id") if "modelVersions" in self.data else self.data.get("modelId")

    @property
    def version_id(self) -> Any:
        return self.version.get("id")

    @property
    def filename(self) -> str | None:
        if self._file and self._file.get("name"):
            return str(self._file["name"])
        name = self.version.get("name")
        return str(name) if name else None

    @property
    def sha256(self) -> str | None:
        return self._file.get("hashes", {}).get("SHA256") if self._file else None

    @property
    def download_url(self) -> str | None:
        raw = self._file.get("downloadUrl") if self._file else None
        if not raw:
            return None
        # Preserve civitai.red when user explicitly requested it
        if self.domain_name and self.domain_name != "civitai.com":
            raw = raw.replace("://civitai.com/", f"://{self.domain_name}/")
        return raw

    @property
    def preview_url(self) -> str | None:
        for img in self.version.get("images", []):
            img_url = img.get("url", "")
            if img_url and not img_url.lower().endswith((".mp4", ".webm", ".gif")):
                return img_url
        return None

    @property
    def activation_text(self) -> str:
        return ", ".join(self.version.get("trainedWords", []) or [])

    @property
    def sd_version(self) -> str:
        base = self.version.get("baseModel", "") or ""
        return next((v for k, v in self.BASE_MODEL_MAP.items() if k.lower() in base.lower()), "")

    @property
    def is_early_access(self) -> bool:
        return self.version.get("availability") == "EarlyAccess" or bool(self.version.get("earlyAccessEndsAt"))

    def warn_if_early_access(self) -> bool:
        if not self.is_early_access:
            return False
        page = f"https://{self.domain_name}/models/{self.model_id}?modelVersionId={self.version_id}"
        ends_raw = self.version.get("earlyAccessEndsAt")
        ends_text = ""
        if ends_raw:
            try:
                ends_text = " (ends " + datetime.fromisoformat(ends_raw.replace("Z", "+00:00")).strftime("%Y-%m-%d") + ")"
            except Exception:
                pass
        log_warn(f"Early access model{ends_text}: {page}")
        return True

    @staticmethod
    def _resize_preview(raw_bytes: bytes, max_dim: int = 512) -> io.BytesIO:
        from PIL import Image

        img = Image.open(io.BytesIO(raw_bytes))
        w, h = img.size
        target = (max_dim, max(1, int(h * max_dim / w))) if w > h else (max(1, int(w * max_dim / h)), max_dim)
        out = io.BytesIO()
        img.resize(target, Image.LANCZOS).save(out, format="PNG")
        out.seek(0)
        return out

    def write_metadata(self, folder: Path, filename: str | None = None) -> None:
        name = filename or self.filename
        if not name:
            return
        info_path = Path(folder) / f"{Path(name).stem}.json"
        if info_path.exists():
            return
        payload = {
            "activation text": self.activation_text,
            "sd version": self.sd_version,
            "modelId": self.model_id,
            "modelVersionId": self.version_id,
            "sha256": self.sha256,
        }
        try:
            info_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except Exception:
            pass

    def write_preview(self, folder: Path, filename: str | None = None) -> None:
        name = filename or self.filename
        preview = self.preview_url
        if not name or not preview:
            return
        out_path = Path(folder) / f"{Path(name).stem}.preview.png"
        if out_path.exists():
            return
        try:
            resp = requests.get(preview, headers=self.headers(include_auth=False), timeout=20)
            if resp.status_code != 200 or not resp.content:
                return
            resized = self._resize_preview(resp.content)
            if is_kaggle():
                from core.encryption import encrypt_image_to_path

                encrypt_image_to_path(resized, out_path)
            else:
                out_path.write_bytes(resized.read())
        except Exception:
            pass

    def fetch_extras_async(self, folder: Path, filename: str | None) -> None:
        resolved_folder = Path(folder).resolve()

        def _worker() -> None:
            self.write_metadata(resolved_folder, filename)
            self.write_preview(resolved_folder, filename)

        threading.Thread(target=_worker, daemon=True).start()


def classify_url(url: str) -> dict[str, Any]:
    return {
        "civitai": CivitaiClient.detect_domain(url),
        "huggingface": "huggingface.co" in url,
        "github": "github.com" in url or "raw.githubusercontent.com" in url,
        "gdrive": "drive.google.com" in url,
    }


def _safe_shlex_split(text: str) -> list[str]:
    try:
        return shlex.split(text)
    except ValueError:
        return text.split()


def parse_download_spec(line: str, cwd: Path | None = None) -> tuple[str, Path, str | None] | None:
    """Parse '<url> [dest_dir] [filename]' with support for quoted arguments."""
    cleaned = line.split("#", 1)[0].strip()
    if not cleaned:
        return None
    parts = _safe_shlex_split(cleaned)
    if not parts:
        return None

    base_cwd = (cwd or Path.cwd()).resolve()
    url = parts[0].replace("\\", "")
    kind = classify_url(url)
    is_dir_hint = lambda s: "/" in s or "\\" in s or s.startswith(("~", "."))

    dest_dir = base_cwd
    filename: str | None = None

    if len(parts) >= 3:
        a, b = parts[1], parts[2]
        a_is_dir, b_is_dir = is_dir_hint(a), is_dir_hint(b)
        if b_is_dir and not a_is_dir:
            dest_dir, filename = Path(b).expanduser(), a
        elif a_is_dir and not b_is_dir:
            dest_dir, filename = Path(a).expanduser(), b
        elif Path(b).suffix == "" and Path(a).suffix != "":
            dest_dir, filename = Path(b).expanduser(), a
        else:
            dest_dir, filename = Path(a).expanduser(), b
    elif len(parts) == 2:
        arg = parts[1]
        if is_dir_hint(arg):
            dest_dir = Path(arg).expanduser()
            if not (kind["civitai"] or kind["gdrive"]):
                filename = unquote(Path(urlparse(url).path).name) or None
        else:
            filename = arg
    else:
        if not (kind["civitai"] or kind["gdrive"]):
            filename = unquote(Path(urlparse(url).path).name) or None

    if not dest_dir.is_absolute():
        dest_dir = (base_cwd / dest_dir).resolve()

    return url, dest_dir, filename


def _resolve_source(url: str, filename: str | None) -> tuple[str | None, CivitaiClient | None, str | None]:
    kind = classify_url(url)
    _, hf_token = get_tokens()

    if kind["github"]:
        return url.replace("/blob/", "/raw/"), None, filename

    if kind["huggingface"]:
        clean_url = url.split("?")[0]
        client: CivitaiClient | None = None
        if filename and Path(filename).suffix.lower() in MODEL_EXTENSIONS:
            try:
                raw_url = re.sub(r"/(resolve|blob)/", "/raw/", clean_url)
                headers = {"User-Agent": "Mozilla/5.0"}
                if hf_token:
                    headers["Authorization"] = f"Bearer {hf_token}"
                resp = requests.get(raw_url, headers=headers, timeout=15)
                if resp.status_code == 200:
                    match = re.search(r"oid sha256:([a-fA-F0-9]{64})", resp.text)
                    if match:
                        client = CivitaiClient.from_sha256(match.group(1).lower())
            except Exception:
                pass
        return clean_url.replace("/blob/", "/resolve/"), client, filename

    if kind["civitai"]:
        client = CivitaiClient.from_url(url)
        if not client:
            if f"{kind['civitai']}/api/download/models/" in url:
                return url, None, filename
            log_error(f"Could not resolve Civitai URL: {url}")
            return None, None, None
        if client.warn_if_early_access():
            return None, None, None
        return client.download_url, client, filename or client.filename

    return url, None, filename


def _extract_cd_filename(content_disposition: str | None) -> str | None:
    if not content_disposition:
        return None
    m_star = re.search(r"filename\*\s*=\s*(?:UTF-8''|utf-8'')([^;\r\n]+)", content_disposition)
    if m_star:
        name = Path(unquote(m_star.group(1).strip().strip('"\''))).name
        if name:
            return name
    m_plain = re.search(r'filename\s*=\s*"?([^";\r\n]+)"?', content_disposition)
    if m_plain:
        name = Path(m_plain.group(1).strip()).name
        if name:
            return name
    return None


def _normalize_git_tokens(tokens: list[str]) -> list[str]:
    """Convert GitHub browser /tree/<branch> URLs into valid '-b <branch> <repo_url>' args."""
    out: list[str] = []
    for tok in tokens:
        m = re.match(r"^(https?://github\.com/[^/\s]+/[^/\s]+)/tree/([^/\s#?]+)", tok)
        if m and "-b" not in tokens and "--branch" not in tokens:
            out.extend(["-b", m.group(2), m.group(1)])
        else:
            out.append(tok)
    return out


def _download_aria2(url: str, dest_dir: Path, filename: str | None) -> bool:
    resolved_url, client, final_name = _resolve_source(url, filename)
    if not resolved_url:
        return False

    dest_dir.mkdir(parents=True, exist_ok=True)
    if final_name:
        existing_file = dest_dir / final_name
        partial_marker = dest_dir / f"{final_name}.aria2"
        min_bytes = 1 if Path(final_name).suffix.lower() in {".yaml", ".yml", ".json", ".txt"} else 1024
        if existing_file.is_file() and existing_file.stat().st_size >= min_bytes and not partial_marker.exists():
            if client:
                client.fetch_extras_async(dest_dir, final_name)
            print(f"[SKIP] Already exists: {existing_file}")
            return True

    kind = classify_url(resolved_url)
    civitai_key, hf_token = get_tokens()

    user_agent = CivitaiClient.headers(False)["User-Agent"] if kind["civitai"] else "Mozilla/5.0"
    extra_headers: list[str] = [f"--header=User-Agent: {user_agent}"]
    original_hf_url = resolved_url if kind["huggingface"] else None

    if kind["civitai"] and f"{kind['civitai']}/api/download/models/" in resolved_url:
        preflight_headers = {"User-Agent": user_agent}
        if civitai_key:
            preflight_headers["Authorization"] = f"Bearer {civitai_key}"
        try:
            with requests.get(
                resolved_url,
                headers=preflight_headers,
                allow_redirects=True,
                stream=True,
                timeout=30,
            ) as resp:
                if resp.status_code in (401, 403):
                    log_error(
                        f"Civitai denied access (HTTP {resp.status_code}) for {final_name or resolved_url}. "
                        "Check your Civitai API key or model access."
                    )
                    return False
                if resp.status_code == 404:
                    log_error(f"Civitai file not found (HTTP 404): {resolved_url}")
                    return False
                if not final_name:
                    cd_name = _extract_cd_filename(resp.headers.get("Content-Disposition"))
                    if cd_name:
                        final_name = cd_name
                        existing_cd = dest_dir / final_name
                        if existing_cd.is_file() and existing_cd.stat().st_size >= 1024 and not (dest_dir / f"{final_name}.aria2").exists():
                            print(f"[SKIP] Already exists: {existing_cd}")
                            return True
                if resp.url and resp.url != resolved_url:
                    resolved_url = resp.url
                elif civitai_key:
                    extra_headers.append(f"--header=Authorization: Bearer {civitai_key}")
        except Exception as exc:
            log_warn(f"Preflight failed ({exc}); falling back to direct aria2 download.")
            if civitai_key:
                extra_headers.append(f"--header=Authorization: Bearer {civitai_key}")

    def _preflight_hf(source_url: str) -> tuple[str | None, bool]:
        """Resolve HuggingFace redirect to pre-signed CDN/Xet URL without leaking Authorization header."""
        hf_headers = {"User-Agent": user_agent}
        if hf_token:
            hf_headers["Authorization"] = f"Bearer {hf_token}"
        try:
            with requests.get(
                source_url,
                headers=hf_headers,
                allow_redirects=True,
                stream=True,
                timeout=30,
            ) as resp:
                if resp.status_code in (401, 403):
                    log_error(
                        f"HuggingFace denied access (HTTP {resp.status_code}) for {final_name or source_url}. "
                        "Provide HF_TOKEN in Setup or Colab Secrets and accept the repo license on HuggingFace."
                    )
                    return None, False
                if resp.status_code == 404:
                    log_error(f"HuggingFace file not found (HTTP 404): {source_url}")
                    return None, False
                target_url = resp.url or source_url
                still_hf = "huggingface.co" in urlparse(target_url).netloc.lower()
                return target_url, still_hf
        except Exception as exc:
            log_warn(f"HuggingFace preflight failed ({exc}); falling back to direct download.")
            return source_url, True

    if kind["huggingface"]:
        hf_resolved, keep_hf_auth = _preflight_hf(resolved_url)
        if not hf_resolved:
            return False
        resolved_url = hf_resolved
        if keep_hf_auth and hf_token:
            extra_headers.append(f"--header=Authorization: Bearer {hf_token}")

    if client:
        client.fetch_extras_async(dest_dir, final_name)

    if shutil.which("aria2c") is None:
        log_warn("aria2c not found; falling back to curl.")
        return _download_curl(resolved_url, dest_dir, final_name, headers=extra_headers)

    def _build_aria2_cmd(target_url: str, hdrs: list[str]) -> list[str]:
        return [
            "aria2c",
            *hdrs,
            "--allow-overwrite=true",
            "--auto-file-renaming=false",
            "--console-log-level=error",
            "--stderr=true",
            "-c",
            "-x16",
            "-s16",
            "-k1M",
            "-d",
            str(dest_dir),
            *(["-o", final_name] if final_name else ["--content-disposition=true"]),
            target_url,
        ]

    cmd = _build_aria2_cmd(resolved_url, extra_headers)

    display_name = final_name or Path(urlparse(resolved_url).path).name or "file"
    max_attempts = 15 if kind["huggingface"] else 1
    progress_re = re.compile(
        r"\[#\w+\s+(?:(\d+(?:\.\d+)?\w+/\d+(?:\.\d+)?\w+))?\((\d+%)\).*?DL:(\d+(?:\.\d+)?\w+)(?:.*?ETA:(\d+\w+))?"
    )

    try:
        for attempt in range(1, max_attempts + 1):
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            captured: list[str] = []
            errors: list[str] = []
            printed_progress = False

            assert proc.stderr is not None
            for raw_line in proc.stderr:
                captured.append(raw_line)
                line = raw_line.strip()
                if not line:
                    continue
                if "errorCode" in line or "Exception" in line or "|ERR|" in line.replace(" ", ""):
                    errors.append(line)

                match = progress_re.search(line)
                if match:
                    sizes, pct, speed, eta = match.groups()
                    size_str = f" {sizes}" if sizes else ""
                    eta_str = f" ETA {eta}" if eta else ""
                    sys.stdout.write(
                        f"{CLEAR_LINE}[DL] {display_name} {pct}{size_str} {speed}/s{eta_str}"
                    )
                    sys.stdout.flush()
                    printed_progress = True

            proc.wait()
            if proc.stderr:
                try:
                    proc.stderr.close()
                except Exception:
                    pass
            full_err = "".join(captured)

            if (
                kind["huggingface"]
                and proc.returncode != 0
                and "xet-bridge" in full_err
                and "status=403" in full_err
                and attempt < max_attempts
            ):
                sys.stdout.write(
                    f"{CLEAR_LINE}[WAIT] Retrying {display_name} ({attempt}/{max_attempts})..."
                )
                sys.stdout.flush()
                time.sleep(1.5)
                if original_hf_url:
                    refreshed, keep_auth = _preflight_hf(original_hf_url)
                    if refreshed:
                        retry_headers = [f"--header=User-Agent: {user_agent}"]
                        if keep_auth and hf_token:
                            retry_headers.append(f"--header=Authorization: Bearer {hf_token}")
                        cmd = _build_aria2_cmd(refreshed, retry_headers)
                continue

            if proc.returncode == 0:
                saved_path = str(dest_dir / display_name)
                for line in full_err.splitlines():
                    if "|" in line and "OK" in line:
                        cols = [c.strip() for c in line.split("|")]
                        if len(cols) >= 4 and cols[3]:
                            saved_path = cols[3]
                sys.stdout.write(f"{CLEAR_LINE}{GREEN}[OK]{RESET} {saved_path}\n")
                sys.stdout.flush()
                return True

            if printed_progress:
                sys.stdout.write("\n")
            if kind["huggingface"] and ("status=401" in full_err or "status=403" in full_err):
                log_error(
                    f"HuggingFace denied access for {display_name}. "
                    "Provide HF_TOKEN in Setup or Colab Secrets and accept the repo license on HuggingFace."
                )
            else:
                log_error(f"Download failed for {display_name} (exit {proc.returncode})")
                for err in errors[:3]:
                    print(f"  {DIM}{err}{RESET}")
            return False

    except KeyboardInterrupt:
        sys.stdout.write("\n")
        log_warn("Download canceled.")
        return False

    return False


def _download_gdrive(url: str, dest_dir: Path, filename: str | None) -> bool:
    dest_dir.mkdir(parents=True, exist_ok=True)
    gdown_bin = shutil.which("gdown")
    if gdown_bin is None:
        check_mod = subprocess.run(
            [sys.executable, "-c", "import gdown"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        if check_mod.returncode != 0:
            log_info("Installing gdown for Google Drive downloads")
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "-q", "gdown"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            gdown_bin = shutil.which("gdown")
            check_mod = subprocess.run(
                [sys.executable, "-c", "import gdown"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            if gdown_bin is None and check_mod.returncode != 0:
                log_error("gdown is unavailable; cannot download Google Drive link.")
                return False

    base_cmd = [gdown_bin] if gdown_bin else [sys.executable, "-m", "gdown"]
    is_folder = "drive.google.com/drive/folders" in url
    cmd = [*base_cmd, "--fuzzy"]
    if is_folder:
        cmd.append("--folder")
    cmd.append(url)
    if filename:
        cmd.extend(["-O", str(dest_dir / filename)])

    label = filename or "google-drive"
    saved: str | None = None
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(dest_dir),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert proc.stdout is not None
        for raw_line in proc.stdout:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("To: "):
                saved = line[4:].strip()
                label = Path(saved).name
                continue
            if "%" in line and "/" in line:
                sys.stdout.write(f"{CLEAR_LINE}[DL] {label} {line}")
                sys.stdout.flush()
        proc.wait()
        if proc.stdout:
            try:
                proc.stdout.close()
            except Exception:
                pass
        if proc.returncode == 0:
            sys.stdout.write(f"{CLEAR_LINE}{GREEN}[OK]{RESET} {saved or dest_dir}\n")
            sys.stdout.flush()
            return True
        sys.stdout.write("\n")
        log_error(f"Google Drive download failed: {url}")
        return False
    except KeyboardInterrupt:
        sys.stdout.write("\n")
        log_warn("Download canceled.")
        return False


def _download_curl(
    url: str,
    dest_dir: Path,
    filename: str | None,
    headers: list[str] | None = None,
) -> bool:
    dest_dir.mkdir(parents=True, exist_ok=True)
    if filename:
        existing_file = dest_dir / filename
        min_bytes = 1 if Path(filename).suffix.lower() in {".yaml", ".yml", ".json", ".txt"} else 1024
        if existing_file.is_file() and existing_file.stat().st_size >= min_bytes:
            print(f"[SKIP] Already exists: {existing_file}")
            return True

    label = filename or Path(urlparse(url).path).name or "download"
    cmd = ["curl", "-fSL", "--progress-bar"]
    for h in headers or ():
        if h.startswith("--header="):
            cmd.extend(["-H", h[len("--header="):]])
    cmd.append(url)
    target_path = (dest_dir / filename) if filename else None
    if target_path is not None:
        cmd.extend(["-o", str(target_path)])
    else:
        cmd.extend(["-O", "-J"])

    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(dest_dir),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        _, stderr = proc.communicate()
        if proc.returncode == 0:
            log_ok(f"{dest_dir / label}")
            return True
        if target_path is not None and target_path.exists() and target_path.stat().st_size == 0:
            target_path.unlink(missing_ok=True)
        log_error(f"curl failed for {url}: {stderr.strip()}")
        return False
    except KeyboardInterrupt:
        log_warn("Download canceled.")
        return False


def download_url(url: str, dest_dir: Path, filename: str | None = None) -> bool:
    """Download a single URL directly into dest_dir without shell-splitting paths."""
    clean_url = url.strip().replace("\\", "")
    if not clean_url:
        return True
    safe_name = Path(filename.strip()).name if filename and filename.strip() else None
    resolved_dir = Path(dest_dir).expanduser().resolve()
    kind = classify_url(clean_url)
    if not safe_name and not (kind["civitai"] or kind["gdrive"]):
        safe_name = unquote(Path(urlparse(clean_url).path).name) or None
    if kind["civitai"] or kind["huggingface"] or kind["github"]:
        return _download_aria2(clean_url, resolved_dir, safe_name)
    if kind["gdrive"]:
        return _download_gdrive(clean_url, resolved_dir, safe_name)
    return _download_curl(clean_url, resolved_dir, safe_name)


def download_file(spec: str, cwd: Path | None = None) -> bool:
    """Download a single URL spec or every line from a .txt manifest file."""
    cleaned = spec.split("#", 1)[0].strip()
    if not cleaned:
        return True

    first_token = _safe_shlex_split(cleaned)[0]
    maybe_txt = Path(first_token).expanduser()
    if first_token.endswith(".txt") and maybe_txt.is_file():
        ok = True
        for raw in maybe_txt.read_text(encoding="utf-8").splitlines():
            line = raw.split("#", 1)[0].strip()
            if line:
                ok = download_file(line, cwd=cwd) and ok
        return ok

    parsed = parse_download_spec(cleaned, cwd=cwd)
    if not parsed:
        return True

    url, dest_dir, filename = parsed
    return download_url(url, dest_dir=dest_dir, filename=filename)


def clone_repo(spec: str | Path, cwd: Path | None = None, shallow: bool = True) -> bool:
    """Clone one git repository or all repositories listed in a .txt file."""
    target = Path(str(spec)).expanduser()
    if target.suffix == ".txt" and target.is_file():
        lines = [
            line.split("#", 1)[0].strip()
            for line in target.read_text(encoding="utf-8").splitlines()
        ]
        entries = [line for line in lines if line]
    else:
        raw = str(spec).split("#", 1)[0].strip()
        entries = [raw] if raw else []

    work_dir = (cwd or Path.cwd()).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    all_ok = True

    for entry in entries:
        if entry.startswith("git clone "):
            entry = entry[len("git clone "):].strip()
        tokens = _normalize_git_tokens(_safe_shlex_split(entry))
        if not tokens:
            continue

        repo_url = next((t for t in tokens if re.match(r"https?://", t)), None)
        if not repo_url:
            continue

        url_idx = tokens.index(repo_url)
        if url_idx + 1 < len(tokens) and not tokens[url_idx + 1].startswith("-"):
            folder_name = tokens[url_idx + 1]
        else:
            folder_name = Path(urlparse(repo_url).path).name.removesuffix(".git")

        dest_path = work_dir / folder_name
        if dest_path.exists():
            if (dest_path / ".git").exists():
                print(f"[SKIP] {folder_name} (already cloned)")
                continue
            shutil.rmtree(dest_path, ignore_errors=True)

        cmd = ["git", "clone"]
        if shallow and "--depth" not in tokens:
            cmd.extend(["--depth", "1"])
        cmd.extend(tokens)

        print(f"[CLONE] {folder_name} <- {repo_url}")
        proc = subprocess.run(
            cmd,
            cwd=str(work_dir),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode != 0:
            log_error(f"Failed to clone {repo_url}")
            for err_line in proc.stdout.splitlines()[-3:]:
                print(f"  {DIM}{err_line}{RESET}")
            if dest_path.exists() and not (dest_path / ".git").exists():
                shutil.rmtree(dest_path, ignore_errors=True)
            all_ok = False

    return all_ok


def register_download_magics() -> None:
    """Register %download and %clone line magics if running inside IPython."""
    try:
        from IPython import get_ipython

        ip = get_ipython()
        if ip is None:
            return

        ip.register_magic_function(lambda line: download_file(line), "line", "download")
        ip.register_magic_function(lambda line: clone_repo(line), "line", "clone")
    except Exception:
        pass
