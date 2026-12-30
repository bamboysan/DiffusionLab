"""System package, Python environment, .NET runtime, and tunnel binary management."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import time

import requests

from core.downloader import download_url
from core.logger import CLEAR_LINE, format_transfer_progress, log_error, log_info, log_ok, log_warn
from core.registry import PYTORCH_WHEEL_INDEX_BASE, PYTHON_ENVS, TMP_DIR, TUNNEL_BINARIES, WEBUI_REGISTRY

ENV_READY_MARKER = ".diffusionlab-env-ready"
STREAM_CHUNK_BYTES = 1024 * 1024
PROGRESS_INTERVAL_SECONDS = 0.5


def _run_quiet(cmd: str) -> int:
    proc = subprocess.run(cmd, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return proc.returncode


def _apt_prefix() -> str:
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        return ""
    return "sudo " if shutil.which("sudo") else ""


def _extract_lz4_tar(archive_path: Path, dest_dir: Path) -> bool:
    """Decompress .tar.lz4 into dest_dir checking both lz4 and tar exit codes cleanly."""
    lz4_proc = subprocess.Popen(
        ["lz4", "-dc", str(archive_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    tar_proc = subprocess.Popen(
        ["tar", "-C", str(dest_dir), "-xf", "-"],
        stdin=lz4_proc.stdout,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    assert lz4_proc.stdout is not None
    lz4_proc.stdout.close()
    tar_rc = tar_proc.wait()
    lz4_rc = lz4_proc.wait()
    return lz4_rc == 0 and tar_rc == 0


def _probe_remote_size(url: str) -> int | None:
    """Return the remote Content-Length (following redirects) or None when unknown."""
    try:
        with requests.head(url, allow_redirects=True, timeout=15) as resp:
            if resp.status_code >= 400:
                return None
            raw = resp.headers.get("Content-Length")
            size = int(raw) if raw else 0
            return size if size > 0 else None
    except (requests.RequestException, ValueError):
        return None


def _stream_extract_lz4_tar(archive_url: str, dest_dir: Path) -> bool:
    """Stream .tar.lz4 via curl -> lz4 -dc -> tar -xf - with a live progress line and no temp archive."""
    if not all(shutil.which(tool) is not None for tool in ("curl", "lz4", "tar")):
        return False

    dest_dir.mkdir(parents=True, exist_ok=True)
    archive_name = Path(archive_url).name
    total_bytes = _probe_remote_size(archive_url)
    curl_proc: subprocess.Popen | None = None
    lz4_proc: subprocess.Popen | None = None
    tar_proc: subprocess.Popen | None = None
    copied = 0
    started = time.monotonic()
    last_print = 0.0
    try:
        curl_proc = subprocess.Popen(
            ["curl", "-fsSL", "--retry", "3", "--retry-delay", "2", archive_url],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        lz4_proc = subprocess.Popen(
            ["lz4", "-dc"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        tar_proc = subprocess.Popen(
            ["tar", "-C", str(dest_dir), "-xf", "-"],
            stdin=lz4_proc.stdout,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if lz4_proc.stdout is not None:
            lz4_proc.stdout.close()
        assert curl_proc.stdout is not None and lz4_proc.stdin is not None

        pump_ok = True
        try:
            while True:
                chunk = curl_proc.stdout.read(STREAM_CHUNK_BYTES)
                if not chunk:
                    break
                lz4_proc.stdin.write(chunk)
                copied += len(chunk)
                now = time.monotonic()
                if now - last_print >= PROGRESS_INTERVAL_SECONDS:
                    last_print = now
                    sys.stdout.write(CLEAR_LINE + format_transfer_progress(archive_name, copied, total_bytes, now - started))
                    sys.stdout.flush()
        except OSError:
            pump_ok = False
        finally:
            for stream in (lz4_proc.stdin, curl_proc.stdout):
                try:
                    stream.close()
                except OSError:
                    pass

        tar_rc = tar_proc.wait()
        lz4_rc = lz4_proc.wait()
        curl_rc = curl_proc.wait()
        ok = pump_ok and curl_rc == 0 and lz4_rc == 0 and tar_rc == 0
        final_line = format_transfer_progress(archive_name, copied, total_bytes, time.monotonic() - started)
        sys.stdout.write(f"{CLEAR_LINE}{final_line}\n")
        sys.stdout.flush()
        if not ok:
            log_warn(f"Streaming {archive_name} failed; retrying with a regular download.")
        return ok
    except Exception:
        for proc in (tar_proc, lz4_proc, curl_proc):
            if proc is not None and proc.poll() is None:
                proc.kill()
                proc.wait()
        return False


def _cleanup_unused_python_envs(active_env_dir: Path) -> None:
    """Remove other inactive prebuilt Python envs in /tmp to avoid running out of disk space."""
    for cfg in PYTHON_ENVS.values():
        candidate = Path(cfg["path"])
        if candidate != active_env_dir and candidate.exists():
            log_info(f"Removing unused runtime {candidate} to free disk space")
            shutil.rmtree(candidate, ignore_errors=True)


def ensure_system_packages() -> None:
    """Install required Linux system utilities if missing."""
    required = {
        "aria2c": "aria2",
        "lz4": "lz4",
        "ffmpeg": "ffmpeg",
        "unzip": "unzip",
        "curl": "curl",
        "ssh": "openssh-client",
    }
    missing = [pkg for binary, pkg in required.items() if shutil.which(binary) is None]
    if missing and shutil.which("apt-get"):
        prefix = _apt_prefix()
        log_info(f"Installing system tools: {', '.join(missing)}")
        _run_quiet(f"{prefix}apt-get -qq update && {prefix}apt-get -qq -y install {' '.join(missing)}")

    if shutil.which("uv") is None:
        log_info("Installing uv package manager")
        _run_quiet("curl -LsSf https://astral.sh/uv/install.sh | sh")
        local_bin = str(Path.home() / ".local" / "bin")
        cargo_bin = str(Path.home() / ".cargo" / "bin")
        current_path = os.environ.get("PATH", "")
        for extra in (local_bin, cargo_bin):
            if Path(extra).exists() and extra not in current_path:
                os.environ["PATH"] = f"{extra}:{os.environ.get('PATH', '')}"


def get_python_env_dir(ui: str) -> Path:
    env_key = WEBUI_REGISTRY[ui]["python_env"]
    return Path(PYTHON_ENVS[env_key]["path"])


def _env_python_bin(env_dir: Path) -> Path:
    posix_py = env_dir / "bin" / "python3"
    if posix_py.exists():
        return posix_py
    win_py = env_dir / "Scripts" / "python.exe"
    if win_py.exists():
        return win_py
    return posix_py


def _has_host_nvidia_gpu() -> bool:
    if Path("/proc/driver/nvidia").exists():
        return True
    if shutil.which("nvidia-smi") is not None:
        proc = subprocess.run(
            ["nvidia-smi", "-L"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        return proc.returncode == 0
    return False


def has_host_nvidia_gpu() -> bool:
    """Public helper: True when the Colab runtime exposes an NVIDIA GPU."""
    return _has_host_nvidia_gpu()


def detect_cuda_version() -> tuple[int, int] | None:
    """Parse maximum supported CUDA version (major, minor) from nvidia-smi output."""
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        proc = subprocess.run(
            ["nvidia-smi"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except Exception:
        return None
    if proc.returncode != 0:
        return None
    match = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", proc.stdout)
    if not match:
        return None
    return int(match.group(1)), int(match.group(2))


def resolve_pytorch_index_url(cuda_version: tuple[int, int] | None = None) -> tuple[str, str]:
    """Select the best matching official PyTorch wheel index for the detected CUDA driver."""
    override = os.environ.get("DIFFUSIONLAB_TORCH_INDEX_URL", "").strip().rstrip("/")
    if override:
        tag = override.rsplit("/", 1)[-1] or "custom"
        return tag, override

    ver = cuda_version if cuda_version is not None else detect_cuda_version()
    if ver is None:
        if _has_host_nvidia_gpu():
            return "cu128", f"{PYTORCH_WHEEL_INDEX_BASE}/cu128"
        return "cpu", f"{PYTORCH_WHEEL_INDEX_BASE}/cpu"
    if ver >= (13, 0):
        return "cu130", f"{PYTORCH_WHEEL_INDEX_BASE}/cu130"
    if ver >= (12, 8):
        return "cu128", f"{PYTORCH_WHEEL_INDEX_BASE}/cu128"
    if ver >= (12, 6):
        return "cu126", f"{PYTORCH_WHEEL_INDEX_BASE}/cu126"
    if ver >= (12, 4):
        return "cu124", f"{PYTORCH_WHEEL_INDEX_BASE}/cu124"
    return "cu121", f"{PYTORCH_WHEEL_INDEX_BASE}/cu121"


def _verify_python_env(
    env_dir: Path,
    require_torch: bool = False,
    require_cuda_if_gpu: bool = False,
) -> tuple[bool, str, dict[str, object]]:
    """Verify interpreter health and optionally PyTorch/CUDA usability inside env_dir."""
    py_bin = _env_python_bin(env_dir)
    if not py_bin.exists():
        return False, "python binary missing", {}

    probe_script = (
        "import json, sys\n"
        "info = {'python': sys.version.split()[0], 'torch': None, 'cuda': False, 'has_xformers': False}\n"
        "try:\n"
        "    import torch\n"
        "    info['torch'] = getattr(torch, '__version__', 'unknown')\n"
        "    try:\n"
        "        import xformers.ops\n"
        "        _ = xformers.ops.memory_efficient_attention\n"
        "        info['has_xformers'] = True\n"
        "    except Exception:\n"
        "        info['has_xformers'] = False\n"
        "    if torch.cuda.is_available():\n"
        "        try:\n"
        "            x = torch.ones([1], device='cuda')\n"
        "            _ = x.mul(2.0).cpu()\n"
        "            info['cuda'] = True\n"
        "        except Exception as cuda_exc:\n"
        "            info['cuda'] = False\n"
        "            info['cuda_error'] = str(cuda_exc)\n"
        "except Exception as exc:\n"
        "    info['torch_error'] = str(exc)\n"
        "print(json.dumps(info))\n"
    )
    try:
        proc = subprocess.run(
            [str(py_bin), "-c", probe_script],
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )
    except Exception as exc:
        return False, f"interpreter execution failed: {exc}", {}

    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip().splitlines()
        msg = detail[-1] if detail else f"exit code {proc.returncode}"
        return False, f"interpreter health check failed ({msg})", {}

    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    if not lines:
        return False, "empty health check output", {}
    try:
        info = json.loads(lines[-1])
    except Exception:
        return False, "malformed health check output", {}

    if require_torch and not info.get("torch"):
        err = info.get("torch_error") or "torch not installed"
        return False, f"PyTorch unavailable ({err})", info

    if require_cuda_if_gpu and info.get("torch") and not info.get("cuda") and _has_host_nvidia_gpu():
        cuda_detail = str(info.get("cuda_error") or "CUDA/driver mismatch")
        return (
            False,
            f"PyTorch {info.get('torch')} cannot run on host NVIDIA GPU ({cuda_detail})",
            info,
        )

    return True, "ok", info


def _write_env_ready_marker(env_dir: Path, mode: str, info: dict[str, object]) -> None:
    marker = env_dir / ENV_READY_MARKER
    payload = {
        "mode": mode,
        "python": info.get("python"),
        "torch": info.get("torch"),
        "cuda": bool(info.get("cuda", False)),
        "has_xformers": bool(info.get("has_xformers", False)),
    }
    marker.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def is_native_python_env(ui: str) -> bool:
    """Return True when the active WebUI runtime was provisioned via host native venv fallback."""
    marker = get_python_env_dir(ui) / ENV_READY_MARKER
    if not marker.is_file():
        return False
    try:
        data = json.loads(marker.read_text(encoding="utf-8"))
        return str(data.get("mode", "")).lower() == "native"
    except Exception:
        return False


def env_has_xformers(ui: str) -> bool:
    """Return True when the provisioned WebUI runtime has xFormers installed and verified."""
    marker = get_python_env_dir(ui) / ENV_READY_MARKER
    if not marker.is_file():
        return False
    try:
        data = json.loads(marker.read_text(encoding="utf-8"))
        if "has_xformers" in data:
            return bool(data["has_xformers"])
        return str(data.get("mode", "")).lower() == "prebuilt"
    except Exception:
        return False


def get_python_executable(ui: str, warn_on_fallback: bool = False) -> str:
    env_dir = get_python_env_dir(ui)
    candidate = _env_python_bin(env_dir)
    if candidate.exists():
        return str(candidate)
    if warn_on_fallback:
        log_warn(
            f"Isolated runtime for {ui} not found at {env_dir}; "
            f"falling back to host Python ({sys.executable})."
        )
    return sys.executable


def _install_native_venv(env_dir: Path, target_version: str | None = None) -> bool:
    """Fallback: create a fast venv inheriting system PyTorch/CUDA packages."""
    log_warn(f"Prebuilt environment unavailable; creating native environment at {env_dir}")
    if env_dir.exists():
        shutil.rmtree(env_dir, ignore_errors=True)
    if shutil.which("uv"):
        rc = _run_quiet(f'uv venv --system-site-packages "{env_dir}"')
    else:
        rc = _run_quiet(f'"{sys.executable}" -m venv --system-site-packages "{env_dir}"')
    if rc != 0:
        shutil.rmtree(env_dir, ignore_errors=True)
        return False

    ok, reason, info = _verify_python_env(env_dir, require_torch=False, require_cuda_if_gpu=False)
    if not ok:
        log_error(f"Native environment verification failed: {reason}")
        shutil.rmtree(env_dir, ignore_errors=True)
        return False
    if target_version:
        target_mm = ".".join(target_version.split(".")[:2])
        actual_py = str(info.get("python") or f"{sys.version_info.major}.{sys.version_info.minor}")
        actual_mm = ".".join(actual_py.split(".")[:2])
        if target_mm and actual_mm and target_mm != actual_mm:
            log_warn(
                f"Native fallback uses Python {actual_mm} while WebUI targets Python {target_mm}; "
                f"some extensions may require Python {target_mm}."
            )
    if info.get("torch") and not info.get("cuda") and _has_host_nvidia_gpu():
        log_warn(f"PyTorch ({info.get('torch')}) loaded in native venv, but CUDA is unavailable.")
    _write_env_ready_marker(env_dir, mode="native", info=info)
    return True


def _install_uv_managed_env(
    ui: str,
    env_dir: Path,
    target_version: str,
    torch_packages: tuple[str, ...] = ("torch", "torchvision", "torchaudio"),
) -> tuple[bool, dict[str, object]]:
    """Provision an isolated Python + official PyTorch runtime using uv (zero third-party archive mirrors)."""
    if shutil.which("uv") is None:
        return False, {}

    if env_dir.exists():
        shutil.rmtree(env_dir, ignore_errors=True)

    log_info(f"Creating isolated Python {target_version} environment via uv ({env_dir})")
    venv_proc = subprocess.run(
        ["uv", "venv", "--python", target_version, "--managed-python", "--seed", str(env_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    if venv_proc.returncode != 0:
        detail = (venv_proc.stderr or venv_proc.stdout or "").strip().splitlines()
        log_warn(f"uv venv creation failed ({detail[-1] if detail else venv_proc.returncode}).")
        shutil.rmtree(env_dir, ignore_errors=True)
        return False, {}

    py_bin = _env_python_bin(env_dir)
    cuda_tag, index_url = resolve_pytorch_index_url()
    log_info(f"Installing official PyTorch ({cuda_tag}) from {index_url}...")
    install_cmd = [
        "uv",
        "pip",
        "install",
        "--python",
        str(py_bin),
        "--index-url",
        index_url,
        "--extra-index-url",
        "https://pypi.org/simple",
        *torch_packages,
    ]
    pip_proc = subprocess.run(install_cmd, check=False)
    if pip_proc.returncode != 0:
        log_warn(f"Official PyTorch ({cuda_tag}) installation via uv failed.")
        shutil.rmtree(env_dir, ignore_errors=True)
        return False, {}

    wants_xformers = "--xformers" in str(WEBUI_REGISTRY[ui].get("default_args", ""))
    if wants_xformers and cuda_tag != "cpu":
        log_info(f"Checking xFormers + mslk wheel ({cuda_tag})...")
        xf_proc = subprocess.run(
            [
                "uv",
                "pip",
                "install",
                "--python",
                str(py_bin),
                "--index-url",
                index_url,
                "--extra-index-url",
                "https://pypi.org/simple",
                "xformers",
                "mslk",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        if xf_proc.returncode != 0:
            # Uninstall partial xformers without mslk so WebUI uses PyTorch SDPA cleanly
            subprocess.run(
                ["uv", "pip", "uninstall", "--python", str(py_bin), "xformers"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            log_info("No matching xFormers+mslk wheel for this CUDA/PyTorch build; WebUI will use native PyTorch SDPA.")

    ok, reason, info = _verify_python_env(env_dir, require_torch=True, require_cuda_if_gpu=True)
    if not ok:
        log_warn(f"Managed uv runtime check failed ({reason}).")
        shutil.rmtree(env_dir, ignore_errors=True)
        return False, {}

    _write_env_ready_marker(env_dir, mode="uv", info=info)
    return True, info


def install_python_env(ui: str, native_fallback: bool = False) -> bool:
    """Install fast prebuilt Python/PyTorch runtime with automatic official uv and native venv fallbacks."""
    env_key = WEBUI_REGISTRY[ui]["python_env"]
    spec = PYTHON_ENVS[env_key]
    env_dir: Path = Path(spec["path"])
    version: str = spec["version"]
    marker = env_dir / ENV_READY_MARKER
    wants_xformers = "--xformers" in str(WEBUI_REGISTRY[ui].get("default_args", ""))

    custom_mirror = os.environ.get("DIFFUSIONLAB_ENV_MIRROR", "").strip().rstrip("/")
    raw_archives: list[str] = list(spec.get("archives") or [])
    if custom_mirror and raw_archives:
        archives = [f"{custom_mirror}/{Path(url).name}" for url in raw_archives]
    else:
        archives = [url for url in raw_archives if url.startswith(("http://", "https://"))]

    if _env_python_bin(env_dir).exists() and marker.exists():
        existing_mode = ""
        try:
            existing_mode = str(json.loads(marker.read_text(encoding="utf-8")).get("mode", "")).lower()
        except Exception:
            existing_mode = ""
        ok, reason, probed = _verify_python_env(env_dir, require_torch=False, require_cuda_if_gpu=False)
        stale_uv_upgrade = bool(archives) and not native_fallback and existing_mode == "uv" and wants_xformers and not probed.get("has_xformers")
        if ok and not stale_uv_upgrade:
            _write_env_ready_marker(env_dir, mode=existing_mode or "prebuilt", info=probed)
            log_ok(f"Python {version} environment ready ({env_dir})")
            activate_python_env(ui)
            return True
        detail = "xFormers/mslk incomplete in previous uv runtime" if stale_uv_upgrade else reason
        log_warn(f"Existing runtime at {env_dir} failed verification ({detail}); reinstalling.")
        shutil.rmtree(env_dir, ignore_errors=True)
    elif env_dir.exists():
        log_warn(f"Removing incomplete runtime at {env_dir} from an interrupted install")
        shutil.rmtree(env_dir, ignore_errors=True)

    ensure_system_packages()

    if native_fallback:
        ok = _install_native_venv(env_dir, target_version=version)
        if ok:
            activate_python_env(ui)
            log_ok(f"Native Python environment ready ({env_dir})")
        return ok

    log_info(f"Installing Python {version} runtime for {ui}")
    _cleanup_unused_python_envs(env_dir)
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    runtime_ready = False
    if archives:
        work_dir = Path("/tmp/.diffusionlab-dl")
        extracted_ok = True
        for archive_url in archives:
            if _stream_extract_lz4_tar(archive_url, TMP_DIR):
                continue
            work_dir.mkdir(parents=True, exist_ok=True)
            archive_name = Path(archive_url).name
            archive_path = work_dir / archive_name
            if not download_url(archive_url, dest_dir=work_dir, filename=archive_name):
                extracted_ok = False
                break
            ok = _extract_lz4_tar(archive_path, TMP_DIR)
            archive_path.unlink(missing_ok=True)
            if not ok:
                extracted_ok = False
                break
        if work_dir.exists():
            shutil.rmtree(work_dir, ignore_errors=True)
        if extracted_ok:
            ok, reason, info = _verify_python_env(env_dir, require_torch=True, require_cuda_if_gpu=True)
            if ok:
                _write_env_ready_marker(env_dir, mode="prebuilt", info=info)
                runtime_ready = True
            else:
                log_warn(f"Prebuilt runtime check failed ({reason}); building official uv runtime.")
                shutil.rmtree(env_dir, ignore_errors=True)

    if not runtime_ready:
        torch_pkgs = tuple(spec.get("torch_packages") or ("torch", "torchvision", "torchaudio"))
        uv_ver = ".".join(version.split(".")[:2])
        uv_ok, _ = _install_uv_managed_env(ui, env_dir, target_version=uv_ver, torch_packages=torch_pkgs)
        if uv_ok:
            runtime_ready = True

    if not runtime_ready:
        if not _install_native_venv(env_dir, target_version=version):
            log_error("Failed to provision Python runtime environment.")
            return False

    activate_python_env(ui)

    log_ok(f"Python {version} runtime ready")
    return True


def activate_python_env(ui: str) -> None:
    """Expose the WebUI Python bin/ in PATH without polluting host kernel sys.path/PYTHONPATH."""
    env_dir = get_python_env_dir(ui)
    if not env_dir.exists():
        return

    bin_dir = str(env_dir / "bin")
    managed_bins = {str(Path(cfg["path"]) / "bin") for cfg in PYTHON_ENVS.values()}

    cur_parts = [p for p in os.environ.get("PATH", "").split(os.pathsep) if p and p not in managed_bins]
    os.environ["PATH"] = os.pathsep.join([bin_dir, *cur_parts])


def build_webui_subprocess_env(ui: str, base_env: dict[str, str] | None = None) -> dict[str, str]:
    """Build a clean environment dict for launching a WebUI in its own isolated Python runtime."""
    env = dict(base_env or os.environ)
    env_dir = get_python_env_dir(ui)
    managed_bins = {str(Path(cfg["path"]) / "bin") for cfg in PYTHON_ENVS.values()}
    managed_roots = tuple(str(Path(cfg["path"])) for cfg in PYTHON_ENVS.values())

    # Remove any cross-version managed site-packages from PYTHONPATH
    pypath_parts = [
        p
        for p in env.get("PYTHONPATH", "").split(os.pathsep)
        if p and not any(p.startswith(root) for root in managed_roots)
    ]
    if env_dir.exists():
        bin_dir = str(env_dir / "bin")
        path_parts = [p for p in env.get("PATH", "").split(os.pathsep) if p and p not in managed_bins]
        env["PATH"] = os.pathsep.join([bin_dir, *path_parts])

        lib_dir = env_dir / "lib"
        site_packages = next(lib_dir.glob("python*/site-packages"), None) if lib_dir.exists() else None
        if site_packages is not None:
            pypath_parts.insert(0, str(site_packages))

    if pypath_parts:
        env["PYTHONPATH"] = os.pathsep.join(pypath_parts)
    else:
        env.pop("PYTHONPATH", None)

    # Override Colab/Jupyter inline matplotlib backend so isolated runtimes never require matplotlib_inline
    env["MPLBACKEND"] = "agg"
    return env


def install_dotnet_for_swarm(webui_dir: Path) -> bool:
    """Install .NET 10.0 and 8.0 runtimes required by SwarmUI."""
    dotnet_root = Path.home() / ".dotnet"
    dotnet_bin = dotnet_root / "dotnet"

    if dotnet_bin.exists():
        check = subprocess.run(
            [str(dotnet_bin), "--list-sdks"],
            capture_output=True,
            text=True,
        )
        if check.returncode == 0 and "10.0" in check.stdout:
            os.environ["DOTNET_ROOT"] = str(dotnet_root)
            if str(dotnet_root) not in os.environ.get("PATH", ""):
                os.environ["PATH"] = f"{dotnet_root}:{os.environ.get('PATH', '')}"
            log_ok(".NET 10 SDK already installed")
            return True

    log_info("Installing .NET 10 & 8 SDK for SwarmUI")
    installer = webui_dir / "launchtools" / "linux-dotnet-install.sh"
    if installer.exists():
        installer.chmod(installer.stat().st_mode | stat.S_IEXEC)
        rc = _run_quiet(f'bash "{installer}" "{dotnet_root}"')
    else:
        script = TMP_DIR / "dotnet-install.sh"
        _run_quiet(f'curl -sLo "{script}" https://dot.net/v1/dotnet-install.sh')
        script.chmod(0o755)
        rc1 = _run_quiet(f'bash "{script}" --channel 10.0 --install-dir "{dotnet_root}"')
        rc2 = _run_quiet(f'bash "{script}" --channel 8.0 --install-dir "{dotnet_root}"')
        script.unlink(missing_ok=True)
        rc = rc1 or rc2

    if rc == 0 and dotnet_bin.exists():
        os.environ["DOTNET_ROOT"] = str(dotnet_root)
        if str(dotnet_root) not in os.environ.get("PATH", ""):
            os.environ["PATH"] = f"{dotnet_root}:{os.environ.get('PATH', '')}"
        log_ok(".NET SDK ready")
        return True

    log_warn("Automatic .NET installation reported an error; SwarmUI may attempt to install on launch.")
    return False


def install_tunnel_binaries(repo_dir: Path, bin_dir: Path = Path("/usr/local/bin")) -> None:
    """Install cloudflared, zrok2 (v2.0.12), ngrok, and gradio-tun wrapper."""
    try:
        bin_dir.mkdir(parents=True, exist_ok=True)
        probe = bin_dir / ".diffusionlab_write_test"
        probe.touch()
        probe.unlink(missing_ok=True)
    except OSError:
        bin_dir = Path.home() / ".local" / "bin"
        bin_dir.mkdir(parents=True, exist_ok=True)

    min_binary_bytes = 65536
    for name, cfg in TUNNEL_BINARIES.items():
        target = bin_dir / cfg["bin"]
        marker = bin_dir / f".{name}-{cfg.get('version', 'latest')}"
        if target.exists() and marker.exists() and target.stat().st_size >= min_binary_bytes:
            continue

        url = cfg["url"]
        if cfg["type"] == "binary":
            rc = _run_quiet(f'curl -fsSL -o "{target}" "{url}"')
            if rc == 0 and target.exists() and target.stat().st_size >= min_binary_bytes:
                target.chmod(0o755)
                marker.touch()
            else:
                target.unlink(missing_ok=True)
                marker.unlink(missing_ok=True)
                log_warn(f"Could not install tunnel binary '{name}' from {url}")
        elif cfg["type"] == "tar.gz":
            archive = TMP_DIR / Path(url).name
            rc = _run_quiet(f'curl -fsSL -o "{archive}" "{url}" && tar -xzf "{archive}" -C "{bin_dir}"')
            archive.unlink(missing_ok=True)
            if rc == 0 and target.exists() and target.stat().st_size >= min_binary_bytes:
                target.chmod(0o755)
                marker.touch()
            else:
                target.unlink(missing_ok=True)
                marker.unlink(missing_ok=True)
                log_warn(f"Could not install tunnel archive '{name}' from {url}")

    gradio_script = repo_dir / "core" / "gradio_tunnel.py"
    gradio_wrapper = bin_dir / "gradio-tun"
    if gradio_script.exists():
        wrapper_code = f'#!/usr/bin/env bash\nexec env -u PYTHONPATH "{sys.executable}" "{gradio_script}" "$@"\n'
        gradio_wrapper.write_text(wrapper_code, encoding="utf-8")
        gradio_wrapper.chmod(0o755)

    if str(bin_dir) not in os.environ.get("PATH", "").split(os.pathsep):
        os.environ["PATH"] = f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"


def patch_installed_extensions(extensions_dir: Path) -> int:
    """Apply idempotent compatibility fixes to known upstream extension bugs on symlinked Drive models."""
    if not extensions_dir.is_dir():
        return 0

    patched = 0

    # Fix gutris1/sd_civitai_extension crash on symlinked models outside WebUI root:
    # `except ValueError: fullname = path.name` stores a str then calls `fullname.with_suffix('')`.
    civitai_lib = extensions_dir / "sd_civitai_extension" / "civitai" / "lib.py"
    if civitai_lib.is_file():
        try:
            src = civitai_lib.read_text(encoding="utf-8")
            old = "except ValueError: fullname = path.name"
            new = "except ValueError: fullname = Path(path.name)"
            if old in src:
                civitai_lib.write_text(src.replace(old, new, 1), encoding="utf-8")
                patched += 1
        except OSError:
            pass

    # Prevent sd-webui-supermerger-forgeneo-anima from downgrading diffusers==0.31.0 and forcing
    # Forge-Neo to reinstall diffusers==0.37.1 on every startup (~35s wasted per launch).
    supermerger_install = extensions_dir / "sd-webui-supermerger-forgeneo-anima" / "install.py"
    if supermerger_install.is_file():
        try:
            src = supermerger_install.read_text(encoding="utf-8")
            old = '"diffusers==0.31.0"'
            new = '"diffusers>=0.31.0"'
            if old in src:
                supermerger_install.write_text(src.replace(old, new, 1), encoding="utf-8")
                patched += 1
        except OSError:
            pass

    # Default ADetailer-Neo to 8 tabs instead of 4 so all slots are ready immediately in Forge-Neo.
    adetailer_neo = extensions_dir / "ADetailer-Neo" / "scripts" / "adetailer.py"
    if adetailer_neo.is_file():
        try:
            src = adetailer_neo.read_text(encoding="utf-8")
            updated = src
            updated = updated.replace('opts.data.get("ad_max_models", 2)', 'opts.data.get("ad_max_models", 8)')
            updated = re.sub(
                r'("ad_max_models",\s*shared\.OptionInfo\(\s*default=)4,',
                r"\g<1>8,",
                updated,
                count=1,
            )
            if updated != src:
                adetailer_neo.write_text(updated, encoding="utf-8")
                patched += 1
        except OSError:
            pass

    return patched
