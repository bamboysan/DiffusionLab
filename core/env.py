"""System package, Python environment, .NET runtime, and tunnel binary management."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys

from core.downloader import download_url, log_error, log_info, log_ok, log_warn
from core.paths import is_kaggle
from core.registry import PYTHON_ENVS, TMP_DIR, TUNNEL_BINARIES, WEBUI_REGISTRY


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


def get_python_executable(ui: str) -> str:
    env_dir = get_python_env_dir(ui)
    candidate = env_dir / "bin" / "python3"
    if candidate.exists():
        return str(candidate)
    return sys.executable


def _install_native_venv(env_dir: Path) -> bool:
    """Fallback: create a fast venv inheriting system PyTorch/CUDA packages."""
    log_warn(f"Prebuilt environment unavailable; creating native environment at {env_dir}")
    if env_dir.exists():
        shutil.rmtree(env_dir, ignore_errors=True)
    if shutil.which("uv"):
        rc = _run_quiet(f'uv venv --system-site-packages "{env_dir}"')
    else:
        rc = _run_quiet(f'"{sys.executable}" -m venv --system-site-packages "{env_dir}"')
    return rc == 0 and (env_dir / "bin" / "python3").exists()


def install_python_env(ui: str, native_fallback: bool = False) -> bool:
    """Install prebuilt Python + PyTorch + CUDA environment with automatic native fallback."""
    env_key = WEBUI_REGISTRY[ui]["python_env"]
    spec = PYTHON_ENVS[env_key]
    env_dir: Path = Path(spec["path"])
    version: str = spec["version"]

    if (env_dir / "bin" / "python3").exists():
        log_ok(f"Python {version} environment ready ({env_dir})")
        activate_python_env(ui)
        return True

    ensure_system_packages()

    if native_fallback:
        ok = _install_native_venv(env_dir)
        if ok:
            activate_python_env(ui)
            log_ok(f"Native Python environment ready ({env_dir})")
        return ok

    log_info(f"Installing Python {version} runtime for {ui}")
    _cleanup_unused_python_envs(env_dir)
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    work_dir = Path("/tmp/.diffusionlab-dl")
    work_dir.mkdir(parents=True, exist_ok=True)

    extracted_ok = True
    for archive_url in spec["archives"]:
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

    shutil.rmtree(work_dir, ignore_errors=True)

    if not extracted_ok or not (env_dir / "bin" / "python3").exists():
        if not _install_native_venv(env_dir):
            log_error("Failed to provision Python runtime environment.")
            return False

    activate_python_env(ui)

    if is_kaggle():
        _run_quiet("pip install -q ipywidgets jupyterlab_widgets --upgrade")
        _run_quiet("rm -f /usr/lib/python3.10/sitecustomize.py")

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

    for name, cfg in TUNNEL_BINARIES.items():
        target = bin_dir / cfg["bin"]
        marker = bin_dir / f".{name}-{cfg.get('version', 'latest')}"
        if target.exists() and marker.exists():
            continue

        url = cfg["url"]
        if cfg["type"] == "binary":
            rc = _run_quiet(f'curl -fsSL -o "{target}" "{url}"')
            if rc == 0 and target.exists():
                target.chmod(0o755)
                marker.touch()
            else:
                log_warn(f"Could not install tunnel binary '{name}' from {url}")
        elif cfg["type"] == "tar.gz":
            archive = TMP_DIR / Path(url).name
            rc = _run_quiet(f'curl -fsSL -o "{archive}" "{url}" && tar -xzf "{archive}" -C "{bin_dir}"')
            archive.unlink(missing_ok=True)
            if rc == 0 and target.exists():
                target.chmod(0o755)
                marker.touch()
            else:
                log_warn(f"Could not install tunnel archive '{name}' from {url}")

    gradio_script = repo_dir / "core" / "gradio_tunnel.py"
    gradio_wrapper = bin_dir / "gradio-tun"
    if gradio_script.exists():
        wrapper_code = f'#!/usr/bin/env bash\nexec env -u PYTHONPATH "{sys.executable}" "{gradio_script}" "$@"\n'
        gradio_wrapper.write_text(wrapper_code, encoding="utf-8")
        gradio_wrapper.chmod(0o755)

    if str(bin_dir) not in os.environ.get("PATH", "").split(":"):
        os.environ["PATH"] = f"{bin_dir}:{os.environ.get('PATH', '')}"
