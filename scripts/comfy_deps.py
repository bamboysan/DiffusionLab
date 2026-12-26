"""Safe ComfyUI custom-node dependency resolver (PEP 508 aware, preserves Torch/CUDA pins)."""

from __future__ import annotations

import hashlib
import importlib
from importlib.metadata import PackageNotFoundError, distribution
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys

PROTECTED_PACKAGES = {
    "torch",
    "torchvision",
    "torchaudio",
    "xformers",
    "triton",
    "nvidia-cuda-runtime-cu12",
    "nvidia-cuda-runtime-cu13",
}


def _strip_comment(line: str) -> str:
    """Strip pip-style comments (# at start of line or preceded by whitespace outside quotes)
    without truncating URL fragments such as #egg= or #subdirectory=."""
    quote: str | None = None
    for idx, ch in enumerate(line):
        if ch in ("'", '"'):
            if quote is None:
                quote = ch
            elif quote == ch:
                quote = None
        elif ch == "#" and quote is None:
            if idx == 0 or line[idx - 1].isspace():
                return line[:idx].strip()
    return line.strip()


def _normalize_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower().strip()


def _eval_fallback_marker(marker_expr: str) -> bool:
    """Evaluate common PEP 508 platform markers when `packaging` is not installed."""
    env = {
        "sys_platform": sys.platform,
        "os_name": os.name,
        "platform_system": platform.system(),
    }
    m = re.match(
        r"^\s*(sys_platform|os_name|platform_system)\s*(==|!=)\s*['\"]([^'\"]+)['\"]\s*$",
        marker_expr,
    )
    if not m:
        return True
    var, op, expected = m.groups()
    actual = env[var]
    return (actual == expected) if op == "==" else (actual != expected)


def _marker_allows(marker_expr: str) -> bool:
    expr = marker_expr.strip()
    if not expr:
        return True
    try:
        from packaging.markers import Marker

        return bool(Marker(expr).evaluate())
    except Exception:
        return _eval_fallback_marker(expr)


_PEP508_MARKER_SPLIT_RE = re.compile(
    r"\s*;\s*(?=(?:sys_platform|os_name|platform_\w+|python_\w+|implementation_\w+|extra)\b)"
)


def parse_requirement_line(raw_line: str) -> dict[str, str | bool | None]:
    """Parse a single requirements.txt line safely, handling PEP 508 markers and git URLs."""
    line = _strip_comment(raw_line)
    if not line:
        return {"kind": "skip", "raw": ""}

    if line.startswith(("-r ", "--requirement ", "-c ", "--constraint ", "--extra-index-url", "--find-links", "-f ", "--index-url")):
        return {"kind": "pip_flag", "raw": line}

    if "git+" in line or re.search(r"(?:^|[\s@])https?://", line):
        marker_parts = _PEP508_MARKER_SPLIT_RE.split(line, maxsplit=1)
        if len(marker_parts) == 2 and not _marker_allows(marker_parts[1]):
            return {"kind": "skip", "raw": line}
        clean_req = marker_parts[0].strip()
        return {"kind": "git", "raw": clean_req, "name": _extract_git_pkg_name(clean_req)}

    try:
        from packaging.requirements import Requirement

        req = Requirement(line)
        if req.marker and not req.marker.evaluate():
            return {"kind": "skip", "raw": line}
        return {
            "kind": "pypi",
            "raw": line,
            "name": req.name,
            "specifier": str(req.specifier),
        }
    except Exception:
        parts = line.split(";", 1)
        if len(parts) == 2 and not _marker_allows(parts[1]):
            return {"kind": "skip", "raw": line}
        base = parts[0].strip()
        base = re.sub(r"\[[^\]]+\]", "", base)
        match = re.match(r"^([A-Za-z0-9_.-]+)(.*)$", base)
        if not match:
            return {"kind": "skip", "raw": line}
        return {
            "kind": "pypi",
            "raw": line,
            "name": match.group(1).strip(),
            "specifier": match.group(2).strip(),
        }


def _extract_git_pkg_name(spec: str) -> str | None:
    direct = re.match(r"^([A-Za-z0-9_.-]+)(?:\[[^\]]*\])?\s*@\s*(.+)$", spec)
    if direct:
        return direct.group(1).strip()

    egg_match = re.search(r"[#&]egg=([^&\s;]+)", spec)
    if egg_match:
        return egg_match.group(1).strip()

    clean_url = spec.split("#", 1)[0].split("?", 1)[0].rstrip("/")
    gh_archive = re.search(r"github\.com/[^/]+/([^/]+?)(?:\.git)?/archive/", clean_url)
    if gh_archive:
        return gh_archive.group(1).strip()

    basename = clean_url.rsplit("/", 1)[-1]
    if basename.lower().endswith(".whl") and "-" in basename:
        return basename.split("-", 1)[0].strip()
    for archive_ext in (".tar.gz", ".tgz", ".zip"):
        if basename.lower().endswith(archive_ext):
            stem = basename[: -len(archive_ext)]
            stem = re.sub(r"-v?\d+(?:\.\d+)*[A-Za-z0-9._-]*$", "", stem)
            return stem.strip() or None

    match = re.search(r"/([^/@]+?)(?:\.git)?(?:@[^/]+)?$", clean_url)
    return match.group(1) if match else None


def is_pypi_satisfied(name: str, specifier: str = "") -> bool:
    norm = _normalize_name(name)
    try:
        installed_ver = distribution(name).version
    except PackageNotFoundError:
        try:
            installed_ver = distribution(norm).version
        except PackageNotFoundError:
            return False

    if norm in PROTECTED_PACKAGES:
        return True

    if not specifier:
        return True

    try:
        from packaging.specifiers import SpecifierSet
        from packaging.version import Version

        return Version(installed_ver) in SpecifierSet(specifier)
    except Exception:
        return True


def is_git_pkg_installed(name: str | None) -> bool:
    if not name:
        return False
    variants = {name, name.lower(), name.replace("-", "_"), name.lower().replace("-", "_")}
    for variant in variants:
        try:
            distribution(variant)
            return True
        except PackageNotFoundError:
            pass
        try:
            importlib.import_module(variant)
            return True
        except Exception:
            continue
    return False


def _pip_install(packages: list[str], cwd: Path | None = None) -> bool:
    if not packages:
        return True
    use_uv = shutil.which("uv") is not None
    if use_uv:
        cmd = ["uv", "pip", "install", "--python", sys.executable, "--quiet", *packages]
        proc = subprocess.run(
            cmd,
            cwd=str(cwd) if cwd else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode == 0:
            return True
    cmd = [sys.executable, "-m", "pip", "install", "-q", *packages]
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        print(f"[WARN] Dependency install issue ({' '.join(packages[:2])}):")
        for err_line in proc.stdout.splitlines()[-3:]:
            print(f"  {err_line}")
        return False
    return True


def install_requirements_file(req_file: Path) -> None:
    if not req_file.exists():
        return

    missing: list[str] = []
    for raw in req_file.read_text(encoding="utf-8", errors="ignore").splitlines():
        parsed = parse_requirement_line(raw)
        kind = parsed["kind"]
        if kind == "skip":
            continue
        if kind == "pip_flag":
            continue
        if kind == "git":
            if not is_git_pkg_installed(str(parsed.get("name") or "")):
                missing.append(str(parsed["raw"]))
            continue
        if kind == "pypi":
            name = str(parsed.get("name") or "")
            spec = str(parsed.get("specifier") or "")
            if _normalize_name(name) in PROTECTED_PACKAGES and is_pypi_satisfied(name):
                continue
            if not is_pypi_satisfied(name, spec):
                missing.append(str(parsed["raw"]))

    if not missing:
        return

    print(f"[DEPS] Installing {len(missing)} package(s) from {req_file.parent.name}/{req_file.name}")
    if not _pip_install(missing, cwd=req_file.parent):
        for single in missing:
            _pip_install([single], cwd=req_file.parent)


def run_install_script(script_path: Path) -> None:
    if not script_path.exists():
        return
    print(f"[DEPS] Running {script_path.parent.name}/install.py")
    proc = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=str(script_path.parent),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        print(f"[WARN] {script_path.parent.name}/install.py exited with code {proc.returncode}")


def compute_deps_fingerprint(root: Path) -> str:
    """Hash main requirements and active custom node requirements/installers for auto-caching."""
    h = hashlib.sha256()
    main_req = root / "requirements.txt"
    if main_req.exists():
        st = main_req.stat()
        h.update(f"main:{st.st_size}:{int(st.st_mtime)}".encode("utf-8"))

    nodes_dir = root / "custom_nodes"
    if nodes_dir.exists():
        for node in sorted(nodes_dir.iterdir()):
            if not node.is_dir() or node.name.startswith(".") or node.name.endswith(".disabled") or node.name == "__pycache__":
                continue
            h.update(f"node:{node.name}".encode("utf-8"))
            for rel in ("requirements.txt", "install.py"):
                f = node / rel
                if f.exists():
                    st = f.stat()
                    h.update(f"{node.name}/{rel}:{st.st_size}:{int(st.st_mtime)}".encode("utf-8"))
    return h.hexdigest()


def check_comfyui_dependencies(comfy_root: Path | None = None, force: bool = False) -> None:
    root = (comfy_root or Path.cwd()).resolve()
    cache_file = root / ".diffusionlab_deps.hash"
    fingerprint = compute_deps_fingerprint(root)

    if not force and cache_file.exists():
        try:
            if cache_file.read_text(encoding="utf-8").strip() == fingerprint:
                print("[OK] ComfyUI dependencies unchanged (cached)")
                return
        except OSError:
            pass

    main_req = root / "requirements.txt"
    if main_req.exists():
        install_requirements_file(main_req)

    nodes_dir = root / "custom_nodes"
    if nodes_dir.exists():
        for node in sorted(nodes_dir.iterdir()):
            if not node.is_dir():
                continue
            if node.name.startswith(".") or node.name.endswith(".disabled") or node.name == "__pycache__":
                continue
            install_requirements_file(node / "requirements.txt")
            run_install_script(node / "install.py")

    try:
        cache_file.write_text(fingerprint, encoding="utf-8")
    except OSError:
        pass
    print("[OK] ComfyUI dependencies verified")


if __name__ == "__main__":
    force_flag = "--force" in sys.argv
    pos = [a for a in sys.argv[1:] if not a.startswith("-")]
    target = Path(pos[0]) if pos else Path.cwd()
    check_comfyui_dependencies(target, force=force_flag)
