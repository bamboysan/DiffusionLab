"""IPython startup hook: restores DiffusionLab paths, Python env, and magics across restarts."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys


def _find_repo_dir() -> Path | None:
    env_repo = os.environ.get("DIFFUSIONLAB_REPO_DIR")
    if env_repo and Path(env_repo).exists():
        return Path(env_repo)

    for home in (Path("/content"), Path("/kaggle/working"), Path.home()):
        state_file = home / ".diffusionlab-state" / "state.json"
        if state_file.exists():
            try:
                repo = json.loads(state_file.read_text(encoding="utf-8")).get("repo_dir")
                if repo and Path(repo).exists():
                    return Path(repo)
            except Exception:
                pass
        candidate = home / ".diffusionlab"
        if (candidate / "core").exists():
            return candidate
    return None


def bootstrap() -> None:
    repo_dir = _find_repo_dir()
    if repo_dir is None:
        return

    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))

    from core.downloader import register_download_magics
    from core.env import activate_python_env
    from core.paths import export_paths_to_ipython, load_state
    from core.utils import register_utility_magics

    state = load_state()
    ui = state.get("ui")
    if ui:
        activate_python_env(ui)
        export_paths_to_ipython(ui)

    for extra_bin in (Path.home() / ".local" / "bin", Path.home() / ".cargo" / "bin", Path("/usr/local/bin")):
        if extra_bin.exists() and str(extra_bin) not in os.environ.get("PATH", "").split(os.pathsep):
            os.environ["PATH"] = f"{extra_bin}{os.pathsep}{os.environ.get('PATH', '')}"

    dotnet_root = Path.home() / ".dotnet"
    if dotnet_root.exists():
        os.environ.setdefault("DOTNET_ROOT", str(dotnet_root))
        if str(dotnet_root) not in os.environ.get("PATH", "").split(os.pathsep):
            os.environ["PATH"] = f"{dotnet_root}{os.pathsep}{os.environ.get('PATH', '')}"

    register_download_magics()
    register_utility_magics()


bootstrap()
