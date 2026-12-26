"""Runtime environment detection, persistent state, Colab Secrets, and workspace paths."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any

from core.registry import TMP_DIR, TMP_SUBDIRS, WEBUI_REGISTRY


def is_kaggle() -> bool:
    return "KAGGLE_DATA_PROXY_TOKEN" in os.environ or Path("/kaggle/working").exists()


def is_colab() -> bool:
    return (
        "COLAB_RELEASE_TAG" in os.environ
        or "COLAB_GPU" in os.environ
        or Path("/content").exists()
    )


def get_home_dir() -> Path:
    override = os.environ.get("DIFFUSIONLAB_HOME")
    if override:
        return Path(override)
    if is_kaggle():
        return Path("/kaggle/working")
    if is_colab():
        return Path("/content")
    return Path.cwd()


def get_repo_dir() -> Path:
    override = os.environ.get("DIFFUSIONLAB_REPO_DIR")
    if override:
        return Path(override)
    return Path(__file__).resolve().parent.parent


def get_state_dir(create: bool = True) -> Path:
    state_dir = get_home_dir() / ".diffusionlab-state"
    if create:
        state_dir.mkdir(parents=True, exist_ok=True)
    return state_dir


def get_state_file(create: bool = True) -> Path:
    return get_state_dir(create=create) / "state.json"


def load_state() -> dict[str, Any]:
    path = get_state_file(create=False)
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_state(updates: dict[str, Any]) -> dict[str, Any]:
    path = get_state_file(create=True)
    current = load_state()
    current.update(updates)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(current, indent=2), encoding="utf-8")
    os.replace(tmp, path)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    return current


def get_colab_secret(*names: str) -> str:
    """Safely read a secret from Google Colab userdata if available and granted."""
    try:
        from google.colab import userdata  # type: ignore

        for name in names:
            try:
                val = userdata.get(name)
                if val and str(val).strip():
                    return str(val).strip()
            except Exception:
                continue
    except Exception:
        pass
    return ""


def get_tokens() -> tuple[str, str]:
    """Return (civitai_key, hf_token) from env vars, runtime state, or Colab Secrets."""
    state = load_state()
    civitai_key = (
        os.environ.get("CIVITAI_API_KEY")
        or state.get("civitai_key")
        or get_colab_secret("CIVITAI_API_KEY", "CIVITAI_KEY")
        or ""
    ).strip()
    hf_token = (
        os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        or state.get("hf_token")
        or get_colab_secret("HF_TOKEN", "HF_READ_TOKEN", "HUGGINGFACE_TOKEN")
        or ""
    ).strip()
    return civitai_key, hf_token


def ensure_tmp_dirs(tmp_root: Path = TMP_DIR) -> None:
    tmp_root.mkdir(parents=True, exist_ok=True)
    for subdir in TMP_SUBDIRS:
        (tmp_root / subdir).mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class WorkspacePaths:
    ui: str
    home: Path
    repo: Path
    webui: Path
    models: Path
    output: Path
    extensions: Path
    embeddings: Path
    vae: Path
    ckpt: Path
    lora: Path
    upscalers: Path
    controlnet: Path
    adetailer: Path | None
    te: Path | None
    unet: Path | None
    clip: Path | None
    diffusion_models: Path | None
    facerestore: Path | None
    tmp_ckpt: Path
    tmp_lora: Path
    tmp_controlnet: Path

    def ensure_dirs(self) -> None:
        ensure_tmp_dirs()
        candidates = [
            self.models,
            self.output,
            self.extensions,
            self.embeddings,
            self.vae,
            self.ckpt,
            self.lora,
            self.upscalers,
            self.controlnet,
            self.adetailer,
            self.te,
            self.unet,
            self.clip,
            self.diffusion_models,
            self.facerestore,
        ]
        for path in candidates:
            if path is not None:
                path.mkdir(parents=True, exist_ok=True)

    def as_ipython_vars(self) -> dict[str, Path | None]:
        return {
            "HOME": self.home,
            "WebUI": self.webui,
            "Models": self.models,
            "WebUI_Output": self.output,
            "Extensions": self.extensions,
            "Embeddings": self.embeddings,
            "VAE": self.vae,
            "CKPT": self.ckpt,
            "LORA": self.lora,
            "Upscalers": self.upscalers,
            "ControlNet": self.controlnet,
            "ADetailer": self.adetailer,
            "TE": self.te,
            "UNET": self.unet,
            "CLIP": self.clip,
            "DiffusionModels": self.diffusion_models,
            "TMP_CKPT": self.tmp_ckpt,
            "TMP_LORA": self.tmp_lora,
            "TMP_ControlNet": self.tmp_controlnet,
        }


def resolve_paths(ui: str, home: Path | None = None, repo: Path | None = None) -> WorkspacePaths:
    if ui not in WEBUI_REGISTRY:
        raise KeyError(f"Unknown WebUI: {ui}")

    spec = WEBUI_REGISTRY[ui]
    home_dir = home or get_home_dir()
    repo_dir = repo or get_repo_dir()
    webui_dir = home_dir / spec["dir_name"]
    models_dir = webui_dir / spec["models_root"]
    mdirs = spec["model_dirs"]

    embeddings_dir = (
        models_dir / mdirs["embeddings"]
        if spec.get("embeddings_in_models", True)
        else webui_dir / mdirs["embeddings"]
    )

    def opt(key: str) -> Path | None:
        rel = mdirs.get(key)
        return (models_dir / rel) if rel else None

    return WorkspacePaths(
        ui=ui,
        home=home_dir,
        repo=repo_dir,
        webui=webui_dir,
        models=models_dir,
        output=webui_dir / spec["output_dir"],
        extensions=webui_dir / spec["extensions_dir"],
        embeddings=embeddings_dir,
        vae=models_dir / mdirs["vae"],
        ckpt=models_dir / mdirs["checkpoints"],
        lora=models_dir / mdirs["loras"],
        upscalers=models_dir / mdirs["upscalers"],
        controlnet=models_dir / mdirs["controlnet"],
        adetailer=opt("adetailer"),
        te=opt("text_encoders"),
        unet=opt("unet"),
        clip=opt("clip"),
        diffusion_models=opt("diffusion_models"),
        facerestore=opt("facerestore"),
        tmp_ckpt=TMP_DIR / "ckpt",
        tmp_lora=TMP_DIR / "lora",
        tmp_controlnet=TMP_DIR / "controlnet",
    )


def export_paths_to_ipython(ui: str | None = None) -> WorkspacePaths | None:
    """Publish path variables into the active IPython user namespace."""
    active_ui = ui or load_state().get("ui")
    if not active_ui or active_ui not in WEBUI_REGISTRY:
        return None

    paths = resolve_paths(active_ui)
    try:
        from IPython import get_ipython

        ip = get_ipython()
        if ip is not None:
            for key, value in paths.as_ipython_vars().items():
                if value is not None:
                    ip.user_ns[key] = value
                else:
                    ip.user_ns.pop(key, None)
    except Exception:
        pass
    return paths
