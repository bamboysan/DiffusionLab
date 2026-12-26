# Bamboy Generative AI Web UI

[![Open in Colab](https://img.shields.io/badge/Colab-Open_Notebook-2563eb?style=flat-square&labelColor=111827)](https://colab.research.google.com/github/bamboysan/Bamboy-Generative-AI-WebUI/blob/main/notebook/Bamboy_Generative_AI_Colab.ipynb)
[![WebUIs](https://img.shields.io/badge/WebUIs-10_Supported-1f2937?style=flat-square&labelColor=111827)](#supported-webuis)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.12.1_%7C_CUDA_13.0-1f2937?style=flat-square&labelColor=111827)](https://github.com/bamboysan/Bamboy-Generative-AI-WebUI)
[![Python](https://img.shields.io/badge/Python-3.10--3.13-1f2937?style=flat-square&labelColor=111827)](https://github.com/bamboysan/Bamboy-Generative-AI-WebUI)
[![Last Commit](https://img.shields.io/github/last-commit/bamboysan/Bamboy-Generative-AI-WebUI?style=flat-square&color=1f2937&labelColor=111827)](https://github.com/bamboysan/Bamboy-Generative-AI-WebUI/commits/main)
[![Stars](https://img.shields.io/github/stars/bamboysan/Bamboy-Generative-AI-WebUI?style=flat-square&color=1f2937&labelColor=111827)](https://github.com/bamboysan/Bamboy-Generative-AI-WebUI/stargazers)
[![License](https://img.shields.io/github/license/bamboysan/Bamboy-Generative-AI-WebUI?style=flat-square&color=1f2937&labelColor=111827)](LICENSE)

Minimalist, modular cloud launcher for 10 Generative AI WebUIs on Google Colab and Kaggle.

## Supported WebUIs

| WebUI | Upstream | Branch | Default Port | Default Launch Args |
| --- | --- | --- | --- | --- |
| Forge-Neo | `Haoming02/sd-webui-forge-classic` | `neo` | `7860` | `--xformers --cuda-malloc --cuda-stream` |
| ComfyUI | `Comfy-Org/ComfyUI` | `master` | `8188` | `--dont-print-server --use-pytorch-cross-attention` |
| ReForge | `Panchovix/stable-diffusion-webui-reForge` | `main` | `7860` | `--xformers --cuda-stream` |
| Forge-Classic | `Haoming02/sd-webui-forge-classic` | `classic` | `7860` | `--xformers --cuda-stream --persistent-patches` |
| SwarmUI | `mcmonkeyprojects/SwarmUI` | `master` | `7801` | `--launch_mode none` |
| SD.Next | `vladmandic/sdnext` | `master` | `7860` | `--use-cuda --insecure` |
| Fooocus | `lllyasviel/Fooocus` | `main` | `7865` | `--port 7865 --theme dark` |
| Forge | `lllyasviel/stable-diffusion-webui-forge` | `main` | `7860` | `--disable-xformers --opt-sdp-attention --cuda-stream` |
| A1111 | `AUTOMATIC1111/stable-diffusion-webui` | `master` | `7860` | `--xformers` |
| ReForge-old | `Panchovix/stable-diffusion-webui-reForge` | `main-old` | `7860` | `--xformers --cuda-stream` |

## Key Features

- **Single-clone bootstrap:** Clones this repository once into `.bamboy` and uses local configs, themes, and extension manifests.
- **Fast runtimes with fallback:** Uses prebuilt PyTorch 2.12.1 + CUDA 13.0 runtimes with automatic `uv`/native venv fallback, `ffmpeg`, and `.NET 10 + 8` for SwarmUI.
- **Unified downloader (`%download`, `%clone`):** Supports Civitai (`civitai.com` and `civitai.red` with Bearer auth and preview/metadata sync), HuggingFace (with Xet retry and SHA256 lookup), Google Drive, GitHub, direct URLs, and `.txt` manifests.
- **Optional tokens:** Civitai API key and HuggingFace token are optional and stored locally in runtime state (`.bamboy-state/state.json`), never injected into source files.
- **Google Drive sync:** Automatically links `checkpoints`, `loras`, `vae`, `embeddings`, `text_encoders`, `controlnet`, `adetailer`, `upscalers`, `outputs`, and `cache` under `MyDrive/<Drive_Folder>/`.
- **Safe ComfyUI dependency resolver:** PEP 508 aware, runs `install.py` in per-node directories, preserves pinned PyTorch/CUDA/xFormers wheels, and treats optional node errors as non-fatal warnings.
- **Managed tunnels:** Cloudflared, Gradio, Pinggy, Ngrok, and Zrok v2.0.12 with thread-safe URL detection and clean shutdown.

## Notebook Variables & Magics

After running **Setup**, the following path variables and magics are available in every cell:

- **Paths:** `$WebUI`, `$Models`, `$CKPT`, `$LORA`, `$VAE`, `$TE`, `$ControlNet`, `$ADetailer`, `$Upscalers`, `$Embeddings`, `$UNET`, `$CLIP`, `$DiffusionModels`, `$Extensions`, `$WebUI_Output`, `$ControlNet_Widget`
- **Magics:** `%download`, `%clone`, `%storage`, `%list_models`, `%clean_cache`, `%zip_output`, `%update_webui`, `%set_tokens`

## Project Layout

```text
core/
  registry.py        # 10-WebUI registry, Python envs, base assets
  paths.py           # Environment detection, runtime state, workspace paths
  env.py             # System deps, Python runtime + uv fallback, .NET, tunnels
  downloader.py      # Civitai / HuggingFace / GDrive / GitHub / curl downloader
  tunnel.py          # Multi-tunnel process manager
  gradio_tunnel.py   # Self-contained Gradio FRP tunnel wrapper
  drive.py           # Google Drive mount & symlink sync
  encryption.py      # Kaggle preview encryption helper
  utils.py           # Storage, model listing, cache, update, zip, token magics
  controlnet/        # SD 1.5, SDXL, and Flux ControlNet catalog & widget
scripts/
  setup.py           # Unified WebUI installer CLI
  launch.py          # Unified WebUI launcher CLI
  startup.py         # IPython startup hook
  comfy_deps.py      # Safe ComfyUI custom-node dependency resolver
config/              # Minimal dark theme, CSS, and curated extension lists
notebook/            # Minimalist Google Colab notebook
tests/               # Automated test suite
```

## License

MIT License. See [LICENSE](LICENSE).
