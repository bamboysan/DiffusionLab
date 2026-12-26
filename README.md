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
- **Fast runtimes with fallback:** Uses prebuilt PyTorch 2.12.1 + CUDA 13.0 runtimes with automatic `uv`/native venv fallback, `ffmpeg`, `.NET 10 + 8` for SwarmUI, and default SDXL VAE (`sdxl_vae.safetensors`) + core upscalers.
- **Interactive column-based downloader:** Cell 2 provides clean URL + optional filename rows per model category (`Checkpoints`, `LoRA`, `VAE`, `Text Encoders`, `ControlNet`, `ADetailer`, `Upscalers`, `Embeddings`, `UNET`, `Diffusion Models`, `Extensions`) with `+ Add` and `Remove` controls and a Local / Google Drive target selector.
- **Automatic Google Drive folders, manual uploads & persistent settings:** Cell 1 creates all component folders under `MyDrive/<Drive_Folder>/`, persists WebUI settings (`config.json`, `ui-config.json`, `styles.csv`, ComfyUI `user/`, SwarmUI `Data/`, Fooocus `config.txt`) with an automatic 30-second background sync watcher during launch, and skips re-downloading already stored models/VAE/upscalers across sessions.
- **Optional tokens:** Civitai API key and HuggingFace token are optional and stored in local runtime state (`.bamboy-state/state.json`), never injected into source files.
- **Auto-cached ComfyUI dependency resolver:** PEP 508 aware, fingerprints `requirements.txt` and `custom_nodes/` to skip redundant checks automatically, runs `install.py` in per-node directories, preserves pinned PyTorch/CUDA/xFormers wheels, and treats optional node errors as non-fatal warnings.
- **Self-healing multi-tunnel watchdog:** `Auto` mode runs Cloudflared (primary), Gradio (backup 1), and Pinggy (backup 2) simultaneously against the same local WebUI port. If any single tunnel drops or expires (such as Pinggy's 60-minute limit), only that tunnel auto-reconnects while the WebUI and backup URLs stay live without losing generation state.

## Google Drive Folder Structure

When `Google_Drive` is enabled in Setup, these folders are created automatically under `MyDrive/<Drive_Folder>/`:

```text
MyDrive/BamboyAI/
  checkpoints/       # Manual or downloaded checkpoints
  loras/             # Manual or downloaded LoRAs
  vae/               # Manual or downloaded VAEs
  text_encoders/     # Text encoders (CLIP / T5 / Qwen)
  controlnet/        # ControlNet & IP-Adapter weights
  adetailer/         # ADetailer / YOLO detector models
  upscalers/         # ESRGAN / upscaler weights
  embeddings/        # Textual inversion embeddings
  unet/              # UNET weights
  diffusion_models/  # Diffusion model weights
  settings/          # Persistent per-WebUI config, ui-config, styles, workflows
  outputs/           # Generated outputs
  cache/             # WebUI cache
```

## Notebook Variables & Magics

- **Paths:** `$WebUI`, `$Models`, `$CKPT`, `$LORA`, `$VAE`, `$TE`, `$ControlNet`, `$ADetailer`, `$Upscalers`, `$Embeddings`, `$UNET`, `$CLIP`, `$DiffusionModels`, `$Extensions`, `$WebUI_Output`, `$Download_UI`
- **Magics:** `%download`, `%clone`, `%storage`, `%list_models`, `%sync_drive`, `%backup_settings`, `%clean_cache`, `%zip_output`, `%update_webui`, `%set_tokens`

## Project Layout

```text
core/
  registry.py            # 10-WebUI registry, Python envs, default VAE & upscalers
  paths.py               # Environment detection, runtime state, workspace paths
  env.py                 # System deps, Python runtime + uv fallback, .NET, tunnels
  downloader.py          # Civitai / HuggingFace / GDrive / GitHub / curl downloader
  model_downloader_ui.py # Column-based interactive downloader widget (+ Add / Remove)
  tunnel.py              # Multi-tunnel process manager
  gradio_tunnel.py       # Self-contained Gradio FRP tunnel wrapper
  drive.py               # Google Drive provisioning & automatic symlink sync
  encryption.py          # Kaggle preview encryption helper
  utils.py               # Storage, model listing, Drive sync, cache, update, zip, tokens
scripts/
  setup.py               # Unified WebUI installer CLI
  launch.py              # Unified WebUI launcher CLI
  startup.py             # IPython startup hook
  comfy_deps.py          # Safe ComfyUI custom-node dependency resolver
config/                  # Minimal dark theme, CSS, and curated extension lists
notebook/                # Minimalist 4-cell Google Colab notebook
tests/                   # Automated test suite
```

## License

MIT License. See [LICENSE](LICENSE).
