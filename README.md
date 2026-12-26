<div align="center">

# DiffusionLab

**Cloud Workbench & Resilient Launcher for Generative AI WebUIs**

[![Open in Colab](https://img.shields.io/badge/Google_Colab-Open_Notebook-2563eb?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/bamboysan/DiffusionLab/blob/main/notebook/DiffusionLab_Colab.ipynb)

[![CI](https://img.shields.io/github/actions/workflow/status/bamboysan/DiffusionLab/ci.yml?branch=main&style=flat-square&label=CI&labelColor=111827)](https://github.com/bamboysan/DiffusionLab/actions/workflows/ci.yml)
[![WebUIs](https://img.shields.io/badge/WebUIs-10_Supported-1f2937?style=flat-square&labelColor=111827)](#supported-webuis)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.12.1_%7C_CUDA_13.0-1f2937?style=flat-square&labelColor=111827)](https://github.com/bamboysan/DiffusionLab)
[![Python](https://img.shields.io/badge/Python-3.10--3.13-1f2937?style=flat-square&labelColor=111827)](https://github.com/bamboysan/DiffusionLab)
[![Last Commit](https://img.shields.io/github/last-commit/bamboysan/DiffusionLab?style=flat-square&color=1f2937&labelColor=111827)](https://github.com/bamboysan/DiffusionLab/commits/main)
[![Stars](https://img.shields.io/github/stars/bamboysan/DiffusionLab?style=flat-square&color=1f2937&labelColor=111827)](https://github.com/bamboysan/DiffusionLab/stargazers)
[![License](https://img.shields.io/github/license/bamboysan/DiffusionLab?style=flat-square&color=1f2937&labelColor=111827)](LICENSE)

</div>

---

## Overview

**DiffusionLab** is a clean, modular runtime manager for launching and maintaining 10 open-source Generative AI WebUIs on **Google Colab** and **Kaggle**. It is engineered for long, uninterrupted sessions: isolated per-WebUI Python runtimes, self-healing multi-tunnel failover, native Colab form downloads with persistent Drive presets, automatic Google Drive folder & settings synchronization, and verified up-to-date extension manifests.

## Quick Start

1. Open [DiffusionLab_Colab.ipynb](https://colab.research.google.com/github/bamboysan/DiffusionLab/blob/main/notebook/DiffusionLab_Colab.ipynb) in Google Colab and select a GPU runtime (`T4`, `L4`, or `A100`).
2. Run **Cell 1 (Setup)** — select your WebUI, enable Google Drive sync, and optionally add tokens (or configure Colab Secrets `CIVITAI_API_KEY` / `HF_TOKEN`).
3. Run **Cell 2 (Download Models)** — paste one or more comma-separated URLs into any native form field, or load your saved `downloads.json` preset from Drive.
4. Run **Cell 3 (Launch)** — open the primary **Cloudflared** or backup **Gradio / Pinggy** URL.

## Supported WebUIs

| WebUI | Upstream Repository | Branch | Default Port | Default Launch Arguments |
| --- | --- | --- | --- | --- |
| **Forge-Neo** | `Haoming02/sd-webui-forge-classic` | `neo` | `7860` | `--xformers --cuda-malloc --cuda-stream` |
| **ComfyUI** | `Comfy-Org/ComfyUI` | `master` | `8188` | `--dont-print-server --use-pytorch-cross-attention` |
| **ReForge** | `Panchovix/stable-diffusion-webui-reForge` | `main` | `7860` | `--xformers --cuda-stream` |
| **Forge-Classic** | `Haoming02/sd-webui-forge-classic` | `classic` | `7860` | `--xformers --cuda-stream --persistent-patches` |
| **SwarmUI** | `mcmonkeyprojects/SwarmUI` | `master` | `7801` | `--launch_mode none --host 127.0.0.1` |
| **SD.Next** | `vladmandic/sdnext` | `master` | `7860` | `--use-cuda --insecure` |
| **Fooocus** | `lllyasviel/Fooocus` | `main` | `7865` | `--port 7865 --theme dark` |
| **Forge** | `lllyasviel/stable-diffusion-webui-forge` | `main` | `7860` | `--disable-xformers --opt-sdp-attention --cuda-stream` |
| **A1111** | `AUTOMATIC1111/stable-diffusion-webui` | `master` | `7860` | `--xformers` |
| **ReForge-old** | `Panchovix/stable-diffusion-webui-reForge` | `main-pre-newbackend` | `7860` | `--xformers --cuda-stream` |

## Key Engineering Highlights

- **Single-Clone Architecture:** Clones this repository once into `.diffusionlab`; all configs, themes, and verified extension lists are loaded locally with zero redundant HTTP calls.
- **Isolated Runtimes & Native Fallback:** Provisions prebuilt PyTorch 2.12.1 + CUDA 13.0 environments per WebUI without polluting Colab's host kernel ABI, with automatic `uv`/venv fallback, `ffmpeg` for video workflows, `.NET 10 + 8` for SwarmUI, and `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` for legacy WebUIs.
- **Self-Healing Multi-Tunnel Watchdog:** `Auto` mode exposes the running WebUI simultaneously via **Cloudflared** (primary), **Gradio** (backup 1), and **Pinggy** (backup 2). If a single tunnel disconnects or expires, only that tunnel reconnects automatically while the WebUI and sibling URLs stay online.
- **Native Colab Form Downloader & Drive Presets:** Paste multiple URLs per category (`URL1, URL2`, optional custom filename via `URL | filename.safetensors`), save reusable presets to `MyDrive/DiffusionLab/downloads.json`, skip already-downloaded files, and resume interrupted transfers automatically (`aria2c -c`).
- **Persistent Settings & Manual Drive Uploads:** Automatically provisions all model folders in Google Drive, refreshes symlinks on Setup, Download, and Launch so manually uploaded files are always detected, and continuously syncs WebUI settings (`config.json`, `ui-config.json`, `styles.csv`, ComfyUI `user/`, SwarmUI `Data/`, Fooocus `config.txt`) every 30 seconds.
- **Colab Secrets Integration:** Automatically reads `CIVITAI_API_KEY` and `HF_TOKEN` from Google Colab Secrets (`google.colab.userdata`) when form inputs are left blank.
- **Auto-Cached ComfyUI Dependency Resolver:** PEP 508 aware, hashes `requirements.txt` and `custom_nodes/` to skip unchanged runs automatically, preserves pinned Torch/CUDA/xFormers wheels, and executes `install.py` inside each node's directory.

## Google Drive Layout

Enabling `Google_Drive` creates and synchronizes the following layout under `MyDrive/<Drive_Folder>/`:

```text
MyDrive/DiffusionLab/
├── checkpoints/       # Checkpoints (downloaded or uploaded manually)
├── loras/             # LoRA weights
├── vae/               # VAEs (includes default sdxl_vae.safetensors)
├── text_encoders/     # Text encoders (CLIP / T5 / Qwen)
├── controlnet/        # ControlNet & IP-Adapter models
├── adetailer/         # ADetailer / YOLO detector weights
├── upscalers/         # ESRGAN / upscaler weights (includes base upscalers)
├── embeddings/        # Textual inversion embeddings
├── unet/              # UNET weights
├── diffusion_models/  # Diffusion model weights
├── settings/          # Persistent per-WebUI config, UI defaults, styles, workflows
├── outputs/           # Generated images and videos
├── cache/             # WebUI cache
└── downloads.json     # Saved batch download preset (optional)
```

## Colab Secrets & Token Resolution

Tokens are optional and never written into source files. DiffusionLab resolves credentials in this order:

1. Form fields in **Cell 1 (Setup)**
2. Environment variables (`CIVITAI_API_KEY`, `HF_TOKEN`)
3. Local runtime state (`.diffusionlab-state/state.json`)
4. **Google Colab Secrets** (`CIVITAI_API_KEY` / `CIVITAI_KEY`, `HF_TOKEN` / `HF_READ_TOKEN`)

## Notebook Magics & Workspace Variables

After **Setup**, these variables and IPython magics are available in any cell:

- **Path Variables:** `$WebUI`, `$Models`, `$CKPT`, `$LORA`, `$VAE`, `$TE`, `$ControlNet`, `$ADetailer`, `$Upscalers`, `$Embeddings`, `$UNET`, `$CLIP`, `$DiffusionModels`, `$Extensions`, `$WebUI_Output`
- **Magics:** `%doctor`, `%download`, `%clone`, `%storage`, `%list_models`, `%tunnels`, `%sync_drive`, `%backup_settings`, `%clean_cache`, `%zip_output`, `%update_webui`, `%set_tokens`

## Project Structure

```text
DiffusionLab/
├── core/
│   ├── registry.py        # 10-WebUI registry, Python runtimes, default assets
│   ├── logger.py          # Centralized ANSI and structured logging helpers
│   ├── paths.py           # Environment detection, Colab Secrets, state & paths
│   ├── env.py             # System tools, isolated Python runtimes, .NET, tunnels
│   ├── downloader.py      # Civitai (.com/.red), HF, GDrive, GitHub, aria2c/curl
│   ├── tunnel.py          # Self-healing multi-tunnel watchdog
│   ├── gradio_tunnel.py   # Standalone Gradio FRP tunnel runner
│   ├── drive.py           # Google Drive provisioning, file links & settings sync
│   ├── encryption.py      # Optional Kaggle preview encryption
│   └── utils.py           # Interactive IPython utility magics
├── scripts/
│   ├── setup.py           # Unified installer CLI
│   ├── download_models.py # Native form batch downloader & preset manager
│   ├── launch.py          # Unified WebUI launcher with process-group cleanup
│   ├── startup.py         # IPython profile startup hook
│   └── comfy_deps.py      # Auto-cached ComfyUI dependency resolver
├── config/                # Minimal dark theme, CSS, and curated extension lists
├── notebook/
│   └── DiffusionLab_Colab.ipynb
├── tests/                 # Modular verification suites (integrity, downloader, drive, env, tunnel)
└── pyproject.toml         # Package metadata, pytest, ruff, and mypy configuration
```

## Verification

Run the automated test suite locally (via standalone runner or `pytest`):

```bash
python -W error::ResourceWarning tests/test_suite.py
```

## License

Released under the [MIT License](LICENSE).
