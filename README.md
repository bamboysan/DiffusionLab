<div align="center">

<img alt="DiffusionLab" width="380" src="assets/header.svg"/>

**Cloud Workbench for Generative AI WebUIs**

[![Open in Colab](https://img.shields.io/badge/Google_Colab-Open_Notebook-f97316?style=flat-square&logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/bamboysan/DiffusionLab/blob/main/notebook/DiffusionLab_Colab.ipynb)
[![CI](https://img.shields.io/github/actions/workflow/status/bamboysan/DiffusionLab/ci.yml?branch=main&style=flat-square&label=CI&labelColor=111827)](https://github.com/bamboysan/DiffusionLab/actions/workflows/ci.yml)
[![WebUIs](https://img.shields.io/badge/WebUIs-10_Supported-1f2937?style=flat-square&labelColor=111827)](#supported-webuis)
[![Python](https://img.shields.io/badge/Python-3.10--3.13-1f2937?style=flat-square&labelColor=111827)](https://github.com/bamboysan/DiffusionLab)
[![Last Commit](https://img.shields.io/github/last-commit/bamboysan/DiffusionLab?style=flat-square&color=1f2937&labelColor=111827)](https://github.com/bamboysan/DiffusionLab/commits/main)
[![License](https://img.shields.io/github/license/bamboysan/DiffusionLab?style=flat-square&color=1f2937&labelColor=111827)](LICENSE)

[Quick Start](#quick-start) · [Supported WebUIs](#supported-webuis) · [Upscalers](#included-upscalers) · [Google Drive](#google-drive-layout) · [FAQ](#troubleshooting--faq) · [Contributing](CONTRIBUTING.md)

</div>

---

## Overview

**DiffusionLab** is a modular Google Colab workbench for installing, managing models in, and launching 10 open-source Generative AI WebUIs. It streams fast prebuilt Python + PyTorch CUDA runtimes (with automatic official `uv` + PyTorch and native venv fallbacks), keeps models and settings synchronized with Google Drive, and exposes running WebUIs through self-healing public tunnels.

## Highlights

- **10 WebUIs in One Notebook:** Switch between Forge-Neo, ComfyUI, ReForge, Forge-Classic, SwarmUI, SD.Next, Fooocus, Forge, A1111, and ReForge-old from a single dropdown.
- **Fast Isolated Runtimes with 3-Tier Resilience:** Streams prebuilt Python (`3.10`–`3.13`) + PyTorch + xFormers runtimes with live transfer progress so WebUIs launch in ~25 seconds, automatically falling back to an official `uv` + PyTorch build (or Colab native venv) if the mirror is unavailable or incompatible with the host GPU driver.
- **Forge-Neo Ready Out of the Box:** Pre-configured with **8 ADetailer tabs**, automatic `VERSION_UID` update handling, dark minimal Gradio theme, and automatic symlink/dependency compatibility patches.
- **Resilient Multi-Tunnel Access:** `Auto` mode launches **Cloudflared**, **Gradio**, and **Pinggy** simultaneously with clean colored console links. If one tunnel disconnects or expires, only that tunnel reconnects while the WebUI stays running.
- **Fast Batch Model Downloader & Presets:** Defaults to fast `Local (Session)` storage (or switch to `Google Drive`), supports comma-separated Civitai (`civitai.com` / `civitai.red`), HuggingFace, GitHub, and direct URLs (`URL | custom.safetensors`), and saves reusable presets to `downloads.json`.
- **Google Drive Sync & Colab Secrets:** Automatically creates organized Drive model folders, detects manually uploaded weights on launch, backs up WebUI settings every 30 seconds, and reads `CIVITAI_API_KEY` / `HF_TOKEN` from Google Colab Secrets.
- **Built-in Diagnostics:** Run **Cell 4 -> Doctor (Diagnostics)** anytime to inspect GPU, Python/CUDA status, free disk space, Drive links, and live tunnels.

## Quick Start

1. Open [DiffusionLab_Colab.ipynb](https://colab.research.google.com/github/bamboysan/DiffusionLab/blob/main/notebook/DiffusionLab_Colab.ipynb) in Google Colab and select a GPU runtime (`T4`, `L4`, or `A100`).
2. Run **Cell 1 (Setup)** — pick your WebUI, keep `Google_Drive` enabled to persist models and settings, and optionally set Colab Secrets (`CIVITAI_API_KEY` / `HF_TOKEN`).
3. Run **Cell 2 (Download Models)** — paste model URLs (defaults to `Local (Session)`, switch to `Google Drive` to persist) or load a saved preset.
4. Run **Cell 3 (Launch)** — open the primary **Cloudflared** or backup **Gradio / Pinggy** URL printed in the cell output.

## Supported WebUIs

| WebUI | Upstream Repository | Branch | Port | Default Launch Arguments |
| --- | --- | --- | :---: | --- |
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

## Included Upscalers

Installed automatically during Setup from original community repositories (with fallback mirrors where available):

| Model | Architecture | Best For |
| --- | --- | --- |
| `4xNomos2_hq_dat2.safetensors` | DAT2 | High-fidelity photographic & general detail |
| `4x-UltraSharpV2.pth` | ESRGAN | Crisp modern general upscaling |
| `4x-UltraSharp.pth` | ESRGAN | Classic balanced general upscaling |
| `4x-AnimeSharp.pth` | ESRGAN | Anime & sharp lineart |
| `RealESRGAN_x4plus_anime_6B.pth` | Real-ESRGAN | Lightweight fast anime upscaling |
| `4x_NMKD-Superscale-SP_178000_G.pth` | ESRGAN | Natural texture preservation |
| `4x_foolhardy_Remacri.pth` | ESRGAN | Organic & realistic photo textures |
| `4x-ClearRealityV1.pth` | SPAN | Ultra-fast clean upscaling |

## Google Drive Layout

Enabling `Google_Drive` provisions and synchronizes this folder structure under `MyDrive/<Drive_Folder>/`:

```text
MyDrive/DiffusionLab/
├── checkpoints/       # Checkpoints (downloaded or uploaded manually)
├── loras/             # LoRA weights
├── vae/               # VAEs (includes default sdxl_vae.safetensors)
├── text_encoders/     # Text encoders (CLIP / T5 / Qwen)
├── controlnet/        # ControlNet & IP-Adapter models
├── adetailer/         # ADetailer / YOLO detector weights
├── upscalers/         # ESRGAN / UltraSharp V2 / DAT2 / SPAN upscalers
├── embeddings/        # Textual inversion embeddings
├── unet/              # UNET weights
├── diffusion_models/  # Diffusion model weights
├── settings/          # Persistent per-WebUI config, UI defaults, styles, workflows
├── outputs/           # Generated images and videos
├── cache/             # WebUI cache
└── downloads.json     # Saved batch download preset (optional)
```

## Colab Secrets & Workspace Magics

Tokens are optional and never written into source files. DiffusionLab resolves credentials in this order:

1. Form fields in **Cell 1 (Setup)**
2. Environment variables (`CIVITAI_API_KEY`, `HF_TOKEN`)
3. Local session state (`.diffusionlab-state/state.json`)
4. **Google Colab Secrets** (`CIVITAI_API_KEY` / `CIVITAI_KEY`, `HF_TOKEN` / `HF_READ_TOKEN`)

After **Setup**, these variables and line magics are available in any Colab cell:

- **Path Variables:** `$WebUI`, `$Models`, `$CKPT`, `$LORA`, `$VAE`, `$TE`, `$ControlNet`, `$ADetailer`, `$Upscalers`, `$Embeddings`, `$UNET`, `$CLIP`, `$DiffusionModels`, `$Extensions`, `$WebUI_Output`
- **Magics:** `%doctor`, `%download`, `%clone`, `%storage`, `%list_models`, `%tunnels`, `%sync_drive`, `%backup_settings`, `%clean_cache`, `%zip_output`, `%update_webui`, `%set_tokens`

## Troubleshooting & FAQ

- **Models uploaded manually to Google Drive do not show up in the WebUI:**
  Run **Cell 4 -> `Sync Drive Files`** (or restart **Cell 3 (Launch)**), then click the refresh icon next to the model dropdown in the WebUI.
- **Public tunnel URL disconnects or stops responding:**
  Switch to one of the backup URLs (**Gradio** or **Pinggy**), or wait a few seconds for automatic reconnection. Check live URLs anytime via **Cell 4 -> `Show Tunnel URLs`**.
- **WebUI exits on startup after an upstream breaking update (such as Forge-Neo `! ALERT !`):**
  DiffusionLab automatically synchronizes `VERSION_UID` in `config.json` and clears incompatible `ui-config.json` files during Setup and Launch. If an old broken setting persists on Google Drive, remove `MyDrive/DiffusionLab/settings/<webui>/ui-config.json` and re-run **Cell 3 (Launch)**.
- **Existing Forge-Neo Drive config still shows 4 ADetailer tabs:**
  Fresh configs default to **8 tabs** (`ad_max_models: 8`). If your existing Drive `config.json` already saved `4`, change **Settings -> ADetailer -> Max Tabs** to `8` and click Apply Settings.
- **Running out of Colab disk space or Google Drive quota:**
  Run **Cell 4 -> `Storage`** to inspect free space, run **Cell 4 -> `Clean Cache`** (or `%clean_cache --hf` to also purge the HuggingFace cache), or keep `Save_To = "Local (Session)"` in Cell 2 for temporary checkpoints.
- **Need to report an issue:**
  Run **Cell 4 -> `Doctor (Diagnostics)`** and paste the output into a [GitHub Bug Report](https://github.com/bamboysan/DiffusionLab/issues/new/choose).

## Credits & Acknowledgments

DiffusionLab builds on top of the open-source Generative AI ecosystem. Credit goes to all upstream WebUI, runtime, upscaler, extension, and tunnel maintainers:

- **WebUIs:** [Haoming02](https://github.com/Haoming02/sd-webui-forge-classic) (Forge-Neo, Forge-Classic, ADetailer-Neo), [Comfy-Org](https://github.com/Comfy-Org/ComfyUI), [Panchovix](https://github.com/Panchovix/stable-diffusion-webui-reForge), [mcmonkeyprojects](https://github.com/mcmonkeyprojects/SwarmUI), [vladmandic](https://github.com/vladmandic/sdnext), [lllyasviel](https://github.com/lllyasviel/Fooocus), and [AUTOMATIC1111](https://github.com/AUTOMATIC1111/stable-diffusion-webui)
- **Runtimes & Upscalers:** [PyTorch](https://pytorch.org), [Astral uv](https://github.com/astral-sh/uv), [Kim2091](https://huggingface.co/Kim2091), [Phips](https://huggingface.co/Phips), and [xinntao/Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)
- **Community Extensions & Runtime Archives:** [gutris1](https://github.com/gutris1/segsmaker) (prebuilt runtime archives, `sd-hub`, and community WebUI extensions), [zanllp](https://github.com/zanllp/infinite-image-browsing), [DominikDoom](https://github.com/DominikDoom/a1111-sd-webui-tagcomplete), [ltdrdata](https://github.com/ltdrdata/ComfyUI-Impact-Pack), [kijai](https://github.com/kijai/ComfyUI-KJNodes), and [city96](https://github.com/city96/ComfyUI-GGUF)
- **Tunnels:** [Cloudflare](https://github.com/cloudflare/cloudflared), [Gradio](https://github.com/gradio-app/gradio), [Pinggy](https://pinggy.io), [Ngrok](https://ngrok.com), and [zrok](https://github.com/openziti/zrok)

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for the codebase layout, environment overrides (`DIFFUSIONLAB_TORCH_INDEX_URL`, `DIFFUSIONLAB_ENV_MIRROR`), and local test/lint instructions.

## License

Released under the [MIT License](LICENSE).
