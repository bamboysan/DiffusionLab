<div align="center">

# DiffusionLab

**Google Colab Launcher & Workbench for Generative AI WebUIs**

[![Open in Colab](https://img.shields.io/badge/Google_Colab-Open_Notebook-2563eb?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/bamboysan/DiffusionLab/blob/main/notebook/DiffusionLab_Colab.ipynb)

[![CI](https://img.shields.io/github/actions/workflow/status/bamboysan/DiffusionLab/ci.yml?branch=main&style=flat-square&label=CI&labelColor=111827)](https://github.com/bamboysan/DiffusionLab/actions/workflows/ci.yml)
[![Platform](https://img.shields.io/badge/Platform-Google_Colab-1f2937?style=flat-square&labelColor=111827)](https://colab.research.google.com/github/bamboysan/DiffusionLab/blob/main/notebook/DiffusionLab_Colab.ipynb)
[![WebUIs](https://img.shields.io/badge/WebUIs-10_Supported-1f2937?style=flat-square&labelColor=111827)](#supported-webuis)
[![Python](https://img.shields.io/badge/Python-3.10--3.13-1f2937?style=flat-square&labelColor=111827)](https://github.com/bamboysan/DiffusionLab)
[![Last Commit](https://img.shields.io/github/last-commit/bamboysan/DiffusionLab?style=flat-square&color=1f2937&labelColor=111827)](https://github.com/bamboysan/DiffusionLab/commits/main)
[![License](https://img.shields.io/github/license/bamboysan/DiffusionLab?style=flat-square&color=1f2937&labelColor=111827)](LICENSE)

</div>

---

## Overview

**DiffusionLab** is a clean Google Colab notebook and runtime manager for installing, downloading models into, and launching 10 open-source Generative AI WebUIs. It is built for long, hassle-free sessions with persistent Google Drive storage, automatic settings backup, self-healing public tunnels, and curated extension lists.

## Features

- **10 WebUIs in One Notebook:** Switch between Forge-Neo, ComfyUI, ReForge, Forge-Classic, SwarmUI, SD.Next, Fooocus, Forge, A1111, and ReForge-old from a single dropdown.
- **Fast Isolated Runtimes:** Streams prebuilt PyTorch + CUDA environments with live download progress and automatic native fallback if the Colab GPU driver does not match.
- **Resilient Public URLs:** `Auto` mode starts **Cloudflared**, **Gradio**, and **Pinggy** together with clickable **Open WebUI** buttons. If one tunnel drops or expires, only that tunnel reconnects while the WebUI stays running.
- **Persistent Google Drive Storage:** Automatically creates organized Drive folders for every model type, detects manually uploaded files on launch, and backs up WebUI settings every 30 seconds.
- **Native Colab Form Downloader & Presets:** Paste multiple Civitai (`civitai.com` / `civitai.red`), HuggingFace, GitHub, or Google Drive URLs per category (`URL1, URL2` or `URL | custom.safetensors`) and save reusable presets to `MyDrive/DiffusionLab/downloads.json`.
- **Safe Credential Handling:** Reads `CIVITAI_API_KEY` and `HF_TOKEN` directly from **Google Colab Secrets** when form fields are left blank.
- **Built-in Diagnostics:** Run **Cell 4 -> Doctor (Diagnostics)** anytime to inspect GPU, Python/CUDA status, free disk space, Drive links, and active tunnels.

## Quick Start

1. Open [DiffusionLab_Colab.ipynb](https://colab.research.google.com/github/bamboysan/DiffusionLab/blob/main/notebook/DiffusionLab_Colab.ipynb) in Google Colab.
2. Select a GPU runtime via **Runtime -> Change runtime type -> T4, L4, or A100 GPU**.
3. Run **Cell 1 (Setup)** — pick your WebUI, keep `Google_Drive` enabled to persist models and settings, and optionally configure Colab Secrets (`CIVITAI_API_KEY` / `HF_TOKEN`).
4. Run **Cell 2 (Download Models)** — paste model URLs or load your saved `downloads.json` preset from Google Drive.
5. Run **Cell 3 (Launch)** — click **Open WebUI** on the primary **Cloudflared** or backup **Gradio / Pinggy** URL card.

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

## Google Drive Layout

Enabling `Google_Drive` creates and synchronizes this folder tree under `MyDrive/<Drive_Folder>/`:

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

Tokens are optional and never saved inside source files. DiffusionLab checks credentials in this order:

1. Form fields in **Cell 1 (Setup)**
2. Environment variables (`CIVITAI_API_KEY`, `HF_TOKEN`)
3. Local session state (`.diffusionlab-state/state.json`)
4. **Google Colab Secrets** (`CIVITAI_API_KEY` / `CIVITAI_KEY`, `HF_TOKEN` / `HF_READ_TOKEN`)

## Notebook Magics & Workspace Variables

After **Cell 1 (Setup)** finishes, these IPython variables and line magics are available in any Colab cell:

- **Path Variables:** `$WebUI`, `$Models`, `$CKPT`, `$LORA`, `$VAE`, `$TE`, `$ControlNet`, `$ADetailer`, `$Upscalers`, `$Embeddings`, `$UNET`, `$CLIP`, `$DiffusionModels`, `$Extensions`, `$WebUI_Output`
- **Magics:** `%doctor`, `%download`, `%clone`, `%storage`, `%list_models`, `%tunnels`, `%sync_drive`, `%backup_settings`, `%clean_cache`, `%zip_output`, `%update_webui`, `%set_tokens`

## Troubleshooting & FAQ

- **Models uploaded manually to Google Drive do not show up in the WebUI:**
  Run **Cell 4 -> `Sync Drive Files`** (or restart **Cell 3 (Launch)**), then click the refresh icon next to the model dropdown in the WebUI.
- **Public tunnel URL disconnects or stops responding:**
  Click one of the backup URLs (**Gradio** or **Pinggy**) in the tunnel card, or wait a few seconds for the disconnected tunnel to auto-reconnect. You can view currently live URLs anytime via **Cell 4 -> `Show Tunnel URLs`**.
- **WebUI exits on startup after an upstream breaking update (for example Forge-Neo `! ALERT !`):**
  DiffusionLab automatically synchronizes `VERSION_UID` in `config.json` and clears incompatible `ui-config.json` files during Setup and Launch. If an old broken setting persists on Google Drive, remove `MyDrive/DiffusionLab/settings/<webui>/ui-config.json` and re-run **Cell 3 (Launch)**.
- **Running out of Colab disk space or Google Drive quota:**
  Run **Cell 4 -> `Storage`** to inspect free space, run **Cell 4 -> `Clean Cache`** (or `%clean_cache --hf` to also purge the HuggingFace cache), or set `Save_To = "Local (Session)"` in Cell 2 for temporary checkpoints.
- **Colab GPU unavailable / slow CPU mode warning:**
  Switch the notebook to a GPU runtime (**Runtime -> Change runtime type -> GPU**). If your Colab free GPU quota is temporarily exhausted, wait for quota reset before launching.
- **Need to report an issue:**
  Run **Cell 4 -> `Doctor (Diagnostics)`** and paste the output into a [GitHub Bug Report](https://github.com/bamboysan/DiffusionLab/issues/new/choose).

## Credits & Acknowledgments

DiffusionLab was originally inspired by [gutris1/segsmaker](https://github.com/gutris1/segsmaker) (MIT License, Copyright (c) 2024 gutris1), which also hosts the prebuilt Python/PyTorch runtime archives and curated extension ecosystem.

All supported WebUIs and tunnel tools belong to their respective upstream authors and communities:

- [Haoming02/sd-webui-forge-classic](https://github.com/Haoming02/sd-webui-forge-classic) (Forge-Neo & Forge-Classic)
- [Comfy-Org/ComfyUI](https://github.com/Comfy-Org/ComfyUI)
- [Panchovix/stable-diffusion-webui-reForge](https://github.com/Panchovix/stable-diffusion-webui-reForge)
- [mcmonkeyprojects/SwarmUI](https://github.com/mcmonkeyprojects/SwarmUI)
- [vladmandic/sdnext](https://github.com/vladmandic/sdnext)
- [lllyasviel/Fooocus](https://github.com/lllyasviel/Fooocus) and [lllyasviel/stable-diffusion-webui-forge](https://github.com/lllyasviel/stable-diffusion-webui-forge)
- [AUTOMATIC1111/stable-diffusion-webui](https://github.com/AUTOMATIC1111/stable-diffusion-webui)
- [Cloudflare Tunnel](https://github.com/cloudflare/cloudflared), [Gradio](https://github.com/gradio-app/gradio), [Pinggy](https://pinggy.io), [Ngrok](https://ngrok.com), and [zrok](https://github.com/openziti/zrok)

## Contributing

For the codebase layout, architecture notes, and local test/lint instructions, see [CONTRIBUTING.md](CONTRIBUTING.md).

## License

Released under the [MIT License](LICENSE).
