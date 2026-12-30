# Contributing to DiffusionLab

Thank you for contributing to **DiffusionLab**. This document outlines the codebase layout, architecture design, and local verification workflow.

## Project Structure

```text
DiffusionLab/
├── core/
│   ├── registry.py        # 10-WebUI registry, Python runtimes, default assets
│   ├── logger.py          # ANSI console logging, transfer progress & colored summaries
│   ├── paths.py           # Colab detection, Colab Secrets, session state & paths
│   ├── env.py             # System tools, isolated Python runtimes, extension patches, tunnels
│   ├── downloader.py      # Civitai (.com/.red), HF, GDrive, GitHub, aria2c/curl
│   ├── tunnel.py          # Self-healing multi-tunnel watchdog with health probing
│   ├── gradio_tunnel.py   # Standalone Gradio FRP tunnel runner
│   ├── drive.py           # Google Drive provisioning, symlinks & atomic settings sync
│   └── utils.py           # Interactive IPython utility magics & %doctor diagnostics
├── scripts/
│   ├── setup.py           # Unified Google Colab installer CLI
│   ├── download_models.py # Native form batch downloader & Drive preset manager
│   ├── launch.py          # Unified WebUI launcher with process-group cleanup & auto-restart
│   ├── startup.py         # IPython profile startup hook
│   └── comfy_deps.py      # Auto-cached PEP 508 ComfyUI dependency resolver
├── config/                # Minimal dark Gradio theme, CSS, and curated extension manifests
├── notebook/
│   └── DiffusionLab_Colab.ipynb
├── tests/                 # Modular verification suites (integrity, downloader, drive, env, tunnel)
├── .github/
│   ├── workflows/ci.yml   # GitHub Actions CI across Python 3.10-3.13
│   └── ISSUE_TEMPLATE/    # Structured bug report and feature request forms
└── pyproject.toml         # Pytest, Ruff, and Mypy configuration
```

## Architecture Notes

- **Single-Clone Architecture:** The notebook clones this repository once into `/content/.diffusionlab`; configs, themes, and extension manifests are read locally with zero redundant GitHub fetches.
- **Isolated Runtimes & Native Fallback:** Prebuilt PyTorch + CUDA runtimes are streamed directly into `/tmp` with live transfer progress and verified via an actual CUDA tensor op (`torch.ones([1], device="cuda").mul(2.0).cpu()`). If the host driver or GPU kernel does not match, Setup automatically falls back to a native `uv`/venv runtime inheriting Colab's PyTorch.
- **Safe Google Drive Sync:** Large model folders use symlinks (`drive/` for hierarchical folders, flat per-file links for dropdown folders and Fooocus, `bbox`/`segm` routing for ComfyUI Impact-Pack), while persistent settings are copied atomically every 30 seconds and exclude SQLite/LiteDB databases to avoid Google Drive FUSE corruption.
- **Emoji-Free Output & Strict Hygiene:** Code, notebook cells, and docs stay emoji-free and pass strict `ruff`, `mypy`, and `-W error::ResourceWarning` checks.

## Local Verification

Install development dependencies and run the full check suite before opening a pull request:

```bash
python -m pip install requests pillow packaging pytest ruff mypy types-requests
ruff check core scripts tests
mypy core scripts
pytest -q
python -W error::ResourceWarning tests/test_suite.py
```

All tests must pass with zero `ResourceWarning`s across Python 3.10–3.13 (enforced automatically by GitHub Actions CI).
