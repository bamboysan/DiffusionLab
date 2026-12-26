"""Minimalist, icon-free column-based model downloader UI with dynamic Add/Remove rows."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.downloader import clone_repo, download_file, log_error, log_info, log_ok, log_warn
from core.drive import get_drive_root, refresh_drive_links
from core.paths import WorkspacePaths, is_colab, load_state, resolve_paths


@dataclass(frozen=True)
class SectionSpec:
    key: str
    label: str
    local_dir: Path
    drive_subdir: str | None
    is_git: bool = False

    def target_dir(self, use_drive: bool, drive_root: Path | None) -> Path:
        if use_drive and drive_root is not None and self.drive_subdir and not self.is_git:
            return drive_root / self.drive_subdir
        return self.local_dir


def build_sections(paths: WorkspacePaths) -> list[SectionSpec]:
    """Return ordered downloader sections supported by the active WebUI."""
    candidates: list[tuple[str, str, Path | None, str | None, bool]] = [
        ("checkpoints", "Checkpoints", paths.ckpt, "checkpoints", False),
        ("loras", "LoRA", paths.lora, "loras", False),
        ("vae", "VAE", paths.vae, "vae", False),
        ("text_encoders", "Text Encoders", paths.te, "text_encoders", False),
        ("controlnet", "ControlNet", paths.controlnet, "controlnet", False),
        ("adetailer", "ADetailer", paths.adetailer, "adetailer", False),
        ("upscalers", "Upscalers", paths.upscalers, "upscalers", False),
        ("embeddings", "Embeddings", paths.embeddings, "embeddings", False),
        ("unet", "UNET", paths.unet, "unet", False),
        ("diffusion_models", "Diffusion Models", paths.diffusion_models, "diffusion_models", False),
        ("extensions", "Extensions / Custom Nodes", paths.extensions, None, True),
    ]
    return [
        SectionSpec(key=k, label=lbl, local_dir=p, drive_subdir=dsub, is_git=git)
        for k, lbl, p, dsub, git in candidates
        if p is not None
    ]


def collect_jobs(
    sections: list[SectionSpec],
    raw_rows: dict[str, list[tuple[str, str]]],
    use_drive: bool,
    drive_root: Path | None,
) -> list[tuple[SectionSpec, Path, str, str]]:
    """Filter non-empty (url, optional_name) entries into concrete download/clone jobs."""
    jobs: list[tuple[SectionSpec, Path, str, str]] = []
    for sec in sections:
        dest = sec.target_dir(use_drive=use_drive, drive_root=drive_root)
        for url, name in raw_rows.get(sec.key, []):
            clean_url = url.strip()
            clean_name = name.strip()
            if clean_url:
                jobs.append((sec, dest, clean_url, clean_name))
    return jobs


def show_downloader() -> None:
    """Render the interactive multi-column model downloader widget inside Colab/Jupyter."""
    from IPython.display import HTML, display
    import ipywidgets as widgets

    state = load_state()
    ui = state.get("ui")
    if not ui:
        log_error("No active WebUI found. Run Cell 1 (Setup) first.")
        return

    paths = resolve_paths(ui)
    sections = build_sections(paths)
    drive_root = get_drive_root()
    has_drive = drive_root is not None and drive_root.exists()

    css_path = Path(__file__).with_suffix(".css")
    if css_path.exists():
        display(HTML(f"<style>{css_path.read_text(encoding='utf-8')}</style>"))

    dest_options = ["Google Drive", "Local (Session)"] if has_drive else ["Local (Session)"]
    dest_select = widgets.Dropdown(
        options=dest_options,
        value="Google Drive" if has_drive else "Local (Session)",
        description="Save To:",
        style={"description_width": "62px"},
        layout=widgets.Layout(width="230px"),
    )

    title_html = widgets.HTML(
        f"<div class='bamboy-dl-title'>Model Downloader</div>"
        f"<div class='bamboy-dl-sub'>Active WebUI: {ui}</div>"
    )
    topbar = widgets.HBox(
        [title_html, dest_select],
        layout=widgets.Layout(justify_content="space-between", align_items="center"),
    )
    topbar.add_class("bamboy-dl-topbar")

    # Track rows per section: list of (row_widget, url_input, name_input)
    row_store: dict[str, list[tuple[widgets.HBox, widgets.Text, widgets.Text]]] = {}
    row_containers: dict[str, widgets.VBox] = {}
    path_labels: dict[str, widgets.HTML] = {}

    def _use_drive() -> bool:
        return has_drive and dest_select.value == "Google Drive"

    def _refresh_path_hints() -> None:
        ud = _use_drive()
        for sec in sections:
            target = sec.target_dir(use_drive=ud, drive_root=drive_root)
            path_labels[sec.key].value = (
                f"<span class='bamboy-dl-sec-label'>{sec.label}</span>"
                f"<span class='bamboy-dl-sec-path'>{target}</span>"
            )

    def _add_row(sec: SectionSpec) -> None:
        url_ph = (
            "Paste GitHub repository URL"
            if sec.is_git
            else "Paste URL (Civitai, HuggingFace, Drive, direct link)"
        )
        name_ph = "Folder name (optional)" if sec.is_git else "Filename (optional)"

        url_in = widgets.Text(
            value="",
            placeholder=url_ph,
            layout=widgets.Layout(flex="3 1 360px", width="auto"),
        )
        name_in = widgets.Text(
            value="",
            placeholder=name_ph,
            layout=widgets.Layout(flex="1 1 160px", width="auto"),
        )
        remove_btn = widgets.Button(
            description="Remove",
            layout=widgets.Layout(width="76px", height="29px"),
        )

        url_in.add_class("bamboy-dl-input")
        name_in.add_class("bamboy-dl-input")
        remove_btn.add_class("bamboy-dl-btn-remove")

        row_box = widgets.HBox(
            [url_in, name_in, remove_btn],
            layout=widgets.Layout(width="100%", align_items="center", gap="6px"),
        )
        row_box.add_class("bamboy-dl-row")

        entry = (row_box, url_in, name_in)
        row_store[sec.key].append(entry)
        row_containers[sec.key].children = tuple(r[0] for r in row_store[sec.key])

        def _on_remove(_btn, target_entry=entry, key=sec.key) -> None:
            if target_entry in row_store[key]:
                row_store[key].remove(target_entry)
                row_containers[key].children = tuple(r[0] for r in row_store[key])

        remove_btn.on_click(_on_remove)

    section_widgets: list[widgets.VBox] = []
    for sec in sections:
        row_store[sec.key] = []
        row_containers[sec.key] = widgets.VBox([], layout=widgets.Layout(width="100%"))
        path_labels[sec.key] = widgets.HTML()

        add_btn = widgets.Button(
            description="+ Add",
            layout=widgets.Layout(width="76px", height="26px"),
        )
        add_btn.add_class("bamboy-dl-btn")
        add_btn.on_click(lambda _b, s=sec: _add_row(s))

        sec_head = widgets.HBox(
            [path_labels[sec.key], add_btn],
            layout=widgets.Layout(justify_content="space-between", align_items="center", width="100%"),
        )
        sec_head.add_class("bamboy-dl-sec-head")

        _add_row(sec)

        sec_box = widgets.VBox(
            [sec_head, row_containers[sec.key]],
            layout=widgets.Layout(width="100%"),
        )
        sec_box.add_class("bamboy-dl-section")
        section_widgets.append(sec_box)

    _refresh_path_hints()
    dest_select.observe(lambda _chg: _refresh_path_hints(), names="value")

    download_btn = widgets.Button(
        description="Download All",
        layout=widgets.Layout(width="130px", height="32px"),
    )
    clear_btn = widgets.Button(
        description="Clear Inputs",
        layout=widgets.Layout(width="110px", height="32px"),
    )
    reset_btn = widgets.Button(
        description="Reset Rows",
        layout=widgets.Layout(width="105px", height="32px"),
    )

    download_btn.add_class("bamboy-dl-btn-primary")
    clear_btn.add_class("bamboy-dl-btn")
    reset_btn.add_class("bamboy-dl-btn")

    output = widgets.Output()
    in_colab = is_colab()

    def _on_clear(_btn) -> None:
        for entries in row_store.values():
            for _, url_in, name_in in entries:
                url_in.value = ""
                name_in.value = ""

    def _on_reset(_btn) -> None:
        for sec in sections:
            row_store[sec.key].clear()
            row_containers[sec.key].children = ()
            _add_row(sec)

    def _on_download(_btn) -> None:
        raw_rows = {
            sec.key: [(u.value, n.value) for _, u, n in row_store[sec.key]]
            for sec in sections
        }
        ud = _use_drive()
        jobs = collect_jobs(sections, raw_rows, use_drive=ud, drive_root=drive_root)

        ctx = nullcontext() if in_colab else output
        if not jobs:
            with ctx:
                log_warn("No URLs entered. Paste at least one link before downloading.")
            return

        download_btn.disabled = True
        download_btn.description = "Downloading..."
        succeeded = 0
        failed = 0

        try:
            with ctx:
                log_info(f"Starting {len(jobs)} download task(s)")
                for sec, dest_dir, url, custom_name in jobs:
                    dest_dir.mkdir(parents=True, exist_ok=True)
                    if sec.is_git:
                        spec = f'{url} "{custom_name}"' if custom_name else url
                        ok = clone_repo(spec, cwd=dest_dir)
                    else:
                        spec = f'{url} "{custom_name}"' if custom_name else url
                        ok = download_file(spec, cwd=dest_dir)
                    if ok:
                        succeeded += 1
                    else:
                        failed += 1

                if ud and drive_root is not None:
                    linked = refresh_drive_links(paths)
                    log_info(f"Drive links refreshed ({linked} direct file link(s))")

                if failed == 0:
                    log_ok(f"All {succeeded} task(s) completed.")
                else:
                    log_warn(f"Finished: {succeeded} succeeded, {failed} failed.")
        finally:
            download_btn.disabled = False
            download_btn.description = "Download All"

    download_btn.on_click(_on_download)
    clear_btn.on_click(_on_clear)
    reset_btn.on_click(_on_reset)

    actions = widgets.HBox([download_btn, clear_btn, reset_btn])
    actions.add_class("bamboy-dl-actions")

    root = widgets.VBox([topbar, *section_widgets, actions])
    root.add_class("bamboy-dl-root")

    display(root)
    if not in_colab:
        display(output)


if __name__ == "__main__":
    show_downloader()
