"""Minimalist, icon-free ipywidgets ControlNet model selector."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.controlnet.catalog import CONTROLNET_CATALOG
from core.downloader import download_file, log_info, log_ok, log_warn
from core.paths import ensure_tmp_dirs, is_colab, load_state, resolve_paths


def _target_controlnet_dir() -> Path:
    ui = load_state().get("ui")
    if ui:
        paths = resolve_paths(ui)
        paths.controlnet.mkdir(parents=True, exist_ok=True)
        return paths.controlnet
    ensure_tmp_dirs()
    return Path("/tmp/controlnet")


def render_controlnet_widget() -> None:
    from IPython.display import HTML, display
    import ipywidgets as widgets

    css_path = Path(__file__).with_suffix(".css")
    css_text = css_path.read_text(encoding="utf-8") if css_path.exists() else ""

    target_dir = _target_controlnet_dir()
    tab_names = list(CONTROLNET_CATALOG.keys())
    tab_boxes: list[widgets.Widget] = []
    checkbox_map: dict[str, list[tuple[widgets.Checkbox, list[str]]]] = {}

    for category in tab_names:
        items = CONTROLNET_CATALOG[category]
        entries: list[tuple[widgets.Checkbox, list[str]]] = []
        cbs: list[widgets.Checkbox] = []
        for label, urls in items.items():
            cb = widgets.Checkbox(
                value=False,
                description=label,
                indent=False,
                layout=widgets.Layout(width="auto"),
            )
            cbs.append(cb)
            entries.append((cb, urls))

        checkbox_map[category] = entries
        grid = widgets.GridBox(
            cbs,
            layout=widgets.Layout(
                grid_template_columns="repeat(2, minmax(260px, 1fr))",
                grid_gap="2px 12px",
                padding="8px 4px",
            ),
        )
        tab_boxes.append(grid)

    tabs = widgets.Tab(children=tab_boxes)
    for idx, name in enumerate(tab_names):
        tabs.set_title(idx, name)

    select_all_btn = widgets.Button(description="Select Tab", layout=widgets.Layout(width="110px"))
    clear_btn = widgets.Button(description="Clear All", layout=widgets.Layout(width="110px"))
    download_btn = widgets.Button(description="Download Selected", layout=widgets.Layout(width="150px"))

    select_all_btn.add_class("bamboy-cn-btn")
    clear_btn.add_class("bamboy-cn-btn")
    download_btn.add_class("bamboy-cn-btn-primary")

    output = widgets.Output()
    in_colab = is_colab()

    def on_select_tab(_btn) -> None:
        active_cat = tab_names[tabs.selected_index]
        for cb, _ in checkbox_map[active_cat]:
            cb.value = True

    def on_clear_all(_btn) -> None:
        for entries in checkbox_map.values():
            for cb, _ in entries:
                cb.value = False

    def on_download(_btn) -> None:
        selected_urls: list[str] = []
        for entries in checkbox_map.values():
            for cb, urls in entries:
                if cb.value:
                    selected_urls.extend(urls)

        if not selected_urls:
            with (nullcontext() if in_colab else output):
                log_warn("No ControlNet models selected.")
            return

        root_box.close()
        target_dir.mkdir(parents=True, exist_ok=True)
        with (nullcontext() if in_colab else output):
            log_info(f"Downloading {len(selected_urls)} file(s) into {target_dir}")
            for spec in selected_urls:
                download_file(spec, cwd=target_dir)
            log_ok("ControlNet download complete.")

    select_all_btn.on_click(on_select_tab)
    clear_btn.on_click(on_clear_all)
    download_btn.on_click(on_download)

    header = widgets.HTML(
        f"<div class='bamboy-cn-header'>ControlNet Manager — Target: {target_dir}</div>"
    )
    actions = widgets.HBox([select_all_btn, clear_btn, download_btn])
    actions.add_class("bamboy-cn-actions")

    root_box = widgets.VBox([header, tabs, actions])
    root_box.add_class("bamboy-cn-root")

    if css_text:
        display(HTML(f"<style>{css_text}</style>"))
    display(root_box)
    if not in_colab:
        display(output)


if __name__ == "__main__":
    render_controlnet_widget()
