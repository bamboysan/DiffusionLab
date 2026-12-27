"""Centralized console logging, progress formatting, and notebook summary cards for DiffusionLab."""

from __future__ import annotations

import html
import logging
import sys

RESET = "\033[0m"
BOLD = "\033[1m"
RED = "\033[31m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
CYAN = "\033[36m"
DIM = "\033[2m"
CLEAR_LINE = "\r\033[K"

MEBIBYTE = 1024 * 1024


def get_logger(name: str = "diffusionlab") -> logging.Logger:
    """Return a configured namespace logger without duplicate handlers."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def log_info(msg: str) -> None:
    print(f"[INFO] {msg}")


def log_ok(msg: str) -> None:
    print(f"{GREEN}[OK]{RESET} {msg}")


def log_warn(msg: str) -> None:
    print(f"{YELLOW}[WARN]{RESET} {msg}")


def log_error(msg: str) -> None:
    print(f"{RED}[ERROR]{RESET} {msg}")


def log_step(index: int, total: int, msg: str) -> None:
    """Print a numbered section header such as '[3/8] Cloning Forge-Neo'."""
    print(f"\n{CYAN}[{index}/{total}]{RESET} {BOLD}{msg}{RESET}", flush=True)


def format_transfer_progress(name: str, done_bytes: int, total_bytes: int | None, elapsed: float) -> str:
    """Format a single-line transfer progress string with percentage, size, speed, and ETA."""
    speed = done_bytes / elapsed if elapsed > 0 else 0.0
    done_mb = done_bytes / MEBIBYTE
    speed_mb = speed / MEBIBYTE
    if total_bytes and total_bytes > 0:
        pct = min(100, int(done_bytes * 100 / total_bytes))
        total_mb = total_bytes / MEBIBYTE
        eta_str = ""
        if speed > 0 and done_bytes < total_bytes:
            eta = int((total_bytes - done_bytes) / speed)
            eta_str = f"  ETA {eta // 60}m{eta % 60:02d}s"
        return f"[DL] {name}  {pct:3d}%  {done_mb:,.0f}/{total_mb:,.0f} MB  {speed_mb:.1f} MB/s{eta_str}"
    return f"[DL] {name}  {done_mb:,.0f} MB  {speed_mb:.1f} MB/s"


def _render_card_html(title: str, rows: list[tuple[str, str]], footer: str | None) -> str:
    cells = "".join(
        "<tr>"
        f'<td style="padding:6px 14px;color:#9ca3af;white-space:nowrap;width:1%;vertical-align:top">{html.escape(k)}</td>'
        f'<td style="padding:6px 14px;font-family:\'JetBrains Mono\',ui-monospace,monospace;word-break:break-all">{html.escape(v)}</td>'
        "</tr>"
        for k, v in rows
    )
    footer_html = (
        f'<div style="padding:9px 14px;border-top:1px solid #252b36;color:#93c5fd;font-size:13px">{html.escape(footer)}</div>'
        if footer
        else ""
    )
    return (
        '<div style="font-family:Inter,ui-sans-serif,system-ui,sans-serif;max-width:760px;margin:8px 0;'
        'border:1px solid #252b36;border-radius:8px;background:#12151a;color:#e6e9ef;overflow:hidden">'
        '<div style="padding:10px 14px;background:#151920;border-bottom:1px solid #252b36;font-size:14px;font-weight:600">'
        f'<span style="color:#60a5fa">DiffusionLab</span> <span style="color:#6b7280">/</span> {html.escape(title)}</div>'
        f'<table style="width:100%;border-collapse:collapse;font-size:13px">{cells}</table>'
        f"{footer_html}</div>"
    )


def _render_tunnel_card_html(
    entries: list[tuple[str, str, str | None]],
    title: str,
    footer: str | None,
) -> str:
    rows_html = ""
    for name, url, note in entries:
        safe_name = html.escape(name)
        safe_url = html.escape(url, quote=True)
        note_html = (
            f'<div style="font-size:11px;color:#9ca3af;margin-top:2px">{html.escape(note)}</div>'
            if note
            else ""
        )
        rows_html += (
            "<tr>"
            f'<td style="padding:8px 14px;white-space:nowrap;width:1%;vertical-align:middle">'
            f'<div style="font-weight:600;color:#60a5fa">{safe_name}</div>{note_html}</td>'
            f'<td style="padding:8px 14px;font-family:\'JetBrains Mono\',ui-monospace,monospace;font-size:12px;'
            f'word-break:break-all;vertical-align:middle">'
            f'<a href="{safe_url}" target="_blank" rel="noopener noreferrer" '
            f'style="color:#e6e9ef;text-decoration:none">{safe_url}</a></td>'
            f'<td style="padding:8px 14px;text-align:right;white-space:nowrap;width:1%;vertical-align:middle">'
            f'<a href="{safe_url}" target="_blank" rel="noopener noreferrer" '
            f'style="display:inline-block;padding:5px 12px;border-radius:6px;background:#2563eb;color:#ffffff;'
            f'font-weight:500;font-size:12px;text-decoration:none">Open WebUI</a></td>'
            "</tr>"
        )
    footer_html = (
        f'<div style="padding:9px 14px;border-top:1px solid #252b36;color:#9ca3af;font-size:12px">{html.escape(footer)}</div>'
        if footer
        else ""
    )
    return (
        '<div style="font-family:Inter,ui-sans-serif,system-ui,sans-serif;max-width:760px;margin:8px 0;'
        'border:1px solid #252b36;border-radius:8px;background:#12151a;color:#e6e9ef;overflow:hidden">'
        '<div style="padding:10px 14px;background:#151920;border-bottom:1px solid #252b36;font-size:14px;font-weight:600">'
        f'<span style="color:#60a5fa">DiffusionLab</span> <span style="color:#6b7280">/</span> {html.escape(title)}</div>'
        f'<table style="width:100%;border-collapse:collapse;font-size:13px">{rows_html}</table>'
        f"{footer_html}</div>"
    )


def render_tunnel_card(
    entries: list[tuple[str, str, str | None]],
    title: str = "Public URLs",
    footer: str | None = "Switch to any backup URL if one drops; tunnels auto-reconnect in the background.",
) -> bool:
    """Render clickable WebUI tunnel buttons in Colab (HTML) or a plain-text list in terminals."""
    if not entries:
        return False
    try:
        from IPython import get_ipython
        from IPython.display import HTML, display

        ip = get_ipython()
        if ip is not None and getattr(ip, "kernel", None) is not None:
            display(HTML(_render_tunnel_card_html(entries, title, footer)))
            return True
    except Exception:
        pass

    print(f"\n--- {title} ---")
    for name, url, note in entries:
        note_str = f"  ({note})" if note else ""
        print(f"{GREEN}[TUNNEL]{RESET} {CYAN}{name:<11}{RESET} : {url}{note_str}")
    if footer:
        print(footer)
    print("-----------------------------------------------------------\n", flush=True)
    return False


def render_card(title: str, rows: list[tuple[str, str]], footer: str | None = None) -> bool:
    """Render a styled summary card in Colab (HTML) or a plain-text block in terminals.

    Returns True when the card was rendered as notebook HTML.
    """
    try:
        from IPython import get_ipython
        from IPython.display import HTML, display

        ip = get_ipython()
        if ip is not None and getattr(ip, "kernel", None) is not None:
            display(HTML(_render_card_html(title, rows, footer)))
            return True
    except Exception:
        pass

    width = max((len(k) for k, _ in rows), default=0)
    print(f"--- DiffusionLab / {title} ---")
    for key, value in rows:
        print(f"{key:<{width}} : {value}")
    if footer:
        print(footer)
    print("-" * (len(title) + 22))
    return False
