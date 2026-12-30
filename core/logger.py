"""Centralized ANSI console logging, transfer progress, and colored text summaries for DiffusionLab."""

from __future__ import annotations

import logging
import sys

RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"
RED = "\033[31m"
GREEN = "\033[38;5;49m"
YELLOW = "\033[33m"
BLUE = "\033[38;5;69m"
PURPLE = "\033[38;5;177m"
CYAN = "\033[36m"
ORANGE = "\033[38;5;208m"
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
    print(f"{BLUE}[INFO]{RESET} {msg}")


def log_ok(msg: str) -> None:
    print(f"{GREEN}[OK]{RESET} {msg}")


def log_warn(msg: str) -> None:
    print(f"{YELLOW}[WARN]{RESET} {msg}")


def log_error(msg: str) -> None:
    print(f"{RED}[ERROR]{RESET} {msg}")


def log_step(index: int, total: int, msg: str) -> None:
    """Print a numbered section header such as '[3/8] Cloning Forge-Neo'."""
    print(f"\n{PURPLE}[{index}/{total}]{RESET} {BOLD}{msg}{RESET}", flush=True)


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
        return f"{CYAN}[DL]{RESET} {name}  {GREEN}{pct:3d}%{RESET}  {done_mb:,.0f}/{total_mb:,.0f} MB  {speed_mb:.1f} MB/s{eta_str}"
    return f"{CYAN}[DL]{RESET} {name}  {done_mb:,.0f} MB  {speed_mb:.1f} MB/s"


def print_summary(title: str, rows: list[tuple[str, str]], footer: str | None = None) -> None:
    """Print a compact, subtly colored ANSI text summary."""
    width = max((len(k) for k, _ in rows), default=0)
    print(f"\n{BOLD}{BLUE}=== {title} ==={RESET}")
    for key, value in rows:
        print(f"  {CYAN}{key:<{width}}{RESET} {ORANGE}:{RESET} {value}")
    if footer:
        print(f"  {DIM}{footer}{RESET}")
    print(f"{BLUE}{'=' * (len(title) + 8)}{RESET}\n", flush=True)


def print_tunnel_urls(
    entries: list[tuple[str, str, str | None]],
    title: str = "Public URLs",
    footer: str | None = None,
) -> None:
    """Print public tunnel URLs as clean, subtly colored plain text (auto-linkified in Colab)."""
    if not entries:
        return
    name_width = max((len(name) for name, _, _ in entries), default=0)
    print(f"\n{BOLD}{PURPLE}--- {title} ---{RESET}")
    for name, url, note in entries:
        note_str = f"  {DIM}({note}){RESET}" if note else ""
        print(f"  {GREEN}[LIVE]{RESET} {CYAN}{name:<{name_width}}{RESET} {ORANGE}:{RESET} {url}{note_str}")
    if footer:
        print(f"  {DIM}{footer}{RESET}")
    print(f"{PURPLE}{'-' * (len(title) + 8)}{RESET}\n", flush=True)


def print_tunnel_reconnect(name: str, url: str, note: str | None = None) -> None:
    """Print a single-line colored notice when a tunnel connects late or reconnects."""
    label = "RECONNECT" if note == "Reconnected" else "LIVE"
    note_str = f"  {DIM}({note}){RESET}" if note and note != "Reconnected" else ""
    print(f"\n  {GREEN}[{label}]{RESET} {CYAN}{name:<11}{RESET} {ORANGE}:{RESET} {url}{note_str}\n", flush=True)
