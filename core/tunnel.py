"""Thread-safe, icon-free multi-tunnel manager for cloud WebUI exposure."""

from __future__ import annotations

import logging
import os
from pathlib import Path
import re
import shlex
import signal
import socket
import subprocess
import sys
from threading import Event, Lock, Thread
import time
from typing import Callable, Optional, TypedDict, Union

if sys.version_info < (3, 10):
    raise RuntimeError(
        f"Python 3.10+ is required; found {sys.version_info.major}.{sys.version_info.minor}."
    )

StrOrPath = Union[str, Path]
StrOrPattern = Union[str, re.Pattern]

RESET = "\033[0m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
CYAN = "\033[36m"


class TunnelSpec(TypedDict):
    command: str
    pattern: re.Pattern
    name: str
    note: Optional[str]
    callback: Optional[Callable[[str, Optional[str], Optional[str]], None]]


class TunnelManager:
    """Run one or more reverse-proxy tunnels against a local port."""

    DISPLAY_PRIORITY = ("Gradio", "Cloudflared", "Pinggy", "Ngrok", "Zrok")

    def __init__(
        self,
        port: int,
        check_local_port: bool = True,
        timeout: int = 30,
        log_dir: StrOrPath | None = None,
        debug: bool = False,
    ) -> None:
        self.port = port
        self.check_local_port = check_local_port
        self.timeout = max(5, timeout)
        self.log_dir = Path(log_dir) if log_dir else Path("/tmp/bamboy-tunnels")
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.debug = debug

        self._is_running = False
        self._windows = os.name == "nt"
        self.urls: list[tuple[str, Optional[str], str]] = []
        self.urls_lock = Lock()
        self.jobs: list[Thread] = []
        self.processes: list[subprocess.Popen] = []
        self.tunnel_list: list[TunnelSpec] = []
        self.stop_event = Event()
        self.printed = Event()

        self.logger = logging.getLogger(f"bamboy.tunnel.{port}")
        self.logger.setLevel(logging.DEBUG if debug else logging.INFO)
        self.logger.propagate = False

    def add_tunnel(
        self,
        *,
        command: str,
        pattern: StrOrPattern,
        name: str,
        note: str | None = None,
        callback: Callable[[str, Optional[str], Optional[str]], None] | None = None,
    ) -> None:
        compiled = re.compile(pattern) if isinstance(pattern, str) else pattern
        existing = {t["name"].lower() for t in self.tunnel_list}
        unique_name = name
        idx = 1
        while unique_name.lower() in existing:
            unique_name = f"{name}_{idx}"
            idx += 1

        self.tunnel_list.append(
            TunnelSpec(
                command=command,
                pattern=compiled,
                name=unique_name,
                note=note,
                callback=callback,
            )
        )

    @staticmethod
    def is_port_open(port: int) -> bool:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.settimeout(1)
                return sock.connect_ex(("127.0.0.1", port)) == 0
        except OSError:
            return False

    @staticmethod
    def wait_for(condition: Callable[[], bool], interval: float = 0.5, timeout: float | None = None) -> bool:
        start = time.monotonic()
        while True:
            if condition():
                return True
            if timeout is not None and (time.monotonic() - start) >= timeout:
                return False
            time.sleep(interval)

    def _extract_url(self, line: str, spec: TunnelSpec) -> bool:
        match = spec["pattern"].search(line)
        if not match:
            return False

        url = match.group().strip()
        if not url.startswith(("http://", "https://")):
            url = f"https://{url}"

        with self.urls_lock:
            self.urls.append((url, spec.get("note"), spec["name"]))

        cb = spec.get("callback")
        if cb:
            try:
                cb(url, spec.get("note"), spec["name"])
            except Exception:
                pass
        return True

    def _run_worker(self, spec: TunnelSpec) -> None:
        name = spec["name"]
        cmd_str = spec["command"].format(port=self.port)
        log_file = self.log_dir / f"tunnel_{name.lower()}.log"
        log_file.write_text("", encoding="utf-8")

        if self.check_local_port:
            self.wait_for(lambda: self.is_port_open(self.port) or self.stop_event.is_set(), interval=0.5)
        if self.stop_event.is_set():
            return

        cmd: Union[str, list[str]] = cmd_str if self._windows else shlex.split(cmd_str)
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                text=True,
                bufsize=1,
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if self._windows else 0,
            )
            self.processes.append(proc)

            extracted = False
            with log_file.open("a", encoding="utf-8") as log_fh:
                assert proc.stdout is not None
                while not self.stop_event.is_set():
                    line = proc.stdout.readline()
                    if not line:
                        if proc.poll() is not None:
                            break
                        continue
                    log_fh.write(line)
                    log_fh.flush()
                    if not extracted:
                        extracted = self._extract_url(line, spec)
        except Exception as exc:
            with log_file.open("a", encoding="utf-8") as log_fh:
                log_fh.write(f"[ERROR] {exc}\n")

    def _print_worker(self) -> None:
        if self.check_local_port:
            self.wait_for(lambda: self.is_port_open(self.port) or self.stop_event.is_set(), interval=0.5)
        if self.stop_event.is_set():
            self.printed.set()
            return

        expected = len(self.tunnel_list)
        start = time.monotonic()
        seen: set[str] = set()
        collected: list[tuple[str, str]] = []

        while (time.monotonic() - start) < self.timeout and not self.stop_event.is_set():
            with self.urls_lock:
                for url, _, name in self.urls:
                    if url not in seen:
                        seen.add(url)
                        collected.append((name, url))
                ready = len(self.urls) >= expected
            if ready:
                break
            time.sleep(0.5)

        if collected:
            order = {n.lower(): i for i, n in enumerate(self.DISPLAY_PRIORITY)}
            collected.sort(key=lambda item: order.get(item[0].lower(), len(order)))
            print("\n--- Public URLs ---")
            for name, url in collected:
                print(f"{GREEN}[TUNNEL]{RESET} {CYAN}{name:<11}{RESET} : {url}")
            print("-------------------\n", flush=True)

        active_names = {name for name, _ in collected}
        missing = [t["name"] for t in self.tunnel_list if t["name"] not in active_names]
        if missing and not self.stop_event.is_set():
            print(f"{YELLOW}[WARN]{RESET} Tunnel timeout: {', '.join(missing)} (logs: {self.log_dir})", flush=True)

        self.printed.set()

    def __enter__(self) -> "TunnelManager":
        if self._is_running:
            raise RuntimeError("TunnelManager is already running.")
        if not self.tunnel_list:
            raise ValueError("No tunnels configured.")

        self.stop_event.clear()
        self.printed.clear()

        printer = Thread(target=self._print_worker, daemon=True)
        printer.start()
        self.jobs.append(printer)

        for spec in self.tunnel_list:
            worker = Thread(target=self._run_worker, args=(spec,), daemon=True)
            worker.start()
            self.jobs.append(worker)

        self._is_running = True
        return self

    def stop(self) -> None:
        if not self._is_running:
            return

        self.stop_event.set()
        for proc in self.processes:
            if proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    if self._windows:
                        try:
                            proc.send_signal(signal.CTRL_BREAK_EVENT)
                        except Exception:
                            pass
                    proc.kill()
            if proc.stdout:
                try:
                    proc.stdout.close()
                except Exception:
                    pass

        for job in self.jobs:
            job.join(timeout=3)

        self.urls.clear()
        self.jobs.clear()
        self.processes.clear()
        self._is_running = False

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()
