"""Thread-safe, self-healing, icon-free multi-tunnel manager for cloud WebUI exposure."""

from __future__ import annotations

import json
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

import requests

from core.logger import CYAN, GREEN, RESET, YELLOW

StrOrPath = Union[str, Path]
StrOrPattern = Union[str, re.Pattern]


class TunnelSpec(TypedDict):
    command: str
    pattern: re.Pattern
    name: str
    note: Optional[str]
    callback: Optional[Callable[[str, Optional[str], Optional[str]], None]]


class TunnelManager:
    """Run one or more self-healing reverse-proxy tunnels against a local port.

    If an individual tunnel process drops or expires (for example Pinggy at 60 min),
    only that tunnel is automatically restarted while the WebUI and sibling tunnels
    keep running without interruption.
    """

    DISPLAY_PRIORITY = ("Cloudflared", "Gradio", "Ngrok", "Zrok", "Pinggy")

    def __init__(
        self,
        port: int,
        check_local_port: bool = True,
        timeout: int = 30,
        log_dir: StrOrPath | None = None,
        state_file: StrOrPath | None = None,
        auto_restart: bool = True,
        max_restarts: int = 20,
        health_check_interval: float = 60.0,
        max_health_failures: int = 3,
        debug: bool = False,
    ) -> None:
        self.port = port
        self.check_local_port = check_local_port
        self.timeout = max(5, timeout)
        self.log_dir = Path(log_dir) if log_dir else Path("/tmp/diffusionlab-tunnels")
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.state_file = Path(state_file) if state_file else None
        self.auto_restart = auto_restart
        self.max_restarts = max(0, max_restarts)
        self.health_check_interval = float(health_check_interval)
        self.max_health_failures = max(1, int(max_health_failures))
        self.debug = debug

        self._is_running = False
        self._windows = os.name == "nt"
        self.urls: list[tuple[str, Optional[str], str]] = []
        self.active_urls: dict[str, str] = {}
        self._last_urls: dict[str, str] = {}
        self._url_activated_at: dict[str, float] = {}
        self._health_failures: dict[str, int] = {}
        self._announced: set[str] = set()
        self.urls_lock = Lock()
        self.proc_lock = Lock()
        self.jobs: list[Thread] = []
        self.processes: dict[str, subprocess.Popen] = {}
        self.tunnel_list: list[TunnelSpec] = []
        self.stop_event = Event()
        self.printed = Event()

        self.logger = logging.getLogger(f"diffusionlab.tunnel.{port}")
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
    def probe_tunnel_url(url: str, timeout: float = 8.0) -> bool:
        """Probe a public tunnel URL; return False on network error or dead-edge HTTP codes."""
        try:
            with requests.get(
                url,
                headers={"User-Agent": "DiffusionLab-HealthProbe/1.0", "Range": "bytes=0-255"},
                timeout=timeout,
                allow_redirects=False,
                stream=True,
            ) as resp:
                code = resp.status_code
                if code in (404, 502, 503, 504) or code >= 520:
                    return False
                return 100 <= code < 500
        except requests.RequestException:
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

    def _persist_urls(self) -> None:
        if self.state_file is None:
            return
        try:
            self.state_file.parent.mkdir(parents=True, exist_ok=True)
            with self.urls_lock:
                snapshot = dict(self.active_urls)
            tmp = self.state_file.with_name(f".{self.state_file.name}.tmp")
            tmp.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
            os.replace(tmp, self.state_file)
        except Exception:
            pass

    def _extract_url(self, line: str, spec: TunnelSpec, announce_reconnect: bool = False) -> bool:
        match = spec["pattern"].search(line)
        if not match:
            return False

        url = match.group().strip()
        if not url.startswith(("http://", "https://")):
            url = f"https://{url}"

        name = spec["name"]
        print_kind: str | None = None
        with self.urls_lock:
            prev = self._last_urls.get(name)
            self._last_urls[name] = url
            self.active_urls[name] = url
            self._url_activated_at[name] = time.monotonic()
            self._health_failures[name] = 0
            if prev != url:
                self.urls.append((url, spec.get("note"), name))
            if self.printed.is_set():
                if prev is not None and prev != url:
                    self._announced.add(name)
                    print_kind = "reconnect"
                elif name not in self._announced:
                    self._announced.add(name)
                    print_kind = "initial"

        self._persist_urls()

        if print_kind == "reconnect" or (announce_reconnect and print_kind == "initial" and prev is not None):
            print(
                f"\n{GREEN}[RECONNECT]{RESET} {CYAN}{name:<11}{RESET} : {url}\n",
                flush=True,
            )
        elif print_kind == "initial":
            note = f"  ({spec['note']})" if spec.get("note") else ""
            print(
                f"{GREEN}[TUNNEL]{RESET} {CYAN}{name:<11}{RESET} : {url}{note}",
                flush=True,
            )

        cb = spec.get("callback")
        if cb:
            try:
                cb(url, spec.get("note"), name)
            except Exception:
                pass
        return True

    def _is_local_port_still_alive(self) -> bool:
        """Confirm local WebUI is truly down (3 checks) rather than briefly busy loading a checkpoint."""
        for attempt in range(3):
            if self.stop_event.is_set():
                return False
            if self.is_port_open(self.port):
                return True
            if attempt < 2 and self.stop_event.wait(1.0):
                return False
        return False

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
        restarts = 0

        while not self.stop_event.is_set():
            started_at = time.monotonic()
            proc: subprocess.Popen | None = None
            try:
                popen_kwargs: dict = {
                    "stdout": subprocess.PIPE,
                    "stderr": subprocess.STDOUT,
                    "stdin": subprocess.DEVNULL,
                    "text": True,
                    "encoding": "utf-8",
                    "errors": "replace",
                    "bufsize": 1,
                }
                if self._windows:
                    popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                else:
                    popen_kwargs["start_new_session"] = True
                proc = subprocess.Popen(cmd, **popen_kwargs)
                with self.proc_lock:
                    if self.stop_event.is_set():
                        proc.terminate()
                        break
                    self.processes[name] = proc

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
                            extracted = self._extract_url(
                                line, spec, announce_reconnect=(restarts > 0)
                            )
                proc.wait()
            except Exception as exc:
                with log_file.open("a", encoding="utf-8") as log_fh:
                    log_fh.write(f"[ERROR] {exc}\n")
            finally:
                if proc is not None and proc.stdout is not None:
                    try:
                        proc.stdout.close()
                    except Exception:
                        pass
                with self.urls_lock:
                    was_active = self.active_urls.pop(name, None) is not None
                    self._url_activated_at.pop(name, None)
                    self._health_failures.pop(name, None)
                if was_active:
                    self._persist_urls()

            if self.stop_event.is_set() or not self.auto_restart:
                break

            # Stop respawning if the local WebUI port itself went down
            if self.check_local_port and not self._is_local_port_still_alive():
                break

            uptime = time.monotonic() - started_at
            if uptime > 300:
                restarts = 0

            restarts += 1
            if restarts > self.max_restarts:
                print(
                    f"{YELLOW}[WARN]{RESET} Tunnel {name} reached max restarts ({self.max_restarts}).",
                    flush=True,
                )
                break

            delay = min(15, 2 * restarts)
            if self.printed.is_set():
                print(
                    f"{YELLOW}[WARN]{RESET} Tunnel {name} disconnected; reconnecting in {delay}s (WebUI still running)...",
                    flush=True,
                )
            if self.stop_event.wait(delay):
                break

    def _print_worker(self) -> None:
        if self.check_local_port:
            self.wait_for(lambda: self.is_port_open(self.port) or self.stop_event.is_set(), interval=0.5)
        if self.stop_event.is_set():
            self.printed.set()
            return

        expected = len(self.tunnel_list)
        start = time.monotonic()
        first_ready_at: float | None = None
        grace_after_first = 6.0

        while (time.monotonic() - start) < self.timeout and not self.stop_event.is_set():
            with self.urls_lock:
                count = len(self.active_urls)
            if count >= expected:
                break
            if count > 0:
                if first_ready_at is None:
                    first_ready_at = time.monotonic()
                elif (time.monotonic() - first_ready_at) >= grace_after_first:
                    break
            time.sleep(0.5)

        with self.urls_lock:
            collected = list(self.active_urls.items())
            for name, _ in collected:
                self._announced.add(name)
            self.printed.set()

        if collected:
            order = {n.lower(): i for i, n in enumerate(self.DISPLAY_PRIORITY)}
            collected.sort(key=lambda item: order.get(item[0].lower(), len(order)))
            notes = {t["name"]: t.get("note") for t in self.tunnel_list}
            print("\n--- Public URLs (switch to any backup URL if one drops) ---")
            for name, url in collected:
                note = f"  ({notes[name]})" if notes.get(name) else ""
                print(f"{GREEN}[TUNNEL]{RESET} {CYAN}{name:<11}{RESET} : {url}{note}")
            print("-----------------------------------------------------------\n", flush=True)

        active_names = {name for name, _ in collected}
        missing = [t["name"] for t in self.tunnel_list if t["name"] not in active_names]
        timed_out = (time.monotonic() - start) >= self.timeout
        if missing and not self.stop_event.is_set():
            if timed_out:
                print(f"{YELLOW}[WARN]{RESET} Tunnel timeout: {', '.join(missing)} (logs: {self.log_dir})", flush=True)
            else:
                print(f"[INFO] Connecting in background: {', '.join(missing)}", flush=True)

    def _health_worker(self) -> None:
        """Periodically probe active public URLs and terminate zombie tunnel processes."""
        while not self.stop_event.wait(self.health_check_interval):
            if self.check_local_port and not self.is_port_open(self.port):
                continue
            now = time.monotonic()
            with self.urls_lock:
                targets = [
                    (name, url)
                    for name, url in self.active_urls.items()
                    if (now - self._url_activated_at.get(name, now)) >= self.health_check_interval
                ]
            for name, url in targets:
                if self.stop_event.is_set():
                    return
                if self.probe_tunnel_url(url):
                    with self.urls_lock:
                        if self.active_urls.get(name) == url:
                            self._health_failures[name] = 0
                    continue
                if self.check_local_port and not self.is_port_open(self.port):
                    continue
                restart_needed = False
                with self.urls_lock:
                    if self.active_urls.get(name) == url:
                        fails = self._health_failures.get(name, 0) + 1
                        self._health_failures[name] = fails
                        restart_needed = fails >= self.max_health_failures
                        if restart_needed:
                            self._health_failures[name] = 0
                if restart_needed:
                    print(
                        f"{YELLOW}[WARN]{RESET} Tunnel {name} failed {self.max_health_failures} "
                        "health probes; restarting zombie tunnel...",
                        flush=True,
                    )
                    with self.proc_lock:
                        zombie = self.processes.get(name)
                    if zombie is not None and zombie.poll() is None:
                        try:
                            if not self._windows:
                                os.killpg(os.getpgid(zombie.pid), signal.SIGTERM)
                            else:
                                zombie.terminate()
                        except (ProcessLookupError, OSError):
                            pass

    def __enter__(self) -> "TunnelManager":
        if self._is_running:
            raise RuntimeError("TunnelManager is already running.")
        if not self.tunnel_list:
            raise ValueError("No tunnels configured.")

        self.stop_event.clear()
        self.printed.clear()
        with self.urls_lock:
            self._announced.clear()
            self.active_urls.clear()
            self._last_urls.clear()
            self._url_activated_at.clear()
            self._health_failures.clear()
            self.urls.clear()
        self._persist_urls()

        printer = Thread(target=self._print_worker, daemon=True)
        printer.start()
        self.jobs.append(printer)

        for spec in self.tunnel_list:
            worker = Thread(target=self._run_worker, args=(spec,), daemon=True)
            worker.start()
            self.jobs.append(worker)

        if self.auto_restart and self.health_check_interval > 0:
            healer = Thread(target=self._health_worker, daemon=True)
            healer.start()
            self.jobs.append(healer)

        self._is_running = True
        return self

    def stop(self) -> None:
        if not self._is_running:
            return

        self.stop_event.set()
        with self.proc_lock:
            procs = list(self.processes.values())
            self.processes.clear()

        for proc in procs:
            if proc.poll() is None:
                try:
                    if not self._windows:
                        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                    else:
                        proc.terminate()
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    if self._windows:
                        ctrl_break = getattr(signal, "CTRL_BREAK_EVENT", None)
                        if ctrl_break is not None:
                            try:
                                proc.send_signal(ctrl_break)
                            except Exception:
                                pass
                        proc.kill()
                    else:
                        try:
                            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                except ProcessLookupError:
                    pass
            if proc.stdout:
                try:
                    proc.stdout.close()
                except Exception:
                    pass

        for job in self.jobs:
            job.join(timeout=3)

        with self.urls_lock:
            self.urls.clear()
            self.active_urls.clear()
            self._last_urls.clear()
            self._url_activated_at.clear()
            self._health_failures.clear()
        self._persist_urls()
        self.jobs.clear()
        self._is_running = False

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()
