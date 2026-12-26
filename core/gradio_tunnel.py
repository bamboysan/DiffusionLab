"""Standalone Gradio FRP tunnel runner for local WebUI ports."""

from __future__ import annotations

import argparse
import atexit
import hashlib
import os
from pathlib import Path
import platform
import queue
import re
import secrets
import signal
import stat
import subprocess
import sys
import threading
import time
from typing import Optional

import requests

VERSION = "0.3"
CHUNK_SIZE = 128
TUNNEL_TIMEOUT_SECONDS = 30
GRADIO_API_SERVER = "https://api.gradio.app/v2/tunnel-request"

_machine = platform.machine()
if _machine == "x86_64":
    _machine = "amd64"
elif _machine == "aarch64":
    _machine = "arm64"

BINARY_REMOTE_NAME = f"frpc_{platform.system().lower()}_{_machine.lower()}"
EXTENSION = ".exe" if os.name == "nt" else ""
BINARY_URL = f"https://cdn-media.huggingface.co/frpc-gradio-{VERSION}/{BINARY_REMOTE_NAME}{EXTENSION}"
BINARY_DIR = Path("/tmp/diffusionlab-frpc")
BINARY_PATH = BINARY_DIR / f"{BINARY_REMOTE_NAME}_v{VERSION}{EXTENSION}"

CHECKSUMS = {
    "https://cdn-media.huggingface.co/frpc-gradio-0.3/frpc_windows_amd64.exe": "14bc0ea470be5d67d79a07412bd21de8a0a179c6ac1116d7764f68e942dc9ceb",
    "https://cdn-media.huggingface.co/frpc-gradio-0.3/frpc_linux_amd64": "c791d1f047b41ff5885772fc4bf20b797c6059bbd82abb9e31de15e55d6a57c4",
    "https://cdn-media.huggingface.co/frpc-gradio-0.3/frpc_linux_arm64": "823ced25104de6dc3c9f4798dbb43f20e681207279e6ab89c40e2176ccbf70cd",
    "https://cdn-media.huggingface.co/frpc-gradio-0.3/frpc_darwin_amd64": "930f8face3365810ce16689da81b7d1941fda4466225a7bbcbced9a2916a6e15",
    "https://cdn-media.huggingface.co/frpc-gradio-0.3/frpc_darwin_arm64": "dfac50c690aca459ed5158fad8bfbe99f9282baf4166cf7c410a6673fbc1f327",
}


class GradioTunnel:
    def __init__(
        self,
        remote_host: str,
        remote_port: int,
        local_host: str,
        local_port: int,
        share_token: str,
    ) -> None:
        self.remote_host = remote_host
        self.remote_port = remote_port
        self.local_host = local_host
        self.local_port = local_port
        self.share_token = share_token
        self.timeout = TUNNEL_TIMEOUT_SECONDS
        self.forward_logs = False
        self.proc: Optional[subprocess.Popen] = None
        self.url: Optional[str] = None
        self._line_queue: queue.Queue[Optional[str]] = queue.Queue()
        self._url_ready = threading.Event()
        self._pump_thread: Optional[threading.Thread] = None

    @staticmethod
    def ensure_binary() -> Path:
        if BINARY_PATH.exists():
            return BINARY_PATH
        BINARY_DIR.mkdir(parents=True, exist_ok=True)
        resp = requests.get(BINARY_URL, timeout=30)
        resp.raise_for_status()
        tmp_path = BINARY_PATH.with_name(f".{BINARY_PATH.name}.{os.getpid()}.tmp")
        tmp_path.write_bytes(resp.content)

        expected = CHECKSUMS.get(BINARY_URL)
        if expected:
            sha = hashlib.sha256()
            with tmp_path.open("rb") as fh:
                for chunk in iter(lambda: fh.read(CHUNK_SIZE * sha.block_size), b""):
                    sha.update(chunk)
            if sha.hexdigest() != expected:
                tmp_path.unlink(missing_ok=True)
                raise RuntimeError(f"Checksum mismatch for {BINARY_URL}")

        tmp_path.chmod(tmp_path.stat().st_mode | stat.S_IEXEC)
        os.replace(tmp_path, BINARY_PATH)
        return BINARY_PATH

    def kill(self) -> None:
        proc = self.proc
        if proc is not None:
            self.proc = None
            if proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    try:
                        proc.wait(timeout=2)
                    except Exception:
                        pass
                except Exception:
                    pass
            if proc.stdout is not None and self._pump_thread is None:
                try:
                    proc.stdout.close()
                except Exception:
                    pass
        if self._pump_thread is not None:
            self._pump_thread.join(timeout=2)
            self._pump_thread = None

    def wait(self) -> int:
        if self.proc is None:
            return 1
        return self.proc.wait()

    def start(self) -> str:
        binary = self.ensure_binary()
        cmd = [
            str(binary),
            "http",
            "-n",
            self.share_token,
            "-l",
            str(self.local_port),
            "-i",
            self.local_host,
            "--uc",
            "--sd",
            "random",
            "--ue",
            "--server_addr",
            f"{self.remote_host}:{self.remote_port}",
            "--disable_log_color",
        ]
        self._url_ready.clear()
        self._line_queue = queue.Queue()
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        self._pump_thread = threading.Thread(
            target=self._pump_stdout,
            args=(self.proc,),
            daemon=True,
        )
        self._pump_thread.start()
        atexit.register(self.kill)
        return self._read_url()

    def _pump_stdout(self, proc: subprocess.Popen) -> None:
        """Continuously drain frpc stdout so the OS pipe buffer never fills and blocks frpc."""
        stream = proc.stdout
        if stream is None:
            self._line_queue.put(None)
            return
        try:
            for raw in iter(stream.readline, b""):
                line = raw.decode("utf-8", errors="ignore")
                if not self._url_ready.is_set():
                    self._line_queue.put(line)
                elif self.forward_logs:
                    sys.stderr.write(line)
                    sys.stderr.flush()
        except Exception:
            pass
        finally:
            try:
                stream.close()
            except Exception:
                pass
            self._line_queue.put(None)

    def _read_url(self) -> str:
        deadline = time.monotonic() + self.timeout
        logs: list[str] = []

        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                line = self._line_queue.get(timeout=min(0.5, remaining))
            except queue.Empty:
                if self.proc is not None and self.proc.poll() is not None:
                    break
                continue
            if line is None:
                break
            logs.append(line.strip())
            if "start proxy success" in line:
                match = re.search(r"start proxy success:\s*(\S+)", line)
                if match:
                    self.url = match.group(1)
                    self._url_ready.set()
                    return self.url
            if "login to server failed" in line:
                break

        self.kill()
        raise RuntimeError("Could not establish Gradio tunnel:\n" + "\n".join(logs))


def open_gradio_tunnel(port: int, subdomain: str | None = None) -> tuple[GradioTunnel, str]:
    resp = requests.get(GRADIO_API_SERVER, timeout=20)
    resp.raise_for_status()
    payload = resp.json()[0]
    tunnel = GradioTunnel(
        remote_host=payload["host"],
        remote_port=int(payload["port"]),
        local_host="127.0.0.1",
        local_port=port,
        share_token=subdomain or secrets.token_urlsafe(32),
    )
    url = tunnel.start()
    return tunnel, url


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a Gradio FRP tunnel for a local port.")
    parser.add_argument("-p", "--port", type=int, help="Local port number.")
    parser.add_argument("port_positional", type=int, nargs="?", help="Local port number.")
    parser.add_argument("--sd", "--subdomain", type=str, default=None, help="Optional share token.")
    args = parser.parse_args()

    port = args.port_positional if args.port_positional is not None else args.port
    if port is None:
        parser.error("Port argument is required. Pass --port PORT or a positional port.")

    tunnel, url = open_gradio_tunnel(port, args.sd)

    def _handle_signal(_signum, _frame) -> None:
        tunnel.kill()
        sys.exit(0)

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    print(url, flush=True)
    tunnel.forward_logs = True
    try:
        rc = tunnel.wait()
        sys.exit(rc if rc != 0 else 1)
    except KeyboardInterrupt:
        tunnel.kill()
        sys.exit(0)


if __name__ == "__main__":
    main()
