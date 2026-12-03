"""Manage the Cloudflare quick tunnel for the local backend."""

import re
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Any
from urllib.parse import quote

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_TRYCLOUDFLARE_URL = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com\b")
_START_TIMEOUT = "Cloudflare Tunnel 启动超时，请检查网络连接"
_EXIT_MESSAGE = "Cloudflare Tunnel 进程已退出"


def find_cloudflared() -> str | None:
    """Find the CLI on PATH or in a known Windows installation directory."""
    executable = shutil.which("cloudflared")
    if executable:
        return str(Path(executable).resolve())
    for path in (
        Path(r"C:\Program Files (x86)\cloudflared\cloudflared.exe"),
        Path(r"C:\Program Files\cloudflared\cloudflared.exe"),
        PROJECT_ROOT / "data" / "bin" / "cloudflared.exe",
    ):
        if path.is_file():
            return str(path.resolve())
    return None


def extract_trycloudflare_url(line: str) -> str | None:
    """Extract the public quick-tunnel URL from a cloudflared log line."""
    match = _TRYCLOUDFLARE_URL.search(line)
    return match.group().lower() if match else None


class TunnelManager:
    """Own one cloudflared process and synchronize its startup and shutdown."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._proc: subprocess.Popen | None = None
        self._public_url = ""
        self._status = "stopped"
        self._error = ""
        self._ready_event = threading.Event()

    def _read_output(self, proc: subprocess.Popen) -> None:
        """Drain the subprocess output and report readiness or an early exit."""
        last_line = ""
        if proc.stdout is not None:
            for line in proc.stdout:
                last_line = line.strip() or last_line
                public_url = extract_trycloudflare_url(line)
                if public_url:
                    with self._lock:
                        if self._proc is proc and self._status == "starting":
                            self._public_url = public_url
                            self._status = "running"
                            self._ready_event.set()

        with self._lock:
            if self._proc is proc:
                self._public_url = ""
                self._status = "error"
                self._error = last_line or _EXIT_MESSAGE
                self._ready_event.set()

    def _stop_process(self) -> None:
        """Detach and reap the current process with the manager lock held."""
        proc, self._proc = self._proc, None
        self._ready_event.set()
        if proc is None or proc.poll() is not None:
            return
        try:
            proc.terminate()
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        except ProcessLookupError:
            pass

    def start(self, port: int = 8000, token: str = "", timeout: float = 15.0) -> dict[str, Any]:
        """Start a quick tunnel and wait for its public URL."""
        with self._lock:
            alive = self._proc is not None and self._proc.poll() is None
            if alive and self._public_url:
                return self.get_status(token=token)
            if not (alive and self._status == "starting"):
                self._stop_process()
                self._public_url = ""
                self._error = ""
                executable = find_cloudflared()
                if not executable:
                    self._status = "error"
                    self._error = "未检测到 cloudflared（请先安装 Cloudflare Tunnel CLI）"
                    raise RuntimeError(self._error)
                try:
                    self._proc = subprocess.Popen(
                        [executable, "tunnel", "--url", f"http://127.0.0.1:{int(port)}", "--no-autoupdate"],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    )
                except (OSError, ValueError) as exc:
                    self._status = "error"
                    self._error = str(exc)
                    raise RuntimeError(self._error) from exc
                self._ready_event = threading.Event()
                self._status = "starting"
                threading.Thread(target=self._read_output, args=(self._proc,), daemon=True).start()
            ready_event = self._ready_event

        ready_event.wait(timeout=timeout)
        with self._lock:
            if ready_event is not self._ready_event:
                raise RuntimeError("Cloudflare Tunnel 启动已中断")
            if self._status == "starting":
                self._stop_process()
                self._status = "error"
                self._error = _START_TIMEOUT
            status = self.get_status(token=token)
            if not status["running"]:
                raise RuntimeError(self._error or _START_TIMEOUT)
            return status

    def stop(self) -> dict[str, Any]:
        """Stop the tunnel and clear its public URLs and error state."""
        with self._lock:
            self._stop_process()
            self._public_url = ""
            self._status = "stopped"
            self._error = ""
            return self.get_status()

    def get_status(self, token: str = "") -> dict[str, Any]:
        """Return the tunnel state and session-specific public links."""
        with self._lock:
            if self._proc is not None and self._proc.poll() is not None:
                self._public_url = ""
                self._status = "error"
                self._error = self._error or _EXIT_MESSAGE
                self._ready_event.set()

            executable = find_cloudflared()
            public_url = self._public_url
            magic_url = f"{public_url}/m" if public_url else ""
            shortcut_ping_url = ""
            if public_url and token:
                encoded_token = quote(token)
                magic_url += f"?t={encoded_token}"
                shortcut_ping_url = f"{public_url}/api/ping?t={encoded_token}&device=Phone&status=active"
            return {
                "running": self._status == "running" and bool(public_url),
                "status": self._status,
                "public_url": public_url,
                "magic_url": magic_url,
                "shortcut_ping_url": shortcut_ping_url,
                "cloudflared_available": bool(executable),
                "cloudflared_path": executable or "",
                "error": self._error,
            }


tunnel_manager = TunnelManager()
