"""Standalone Windows desktop perception probe for Yui-Core v2.

Zero imports from kernel or server packages; communicates strictly over HTTP JSON.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import socket
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "config.json"

DEFAULT_PRIVACY_BLOCKLIST: tuple[str, ...] = (
    "incognito",
    "inprivate",
    "private browsing",
    "无痕",
    "隐私窗口",
    "1password",
    "bitwarden",
    "keepass",
    "lastpass",
    "dashlane",
    "enpass",
    "vaultwarden",
    "keychain",
    "网银",
    "网上银行",
    "online banking",
    "收银台",
    "验证码",
    "authenticator",
    "2fa",
    "otp",
    "password",
    "密码",
    "credit card",
    "信用卡",
    "支付宝付款",
)


class _LASTINPUTINFO(ctypes.Structure):
    _fields_ = [("cbSize", ctypes.c_uint), ("dwTime", ctypes.c_uint)]


class _SYSTEM_POWER_STATUS(ctypes.Structure):
    _fields_ = [
        ("ACLineStatus", ctypes.c_ubyte),
        ("BatteryFlag", ctypes.c_ubyte),
        ("BatteryLifePercent", ctypes.c_ubyte),
        ("SystemStatusFlag", ctypes.c_ubyte),
        ("BatteryLifeTime", ctypes.c_uint32),
        ("BatteryFullLifeTime", ctypes.c_uint32),
    ]


def now_iso_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def get_windows_idle_seconds() -> float:
    """Return seconds since last keyboard/mouse input via Win32 GetLastInputInfo."""
    if sys.platform != "win32":
        return 0.0
    try:
        lii = _LASTINPUTINFO()
        lii.cbSize = ctypes.sizeof(_LASTINPUTINFO)
        if not ctypes.windll.user32.GetLastInputInfo(ctypes.byref(lii)):
            return 0.0
        tick = ctypes.windll.kernel32.GetTickCount()
        elapsed_ms = (tick - lii.dwTime) & 0xFFFFFFFF
        return elapsed_ms / 1000.0
    except (AttributeError, OSError):
        return 0.0


def get_windows_battery_info() -> tuple[Optional[int], Optional[bool]]:
    """Return (battery_pct, charging) on Windows, or (None, None) when unavailable."""
    if sys.platform != "win32":
        return None, None
    status = _SYSTEM_POWER_STATUS()
    try:
        if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)):
            return None, None
    except (AttributeError, OSError):
        return None, None
    pct = int(status.BatteryLifePercent)
    ac = int(status.ACLineStatus)
    charging = bool(ac) if ac in (0, 1) else None
    return (None if pct == 255 or pct > 100 else pct), charging


def _get_foreground_via_ctypes() -> tuple[str, str]:
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32
    user32.GetForegroundWindow.restype = wintypes.HWND
    user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetWindowThreadProcessId.argtypes = [
        wintypes.HWND,
        ctypes.POINTER(wintypes.DWORD),
    ]

    hwnd = user32.GetForegroundWindow()
    if not hwnd:
        return "", ""
    title_buf = ctypes.create_unicode_buffer(4096)
    user32.GetWindowTextW(hwnd, title_buf, len(title_buf))
    title = title_buf.value.strip()

    pid = wintypes.DWORD()
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    if not pid.value:
        return "", title

    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.QueryFullProcessImageNameW.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.LPWSTR,
        ctypes.POINTER(wintypes.DWORD),
    ]
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]

    proc_handle = kernel32.OpenProcess(0x1000, False, pid.value)
    if not proc_handle:
        return "", title
    try:
        path_buf = ctypes.create_unicode_buffer(32768)
        size = wintypes.DWORD(len(path_buf))
        if kernel32.QueryFullProcessImageNameW(proc_handle, 0, path_buf, ctypes.byref(size)):
            return Path(path_buf.value).name, title
        return "", title
    finally:
        kernel32.CloseHandle(proc_handle)


def get_active_window() -> tuple[str, str]:
    """Return (process_name, window_title) of the Windows foreground window."""
    if sys.platform != "win32":
        return "", ""
    try:
        import psutil  # type: ignore
        import win32gui  # type: ignore
        import win32process  # type: ignore

        hwnd = win32gui.GetForegroundWindow()
        if not hwnd:
            return "", ""
        title = (win32gui.GetWindowText(hwnd) or "").strip()
        _, pid = win32process.GetWindowThreadProcessId(hwnd)
        if pid <= 0:
            return "", title
        try:
            proc_name = psutil.Process(pid).name()
            return proc_name, title
        except (psutil.NoSuchProcess, psutil.AccessDenied, ValueError):
            return "", title
    except ImportError:
        try:
            return _get_foreground_via_ctypes()
        except Exception:
            return "", ""
    except Exception:
        return "", ""


def is_private_activity(
    process_name: str,
    window_title: str,
    extra_blocklist: Sequence[str] = (),
) -> bool:
    """Return True when local privacy rules match the process name or window title."""
    combined = f"{process_name or ''} {window_title or ''}".casefold()
    if not combined.strip():
        return False
    terms = list(DEFAULT_PRIVACY_BLOCKLIST) + [
        str(x).strip().casefold() for x in extra_blocklist if str(x).strip()
    ]
    return any(term in combined for term in terms)


def sanitize_sample(
    process_name: str,
    window_title: str,
    *,
    extra_blocklist: Sequence[str] = (),
    privacy_mode: str = "mask",
) -> Optional[dict[str, Any]]:
    """Apply local privacy filtering so sensitive titles never leave the machine."""
    proc = (process_name or "").strip()
    title = (window_title or "").strip()
    if is_private_activity(proc, title, extra_blocklist):
        if (privacy_mode or "mask").strip().lower() == "skip":
            return None
        return {
            "process_name": "",
            "window_title": "",
            "is_private": True,
        }
    return {
        "process_name": proc,
        "window_title": title,
        "is_private": False,
    }


class ProbeDeduplicator:
    """Emit immediately on state/window transitions and throttle steady heartbeats."""

    def __init__(
        self,
        *,
        heartbeat_interval_sec: float = 60.0,
        idle_threshold_sec: float = 180.0,
        return_idle_cutoff_sec: float = 10.0,
    ) -> None:
        self.heartbeat_interval_sec = max(5.0, float(heartbeat_interval_sec))
        self.idle_threshold_sec = max(10.0, float(idle_threshold_sec))
        self.return_idle_cutoff_sec = max(1.0, float(return_idle_cutoff_sec))
        self.is_away = False
        self.last_signature: Optional[tuple[str, ...]] = None
        self.last_sent_mono: Optional[float] = None

    def evaluate(
        self,
        *,
        idle_seconds: float,
        process_name: str,
        window_title: str,
        is_private: bool,
        now_mono: float,
    ) -> Optional[str]:
        """Return effective status ('active'|'away'|'private') if upload should fire, else None."""
        idle = max(0.0, float(idle_seconds))
        if not self.is_away and idle >= self.idle_threshold_sec:
            self.is_away = True
        elif self.is_away and idle < self.return_idle_cutoff_sec:
            self.is_away = False

        if self.is_away:
            status = "away"
            sig: tuple[str, ...] = ("away",)
        elif is_private:
            status = "private"
            sig = ("private",)
        else:
            status = "active"
            sig = ("active", process_name, window_title)

        changed = sig != self.last_signature
        due_heartbeat = (
            self.last_sent_mono is None
            or (now_mono - self.last_sent_mono) >= self.heartbeat_interval_sec
        )
        if changed or due_heartbeat:
            self.last_signature = sig
            self.last_sent_mono = now_mono
            return status
        return None


class BackoffController:
    """Silent exponential reconnect/retry backoff on network or server failures."""

    def __init__(self, *, base_sec: float = 5.0, max_sec: float = 60.0) -> None:
        self.base_sec = max(1.0, float(base_sec))
        self.max_sec = max(self.base_sec, float(max_sec))
        self.failures = 0

    def record_success(self) -> float:
        self.failures = 0
        return 0.0

    def record_failure(self) -> float:
        self.failures += 1
        delay = self.base_sec * (2 ** min(self.failures - 1, 6))
        return min(self.max_sec, delay)


def post_perception(
    url: str,
    payload: dict[str, Any],
    token: str,
    *,
    timeout_sec: float = 10.0,
) -> tuple[bool, Optional[dict[str, Any]]]:
    """POST JSON payload to cloud kernel using stdlib urllib with silent error containment."""
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json; charset=utf-8",
        "User-Agent": "Yui-Desktop-Probe/2.0",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            if 200 <= getattr(resp, "status", 200) < 300:
                parsed = json.loads(raw) if raw.strip() else {}
                return True, parsed if isinstance(parsed, dict) else {}
            return False, None
    except (
        urllib.error.URLError,
        urllib.error.HTTPError,
        TimeoutError,
        OSError,
        ValueError,
    ):
        return False, None


class DesktopProbeClient:
    """Coordinate sampling, local privacy redaction, deduplication, and cloud upload."""

    def __init__(
        self,
        *,
        server_url: str,
        endpoint: str = "/v1/perception/desktop",
        token: str = "",
        user_id: str = "owner",
        persona_id: str = "default",
        device_id: str = "",
        device_name: str = "",
        poll_interval_sec: float = 2.0,
        heartbeat_interval_sec: float = 60.0,
        idle_threshold_sec: float = 180.0,
        request_timeout_sec: float = 10.0,
        privacy_mode: str = "mask",
        privacy_blocklist_extra: Sequence[str] = (),
        sampler: Optional[Callable[[], tuple[str, str, float, Optional[int], Optional[bool]]]] = None,
        sender: Optional[Callable[[str, dict[str, Any], str, float], tuple[bool, Optional[dict[str, Any]]]]] = None,
    ) -> None:
        hostname = socket.gethostname()
        base = server_url.rstrip("/")
        ep = "/" + endpoint.lstrip("/")
        self.target_url = f"{base}{ep}"
        self.token = token.strip()
        self.user_id = (user_id or "owner").strip() or "owner"
        self.persona_id = (persona_id or "default").strip() or "default"
        self.device_id = (device_id or "").strip() or f"pc_{hostname.lower()}"
        self.device_name = (device_name or "").strip() or hostname
        self.poll_interval_sec = max(1.0, float(poll_interval_sec))
        self.request_timeout_sec = max(1.0, float(request_timeout_sec))
        self.privacy_mode = privacy_mode
        self.privacy_blocklist_extra = tuple(privacy_blocklist_extra)
        self.dedup = ProbeDeduplicator(
            heartbeat_interval_sec=heartbeat_interval_sec,
            idle_threshold_sec=idle_threshold_sec,
        )
        self.backoff = BackoffController(base_sec=self.poll_interval_sec, max_sec=60.0)
        self._sampler = sampler or self._default_sample
        self._sender = sender or (
            lambda u, p, t, to: post_perception(u, p, t, timeout_sec=to)
        )

    @staticmethod
    def _default_sample() -> tuple[str, str, float, Optional[int], Optional[bool]]:
        idle = get_windows_idle_seconds()
        proc, title = get_active_window()
        battery_pct, charging = get_windows_battery_info()
        return proc, title, idle, battery_pct, charging

    def step_once(self, *, now_mono: Optional[float] = None, force: bool = False) -> dict[str, Any]:
        """Collect one sample, redact locally, and send if changed or heartbeat due."""
        mono = time.monotonic() if now_mono is None else float(now_mono)
        proc, title, idle, battery_pct, charging = self._sampler()
        sanitized = sanitize_sample(
            proc,
            title,
            extra_blocklist=self.privacy_blocklist_extra,
            privacy_mode=self.privacy_mode,
        )
        if sanitized is None:
            return {"sent": False, "skipped": "privacy_skip"}

        if (
            not force
            and idle < self.dedup.idle_threshold_sec
            and not sanitized["is_private"]
            and not sanitized["process_name"]
            and not sanitized["window_title"]
        ):
            return {"sent": False, "skipped": "empty_foreground"}

        if force:
            status = "away" if idle >= self.dedup.idle_threshold_sec else (
                "private" if sanitized["is_private"] else "active"
            )
            self.dedup.last_sent_mono = mono
        else:
            status = self.dedup.evaluate(
                idle_seconds=idle,
                process_name=sanitized["process_name"],
                window_title=sanitized["window_title"],
                is_private=sanitized["is_private"],
                now_mono=mono,
            )
            if status is None:
                return {"sent": False, "skipped": "dedup"}

        payload = {
            "user_id": self.user_id,
            "persona_id": self.persona_id,
            "device_id": self.device_id,
            "device_name": self.device_name,
            "platform": "Windows",
            "process_name": "" if status == "away" else sanitized["process_name"],
            "window_title": "" if status == "away" else sanitized["window_title"],
            "idle_seconds": int(max(0.0, idle)),
            "status": status,
            "is_private": bool(sanitized["is_private"]) and status != "away",
            "battery_pct": battery_pct,
            "charging": charging,
            "timestamp": now_iso_utc(),
        }
        ok, resp = self._sender(self.target_url, payload, self.token, self.request_timeout_sec)
        wait_sec = self.backoff.record_success() if ok else self.backoff.record_failure()
        return {
            "sent": True,
            "ok": ok,
            "status": status,
            "payload": payload,
            "response": resp,
            "backoff_sec": wait_sec,
        }

    def run_forever(self, *, quiet: bool = False) -> None:
        """Poll desktop activity indefinitely with silent reconnect backoff."""
        if not quiet:
            print(
                f"[YUI-PROBE] target={self.target_url} user={self.user_id} "
                f"persona={self.persona_id} poll={self.poll_interval_sec}s "
                f"heartbeat={self.dedup.heartbeat_interval_sec}s",
                flush=True,
            )
        while True:
            sleep_sec = self.poll_interval_sec
            try:
                res = self.step_once()
                if res.get("sent") and not res.get("ok"):
                    backoff = float(res.get("backoff_sec") or 0.0)
                    sleep_sec = max(self.poll_interval_sec, backoff)
            except Exception:
                sleep_sec = max(self.poll_interval_sec, self.backoff.record_failure())
            time.sleep(sleep_sec)


def load_probe_config(config_path: Path) -> dict[str, Any]:
    if not config_path.is_file():
        return {}
    try:
        parsed = json.loads(config_path.read_text(encoding="utf-8"))
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Yui-Core v2 Standalone Desktop Probe")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="JSON 配置文件路径")
    parser.add_argument("--server", help="云端内核 URL，例如 https://yuankong.eu")
    parser.add_argument("--token", help="YUI_CORE_TOKEN Bearer 鉴权令牌")
    parser.add_argument("--user-id", help="用户 ID，默认 owner")
    parser.add_argument("--persona-id", help="角色 ID，默认 default")
    parser.add_argument("--interval", type=float, help="轮询间隔（秒），默认 2")
    parser.add_argument("--heartbeat", type=float, help="静态保活心跳间隔（秒），默认 60")
    parser.add_argument("--idle-sec", type=float, help="闲置离座判定阈值（秒），默认 180")
    parser.add_argument("--privacy-mode", choices=["mask", "skip"], help="隐私窗口处理模式")
    parser.add_argument("--once", action="store_true", help="采集并上报一次后退出")
    parser.add_argument("--quiet", action="store_true", help="静默模式，不打印启动日志")
    args = parser.parse_args(argv)

    cfg = load_probe_config(args.config.expanduser())
    server_url = (
        args.server
        or os.getenv("YUI_PROBE_SERVER_URL")
        or str(cfg.get("server_url") or "")
        or "http://127.0.0.1:8100"
    )
    token = (
        args.token
        or os.getenv("YUI_CORE_TOKEN")
        or str(cfg.get("token") or "")
    )
    extra_env = [
        x.strip()
        for x in os.getenv("YUI_PROBE_PRIVACY_BLOCKLIST", "").split(",")
        if x.strip()
    ]
    extra_cfg = cfg.get("privacy_blocklist_extra")
    extra_blocklist = (
        list(extra_cfg) if isinstance(extra_cfg, list) else []
    ) + extra_env

    client = DesktopProbeClient(
        server_url=server_url,
        endpoint=str(cfg.get("endpoint") or "/v1/perception/desktop"),
        token=token,
        user_id=args.user_id or os.getenv("YUI_USER_ID") or str(cfg.get("user_id") or "owner"),
        persona_id=args.persona_id or os.getenv("YUI_PERSONA_ID") or str(cfg.get("persona_id") or "default"),
        device_id=str(cfg.get("device_id") or ""),
        device_name=str(cfg.get("device_name") or ""),
        poll_interval_sec=args.interval or float(cfg.get("poll_interval_sec") or 2.0),
        heartbeat_interval_sec=args.heartbeat or float(cfg.get("heartbeat_interval_sec") or 60.0),
        idle_threshold_sec=args.idle_sec or float(cfg.get("idle_threshold_sec") or 180.0),
        request_timeout_sec=float(cfg.get("request_timeout_sec") or 10.0),
        privacy_mode=args.privacy_mode or str(cfg.get("privacy_mode") or "mask"),
        privacy_blocklist_extra=extra_blocklist,
    )

    if args.once:
        res = client.step_once(force=True)
        if not args.quiet:
            print(json.dumps({"sent": res.get("sent"), "ok": res.get("ok"), "status": res.get("status")}))
        return 0 if res.get("ok") else 1

    try:
        client.run_forever(quiet=args.quiet)
    except KeyboardInterrupt:
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
