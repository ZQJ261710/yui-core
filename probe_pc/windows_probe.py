import argparse
import ctypes
import os
import socket
import time
from datetime import datetime, timezone

import psutil
import requests
from dotenv import load_dotenv

load_dotenv()

BRAIN_BASE_URL = os.getenv("BRAIN_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
HOSTNAME = socket.gethostname()
DEVICE_ID = os.getenv("YUI_DEVICE_ID") or f"pc_{HOSTNAME.lower()}"
DEVICE_NAME = os.getenv("YUI_DEVICE_NAME") or HOSTNAME
DEVICE_TOKEN = os.getenv("YUI_DEVICE_TOKEN", "").strip()

PRIVACY_BLOCKLIST = [
    "incognito",
    "inprivate",
    "无痕",
    "1password",
    "bitwarden",
    "keepass",
]


class LASTINPUTINFO(ctypes.Structure):
    _fields_ = [("cbSize", ctypes.c_uint), ("dwTime", ctypes.c_uint)]


class SYSTEM_POWER_STATUS(ctypes.Structure):
    _fields_ = [
        ("ACLineStatus", ctypes.c_ubyte),
        ("BatteryFlag", ctypes.c_ubyte),
        ("BatteryLifePercent", ctypes.c_ubyte),
        ("SystemStatusFlag", ctypes.c_ubyte),
        ("BatteryLifeTime", ctypes.c_uint32),
        ("BatteryFullLifeTime", ctypes.c_uint32),
    ]


def get_windows_battery_info() -> tuple[int | None, bool | None]:
    """Return the battery percentage and whether AC power is connected."""
    status = SYSTEM_POWER_STATUS()
    try:
        if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)):
            return None, None
    except (AttributeError, OSError):
        return None, None

    battery_pct = status.BatteryLifePercent
    ac_status = status.ACLineStatus
    charging = bool(ac_status) if ac_status in (0, 1) else None
    return (None if battery_pct == 255 else battery_pct), charging


def now_iso_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def get_idle_seconds() -> float:
    lii = LASTINPUTINFO()
    lii.cbSize = ctypes.sizeof(LASTINPUTINFO)
    if not ctypes.windll.user32.GetLastInputInfo(ctypes.byref(lii)):
        return 0.0
    tick = ctypes.windll.kernel32.GetTickCount()
    elapsed_ms = (tick - lii.dwTime) & 0xFFFFFFFF
    return elapsed_ms / 1000.0


def get_active_window() -> tuple[str, str]:
    import win32gui
    import win32process

    hwnd = win32gui.GetForegroundWindow()
    if not hwnd:
        return "", ""
    title = (win32gui.GetWindowText(hwnd) or "").strip()
    if not title:
        return "", ""
    try:
        _, pid = win32process.GetWindowThreadProcessId(hwnd)
        if pid <= 0:
            return "", ""
        proc_name = psutil.Process(pid).name()
        return proc_name, title
    except (psutil.NoSuchProcess, psutil.AccessDenied, ValueError):
        return "", ""


def is_private_window(title: str) -> bool:
    lower_title = title.lower()
    return any(word in lower_title for word in PRIVACY_BLOCKLIST)


def post_json(path: str, payload: dict) -> dict | None:
    headers = {"Authorization": f"Bearer {DEVICE_TOKEN}"} if DEVICE_TOKEN else None
    try:
        resp = requests.post(f"{BRAIN_BASE_URL}{path}", json=payload, headers=headers, timeout=15)
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException as exc:
        print(f"[WARN] 请求大脑失败 ({path}): {exc}")
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Yui-Core Windows Activity Probe")
    parser.add_argument("--interval", type=int, default=5, help="轮询间隔（秒），默认 5")
    parser.add_argument("--idle-sec", type=int, default=180, help="判定离开电脑的闲置阈值（秒），默认 180")
    args = parser.parse_args()

    print(f"[PROBE] 已启动 | Brain={BRAIN_BASE_URL} | interval={args.interval}s | idle={args.idle_sec}s")

    last_window: tuple[str, str] = ("", "")
    is_away = False

    while True:
        try:
            idle_sec = get_idle_seconds()

            # 1. 离座与回归检测
            if not is_away and idle_sec >= args.idle_sec:
                is_away = True
                print(f"[EVENT] 检测到离座（闲置 {int(idle_sec)}s），通知大脑整理记忆...")
                res = post_json(
                    "/pc/event",
                    {
                        "event": "USER_LEFT_PC",
                        "idle_seconds": int(idle_sec),
                        "timestamp": now_iso_utc(),
                    },
                )
                if res and res.get("summary"):
                    print(f"[MEMORY] {res['summary']}")
            elif is_away and idle_sec < 10:
                is_away = False
                print("[EVENT] 检测到回到电脑前")
                post_json(
                    "/pc/event",
                    {
                        "event": "USER_RETURNED_PC",
                        "idle_seconds": int(idle_sec),
                        "timestamp": now_iso_utc(),
                    },
                )

            # 2. 前台窗口变化上报（去重 + 隐私过滤）
            if not is_away:
                proc_name, title = get_active_window()
                if proc_name and title:
                    if is_private_window(title):
                        if last_window != ("__PRIVATE__", "__PRIVATE__"):
                            print("[PRIVACY] 命中隐私词，已跳过上报")
                            last_window = ("__PRIVATE__", "__PRIVATE__")
                    elif (proc_name, title) != last_window:
                        last_window = (proc_name, title)
                        battery_pct, charging = get_windows_battery_info()
                        print(f"[HEARTBEAT] {proc_name} | {title}")
                        post_json(
                            "/pc/heartbeat",
                            {
                                "process_name": proc_name,
                                "window_title": title,
                                "timestamp": now_iso_utc(),
                                "device_id": DEVICE_ID,
                                "device_name": DEVICE_NAME,
                                "device_type": "windows_pc",
                                "platform": "Windows",
                                "battery_pct": battery_pct,
                                "charging": charging,
                            },
                        )
        except Exception as exc:
            print(f"[ERROR] 探针循环异常（将继续运行）: {exc}")

        time.sleep(args.interval)


if __name__ == "__main__":
    main()
