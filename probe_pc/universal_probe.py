"""Pair a device and report its foreground activity and hardware status."""

import argparse
import ctypes
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
from ctypes import wintypes
from pathlib import Path
from typing import Any

import requests

DEFAULT_CONFIG = Path.home() / ".yui_probe_device.json"
REQUEST_TIMEOUT = 15
COMMAND_TIMEOUT = 3
IDLE_THRESHOLD_SECONDS = 180


class SYSTEM_POWER_STATUS(ctypes.Structure):
    _fields_ = [
        ("ACLineStatus", wintypes.BYTE),
        ("BatteryFlag", wintypes.BYTE),
        ("BatteryLifePercent", wintypes.BYTE),
        ("SystemStatusFlag", wintypes.BYTE),
        ("BatteryLifeTime", wintypes.DWORD),
        ("BatteryFullLifeTime", wintypes.DWORD),
    ]


class LASTINPUTINFO(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.UINT), ("dwTime", wintypes.DWORD)]


def get_windows_battery_info() -> tuple[int | None, bool | None]:
    """Return the battery level and charging flag from Windows."""
    status = SYSTEM_POWER_STATUS()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)):
        return None, None
    battery_pct = status.BatteryLifePercent
    battery_flag = status.BatteryFlag
    charging = None if battery_flag == 255 or battery_flag & 128 else bool(battery_flag & 8)
    return (battery_pct if battery_pct <= 100 else None), charging


def _get_windows_foreground() -> tuple[str, str]:
    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32
    user32.GetForegroundWindow.restype = wintypes.HWND
    user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]

    hwnd = user32.GetForegroundWindow()
    if not hwnd:
        return "", ""
    title = ctypes.create_unicode_buffer(4096)
    user32.GetWindowTextW(hwnd, title, len(title))
    pid = wintypes.DWORD()
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    if not pid.value:
        return "", title.value.strip()

    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.QueryFullProcessImageNameW.argtypes = [
        wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD),
    ]
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    process = kernel32.OpenProcess(0x1000, False, pid.value)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not process:
        return "", title.value.strip()
    try:
        image_path = ctypes.create_unicode_buffer(32768)
        size = wintypes.DWORD(len(image_path))
        if kernel32.QueryFullProcessImageNameW(process, 0, image_path, ctypes.byref(size)):
            return Path(image_path.value).name, title.value.strip()
        return "", title.value.strip()
    finally:
        kernel32.CloseHandle(process)


def _get_windows_idle_seconds() -> int | None:
    last_input = LASTINPUTINFO()
    last_input.cbSize = ctypes.sizeof(last_input)
    if not ctypes.windll.user32.GetLastInputInfo(ctypes.byref(last_input)):
        return None
    ticks = ctypes.windll.kernel32.GetTickCount()
    return ((ticks - last_input.dwTime) & 0xFFFFFFFF) // 1000


def _run_command(*args: str) -> str:
    try:
        result = subprocess.run(
            args,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=COMMAND_TIMEOUT,
            check=True,
            env={**os.environ, "LC_ALL": "C"},
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return result.stdout.strip()


def _battery_pct(value: object) -> int | None:
    try:
        percent = int(str(value).strip())
    except ValueError:
        return None
    return percent if 0 <= percent <= 100 else None


def _is_charging(value: object) -> bool | None:
    status = str(value).strip().lower().replace("_", " ").replace("-", " ")
    if status == "charging":
        return True
    if status in {"discharging", "not charging", "full", "charged", "ac attached"}:
        return False
    return None


def parse_macos_pmset_output(output: str) -> tuple[int | None, bool | None]:
    """Parse the battery percentage and status from `pmset -g batt`."""
    battery = re.search(r"(\d+)%\s*;\s*([^;\r\n]*)", output)
    if not battery:
        return None, None
    return _battery_pct(battery[1]), _is_charging(battery[2])


def _read_json_object(output: str) -> dict[str, Any]:
    try:
        data = json.loads(output)
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def parse_termux_battery_json(output: str | dict[str, Any]) -> tuple[int | None, bool | None]:
    """Parse the battery percentage and charging status reported by Termux."""
    battery = _read_json_object(output) if isinstance(output, str) else output
    return _battery_pct(battery.get("percentage")), _is_charging(battery.get("status"))


def _read_sysfs(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        return ""


def parse_linux_power_supply(
    path: Path = Path("/sys/class/power_supply"),
) -> tuple[int | None, bool | None]:
    """Read sysfs battery information from a supply or the supply directory."""
    if _read_sysfs(path / "type") == "Battery" or (path / "capacity").is_file():
        batteries = [path]
    else:
        try:
            batteries = [entry for entry in sorted(path.iterdir()) if _read_sysfs(entry / "type") == "Battery"]
        except OSError:
            return None, None
    for battery in batteries:
        percent = _battery_pct(_read_sysfs(battery / "capacity"))
        charging = _is_charging(_read_sysfs(battery / "status"))
        if percent is not None or charging is not None:
            return percent, charging
    return None, None


def _get_linux_foreground() -> tuple[str, str]:
    window_id = _run_command("xdotool", "getactivewindow")
    if not re.fullmatch(r"[1-9][0-9]*", window_id):
        root = _run_command("xprop", "-root", "_NET_ACTIVE_WINDOW")
        match = re.search(r"0x[0-9a-fA-F]+", root)
        if not match or int(match[0], 16) == 0:
            return "", ""
        window_id = match[0]

    properties = _run_command("xprop", "-id", window_id, "WM_CLASS", "_NET_WM_NAME", "WM_NAME")
    app = ""
    title = ""
    for line in properties.splitlines():
        if line.startswith("WM_CLASS("):
            names = re.findall(r'"([^"]*)"', line)
            if names:
                app = names[-1]
        elif line.startswith(("_NET_WM_NAME(", "WM_NAME(")) and not title:
            _, _, value = line.partition("=")
            title = value.strip().strip('"')
    if not title:
        title = _run_command("xdotool", "getwindowname", window_id)
    return app, title


def detect_platform() -> tuple[str, str]:
    """Return the platform label and default device type."""
    if sys.platform == "win32":
        return "Windows", "windows_pc"
    if sys.platform == "darwin":
        return "macOS", "mac_pc"
    if os.getenv("TERMUX_VERSION") or Path("/data/data/com.termux").is_dir():
        return "Android", "android_termux"
    return "Linux", "linux_pc"


def collect_status(platform: str) -> dict[str, Any]:
    """Collect a heartbeat snapshot using the platform's available commands."""
    current_app = window_title = network = ""
    status = "active"
    meta = {}
    if platform == "Windows":
        current_app, window_title = _get_windows_foreground()
        battery_pct, charging = get_windows_battery_info()
        idle_seconds = _get_windows_idle_seconds()
        if idle_seconds is not None:
            meta["idle_seconds"] = idle_seconds
            if idle_seconds >= IDLE_THRESHOLD_SECONDS:
                status = "idle"
    elif platform == "macOS":
        current_app = _run_command(
            "osascript", "-e",
            'tell application "System Events" to get name of first application process whose frontmost is true',
        )
        battery_pct, charging = parse_macos_pmset_output(_run_command("pmset", "-g", "batt"))
    elif platform == "Android":
        battery_pct, charging = parse_termux_battery_json(_run_command("termux-battery-status"))
        wifi = _read_json_object(_run_command("termux-wifi-connectioninfo"))
        network = (wifi.get("ssid") or "").strip('"')
        if network == "<unknown ssid>":
            network = ""
    else:
        current_app, window_title = _get_linux_foreground()
        battery_pct, charging = parse_linux_power_supply()
    return {
        "platform": platform,
        "status": status,
        "current_app": current_app,
        "window_title": window_title,
        "battery_pct": battery_pct,
        "charging": charging,
        "network": network,
        "meta": meta,
    }


def load_config(path: Path) -> dict[str, Any]:
    """Read saved credentials when the config file exists."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    if not isinstance(data, dict):
        raise ValueError("Config must contain a JSON object")
    return data


def save_config(path: Path, config: dict[str, Any]) -> None:
    """Save credentials atomically using a user-only file on POSIX."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False,
    ) as handle:
        temporary_path = Path(handle.name)
        try:
            json.dump(config, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.close()
            temporary_path.replace(path)
        finally:
            handle.close()
            temporary_path.unlink(missing_ok=True)


def pair_device(
    server: str,
    code: str,
    *,
    name: str,
    device_type: str,
    platform: str,
    config_path: Path,
) -> dict[str, Any]:
    """Redeem a pairing code and save the returned credentials."""
    server = server.rstrip("/")
    response = requests.post(
        f"{server}/api/sync/pair",
        json={"code": code, "name": name, "device_type": device_type, "platform": platform},
        timeout=REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    result = response.json()
    if not isinstance(result, dict) or not result.get("device_id") or not result.get("device_token"):
        raise ValueError("Pairing response did not contain device credentials")
    config = {
        "server": server,
        "device_id": result["device_id"],
        "device_token": result["device_token"],
        "name": name,
        "device_type": device_type,
    }
    save_config(config_path, config)
    return config


def send_heartbeat(
    server: str,
    token: str,
    *,
    device_id: str | None,
    name: str,
    device_type: str,
    platform: str,
) -> bool:
    """Send one heartbeat, returning false on a request failure."""
    payload = {"name": name, "device_type": device_type, **collect_status(platform)}
    if device_id:
        payload["device_id"] = device_id
    try:
        response = requests.post(
            f"{server}/api/devices/heartbeat",
            json=payload,
            headers={"Authorization": f"Bearer {token}"},
            timeout=REQUEST_TIMEOUT,
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        print(f"[WARN] Heartbeat failed: {exc}", file=sys.stderr)
        return False
    return True


def main(argv: list[str] | None = None) -> int:
    """Run pairing, send one heartbeat, or start periodic reporting."""
    parser = argparse.ArgumentParser(description="Yui-Core Universal Device Probe")
    parser.add_argument("--server", help="Yui-Core base URL")
    parser.add_argument("--pair", metavar="CODE", help="Redeem a pairing code and save credentials")
    parser.add_argument("--token", help="Use a device token instead of the saved token")
    parser.add_argument("--name", help="Device name, defaulting to the hostname")
    parser.add_argument("--device-type", help="Override the detected device type")
    parser.add_argument("--interval", type=float, default=10, help="Heartbeat interval in seconds")
    parser.add_argument("--once", action="store_true", help="Send one heartbeat or complete pairing only")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Path to device credentials")
    args = parser.parse_args(argv)
    if not 0 < args.interval < float("inf"):
        parser.error("--interval must be a positive, finite number")

    config_path = args.config.expanduser()
    try:
        config = load_config(config_path)
        saved_server = (config.get("server") or "").rstrip("/")
        server = (args.server or saved_server).rstrip("/")
        if not server:
            parser.error("provide --server or pair a device first")
        if server != saved_server:
            config = {}
        platform, default_type = detect_platform()
        name = args.name or config.get("name") or socket.gethostname()
        device_type = args.device_type or config.get("device_type") or default_type

        if args.pair:
            config = pair_device(
                server, args.pair, name=name, device_type=device_type,
                platform=platform, config_path=config_path,
            )
            print(f"Paired {name}. Config saved to {config_path}")
            if args.once:
                return 0
            token = config["device_token"]
        else:
            token = args.token or config.get("device_token")
    except (OSError, ValueError, requests.RequestException) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    if not token:
        parser.error("provide --token or pair a device first")
    device_id = config.get("device_id") if token == config.get("device_token") else None

    try:
        while True:
            sent = send_heartbeat(
                server, token, device_id=device_id, name=name, device_type=device_type, platform=platform,
            )
            if args.once:
                return 0 if sent else 1
            time.sleep(args.interval)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
