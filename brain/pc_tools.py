import base64
import ctypes
import ctypes.wintypes as wintypes
import fnmatch
import html
import json
import os
import re
import shutil
import struct
import subprocess
import time
import uuid
import webbrowser
import zlib
from html.parser import HTMLParser
from itertools import chain
from pathlib import Path
from threading import Lock
from typing import Any, Callable, Iterator, Optional
from urllib.parse import parse_qs, unquote, urlparse

import httpx
import psutil

if os.name == "nt":
    import winreg
    import win32clipboard
    import win32con
    import win32gui
    import win32process
else:
    winreg = None  # type: ignore[assignment]
    win32clipboard = None  # type: ignore[assignment]
    win32con = None  # type: ignore[assignment]
    win32gui = None  # type: ignore[assignment]
    win32process = None  # type: ignore[assignment]

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCREENSHOT_DIR = PROJECT_ROOT / "data" / "screenshots"
SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_dpi_lock = Lock()
_dpi_initialized = False

PROTECTED_WRITE_ROOTS = {
    Path("C:/Windows").resolve(),
    Path("C:/Program Files").resolve(),
    Path("C:/Program Files (x86)").resolve(),
    Path("C:/ProgramData").resolve(),
}

APP_ALIASES: dict[str, tuple[str, list[str]]] = {
    "notepad": ("notepad.exe", []),
    "记事本": ("notepad.exe", []),
    "calc": ("calc.exe", []),
    "计算器": ("calc.exe", []),
    "explorer": ("explorer.exe", []),
    "文件管理器": ("explorer.exe", []),
    "资源管理器": ("explorer.exe", []),
    "cmd": ("cmd.exe", []),
    "powershell": ("powershell.exe", []),
    "terminal": ("wt.exe", []),
    "终端": ("wt.exe", []),
    "taskmgr": ("taskmgr.exe", []),
    "任务管理器": ("taskmgr.exe", []),
    "chrome": ("chrome.exe", []),
    "谷歌浏览器": ("chrome.exe", []),
    "edge": ("msedge.exe", []),
    "vscode": ("code", []),
    "code": ("code", []),
    "mspaint": ("mspaint.exe", []),
    "画图": ("mspaint.exe", []),
    "微信": ("wechat.exe", []),
    "wechat": ("wechat.exe", []),
    "weixin": ("wechat.exe", []),
    "qq": ("qq.exe", []),
    "discord": ("discord.exe", []),
    "steam": ("steam.exe", []),
    "网易云": ("cloudmusic.exe", []),
    "网易云音乐": ("cloudmusic.exe", []),
    "cloudmusic": ("cloudmusic.exe", []),
    "netease cloud music": ("cloudmusic.exe", []),
    "spotify": ("spotify.exe", []),
    "bilibili": ("bilibili.exe", []),
    "哔哩哔哩": ("bilibili.exe", []),
    "obs": ("obs64.exe", []),
    "obs studio": ("obs64.exe", []),
    "cursor": ("cursor.exe", []),
    "antigravity": ("antigravity.exe", []),
    "obsidian": ("obsidian.exe", []),
    "钉钉": ("dingtalk.exe", []),
    "dingtalk": ("dingtalk.exe", []),
    "飞书": ("feishu.exe", []),
    "feishu": ("feishu.exe", []),
    "wegame": ("wegame.exe", []),
    "原神": ("genshinimpact.exe", []),
    "genshin": ("genshinimpact.exe", []),
    "genshin impact": ("genshinimpact.exe", []),
    "yuanshen": ("genshinimpact.exe", []),
    "word": ("winword.exe", []),
    "excel": ("excel.exe", []),
    "ppt": ("powerpnt.exe", []),
    "powerpoint": ("powerpnt.exe", []),
}

MEDIA_VK_MAP: dict[str, int] = {
    "play_pause": 0xB3,  # VK_MEDIA_PLAY_PAUSE
    "next": 0xB0,        # VK_MEDIA_NEXT_TRACK
    "prev": 0xB1,        # VK_MEDIA_PREV_TRACK
    "mute": 0xAD,        # VK_VOLUME_MUTE
    "volume_down": 0xAE, # VK_VOLUME_DOWN
    "volume_up": 0xAF,   # VK_VOLUME_UP
}

KEY_VK_MAP: dict[str, int] = {
    "ctrl": 0x11,
    "control": 0x11,
    "shift": 0x10,
    "alt": 0x12,
    "win": 0x5B,
    "lwin": 0x5B,
    "enter": 0x0D,
    "return": 0x0D,
    "esc": 0x1B,
    "escape": 0x1B,
    "tab": 0x09,
    "space": 0x20,
    "backspace": 0x08,
    "delete": 0x2E,
    "del": 0x2E,
    "home": 0x24,
    "end": 0x23,
    "pageup": 0x21,
    "pagedown": 0x22,
    "up": 0x26,
    "down": 0x28,
    "left": 0x25,
    "right": 0x27,
    "prtsc": 0x2C,
    "f1": 0x70,
    "f2": 0x71,
    "f3": 0x72,
    "f4": 0x73,
    "f5": 0x74,
    "f6": 0x75,
    "f7": 0x76,
    "f8": 0x77,
    "f9": 0x78,
    "f10": 0x79,
    "f11": 0x7A,
    "f12": 0x7B,
}


# ---------------------------------------------------------------------------
# Pure stdlib PNG encoder & Windows GDI screen capture
# ---------------------------------------------------------------------------
def _ensure_dpi_aware() -> None:
    global _dpi_initialized
    if os.name != "nt":
        return
    with _dpi_lock:
        if _dpi_initialized:
            return
        _dpi_initialized = True
        user32 = ctypes.windll.user32
        try:
            if user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):
                return
        except (AttributeError, OSError):
            pass
        try:
            user32.SetProcessDPIAware()
        except (AttributeError, OSError):
            pass


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    body = chunk_type + data
    crc = zlib.crc32(body) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + body + struct.pack(">I", crc)


def encode_rgb_png(rgb_rows: list[bytes], width: int, height: int) -> bytes:
    """Encode raw top-down RGB24 rows into valid PNG bytes using stdlib zlib."""
    raw = bytearray()
    for row in rgb_rows:
        raw.append(0)  # filter type 0 (None)
        raw.extend(row)
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(raw), level=6)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )


def _encode_png(width: int, height: int, rgb: bytes) -> bytes:
    stride = width * 3
    rows = [rgb[y * stride : (y + 1) * stride] for y in range(height)]
    return encode_rgb_png(rows, width, height)


class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD),
        ("biWidth", wintypes.LONG),
        ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", wintypes.LONG),
        ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    ]


def _get_screen_bounds(*, virtual: bool = False) -> tuple[int, int, int, int]:
    if os.name != "nt":
        raise RuntimeError("当前系统不是 Windows，无法截取桌面画面")

    _ensure_dpi_aware()
    user32 = ctypes.windll.user32
    if virtual:
        width = user32.GetSystemMetrics(78)  # SM_CXVIRTUALSCREEN
        height = user32.GetSystemMetrics(79)  # SM_CYVIRTUALSCREEN
        if width > 0 and height > 0:
            left = user32.GetSystemMetrics(76)  # SM_XVIRTUALSCREEN
            top = user32.GetSystemMetrics(77)  # SM_YVIRTUALSCREEN
            return left, top, width, height
    width = user32.GetSystemMetrics(0)
    height = user32.GetSystemMetrics(1)
    if width <= 0 or height <= 0:
        raise RuntimeError("无法获取桌面分辨率（当前可能处于无图形会话状态）")
    return 0, 0, width, height


def _capture_screen_bgr(left: int, top: int, width: int, height: int) -> tuple[bytes, int]:
    user32 = ctypes.windll.user32
    gdi32 = ctypes.windll.gdi32
    user32.GetDC.argtypes = [wintypes.HWND]
    user32.GetDC.restype = wintypes.HDC
    user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
    gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
    gdi32.CreateCompatibleDC.restype = wintypes.HDC
    gdi32.CreateCompatibleBitmap.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int]
    gdi32.CreateCompatibleBitmap.restype = wintypes.HBITMAP
    gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
    gdi32.SelectObject.restype = wintypes.HGDIOBJ
    gdi32.BitBlt.argtypes = [
        wintypes.HDC, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        wintypes.HDC, ctypes.c_int, ctypes.c_int, wintypes.DWORD,
    ]
    gdi32.GetDIBits.argtypes = [
        wintypes.HDC, wintypes.HBITMAP, wintypes.UINT, wintypes.UINT,
        ctypes.c_void_p, ctypes.POINTER(_BITMAPINFOHEADER), wintypes.UINT,
    ]
    gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
    gdi32.DeleteDC.argtypes = [wintypes.HDC]

    desktop_dc = user32.GetDC(None)
    if not desktop_dc:
        raise RuntimeError("获取桌面 DC 失败")

    mem_dc = bmp = old_obj = None
    try:
        mem_dc = gdi32.CreateCompatibleDC(desktop_dc)
        bmp = gdi32.CreateCompatibleBitmap(desktop_dc, width, height)
        if not mem_dc or not bmp:
            raise RuntimeError("创建屏幕位图缓冲失败")
        old_obj = gdi32.SelectObject(mem_dc, bmp)
        if not old_obj:
            raise RuntimeError("选择屏幕位图缓冲失败")
        # SRCCOPY (0x00CC0020) | CAPTUREBLT (0x40000000)
        ok = gdi32.BitBlt(mem_dc, 0, 0, width, height, desktop_dc, left, top, 0x40CC0020)
        if not ok:
            raise RuntimeError("桌面画面拷贝失败（可能是锁屏或安全桌面状态）")

        # GetDIBits requires the bitmap to be deselected from the DC.
        if not gdi32.SelectObject(mem_dc, old_obj):
            raise RuntimeError("解除屏幕位图选择失败")
        old_obj = None
        bmi = _BITMAPINFOHEADER()
        bmi.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
        bmi.biWidth = width
        bmi.biHeight = -height  # top-down DIB
        bmi.biPlanes = 1
        bmi.biBitCount = 24
        bmi.biCompression = 0  # BI_RGB

        stride = (width * 3 + 3) & ~3
        buf = ctypes.create_string_buffer(stride * height)
        lines = gdi32.GetDIBits(desktop_dc, bmp, 0, height, buf, ctypes.byref(bmi), 0)
        if lines != height:
            raise RuntimeError("读取屏幕像素数据失败")
        return buf.raw, stride
    finally:
        if old_obj:
            gdi32.SelectObject(mem_dc, old_obj)
        if mem_dc:
            gdi32.DeleteDC(mem_dc)
        if bmp:
            gdi32.DeleteObject(bmp)
        user32.ReleaseDC(None, desktop_dc)


def _screen_output_size(width: int, height: int, max_width: int) -> tuple[int, int]:
    out_width = min(width, max(1, max_width))
    return out_width, max(1, height * out_width // width)


def capture_screen_rgb(max_width: int = 1440) -> tuple[Any, int, int, int, int]:
    """Capture the primary display as an RGB uint8 array with physical origin (0, 0)."""
    left, top, orig_width, orig_height = _get_screen_bounds()
    import numpy as np

    raw, stride = _capture_screen_bgr(left, top, orig_width, orig_height)
    width, height = _screen_output_size(orig_width, orig_height, max_width)
    rows = np.frombuffer(raw, dtype=np.uint8).reshape(orig_height, stride)
    bgr = rows[:, :orig_width * 3].reshape(orig_height, orig_width, 3)
    if width != orig_width:
        y_indices = np.arange(height) * orig_height // height
        x_indices = np.arange(width) * orig_width // width
        bgr = bgr[y_indices[:, None], x_indices]
    rgb = np.ascontiguousarray(bgr[:, :, ::-1])
    return rgb, width, height, orig_width, orig_height


def norm_to_screen_coords(nx: float, ny: float, screen_width: int, screen_height: int) -> tuple[int, int]:
    x = round(max(0.0, min(nx, 1000.0)) * max(0, screen_width - 1) / 1000.0)
    y = round(max(0.0, min(ny, 1000.0)) * max(0, screen_height - 1) / 1000.0)
    return x, y


def _capture_screen_png(out_path: Path, max_width: int = 1600) -> dict[str, Any]:
    left, top, orig_w, orig_h = _get_screen_bounds(virtual=True)
    raw_bytes, stride = _capture_screen_bgr(left, top, orig_w, orig_h)
    out_w, out_h = _screen_output_size(orig_w, orig_h, max_width)

    x_indices = [int(x * orig_w / out_w) * 3 for x in range(out_w)] if out_w != orig_w else None
    rgb_rows: list[bytes] = []
    for y in range(out_h):
        src_y = int(y * orig_h / out_h) if out_h != orig_h else y
        row_start = src_y * stride
        if x_indices is None:
            row_bgr = raw_bytes[row_start : row_start + orig_w * 3]
            row_rgb = bytearray(orig_w * 3)
            row_rgb[0::3] = row_bgr[2::3]
            row_rgb[1::3] = row_bgr[1::3]
            row_rgb[2::3] = row_bgr[0::3]
            rgb_rows.append(bytes(row_rgb))
        else:
            row_rgb = bytearray(out_w * 3)
            dst = 0
            for sx in x_indices:
                p = row_start + sx
                row_rgb[dst] = raw_bytes[p + 2]
                row_rgb[dst + 1] = raw_bytes[p + 1]
                row_rgb[dst + 2] = raw_bytes[p]
                dst += 3
            rgb_rows.append(bytes(row_rgb))

    png_bytes = encode_rgb_png(rgb_rows, out_w, out_h)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(png_bytes)

    return {
        "path": str(out_path),
        "filename": out_path.name,
        "url": f"/api/agent/screenshots/{out_path.name}",
        "width": out_w,
        "height": out_h,
        "orig_width": orig_w,
        "orig_height": orig_h,
        "screen_width": orig_w,
        "screen_height": orig_h,
        "screen_left": left,
        "screen_top": top,
        "size_kb": round(len(png_bytes) / 1024.0, 1),
    }


# ---------------------------------------------------------------------------
# Path safety & helpers
# ---------------------------------------------------------------------------
_KNOWN_FOLDERS = {
    "Desktop": ("b4bfcc3a-db2c-424c-b029-7fe99a87c641", "桌面", "Escritorio"),
    "Documents": ("fdd39ad0-238f-46af-adb4-6c85480369c7", "文档", "Documentos"),
    "Downloads": ("374de290-123f-4565-9164-39c4925e467b", "下载", "Descargas"),
    "Pictures": ("33e28130-4e1e-4676-835a-98395c3bc3bb", "图片", "Imágenes"),
}
_FOLDER_ALIASES = {
    alias.casefold(): kind
    for kind, (_, chinese, spanish) in _KNOWN_FOLDERS.items()
    for alias in (kind, chinese, spanish)
}


def _get_known_folder(kind: str) -> Path:
    kind = _FOLDER_ALIASES[kind.casefold()]
    folder_id, chinese, spanish = _KNOWN_FOLDERS[kind]
    home = Path.home()
    if os.name == "nt":
        try:
            ole32 = ctypes.windll.ole32
            status = ole32.CoInitializeEx(None, 0x2)  # COINIT_APARTMENTTHREADED
            initialized = status in (0, 1)
            if initialized or (status & 0xFFFFFFFF) == 0x80010106:  # Existing COM apartment
                guid = (ctypes.c_uint32 * 4).from_buffer_copy(uuid.UUID(folder_id).bytes_le)
                path = ctypes.c_wchar_p()
                try:
                    result = ctypes.windll.shell32.SHGetKnownFolderPath(
                        ctypes.byref(guid), 0, None, ctypes.byref(path)
                    )
                    if result == 0 and path.value:
                        return Path(path.value)
                finally:
                    try:
                        if path:
                            ole32.CoTaskMemFree(path)
                    finally:
                        if initialized:
                            ole32.CoUninitialize()
        except (AttributeError, OSError):
            pass

        one_drive_roots = [home / "OneDrive"]
        for key in ("OneDrive", "OneDriveConsumer", "OneDriveCommercial"):
            if value := os.getenv(key):
                one_drive_roots.append(Path(value))
        for root in (home, *one_drive_roots):
            for name in (kind, spanish, chinese):
                candidate = root / name
                if candidate.is_dir():
                    return candidate
    return home / kind


def _expand_user_shortcuts(raw_path: str) -> Path:
    text = (raw_path or "").strip().strip('"').strip("'")
    if not text:
        raise ValueError("路径不能为空")

    first, _, rest = text.replace("\\", "/").partition("/")
    if kind := _FOLDER_ALIASES.get(first.casefold()):
        return _get_known_folder(kind) / rest.lstrip("/")

    return Path(os.path.expandvars(os.path.expanduser(text)))


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _resolve_safe_path(
    raw_path: str, allowed_dirs: list[str], for_write: bool = False
) -> Path:
    p = _expand_user_shortcuts(raw_path).resolve()

    if for_write:
        if p == Path(p.anchor):
            raise PermissionError(f"出于安全限制，禁止直接修改磁盘根目录：{p}")
        sys_root = os.getenv("SystemRoot")
        protected = set(PROTECTED_WRITE_ROOTS)
        if sys_root:
            protected.add(Path(sys_root).resolve())
        for root in protected:
            if p == root or _is_within(p, root):
                raise PermissionError(f"出于安全限制，禁止写入或删除系统目录：{p}")

    if allowed_dirs:
        resolved_roots = [_expand_user_shortcuts(d).resolve() for d in allowed_dirs if d.strip()]
        if resolved_roots and not any(_is_within(p, r) for r in resolved_roots):
            raise PermissionError(
                f"路径 {p} 不在 WebUI 配置的允许目录白名单内"
            )
    return p


# ---------------------------------------------------------------------------
# SendInput / keybd_event helpers for Windows GUI & Media
# ---------------------------------------------------------------------------
class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", ctypes.c_uint32),
        ("time", ctypes.c_uint32),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", ctypes.c_int32),
        ("dy", ctypes.c_int32),
        ("mouseData", ctypes.c_uint32),
        ("dwFlags", ctypes.c_uint32),
        ("time", ctypes.c_uint32),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", ctypes.c_uint32),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [("mi", _MOUSEINPUT), ("ki", _KEYBDINPUT), ("hi", _HARDWAREINPUT)]


class _INPUT(ctypes.Structure):
    _fields_ = [("type", ctypes.c_uint32), ("union", _INPUT_UNION)]


def _send_unicode_text(text: str) -> None:
    if os.name != "nt":
        raise RuntimeError("仅支持 Windows")
    _ensure_dpi_aware()
    INPUT_KEYBOARD = 1
    KEYEVENTF_UNICODE = 0x0004
    KEYEVENTF_KEYUP = 0x0002

    utf16 = text.replace("\r", "").encode("utf-16-le", errors="surrogatepass")
    events = (_INPUT * len(utf16))()
    for i, (unit,) in enumerate(struct.iter_unpack("<H", utf16)):
        if unit == ord("\n"):
            vk, scan, flags = KEY_VK_MAP["enter"], 0, 0
        else:
            vk, scan, flags = 0, unit, KEYEVENTF_UNICODE
        for offset, event_flags in enumerate((flags, flags | KEYEVENTF_KEYUP)):
            events[2 * i + offset] = _INPUT(
                type=INPUT_KEYBOARD, union=_INPUT_UNION(ki=_KEYBDINPUT(vk, scan, event_flags))
            )
    if events:
        sent = ctypes.windll.user32.SendInput(len(events), events, ctypes.sizeof(_INPUT))
        if sent != len(events):
            raise RuntimeError(f"Windows 未能输入全部文本（已发送 {sent}/{len(events)} 个键盘事件）")


def _resolve_vk(key_name: str) -> int:
    k = key_name.strip().lower()
    if k in KEY_VK_MAP:
        return KEY_VK_MAP[k]
    if len(k) == 1 and ("a" <= k <= "z" or "0" <= k <= "9"):
        return ord(k.upper())
    raise ValueError(f"不支持的按键名称：{key_name}")


# ---------------------------------------------------------------------------
# Tool handlers
# ---------------------------------------------------------------------------
def _tool_system_info(args: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    cpu = psutil.cpu_percent(interval=0.2)
    mem = psutil.virtual_memory()
    disk_root = Path.home().anchor or "C:\\"
    disk = psutil.disk_usage(disk_root)

    battery_info = None
    try:
        bat = psutil.sensors_battery()
        if bat:
            battery_info = {
                "percent": round(bat.percent, 1),
                "plugged_in": bool(bat.power_plugged),
            }
    except Exception:
        pass

    active_window = ""
    if win32gui is not None:
        try:
            hwnd = win32gui.GetForegroundWindow()
            if hwnd:
                active_window = (win32gui.GetWindowText(hwnd) or "").strip()
        except Exception:
            pass

    screen_size = None
    if os.name == "nt":
        try:
            u32 = ctypes.windll.user32
            screen_size = f"{u32.GetSystemMetrics(0)}x{u32.GetSystemMetrics(1)}"
        except Exception:
            pass

    return {
        "cpu_percent": cpu,
        "memory_used_gb": round(mem.used / (1024**3), 2),
        "memory_total_gb": round(mem.total / (1024**3), 2),
        "memory_percent": mem.percent,
        "disk_drive": disk_root,
        "disk_free_gb": round(disk.free / (1024**3), 1),
        "disk_total_gb": round(disk.total / (1024**3), 1),
        "battery": battery_info,
        "screen_size": screen_size,
        "active_window": active_window,
    }


def _tool_list_processes(args: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    keyword = str(args.get("filter_name") or "").strip().lower()
    limit = min(40, max(5, int(args.get("limit") or 15)))
    rows: list[dict[str, Any]] = []
    for proc in psutil.process_iter(["pid", "name", "memory_info"]):
        try:
            name = proc.info.get("name") or ""
            if keyword and keyword not in name.lower():
                continue
            mem_info = proc.info.get("memory_info")
            mem_mb = round(mem_info.rss / (1024**2), 1) if mem_info else 0.0
            rows.append({"pid": proc.info["pid"], "name": name, "memory_mb": mem_mb})
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    rows.sort(key=lambda x: x["memory_mb"], reverse=True)
    return {"count": len(rows), "processes": rows[:limit]}


def open_url(url: str) -> dict[str, Any]:
    return _tool_open_url({"url": url}, {})


def _tool_open_url(args: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    url = str(args.get("url") or "").strip()
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("只允许打开 http:// 或 https:// 网页链接")
    webbrowser.open(url)
    return {"opened_url": url}


def _iter_app_shortcuts() -> Iterator[tuple[str, Path]]:
    extensions = {".lnk", ".url", ".exe"}
    for key in ("APPDATA", "ProgramData"):
        if not (base := os.getenv(key)):
            continue
        start_menu = Path(base) / "Microsoft" / "Windows" / "Start Menu" / "Programs"
        for directory, subdirs, filenames in os.walk(start_menu):
            subdirs.sort(key=str.casefold)
            for filename in sorted(filenames, key=str.casefold):
                path = Path(directory) / filename
                if path.suffix.casefold() in extensions:
                    yield path.stem.casefold(), path

    desktops = [_get_known_folder("Desktop")]
    if public := os.getenv("PUBLIC"):
        desktops.append(Path(public) / "Desktop")
    for desktop in desktops:
        try:
            for path in sorted(desktop.iterdir(), key=lambda path: path.name.casefold()):
                if path.suffix.casefold() in extensions and path.is_file():
                    yield path.stem.casefold(), path
        except OSError:
            continue


def _iter_app_paths() -> Iterator[tuple[str, Path]]:
    if winreg is None:
        return
    app_paths = r"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths"
    for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
        try:
            with winreg.OpenKey(hive, app_paths) as root:
                for i in range(winreg.QueryInfoKey(root)[0]):
                    try:
                        name = winreg.EnumKey(root, i)
                        with winreg.OpenKey(root, name) as key:
                            value, _ = winreg.QueryValueEx(key, "")
                    except OSError:
                        continue
                    if isinstance(value, str) and value.strip():
                        path = Path(os.path.expandvars(value.strip().strip('"')))
                        if path.is_file():
                            yield Path(name).stem.casefold(), path
        except OSError:
            continue


def _find_installed_app(target: str) -> str | None:
    if os.name != "nt":
        return None

    name = target.strip().casefold()
    if not name or Path(name).name != name:
        return None
    if Path(name).suffix in {".exe", ".lnk", ".url"}:
        name = Path(name).stem
    exe, _ = APP_ALIASES.get(name, (name, []))
    aliases = {name, Path(exe).stem.casefold()}
    aliases.update(alias for alias, (app, _) in APP_ALIASES.items() if app == exe)

    partial_match = None
    for stem, path in chain(_iter_app_shortcuts(), _iter_app_paths()):
        if stem in aliases:
            return str(path)
        if partial_match is None and any(alias in stem for alias in aliases):
            partial_match = path
    return str(partial_match) if partial_match is not None else None


def open_app(target: str) -> dict[str, Any]:
    return _tool_open_app({"target": target}, {})


def _tool_open_app(args: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    target = str(args.get("target") or "").strip().strip('"').strip("'")
    if not target:
        raise ValueError("请提供要打开的应用名称或路径")

    alias = APP_ALIASES.get(target.casefold())
    exe, extra = alias or (target, [])
    on_path = shutil.which(exe) if Path(exe).name == exe else None
    candidate = _expand_user_shortcuts(target)
    if on_path and (alias or not candidate.exists()):
        try:
            subprocess.Popen([on_path, *extra], creationflags=CREATE_NO_WINDOW)
        except FileNotFoundError:
            pass
        else:
            return {"launched": target, "executable": exe if alias else on_path}

    if candidate.exists():
        if os.name == "nt":
            os.startfile(str(candidate))  # type: ignore[attr-defined]
        else:
            subprocess.Popen(["xdg-open", str(candidate)])
        return {"opened_path": str(candidate)}

    if os.name == "nt":
        if installed := _find_installed_app(target):
            try:
                os.startfile(installed)  # type: ignore[attr-defined]
            except FileNotFoundError:
                pass
            else:
                return {"launched": target, "executable": installed}
        try:
            # startfile uses ShellExecute and passes the name as a single argument.
            os.startfile(exe)  # type: ignore[attr-defined]
        except FileNotFoundError:
            pass
        except OSError as exc:
            raise RuntimeError(f"无法打开应用「{target}」：{exc}") from exc
        else:
            return {"launched": target, "executable": exe}

    raise ValueError(f"未找到已安装的应用或本地路径：{target}。请检查名称或提供完整路径。")


def _tool_media_control(args: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    if os.name != "nt":
        raise RuntimeError("仅支持 Windows 媒体控制")
    action = str(args.get("action") or "").strip().lower()
    if action not in MEDIA_VK_MAP:
        raise ValueError(f"不支持的媒体动作：{action}")
    steps = 1
    if action in ("volume_up", "volume_down"):
        steps = min(15, max(1, int(args.get("steps") or 2)))

    vk = MEDIA_VK_MAP[action]
    u32 = ctypes.windll.user32
    for _ in range(steps):
        u32.keybd_event(vk, 0, 0, 0)
        u32.keybd_event(vk, 0, 0x0002, 0)
        time.sleep(0.03)
    return {"action": action, "steps": steps}


def _tool_clipboard_read(args: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    if win32clipboard is None:
        raise RuntimeError("当前环境不支持剪贴板读取")
    win32clipboard.OpenClipboard()
    try:
        if win32clipboard.IsClipboardFormatAvailable(win32con.CF_UNICODETEXT):
            data = win32clipboard.GetClipboardData(win32con.CF_UNICODETEXT) or ""
        else:
            data = ""
    finally:
        win32clipboard.CloseClipboard()
    truncated = len(data) > 2000
    return {"text": data[:2000], "truncated": truncated, "length": len(data)}


def _tool_clipboard_write(args: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    if win32clipboard is None:
        raise RuntimeError("当前环境不支持剪贴板写入")
    text = str(args.get("text") or "")
    win32clipboard.OpenClipboard()
    try:
        win32clipboard.EmptyClipboard()
        win32clipboard.SetClipboardData(win32con.CF_UNICODETEXT, text)
    finally:
        win32clipboard.CloseClipboard()
    return {"written_length": len(text)}


def _tool_power_action(args: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    if os.name != "nt":
        raise RuntimeError("仅支持 Windows 电源控制")
    action = str(args.get("action") or "").strip().lower()
    if action == "lock":
        ctypes.windll.user32.LockWorkStation()
        return {"action": "lock", "message": "已锁定 Windows 屏幕"}
    if action == "shutdown_delay":
        subprocess.run(["shutdown", "/s", "/t", "60"], check=True, creationflags=CREATE_NO_WINDOW)
        return {"action": "shutdown_delay", "message": "已设置 60 秒后关机（可随时取消）"}
    if action == "shutdown_cancel":
        subprocess.run(["shutdown", "/a"], check=False, creationflags=CREATE_NO_WINDOW)
        return {"action": "shutdown_cancel", "message": "已尝试取消计划中的关机任务"}
    raise ValueError(f"不支持的电源操作：{action}")


def _tool_list_dir(args: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    target = _resolve_safe_path(
        str(args.get("path") or "桌面"), cfg.get("allowed_dirs_list", []), for_write=False
    )
    if not target.exists():
        raise FileNotFoundError(f"目录不存在：{target}")
    if not target.is_dir():
        raise NotADirectoryError(f"不是文件夹：{target}")

    max_entries = min(100, max(5, int(args.get("max_entries") or 50)))
    items: list[dict[str, Any]] = []
    for entry in sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
        try:
            kind = "dir" if entry.is_dir() else "file"
            size = entry.stat().st_size if kind == "file" else None
            items.append({"name": entry.name, "type": kind, "size": size})
        except OSError:
            continue
        if len(items) >= max_entries:
            break
    return {"path": str(target), "count": len(items), "entries": items}


def _tool_read_file(args: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    target = _resolve_safe_path(
        str(args.get("path") or ""), cfg.get("allowed_dirs_list", []), for_write=False
    )
    if not target.exists() or not target.is_file():
        raise FileNotFoundError(f"文件不存在：{target}")
    max_chars = min(12000, max(200, int(args.get("max_chars") or 4000)))
    raw = target.read_bytes()
    for enc in ("utf-8", "gbk"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        text = raw.decode("utf-8", errors="replace")
    return {
        "path": str(target),
        "length": len(text),
        "truncated": len(text) > max_chars,
        "content": text[:max_chars],
    }


def _tool_write_file(args: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    target = _resolve_safe_path(
        str(args.get("path") or ""), cfg.get("allowed_dirs_list", []), for_write=True
    )
    content = str(args.get("content") or "")
    append = bool(args.get("append", False))
    target.parent.mkdir(parents=True, exist_ok=True)
    if append and target.exists():
        with target.open("a", encoding="utf-8") as f:
            f.write(content)
    else:
        target.write_text(content, encoding="utf-8")
    return {"path": str(target), "append": append, "bytes": len(content.encode("utf-8"))}


def _tool_delete_file(args: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    target = _resolve_safe_path(
        str(args.get("path") or ""), cfg.get("allowed_dirs_list", []), for_write=True
    )
    if not target.exists():
        raise FileNotFoundError(f"文件不存在：{target}")
    if target.is_dir():
        raise IsADirectoryError("安全限制：仅支持删除单个文件，不支持直接删除整个文件夹")
    target.unlink()
    return {"deleted": str(target)}


def _tool_run_powershell(args: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    command = str(args.get("command") or "").strip()
    if not command:
        raise ValueError("command 不能为空")
    timeout = min(60, max(3, int(args.get("timeout_sec") or 20)))

    cwd_str = str(args.get("cwd") or "").strip()
    cwd_path: Optional[Path] = None
    if cwd_str:
        cwd_path = _resolve_safe_path(cwd_str, cfg.get("allowed_dirs_list", []), for_write=False)
        if not cwd_path.is_dir():
            raise NotADirectoryError(f"工作目录不存在：{cwd_path}")

    proc = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", command],
        cwd=str(cwd_path) if cwd_path else None,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        creationflags=CREATE_NO_WINDOW,
    )
    stdout = (proc.stdout or "").strip()
    stderr = (proc.stderr or "").strip()
    return {
        "returncode": proc.returncode,
        "stdout": stdout[:3000],
        "stderr": stderr[:1500],
        "truncated": len(stdout) > 3000 or len(stderr) > 1500,
    }


def _tool_screenshot(args: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    filename = f"screen_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}.png"
    out_path = SCREENSHOT_DIR / filename
    info = _capture_screen_png(out_path, max_width=1600)
    question = str(args.get("question") or "").strip()
    return {
        **info,
        "_question": question,
        "_attachment": {
            "type": "image",
            "path": info["path"],
            "url": info["url"],
            "filename": info["filename"],
        },
    }


def _tool_gui_list_windows(args: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    if win32gui is None:
        raise RuntimeError("仅支持 Windows 窗口枚举")
    _ensure_dpi_aware()
    keyword = str(args.get("filter_title") or "").strip().lower()
    windows: list[dict[str, Any]] = []

    def _enum_cb(hwnd: int, _: Any) -> bool:
        if not win32gui.IsWindowVisible(hwnd):
            return True
        title = (win32gui.GetWindowText(hwnd) or "").strip()
        if not title:
            return True
        if keyword and keyword not in title.lower():
            return True
        try:
            left, top, right, bottom = win32gui.GetWindowRect(hwnd)
            if right - left <= 0 or bottom - top <= 0:
                return True
            _, pid = win32process.GetWindowThreadProcessId(hwnd)
            proc_name = psutil.Process(pid).name() if pid > 0 else ""
            windows.append(
                {
                    "hwnd": hwnd,
                    "title": title[:100],
                    "process": proc_name,
                    "rect": [left, top, right - left, bottom - top],
                }
            )
        except Exception:
            pass
        return True

    win32gui.EnumWindows(_enum_cb, None)
    return {"count": len(windows), "windows": windows[:25]}


def gui_focus_window(title_keyword: str) -> dict[str, Any]:
    return _tool_gui_focus_window({"title_keyword": title_keyword}, {})


def _tool_gui_focus_window(args: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    if win32gui is None:
        raise RuntimeError("仅支持 Windows 窗口聚焦")
    keyword = str(args.get("title_keyword") or "").strip().lower()
    if not keyword:
        raise ValueError("title_keyword 不能为空")
    _ensure_dpi_aware()

    matched: list[tuple[int, str]] = []

    def _enum_cb(hwnd: int, _: Any) -> bool:
        if not win32gui.IsWindowVisible(hwnd):
            return True
        title = (win32gui.GetWindowText(hwnd) or "").strip()
        if title and keyword in title.lower():
            matched.append((hwnd, title))
        return True

    win32gui.EnumWindows(_enum_cb, None)
    if not matched:
        raise RuntimeError(f"未找到标题包含「{args.get('title_keyword')}」的可见窗口")

    hwnd, title = matched[0]
    foreground = win32gui.GetForegroundWindow()
    foreground_thread, _ = win32process.GetWindowThreadProcessId(foreground) if foreground else (0, 0)
    if win32gui.IsIconic(hwnd):
        win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)

    user32 = ctypes.windll.user32
    current_thread = ctypes.windll.kernel32.GetCurrentThreadId()
    attached = False
    try:
        if foreground_thread and foreground_thread != current_thread:
            # Worker threads need a message queue before they can attach input.
            msg = wintypes.MSG()
            user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, 0)
            attached = bool(user32.AttachThreadInput(current_thread, foreground_thread, True))
        win32gui.BringWindowToTop(hwnd)
        win32gui.SetForegroundWindow(hwnd)
    finally:
        if attached:
            user32.AttachThreadInput(current_thread, foreground_thread, False)
    return {"focused_title": title, "hwnd": hwnd}


def _gui_user32() -> Any:
    if os.name != "nt":
        raise RuntimeError("仅支持 Windows 鼠标操作")
    _ensure_dpi_aware()
    return ctypes.windll.user32


_MOUSE_BUTTON_FLAGS = {
    "left": (0x0002, 0x0004),
    "right": (0x0008, 0x0010),
    "middle": (0x0020, 0x0040),
}


def _set_cursor_position(user32: Any, x: int, y: int) -> None:
    if not user32.SetCursorPos(x, y):
        raise RuntimeError("无法移动鼠标指针")


def _mouse_button_flags(button: str) -> tuple[int, int]:
    try:
        return _MOUSE_BUTTON_FLAGS[button]
    except KeyError:
        raise ValueError(f"不支持的鼠标按键：{button}") from None


def gui_double_click(x: int, y: int, button: str = "left") -> dict[str, Any]:
    user32 = _gui_user32()
    button = button.strip().lower()
    down, up = _mouse_button_flags(button)
    _set_cursor_position(user32, x, y)
    time.sleep(0.03)
    user32.mouse_event(down, 0, 0, 0, 0)
    user32.mouse_event(up, 0, 0, 0, 0)
    time.sleep(0.05)
    user32.mouse_event(down, 0, 0, 0, 0)
    user32.mouse_event(up, 0, 0, 0, 0)
    return {"x": x, "y": y, "button": button}


def gui_mouse_move(x: int, y: int) -> dict[str, Any]:
    _set_cursor_position(_gui_user32(), x, y)
    return {"x": x, "y": y}


def gui_mouse_drag(
    x1: int, y1: int, x2: int, y2: int, button: str = "left", duration_ms: int = 260,
) -> dict[str, Any]:
    user32 = _gui_user32()
    button = button.strip().lower()
    down, up = _mouse_button_flags(button)
    duration_ms = max(0, duration_ms)
    steps = 16
    step_delay = duration_ms / (1000.0 * steps)
    _set_cursor_position(user32, x1, y1)
    user32.mouse_event(down, 0, 0, 0, 0)
    try:
        for step in range(1, steps + 1):
            time.sleep(step_delay)
            x = x1 + round((x2 - x1) * step / steps)
            y = y1 + round((y2 - y1) * step / steps)
            _set_cursor_position(user32, x, y)
    finally:
        user32.mouse_event(up, 0, 0, 0, 0)
    return {"x1": x1, "y1": y1, "x2": x2, "y2": y2, "button": button, "duration_ms": duration_ms}


def gui_wait(seconds: float = 1.0) -> dict[str, Any]:
    seconds = float(max(0.1, min(seconds, 10.0)))
    time.sleep(seconds)
    return {"seconds": seconds}


def gui_get_cursor_pos() -> tuple[int, int]:
    point = wintypes.POINT()
    if not _gui_user32().GetCursorPos(ctypes.byref(point)):
        raise RuntimeError("无法获取鼠标指针位置")
    return point.x, point.y


def gui_is_key_down(vk: int) -> bool:
    get_async_key_state = _gui_user32().GetAsyncKeyState
    get_async_key_state.argtypes = [ctypes.c_int]
    get_async_key_state.restype = ctypes.c_short
    return bool(get_async_key_state(vk) & 0x8000)


def gui_mouse_click(x: int, y: int, button: str = "left") -> dict[str, Any]:
    return _tool_gui_mouse_click({"x": x, "y": y, "button": button}, {})


def _tool_gui_mouse_click(args: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    x = int(args["x"])
    y = int(args["y"])
    button = str(args.get("button") or "left").strip().lower()
    if button == "double":
        result = gui_double_click(x, y)
        time.sleep(0.05)
        return {**result, "button": "double"}

    u32 = _gui_user32()
    u32.SetCursorPos(x, y)
    time.sleep(0.03)
    button = "right" if button == "right" else "left"
    down, up = _MOUSE_BUTTON_FLAGS[button]
    u32.mouse_event(down, 0, 0, 0, 0)
    u32.mouse_event(up, 0, 0, 0, 0)
    return {"x": x, "y": y, "button": button}


def gui_type_text(text: str, press_enter: bool = False) -> dict[str, Any]:
    return _tool_gui_type_text({"text": text, "press_enter": press_enter}, {})


def _tool_gui_type_text(args: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    text = str(args.get("text") or "")
    if not text:
        raise ValueError("text 不能为空")
    press_enter = bool(args.get("press_enter", False))
    _send_unicode_text(text + ("\n" if press_enter else ""))
    return {"typed_length": len(text), "press_enter": press_enter}


def gui_hotkey(keys: list[str] | Any) -> dict[str, Any]:
    return _tool_gui_hotkey({"keys": keys}, {})


def _tool_gui_hotkey(args: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    if os.name != "nt":
        raise RuntimeError("仅支持 Windows 快捷键")
    _ensure_dpi_aware()
    keys = args.get("keys")
    if not isinstance(keys, list) or not keys:
        raise ValueError("keys 必须是非空按键名数组，例如 [\"ctrl\", \"c\"]")
    vks = [_resolve_vk(str(k)) for k in keys]
    u32 = ctypes.windll.user32
    for vk in vks:
        u32.keybd_event(vk, 0, 0, 0)
        time.sleep(0.02)
    for vk in reversed(vks):
        u32.keybd_event(vk, 0, 0x0002, 0)
        time.sleep(0.02)
    return {"keys": [str(k) for k in keys]}


def gui_scroll(clicks: int, x: int | None = None, y: int | None = None) -> dict[str, Any]:
    return _tool_gui_scroll({"clicks": clicks, "x": x, "y": y}, {})


def _tool_gui_scroll(args: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    if os.name != "nt":
        raise RuntimeError("仅支持 Windows 滚轮")
    _ensure_dpi_aware()
    clicks = int(args.get("clicks") or -3)
    u32 = ctypes.windll.user32
    if args.get("x") is not None and args.get("y") is not None:
        u32.SetCursorPos(int(args["x"]), int(args["y"]))
        time.sleep(0.02)
    u32.mouse_event(0x0800, 0, 0, clicks * 120, 0)  # MOUSEEVENTF_WHEEL
    return {"clicks": clicks}


_INSPECT_UI_SCRIPT = """
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8;
Add-Type -AssemblyName UIAutomationClient, UIAutomationTypes
$root = [System.Windows.Automation.AutomationElement]::FromHandle([IntPtr]$hwnd)
$typeProperty = [System.Windows.Automation.AutomationElement]::ControlTypeProperty
$offscreenProperty = [System.Windows.Automation.AutomationElement]::IsOffscreenProperty
$types = @(
    [System.Windows.Automation.ControlType]::Button
    [System.Windows.Automation.ControlType]::Edit
    [System.Windows.Automation.ControlType]::CheckBox
    [System.Windows.Automation.ControlType]::RadioButton
    [System.Windows.Automation.ControlType]::ComboBox
    [System.Windows.Automation.ControlType]::MenuItem
    [System.Windows.Automation.ControlType]::TabItem
    [System.Windows.Automation.ControlType]::ListItem
    [System.Windows.Automation.ControlType]::TreeItem
    [System.Windows.Automation.ControlType]::Hyperlink
    [System.Windows.Automation.ControlType]::Document
)
$conditions = [System.Windows.Automation.Condition[]]@(
    foreach ($type in $types) {
        [System.Windows.Automation.PropertyCondition]::new($typeProperty, $type)
    }
)
$interactive = [System.Windows.Automation.OrCondition]::new($conditions)
$visible = [System.Windows.Automation.PropertyCondition]::new($offscreenProperty, $false)
$filter = [System.Windows.Automation.AndCondition]::new($interactive, $visible)
$items = [System.Collections.Generic.List[object]]::new()
foreach ($element in $root.FindAll([System.Windows.Automation.TreeScope]::Descendants, $filter)) {
    $current = $element.Current
    $bounds = $current.BoundingRectangle
    if ($bounds.IsEmpty -or $bounds.Width -lt 6 -or $bounds.Height -lt 6) { continue }
    $left = [Math]::Max(0, [Math]::Floor($bounds.Left))
    $top = [Math]::Max(0, [Math]::Floor($bounds.Top))
    $right = [Math]::Min($width, [Math]::Ceiling($bounds.Right))
    $bottom = [Math]::Min($height, [Math]::Ceiling($bounds.Bottom))
    if (($right - $left) -lt 6 -or ($bottom - $top) -lt 6) { continue }
    $cx = [int][Math]::Floor(($left + $right) / 2)
    $cy = [int][Math]::Floor(($top + $bottom) / 2)
    $nx = [int][Math]::Round($cx * 1000 / [Math]::Max(1, $width - 1))
    $ny = [int][Math]::Round($cy * 1000 / [Math]::Max(1, $height - 1))
    $items.Add(@{
        id = $items.Count + 1
        name = $current.Name
        control_type = $current.ControlType.ProgrammaticName.Split('.')[-1]
        rect = @([int]$left, [int]$top, [int]$right, [int]$bottom)
        center = @($cx, $cy)
        norm_center = @($nx, $ny)
    })
    if ($items.Count -ge $limit) { break }
}
ConvertTo-Json -InputObject ($items.ToArray()) -Depth 4 -Compress
"""


def inspect_foreground_ui_elements(
    max_elements: int = 40, timeout_sec: float = 2.5,
) -> list[dict[str, Any]]:
    """Read visible interactive controls in the foreground window on the primary display."""
    if os.name != "nt" or max_elements <= 0 or win32gui is None:
        return []
    try:
        _, _, width, height = _get_screen_bounds()
        hwnd = win32gui.GetForegroundWindow()
        if not hwnd:
            return []
        script = f"$hwnd = {int(hwnd)}; $width = {width}; $height = {height}; $limit = {int(max_elements)}\n"
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", script + _INSPECT_UI_SCRIPT],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=timeout_sec,
            creationflags=CREATE_NO_WINDOW,
        )
        if proc.returncode != 0:
            return []
        items = json.loads(proc.stdout.lstrip("\ufeff"))
        if isinstance(items, dict):
            items = [items]
        if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
            return []
        return items[:max_elements]
    except Exception:
        return []


# ---------------------------------------------------------------------------
# Web search, webpage reading & file search helpers
# ---------------------------------------------------------------------------
_HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
}


class _ReadableHTMLParser(HTMLParser):
    SKIP_TAGS = {"script", "style", "noscript", "svg", "iframe", "nav", "footer", "aside"}
    BLOCK_TAGS = {"p", "div", "section", "article", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._in_title = False
        self.title_parts: list[str] = []
        self.text_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        if t in self.SKIP_TAGS:
            self._skip_depth += 1
            return
        if t == "title" and self._skip_depth == 0:
            self._in_title = True
        if self._skip_depth == 0 and t in self.BLOCK_TAGS:
            self.text_parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self.SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
            return
        if t == "title":
            self._in_title = False
        if self._skip_depth == 0 and t in self.BLOCK_TAGS:
            self.text_parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._in_title:
            self.title_parts.append(data)
        else:
            self.text_parts.append(data)


def _html_to_text(raw_html: str) -> tuple[str, str]:
    parser = _ReadableHTMLParser()
    parser.feed(raw_html or "")
    parser.close()
    title = re.sub(r"\s+", " ", "".join(parser.title_parts)).strip()
    joined = "".join(parser.text_parts)
    lines = [re.sub(r"[ \t\r\f\v]+", " ", ln).strip() for ln in joined.splitlines()]
    non_empty = [ln for ln in lines if ln]
    return title, "\n".join(non_empty)


def _strip_tags(raw: str) -> str:
    txt = re.sub(r"<[^>]+>", " ", raw or "")
    return re.sub(r"\s+", " ", html.unescape(txt)).strip()


def _decode_bing_url(href: str) -> str:
    clean = html.unescape((href or "").strip())
    if not clean:
        return ""
    parsed = urlparse(clean)
    if "bing.com" in parsed.netloc and parsed.path.startswith("/ck/a"):
        qs = parse_qs(parsed.query)
        u_vals = qs.get("u") or []
        if u_vals:
            token = u_vals[0]
            if token.startswith("a1"):
                b64 = token[2:]
                b64 += "=" * (-len(b64) % 4)
                try:
                    decoded = base64.urlsafe_b64decode(b64.encode("ascii")).decode("utf-8", errors="ignore")
                    if decoded.startswith(("http://", "https://")):
                        return decoded
                except Exception:
                    pass
    return clean


def _parse_bing_html(html_text: str, max_results: int) -> list[dict[str, str]]:
    results: list[dict[str, str]] = []
    blocks = re.findall(r'<li[^>]*class="[^"]*b_algo[^"]*"[^>]*>([\s\S]*?)</li>', html_text, flags=re.IGNORECASE)
    for block in blocks:
        m_link = re.search(r"<h2[^>]*>[\s\S]*?<a[^>]*href=\"([^\"]+)\"[^>]*>([\s\S]*?)</a>", block, flags=re.IGNORECASE)
        if not m_link:
            continue
        url = _decode_bing_url(m_link.group(1))
        title = _strip_tags(m_link.group(2))
        if not url.startswith(("http://", "https://")) or not title:
            continue
        m_snip = re.search(r'<p[^>]*class="[^"]*b_lineclamp[^"]*"[^>]*>([\s\S]*?)</p>|<div[^>]*class="[^"]*b_caption[^"]*"[^>]*>[\s\S]*?<p[^>]*>([\s\S]*?)</p>', block, flags=re.IGNORECASE)
        snippet = ""
        if m_snip:
            snippet = _strip_tags(m_snip.group(1) or m_snip.group(2) or "")
        results.append({"title": title, "url": url, "snippet": snippet[:280]})
        if len(results) >= max_results:
            break
    return results


def _parse_ddg_html(html_text: str, max_results: int) -> list[dict[str, str]]:
    results: list[dict[str, str]] = []
    links = re.findall(
        r'<a[^>]*class="[^"]*result__a[^"]*"[^>]*href="([^"]+)"[^>]*>([\s\S]*?)</a>',
        html_text,
        flags=re.IGNORECASE,
    )
    snippets = re.findall(
        r'<a[^>]*class="[^"]*result__snippet[^"]*"[^>]*>([\s\S]*?)</a>|<div[^>]*class="[^"]*result__snippet[^"]*"[^>]*>([\s\S]*?)</div>',
        html_text,
        flags=re.IGNORECASE,
    )
    for idx, (href, raw_title) in enumerate(links):
        url = html.unescape(href)
        if "duckduckgo.com/l/?" in url:
            qs = parse_qs(urlparse(url).query)
            if qs.get("uddg"):
                url = unquote(qs["uddg"][0])
        title = _strip_tags(raw_title)
        if not url.startswith(("http://", "https://")) or not title:
            continue
        snip_raw = ""
        if idx < len(snippets):
            snip_raw = snippets[idx][0] or snippets[idx][1] or ""
        results.append({"title": title, "url": url, "snippet": _strip_tags(snip_raw)[:280]})
        if len(results) >= max_results:
            break
    return results


def _tool_web_search(args: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    query = str(args.get("query") or "").strip()
    if not query:
        raise ValueError("query 不能为空")
    max_results = min(10, max(1, int(args.get("max_results") or 5)))

    results: list[dict[str, str]] = []
    engine = "bing"
    errors: list[str] = []

    with httpx.Client(timeout=8.0, follow_redirects=True, headers=_HTTP_HEADERS) as client:
        try:
            resp = client.get("https://cn.bing.com/search", params={"q": query, "count": str(max_results + 2)})
            resp.raise_for_status()
            results = _parse_bing_html(resp.text, max_results)
        except Exception as exc:
            errors.append(f"bing: {exc}")

        if not results:
            engine = "duckduckgo"
            try:
                resp = client.get("https://html.duckduckgo.com/html/", params={"q": query})
                resp.raise_for_status()
                results = _parse_ddg_html(resp.text, max_results)
            except Exception as exc:
                errors.append(f"ddg: {exc}")

    if not results and errors:
        raise RuntimeError(f"联网搜索请求失败：{' | '.join(errors)}")

    return {
        "query": query,
        "engine": engine,
        "count": len(results),
        "results": results,
    }


def _tool_web_fetch(args: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    url = str(args.get("url") or "").strip()
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("只允许读取 http:// 或 https:// 网址")
    max_chars = min(6000, max(500, int(args.get("max_chars") or 2800)))

    title = ""
    content = ""
    final_url = url
    source = "direct"
    direct_err: Optional[Exception] = None

    with httpx.Client(timeout=10.0, follow_redirects=True, headers=_HTTP_HEADERS) as client:
        try:
            resp = client.get(url)
            resp.raise_for_status()
            final_url = str(resp.url)
            ctype = (resp.headers.get("content-type") or "").lower()
            if "html" in ctype or "<html" in resp.text[:400].lower():
                title, content = _html_to_text(resp.text)
            else:
                content = resp.text.strip()
        except Exception as exc:
            direct_err = exc

        if not content or len(content) < 120:
            try:
                jina_resp = client.get(
                    f"https://r.jina.ai/{url}",
                    headers={**_HTTP_HEADERS, "Accept": "text/plain"},
                )
                jina_resp.raise_for_status()
                jina_text = jina_resp.text.strip()
                if len(jina_text) > len(content):
                    content = jina_text
                    source = "jina_reader"
            except Exception as jina_exc:
                if direct_err is not None and not content:
                    raise RuntimeError(f"读取网页失败：{direct_err}（备用读取也失败：{jina_exc}）")

    if not content:
        raise RuntimeError("网页返回内容为空，未能提取到可读正文")

    return {
        "url": final_url,
        "title": title,
        "source": source,
        "length": len(content),
        "truncated": len(content) > max_chars,
        "content": content[:max_chars],
    }


def _tool_search_files(args: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    keyword = str(args.get("keyword") or "").strip()
    if not keyword:
        raise ValueError("keyword 不能为空")
    root = _resolve_safe_path(
        str(args.get("path") or "桌面"), cfg.get("allowed_dirs_list", []), for_write=False
    )
    if not root.exists() or not root.is_dir():
        raise NotADirectoryError(f"目录不存在：{root}")

    max_results = min(50, max(1, int(args.get("max_results") or 30)))
    max_depth = 4
    skip_dirs = {".git", "node_modules", ".venv", "__pycache__", "$recycle.bin"}
    kw_low = keyword.lower()
    use_glob = any(c in kw_low for c in ("*", "?"))

    matches: list[dict[str, Any]] = []
    root_depth = len(root.parts)
    for cur_root, dirs, files in os.walk(root):
        cur_path = Path(cur_root)
        depth = len(cur_path.parts) - root_depth
        dirs[:] = [d for d in dirs if d.lower() not in skip_dirs and not d.startswith(".")]
        if depth >= max_depth:
            dirs[:] = []

        for name in files:
            name_low = name.lower()
            matched = fnmatch.fnmatch(name_low, kw_low) if use_glob else (kw_low in name_low)
            if matched:
                full = cur_path / name
                try:
                    size = full.stat().st_size
                except OSError:
                    size = None
                matches.append({"path": str(full), "name": name, "size": size})
                if len(matches) >= max_results:
                    return {"root": str(root), "keyword": keyword, "count": len(matches), "matches": matches}

    return {"root": str(root), "keyword": keyword, "count": len(matches), "matches": matches}


# ---------------------------------------------------------------------------
# Tool registry & OpenAI schemas
# ---------------------------------------------------------------------------
TOOL_SPECS: list[dict[str, Any]] = [
    {
        "name": "pc_system_info",
        "group": "system",
        "risk": "safe",
        "label": "查看电脑系统状态",
        "description": "获取当前电脑 CPU、内存、磁盘空间、电量、屏幕分辨率和当前前台窗口标题。",
        "parameters": {"type": "object", "properties": {}, "required": []},
        "handler": _tool_system_info,
    },
    {
        "name": "pc_list_processes",
        "group": "system",
        "risk": "safe",
        "label": "查看运行进程",
        "description": "列出当前电脑内存占用较高的运行进程，可按名称关键词过滤。",
        "parameters": {
            "type": "object",
            "properties": {
                "filter_name": {"type": "string", "description": "可选，进程名过滤关键词"},
                "limit": {"type": "integer", "description": "返回数量，默认 15"},
            },
            "required": [],
        },
        "handler": _tool_list_processes,
    },
    {
        "name": "web_search",
        "group": "web",
        "risk": "safe",
        "label": "联网搜索信息",
        "description": "联网搜索实时信息（如今晚天象/星象、天气、新闻、音乐、资料等）。通常搜 1 次拿摘要即可，不必连续搜很多次。",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "搜索关键词，建议简洁具体"},
                "max_results": {"type": "integer", "description": "最多返回条数（1~10），默认 5"},
            },
            "required": ["query"],
        },
        "handler": _tool_web_search,
    },
    {
        "name": "web_fetch",
        "group": "web",
        "risk": "safe",
        "label": "读取网页正文",
        "description": "直接抓取并提取指定 http/https 网页的可读正文。如果搜索摘要已够回答就直接回复，需要看详情时挑最相关的 1~2 个页面读取即可。",
        "parameters": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "要读取的网页 URL"},
                "max_chars": {"type": "integer", "description": "最多返回字符数（500~6000），默认 2800"},
            },
            "required": ["url"],
        },
        "handler": _tool_web_fetch,
    },
    {
        "name": "pc_open_url",
        "group": "system",
        "risk": "safe",
        "label": "在浏览器中打开网址",
        "description": "仅当用户想自己在电脑浏览器窗口里打开某个网页时调用；如果只是你自己要查资料或读网页内容，请直接调用 web_search / web_fetch，不要用这个工具再去截屏。",
        "parameters": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "完整网址，需以 http:// 或 https:// 开头"},
            },
            "required": ["url"],
        },
        "handler": _tool_open_url,
    },
    {
        "name": "pc_open_app",
        "group": "system",
        "risk": "safe",
        "label": "打开应用或文件夹",
        "description": "启动常用应用（如 notepad/记事本、calc/计算器、explorer/文件管理器、chrome、edge、vscode、cmd、powershell、taskmgr）或打开指定本地文件/文件夹路径。",
        "parameters": {
            "type": "object",
            "properties": {
                "target": {"type": "string", "description": "应用别名或文件/文件夹路径"},
            },
            "required": ["target"],
        },
        "handler": _tool_open_app,
    },
    {
        "name": "pc_media_control",
        "group": "system",
        "risk": "safe",
        "label": "媒体与音量控制",
        "description": "控制电脑媒体播放暂停、上一首/下一首、静音或调节系统音量。",
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["play_pause", "next", "prev", "mute", "volume_up", "volume_down"],
                },
                "steps": {"type": "integer", "description": "调节音量时的步数（1~15），默认 2"},
            },
            "required": ["action"],
        },
        "handler": _tool_media_control,
    },
    {
        "name": "pc_clipboard_read",
        "group": "system",
        "risk": "safe",
        "label": "读取剪贴板",
        "description": "读取当前 Windows 剪贴板中的文本内容。",
        "parameters": {"type": "object", "properties": {}, "required": []},
        "handler": _tool_clipboard_read,
    },
    {
        "name": "pc_clipboard_write",
        "group": "system",
        "risk": "safe",
        "label": "写入剪贴板",
        "description": "将文本写入 Windows 剪贴板。",
        "parameters": {
            "type": "object",
            "properties": {"text": {"type": "string", "description": "要复制进剪贴板的文本"}},
            "required": ["text"],
        },
        "handler": _tool_clipboard_write,
    },
    {
        "name": "pc_power_action",
        "group": "system",
        "risk": "confirm",
        "label": "电源与锁屏操作",
        "description": "锁定屏幕（lock）、设置 60 秒后关机（shutdown_delay）或取消关机（shutdown_cancel）。",
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["lock", "shutdown_delay", "shutdown_cancel"],
                },
            },
            "required": ["action"],
        },
        "handler": _tool_power_action,
    },
    {
        "name": "pc_list_dir",
        "group": "files",
        "risk": "safe",
        "label": "查看目录文件",
        "description": "列出指定目录下的文件和子文件夹（支持“桌面/文档/下载”等快捷名）。",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "目录路径或快捷名，如 桌面、文档、下载 或 C:\\..."},
                "max_entries": {"type": "integer", "description": "最多返回条目数，默认 50"},
            },
            "required": ["path"],
        },
        "handler": _tool_list_dir,
    },
    {
        "name": "pc_search_files",
        "group": "files",
        "risk": "safe",
        "label": "搜索本地文件",
        "description": "按文件名关键词或通配符（如 *.py / 笔记）在指定目录（如 桌面、文档、下载 或项目目录）下搜索文件。",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "搜索起点目录，默认 桌面"},
                "keyword": {"type": "string", "description": "文件名关键词或通配符"},
                "max_results": {"type": "integer", "description": "最多返回文件数，默认 30"},
            },
            "required": ["keyword"],
        },
        "handler": _tool_search_files,
    },
    {
        "name": "pc_read_file",
        "group": "files",
        "risk": "safe",
        "label": "读取文本文件",
        "description": "读取指定文本文件的内容。",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "文件路径"},
                "max_chars": {"type": "integer", "description": "最多读取字符数，默认 4000"},
            },
            "required": ["path"],
        },
        "handler": _tool_read_file,
    },
    {
        "name": "pc_write_file",
        "group": "files",
        "risk": "confirm",
        "label": "写入或修改文件",
        "description": "向指定文件路径写入或追加文本内容（若父目录不存在会自动创建，受系统保护目录限制）。",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "目标文件路径"},
                "content": {"type": "string", "description": "要写入的文本内容"},
                "append": {"type": "boolean", "description": "是否追加到末尾，默认 false（覆盖写入）"},
            },
            "required": ["path", "content"],
        },
        "handler": _tool_write_file,
    },
    {
        "name": "pc_delete_file",
        "group": "files",
        "risk": "confirm",
        "label": "删除文件",
        "description": "删除指定的单个文件（不支持删除整个文件夹）。",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "要删除的文件路径"},
            },
            "required": ["path"],
        },
        "handler": _tool_delete_file,
    },
    {
        "name": "pc_run_powershell",
        "group": "shell",
        "risk": "confirm",
        "label": "执行 PowerShell 命令",
        "description": "在本地电脑执行 PowerShell 命令并返回标准输出与错误输出。",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "要执行的 PowerShell 命令"},
                "cwd": {"type": "string", "description": "可选，执行命令的工作目录"},
                "timeout_sec": {"type": "integer", "description": "超时秒数（3~60），默认 20"},
            },
            "required": ["command"],
        },
        "handler": _tool_run_powershell,
    },
    {
        "name": "pc_screenshot",
        "group": "vision",
        "risk": "safe",
        "label": "截取当前桌面画面",
        "description": "截取当前电脑屏幕并保存图片，可回传给用户或在开启识图时分析画面内容。",
        "parameters": {
            "type": "object",
            "properties": {
                "question": {"type": "string", "description": "可选，截图后想重点查看画面中的什么内容"},
            },
            "required": [],
        },
        "handler": _tool_screenshot,
    },
    {
        "name": "gui_list_windows",
        "group": "gui",
        "risk": "safe",
        "label": "列出桌面窗口",
        "description": "列出当前桌面上所有可见窗口的标题、所属进程与位置坐标 [x, y, w, h]。",
        "parameters": {
            "type": "object",
            "properties": {
                "filter_title": {"type": "string", "description": "可选，按窗口标题关键词筛选"},
            },
            "required": [],
        },
        "handler": _tool_gui_list_windows,
    },
    {
        "name": "gui_focus_window",
        "group": "gui",
        "risk": "safe",
        "label": "切换聚焦窗口",
        "description": "根据标题关键词将指定桌面窗口还原并切换到最前方。",
        "parameters": {
            "type": "object",
            "properties": {
                "title_keyword": {"type": "string", "description": "目标窗口标题包含的关键词"},
            },
            "required": ["title_keyword"],
        },
        "handler": _tool_gui_focus_window,
    },
    {
        "name": "gui_mouse_click",
        "group": "gui",
        "risk": "confirm",
        "label": "鼠标点击屏幕坐标",
        "description": "将鼠标移动到指定屏幕坐标 (x, y) 并执行左键、右键或双击。",
        "parameters": {
            "type": "object",
            "properties": {
                "x": {"type": "integer", "description": "屏幕横坐标 X"},
                "y": {"type": "integer", "description": "屏幕纵坐标 Y"},
                "button": {"type": "string", "enum": ["left", "right", "double"]},
            },
            "required": ["x", "y"],
        },
        "handler": _tool_gui_mouse_click,
    },
    {
        "name": "gui_type_text",
        "group": "gui",
        "risk": "confirm",
        "label": "键盘输入文本",
        "description": "向当前聚焦的窗口模拟键盘输入文本（支持中英文），可选输入后按回车。",
        "parameters": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "要输入的文本内容"},
                "press_enter": {"type": "boolean", "description": "输入后是否按回车，默认 false"},
            },
            "required": ["text"],
        },
        "handler": _tool_gui_type_text,
    },
    {
        "name": "gui_hotkey",
        "group": "gui",
        "risk": "confirm",
        "label": "按下组合快捷键",
        "description": "模拟组合快捷键，例如 [\"ctrl\", \"c\"]、[\"alt\", \"tab\"]、[\"win\", \"d\"]。",
        "parameters": {
            "type": "object",
            "properties": {
                "keys": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "按键序列，如 [\"ctrl\", \"s\"]",
                },
            },
            "required": ["keys"],
        },
        "handler": _tool_gui_hotkey,
    },
    {
        "name": "gui_scroll",
        "group": "gui",
        "risk": "confirm",
        "label": "滚动鼠标滚轮",
        "description": "在当前位置或指定坐标滚动鼠标滚轮，正数向上滚，负数向下滚。",
        "parameters": {
            "type": "object",
            "properties": {
                "clicks": {"type": "integer", "description": "滚动格数，正数向上、负数向下，默认 -3"},
                "x": {"type": "integer", "description": "可选，滚动前移动到的 X 坐标"},
                "y": {"type": "integer", "description": "可选，滚动前移动到的 Y 坐标"},
            },
            "required": ["clicks"],
        },
        "handler": _tool_gui_scroll,
    },
]

_TOOL_MAP: dict[str, dict[str, Any]] = {spec["name"]: spec for spec in TOOL_SPECS}


def get_tool_spec(name: str) -> Optional[dict[str, Any]]:
    return _TOOL_MAP.get(name)


def get_openai_tool_schemas(enabled_groups: dict[str, bool]) -> list[dict[str, Any]]:
    schemas: list[dict[str, Any]] = []
    for spec in TOOL_SPECS:
        if not enabled_groups.get(spec["group"], True):
            continue
        schemas.append(
            {
                "type": "function",
                "function": {
                    "name": spec["name"],
                    "description": spec["description"],
                    "parameters": spec["parameters"],
                },
            }
        )
    return schemas


def summarize_action(name: str, args: dict[str, Any]) -> str:
    spec = get_tool_spec(name)
    label = spec["label"] if spec else name
    if name == "pc_run_powershell":
        cmd = str(args.get("command") or "").strip().replace("\n", " ")
        return f"执行 PowerShell：{cmd[:90]}"
    if name == "pc_write_file":
        mode = "追加" if args.get("append") else "写入"
        return f"{mode}文件：{args.get('path', '')}"
    if name == "pc_delete_file":
        return f"删除文件：{args.get('path', '')}"
    if name == "pc_power_action":
        act_map = {"lock": "锁定电脑屏幕", "shutdown_delay": "60 秒后关机", "shutdown_cancel": "取消关机"}
        return act_map.get(str(args.get("action") or ""), label)
    if name == "gui_mouse_click":
        return f"鼠标 {args.get('button', 'left')} 点击 ({args.get('x')}, {args.get('y')})"
    if name == "gui_type_text":
        txt = str(args.get("text") or "").replace("\n", " ")
        return f"键盘输入：{txt[:40]}"
    if name == "gui_hotkey":
        keys = args.get("keys") or []
        return f"按下快捷键：{'+'.join(str(k) for k in keys)}"
    if name == "gui_scroll":
        return f"滚动鼠标滚轮：{args.get('clicks')} 格"
    if name in ("web_search", "pc_search_files"):
        val = args.get("query") or args.get("keyword") or ""
        return f"{label}：{str(val)[:80]}"
    if name in ("web_fetch", "pc_open_url", "pc_open_app", "pc_list_dir", "pc_read_file"):
        val = args.get("url") or args.get("target") or args.get("path") or ""
        return f"{label}：{str(val)[:80]}"
    return label
