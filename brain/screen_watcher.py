import math
import re
import threading
import time
import uuid
from copy import deepcopy
from datetime import datetime
from pathlib import Path, PureWindowsPath
from typing import Any

from brain import chat_store, llm, pc_tools, webui_store
from brain.process_manager import process_manager

_PRIVACY_KEYWORDS = ("incognito", "inprivate", "无痕", "1password", "bitwarden", "keepass")
_SCENE_PROCESSES = {
    "coding": {"code", "code - insiders", "devenv", "cursor", "windsurf", "pycharm", "pycharm64",
               "idea", "idea64", "webstorm64", "windowsterminal", "wt", "powershell", "pwsh", "cmd"},
    "gaming": {"minecraft", "valorant-win64-shipping", "genshinimpact", "yuanshen", "cs2",
               "eldenring", "league of legends", "starrail", "steam"},
    "video": {"vlc", "potplayer", "potplayermini64", "mpv", "wmplayer", "bilibili"},
    "chat": {"discord", "wechat", "weixin", "telegram", "whatsapp", "teams", "ms-teams", "slack", "qq"},
    "browsing": {"chrome", "msedge", "firefox", "brave", "opera", "vivaldi", "iexplore", "safari"},
}
_SCENE_TITLES = {
    "coding": ("visual studio", "github", "gitlab", "pycharm", "jupyter", "terminal"),
    "gaming": ("minecraft", "valorant", "genshin impact", "原神", "英雄联盟", "honkai: star rail"),
    "video": ("youtube", "bilibili", "哔哩哔哩", "netflix", "twitch", "prime video"),
    "chat": ("discord", "telegram", "whatsapp", "微信", "slack"),
}


def _process_stem(process_name: str) -> str:
    return PureWindowsPath(process_name.strip()).name.casefold().removesuffix(".exe")


def classify_scene(process_name: str, window_title: str) -> str:
    process = _process_stem(process_name)
    for scene, processes in _SCENE_PROCESSES.items():
        if scene != "browsing" and process in processes:
            return scene
    title = window_title.casefold()
    for scene, keywords in _SCENE_TITLES.items():
        if any(keyword in title for keyword in keywords):
            return scene
    return "browsing" if process in _SCENE_PROCESSES["browsing"] else "general"


def _entries(value: Any) -> list[str]:
    entries = value if isinstance(value, (list, tuple)) else re.split(r"[,，;\n]+", str(value or ""))
    return [str(entry).strip().casefold() for entry in entries if str(entry).strip()]


def is_self_immune(process_name: str, window_title: str, cfg: dict | None = None) -> bool:
    if cfg is None:
        cfg = webui_store.get_screen_watch_config()
    ignored = _entries(cfg.get("ignore_processes"))
    if _process_stem(process_name) in {_process_stem(item) for item in ignored}:
        return True
    context = f"{process_name}\n{window_title}".casefold()
    keywords = (*_PRIVACY_KEYWORDS, *_entries(cfg.get("self_immune_keywords")))
    return any(keyword in context for keyword in keywords)


def get_foreground_window() -> tuple[str, str]:
    try:
        from probe_pc.windows_probe import get_active_window

        return get_active_window()
    except Exception:
        return "", ""


class ScreenWatchManager:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._scheduled = threading.local()
        self._active: tuple[object, float] | None = None
        self._last_global: float | None = None
        self._last_by_scene: dict[str, float] = {}
        self._watchdog_unlocks = 0
        self.last_observation: dict[str, Any] = {}

    def _expire_locked(self, now: float, watchdog_sec: float) -> None:
        if self._active and now - self._active[1] > watchdog_sec:
            self._active = None
            self._watchdog_unlocks += 1

    @staticmethod
    def _watchdog_seconds() -> float:
        return max(60.0, llm._get_llm_timeout() + 15.0)

    @staticmethod
    def _cooldown_seconds(cfg: dict) -> tuple[float, float]:
        default = float(webui_store.SCREEN_WATCH_DEFAULTS["cooldown_sec"])
        try:
            scene_sec = float(cfg.get("cooldown_sec", default))
        except (ValueError, TypeError, OverflowError):
            scene_sec = default
        scene_sec = max(0.0, scene_sec) if math.isfinite(scene_sec) else default
        return min(30.0, scene_sec), scene_sec

    @staticmethod
    def _remaining(last: float | None, duration: float, now: float) -> float:
        return max(0.0, duration - (now - last)) if last is not None else 0.0

    def get_status(self) -> dict[str, Any]:
        cfg = webui_store.get_screen_watch_config()
        watchdog_sec = self._watchdog_seconds()
        global_sec, scene_sec = self._cooldown_seconds(cfg)
        with self._lock:
            now = time.monotonic()
            self._expire_locked(now, watchdog_sec)
            return {
                "config": cfg,
                "enabled": cfg["enabled"],
                "sleep_mode": cfg["sleep_mode"],
                "in_flight": self._active is not None,
                "last_observation": deepcopy(self.last_observation),
                "cooldown_sec": scene_sec,
                "global_cooldown_sec": global_sec,
                "global_cooldown_remaining_sec": self._remaining(self._last_global, global_sec, now),
                "scene_cooldowns": {
                    scene: self._remaining(last, scene_sec, now)
                    for scene, last in self._last_by_scene.items()
                },
                "watchdog": {
                    "timeout_sec": watchdog_sec,
                    "elapsed_sec": now - self._active[1] if self._active else 0.0,
                    "unlock_count": self._watchdog_unlocks,
                },
            }

    def _reserve(
        self, process_name: str, window_title: str, scene: str, cfg: dict, force: bool,
        *, scheduled_id: object | None = None, blocking: bool = True,
    ) -> tuple[object | None, str]:
        if not force and not cfg["enabled"]:
            return None, "disabled"
        if not force and cfg["sleep_mode"]:
            return None, "sleep_mode"
        if is_self_immune(process_name, window_title, cfg):
            return None, "self_immune"
        global_sec, scene_sec = self._cooldown_seconds(cfg)
        watchdog_sec = self._watchdog_seconds()
        if not self._lock.acquire(blocking=blocking):
            return None, "in_flight"
        try:
            now = time.monotonic()
            self._expire_locked(now, watchdog_sec)
            if scheduled_id is not None:
                if self._active and self._active[0] is scheduled_id:
                    return scheduled_id, ""
                return None, "watchdog"
            if self._active is not None:
                return None, "in_flight"
            if not force and (
                self._remaining(self._last_global, global_sec, now)
                or self._remaining(self._last_by_scene.get(scene), scene_sec, now)
            ):
                return None, "cooldown"
            call_id = object()
            self._active = (call_id, now)
            return call_id, ""
        finally:
            self._lock.release()

    def _release(self, call_id: object) -> None:
        with self._lock:
            if self._active and self._active[0] is call_id:
                self._active = None

    def observe_now(
        self, process_name: str, window_title: str, force: bool = False,
    ) -> dict[str, Any]:
        scheduled_id = getattr(self._scheduled, "call_id", None)
        if scheduled_id is not None:
            del self._scheduled.call_id
        cfg = webui_store.get_screen_watch_config()
        scene = classify_scene(process_name, window_title)
        call_id, reason = self._reserve(
            process_name, window_title, scene, cfg, force, scheduled_id=scheduled_id,
        )
        if call_id is None:
            return {"ok": False, "reason": reason, "scene": scene}
        return self._observe_reserved(call_id, process_name, window_title, scene, cfg)

    def _observe_reserved(
        self, call_id: object, process_name: str, window_title: str, scene: str, cfg: dict,
    ) -> dict[str, Any]:
        image_path = None
        saved = False
        try:
            if not llm.has_api_key():
                return {"ok": False, "reason": "no_api_key", "scene": scene}

            if cfg["use_vision"]:
                image_path = self._capture_image(cfg)
            history = chat_store.get_recent_messages(limit=20)
            watchdog_sec = self._watchdog_seconds()
            with self._lock:
                self._expire_locked(time.monotonic(), watchdog_sec)
                if not self._active or self._active[0] is not call_id:
                    return {"ok": False, "reason": "watchdog", "scene": scene}
            text = llm.generate_screen_reaction(
                process_name, window_title, scene, image_path=image_path, history=history,
            )
            if not text:
                return {"ok": False, "reason": "empty", "scene": scene}

            meta: dict[str, Any] = {
                "process_name": process_name, "window_title": window_title, "scene": scene,
            }
            if image_path is not None:
                meta["attachments"] = [{
                    "type": "image", "path": str(image_path), "filename": image_path.name,
                    "url": f"/api/agent/screenshots/{image_path.name}",
                }]
            watchdog_sec = self._watchdog_seconds()
            with self._lock:
                now = time.monotonic()
                self._expire_locked(now, watchdog_sec)
                if not self._active or self._active[0] is not call_id:
                    return {"ok": False, "reason": "watchdog", "scene": scene}
                message = chat_store.add_message("assistant", text, source="screen_watch", meta=meta)
                self._last_global = self._last_by_scene[scene] = time.monotonic()
                result = {
                    "ok": True, **meta, "text": text, "message_id": message["id"],
                    "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
                }
                self.last_observation = result
                saved = True
            process_manager.add_log("brain", f"[SCREEN WATCH:{scene}] Saved chat message {message['id']}")
            return deepcopy(result)
        except Exception as exc:
            process_manager.add_log("brain", f"[SCREEN WATCH WARN] {type(exc).__name__}")
            return {"ok": False, "reason": "error", "scene": scene}
        finally:
            self._release(call_id)
            if image_path is not None and not saved:
                self._remove_image(image_path)

    @staticmethod
    def _remove_image(path: Path) -> None:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass

    def _capture_image(self, cfg: dict) -> Path | None:
        focus_before = get_foreground_window()
        if not all(focus_before) or is_self_immune(*focus_before, cfg):
            return None
        path = pc_tools.SCREENSHOT_DIR / f"screen_watch_{uuid.uuid4().hex}.png"
        try:
            pc_tools._capture_screen_png(path, max_width=1024)
            focus_after = get_foreground_window()
            if focus_before == focus_after and path.is_file():
                return path
        except Exception as exc:
            process_manager.add_log("brain", f"[SCREEN WATCH WARN] Screenshot: {type(exc).__name__}")
        self._remove_image(path)
        return None

    def maybe_schedule_observation(self, process_name: str, window_title: str) -> bool:
        cfg = webui_store.get_screen_watch_config()
        scene = classify_scene(process_name, window_title)
        call_id, _ = self._reserve(process_name, window_title, scene, cfg, False, blocking=False)
        if call_id is None:
            return False

        def observe() -> None:
            self._scheduled.call_id = call_id
            try:
                self.observe_now(process_name, window_title)
            finally:
                self._release(call_id)

        try:
            threading.Thread(target=observe, name="screen-watch", daemon=True).start()
        except Exception:
            self._release(call_id)
            return False
        return True


screen_watcher = ScreenWatchManager()
