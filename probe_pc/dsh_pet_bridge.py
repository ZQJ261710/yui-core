import os
import re
import time
from typing import Any
from urllib.parse import unquote, urljoin, urlsplit

import requests
from dotenv import load_dotenv

load_dotenv()

BRAIN_BASE_URL = os.getenv("BRAIN_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
DSH_PET_API_PREFIX = "/dsh-pet-7340"
DEFAULT_ALLOWED_SOURCES = {
    "proactive", "screen_watch", "reminder", "live2d", "live2d_voice",
    "ptt", "webui", "discord",
}
ACTION_TO_DSH_ANIM = {
    "happy": "kaixin",
    "angry": "shengqi",
    "tsundere": "aojiao",
    "sleepy": "dakeshui",
    "shy": "haixiu",
    "sad": "weiqu",
    "surprised": "jingya",
    "sleep": "shuijiao",
    "reminder": "tixing",
    **dict.fromkeys(("开心", "很开心", "高兴"), "kaixin"),
    **dict.fromkeys(("生气", "正在生气"), "shengqi"),
    **dict.fromkeys(("傲娇", "有点小脾气"), "aojiao"),
    **dict.fromkeys(("犯困", "犯困迷糊", "困倦", "打瞌睡"), "dakeshui"),
    **dict.fromkeys(("害羞", "脸红"), "haixiu"),
    **dict.fromkeys(("委屈", "难过", "低落", "有点低落", "有点想你"), "weiqu"),
    **dict.fromkeys(("惊讶", "震惊"), "jingya"),
    **dict.fromkeys(("睡觉", "睡着"), "shuijiao"),
    "提醒": "tixing",
}
_ACTION_TAG = re.compile(
    r"\[\s*动作\s*[:：]\s*[^\[\]【】\r\n]*\]"
    r"|【\s*动作\s*[:：]\s*[^\[\]【】\r\n]*】"
)


def should_forward_message(msg: dict[str, Any], sources: set[str] | None = None) -> bool:
    allowed_sources = DEFAULT_ALLOWED_SOURCES if sources is None else sources
    content = msg.get("content")
    source = msg.get("source")
    return (
        msg.get("role") == "assistant"
        and isinstance(content, str)
        and bool(content.strip())
        and isinstance(source, str)
        and source in allowed_sources
    )


def estimate_duration_ms(text: str) -> int:
    characters = len("".join(text.split()))
    return min(12000, max(4500, 2500 + 140 * characters))


def _message_meta(msg: dict[str, Any]) -> dict[str, Any]:
    meta = msg.get("meta")
    return meta if isinstance(meta, dict) else {}


def resolve_animation(msg: dict[str, Any], current_emotion: str = "") -> str:
    meta = _message_meta(msg)
    action = meta.get("action")
    if isinstance(action, str):
        animation = ACTION_TO_DSH_ANIM.get(action.strip().lower())
        if animation:
            return animation
    if msg.get("source") == "reminder" or meta.get("reminder_id") is not None:
        return ACTION_TO_DSH_ANIM["reminder"]
    emotion = meta.get("emotion_label") or current_emotion
    return ACTION_TO_DSH_ANIM.get(emotion.strip().lower(), "") if isinstance(emotion, str) else ""


def _message_text(msg: dict[str, Any]) -> str:
    content = msg.get("content")
    return _ACTION_TAG.sub("", content).strip() if isinstance(content, str) else ""


def _first_image_url(msg: dict[str, Any]) -> str:
    attachments = _message_meta(msg).get("attachments")
    if not isinstance(attachments, list):
        return ""
    for attachment in attachments:
        if not isinstance(attachment, dict) or attachment.get("type") not in (None, "image", "url"):
            continue
        url = attachment.get("url")
        if not isinstance(url, str) or not url.strip():
            continue
        mime_type = str(attachment.get("mime_type") or "").lower()
        try:
            absolute_url = urljoin(f"{BRAIN_BASE_URL}/", url.strip())
            parts = urlsplit(absolute_url)
        except ValueError:
            continue
        if parts.scheme not in ("http", "https") or not parts.netloc:
            continue
        filename = str(attachment.get("filename") or "").lower()
        if "svg" in mime_type or filename.endswith((".svg", ".svgz")):
            continue
        if not unquote(parts.path).lower().endswith((".svg", ".svgz")):
            return absolute_url
    return ""


def _json_object(response: requests.Response) -> dict[str, Any]:
    response.raise_for_status()
    data = response.json()
    if not isinstance(data, dict):
        raise ValueError("HTTP 响应应为 JSON 对象")
    return data


class DshPetClient:
    def __init__(
        self,
        base_url: str = "http://127.0.0.1:7340",
        pet: str = "",
        use_lock: bool = True,
        speak: bool = False,
        timeout: float = 5.0,
    ):
        self.base_url = f"{base_url.rstrip('/')}{DSH_PET_API_PREFIX}"
        self.pet = pet.strip()
        self.use_lock = use_lock
        self.speak = speak
        self.timeout = timeout

    def _params(self, extra: dict | None = None) -> dict:
        params = dict(extra or {})
        if self.pet:
            params["pet"] = self.pet
        return params

    def acquire_lock(self, ttl_ms: int = 12000) -> str:
        response = requests.post(
            f"{self.base_url}/lock", params=self._params(),
            json={"ttlMs": ttl_ms}, timeout=self.timeout,
        )
        lock_id = _json_object(response).get("lockId")
        return lock_id if isinstance(lock_id, str) else ""

    def broadcast(
        self,
        text: str,
        *,
        animation: str = "",
        duration_ms: int = 7000,
        image_url: str = "",
        lock_id: str = "",
    ) -> dict[str, Any]:
        fields = {
            "text": text,
            "durationMs": duration_ms,
            "animation": animation,
            "image": image_url,
            "speak": self.speak,
        }
        response = requests.post(
            f"{self.base_url}/broadcast",
            params=self._params({"lock": lock_id} if lock_id else None),
            json={key: value for key, value in fields.items() if value},
            timeout=self.timeout,
        )
        if response.status_code == 400:
            raise requests.HTTPError(
                f"dsh-pet /broadcast HTTP 400: {response.text[:200]}",
                response=response,
            )
        if response.status_code == 204:
            return {}
        return _json_object(response)

    def release_lock(self, lock_id: str) -> None:
        if not lock_id:
            return
        try:
            response = requests.post(
                f"{self.base_url}/lock/release", params=self._params(),
                json={"lockId": lock_id}, timeout=self.timeout,
            )
            response.raise_for_status()
        except requests.RequestException:
            pass

    def deliver_message(self, msg: dict[str, Any], current_emotion: str = "") -> bool:
        text = _message_text(msg)
        if not text:
            return False
        animation = resolve_animation(msg, current_emotion)
        image_url = _first_image_url(msg)
        lock_id = ""
        try:
            if self.use_lock:
                lock_id = self.acquire_lock()
                if not lock_id:
                    return False
            result = self.broadcast(
                text, animation=animation, duration_ms=estimate_duration_ms(text),
                image_url=image_url, lock_id=lock_id,
            )
            return not (
                result.get("ok") is False or result.get("error") or result.get("status") == "lock-lost"
            )
        except (requests.RequestException, ValueError):
            return False
        finally:
            if lock_id:
                self.release_lock(lock_id)


def _chat_history(**params: int) -> list[dict[str, Any]]:
    response = requests.get(f"{BRAIN_BASE_URL}/chat/history", params=params, timeout=5.0)
    messages = _json_object(response).get("messages")
    if not isinstance(messages, list):
        raise ValueError("聊天历史响应缺少消息列表")
    return [
        msg for msg in messages
        if isinstance(msg, dict) and isinstance(msg.get("id"), int)
    ]


def _env_flag(name: str, default: bool) -> bool:
    value = os.getenv(name)
    return default if value is None else value.strip().lower() in {"1", "true", "yes", "on"}


def run_bridge_loop(poll_interval: float = 2.5) -> None:
    pet_url = os.getenv("DSH_PET_BASE_URL", "http://127.0.0.1:7340").rstrip("/")
    client = DshPetClient(
        base_url=pet_url,
        pet=os.getenv("DSH_PET_NAME", ""),
        use_lock=_env_flag("DSH_PET_USE_LOCK", True),
        speak=_env_flag("DSH_PET_SPEAK", False),
    )
    while True:
        try:
            last_id = max((msg["id"] for msg in _chat_history(limit=1)), default=0)
        except (requests.RequestException, ValueError):
            time.sleep(poll_interval)
        else:
            break
    print(f"[DSH] 桥接器已就绪 | Brain={BRAIN_BASE_URL} | dsh-pet={pet_url}", flush=True)

    current_emotion = ""
    next_emotion_check = 0.0
    while True:
        time.sleep(poll_interval)
        try:
            messages = _chat_history(after_id=last_id, limit=20)
        except (requests.RequestException, ValueError):
            continue

        now = time.monotonic()
        if messages and now >= next_emotion_check:
            next_emotion_check = now + 15.0
            try:
                response = requests.get(f"{BRAIN_BASE_URL}/api/status", timeout=5.0)
                emotion = _json_object(response).get("emotion")
                if isinstance(emotion, dict):
                    current_emotion = emotion.get("emotion_label") or ""
            except (requests.RequestException, ValueError):
                pass

        for msg in sorted(messages, key=lambda message: message["id"]):
            message_id = msg["id"]
            if message_id <= last_id:
                continue
            if should_forward_message(msg) and _message_text(msg):
                if not client.deliver_message(msg, current_emotion):
                    break
                print(f"[DSH] 已投递消息 {message_id} | source={msg['source']}", flush=True)
            last_id = message_id


if __name__ == "__main__":
    run_bridge_loop()
