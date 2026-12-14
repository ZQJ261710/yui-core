"""Per-user sleep mutters and smart voice reply policy."""

from __future__ import annotations

import random
import re
import threading
import time
from typing import Any, Optional

from kernel.bus import EventBus
from kernel.llm.output_parser import extract_action_tag, infer_action_from_emotion
from kernel.schemas import ActionEnum

_SLEEP_MUTTERS = (
    "唔……{name}梦到一朵棉花糖云。",
    "小星星也要盖好被子……",
    "月亮别走呀……还没讲完故事呢。",
    "嘿嘿……梦里的布丁会跳舞。",
    "晚安……梦里见也算见面哦。",
)
_LAZY_MUTTERS = (
    "再睡五分钟……就五分钟。",
    "嗯……抱枕借我一下嘛。",
    "被窝好暖……我再缩进去一点。",
    "闹钟小声点……梦还没做完呢。",
    "呼……{name}的眼皮好重。",
)
_LONELY_MUTTERS = (
    "唔……别一个人走那么快。",
    "你还在吗……在就好。",
    "梦里也找了你好久……",
    "等一下嘛……我还没跟你说晚安。",
    "嗯……刚才梦到你没听见我叫你。",
)
_CLINGY_MUTTERS = (
    "哼……就借我牵一下手。",
    "枕头往这边挪一点……陪我嘛。",
    "再摸摸头……一下就好。",
    "晚安要说两遍……第二遍给{name}。",
    "唔……别把被角抽走嘛。",
)
_MUTTERS_BY_ACTION = {
    ActionEnum.SLEEPY: _LAZY_MUTTERS,
    ActionEnum.SAD: _LONELY_MUTTERS,
    ActionEnum.ANGRY: _CLINGY_MUTTERS,
    ActionEnum.TSUNDERE: _CLINGY_MUTTERS,
}

SMART_VOICE_DEFAULTS = {
    "enabled": True,
    "mirror_voice_input": True,
    "explicit_trigger": True,
    "emotion_trigger": True,
    "random_probability": 0.16,
    "emotion_probability": 0.45,
    "cooldown_seconds": 240,
    "min_chars": 4,
    "max_chars": 68,
    "dual_output": True,
}
_VOICE_REQUEST_KEYWORDS = (
    "发语音", "发条语音", "发个语音", "用语音", "语音说", "语音回",
    "念给我听", "说给我听", "听你声音", "听听你的声音", "开口说", "读给我听",
)
_VOICE_CHANNELS = {"ptt", "voice", "mobile_voice", "live2d_voice"}
_STAR_ACTION = re.compile(r"(?<!\*)\*(?!\*)[^*\r\n]*\*(?!\*)")
_PARENTHESES = re.compile(r"\([^()（）]*\)|（[^()（）]*）")
_MARKDOWN_EMPHASIS = re.compile(r"\*{2,}|_{2,}|`+")
_UNSUITABLE_CONTENT = re.compile(
    r"```|https?://|www\.|b23\.tv|(?<![a-z0-9])BV[a-z0-9]{10,12}(?![a-z0-9])|[a-z]:\\",
    re.IGNORECASE | re.ASCII,
)
_MARKDOWN_LINE = re.compile(r"^\s*(?:[-+*]|[0-9]+[.)])\s+\S|\S.*\|.*\S")
_HIGH_EMOTION = re.compile(
    r"生气|小脾气|委屈|害羞|开心|激动|撒娇|安慰|晚安|犯困|想你|"
    r"(?<![a-z])(?:angry|shy|happy|affectionate|sulky|sleep(?:y|ing)?|excited|tsundere)(?![a-z])",
    re.IGNORECASE,
)
_EMOTIONAL_REPLY_HINTS = ("晚安", "早安", "抱抱", "哼", "才没有", "mua", "我想你")


def clean_text_for_voice(text: str) -> str:
    clean, _ = extract_action_tag(text)
    clean = _STAR_ACTION.sub("", clean)
    while _PARENTHESES.search(clean):
        clean = _PARENTHESES.sub("", clean)
    return " ".join(_MARKDOWN_EMPHASIS.sub("", clean).split())


class MutterAndVoiceService:
    """Per-user sleep mutters and per-(user_id, channel) voice reply hint decisions."""

    def __init__(self, bus: EventBus) -> None:
        self._bus = bus
        self._lock = threading.Lock()
        self._last_mutter_by_user: dict[str, str] = {}
        self._last_voice_ts: dict[tuple[str, str], float] = {}

    def pick_sleep_mutter(
        self,
        user_id: str,
        *,
        persona_name: str = "Yui",
        emotion_state: Optional[dict[str, Any]] = None,
    ) -> dict[str, str]:
        emotion_label = str((emotion_state or {}).get("emotion_label") or "")
        act = infer_action_from_emotion(emotion_label)
        pool = _MUTTERS_BY_ACTION.get(act, _SLEEP_MUTTERS + _LAZY_MUTTERS)
        lines = [line.format(name=persona_name) for line in pool]
        with self._lock:
            prev = self._last_mutter_by_user.get(user_id, "")
            choices = [line for line in lines if line != prev] or lines
            chosen = random.choice(choices)
            self._last_mutter_by_user[user_id] = chosen
        return {"reply": chosen, "action": ActionEnum.SLEEP.value}

    def publish_sleep_mutter(
        self,
        user_id: str,
        *,
        persona_name: str = "Yui",
        emotion_state: Optional[dict[str, Any]] = None,
    ) -> dict[str, str]:
        mutter = self.pick_sleep_mutter(
            user_id, persona_name=persona_name, emotion_state=emotion_state
        )
        self._bus.publish("sleep_mutter", mutter, user_id=user_id, channel="system")
        return mutter

    def decide_voice_reply(
        self,
        *,
        user_id: str,
        channel: str = "web",
        user_text: str = "",
        reply_text: str = "",
        input_is_voice: bool = False,
        emotion_label: str = "",
        action: str = "",
        config: Optional[dict[str, Any]] = None,
        now: Optional[float] = None,
        rng: Any = None,
    ) -> dict[str, Any]:
        cfg = {**SMART_VOICE_DEFAULTS, **(config or {})}
        spoken_text = clean_text_for_voice(reply_text)
        dual_output = bool(cfg["dual_output"])

        def _decision(should_speak: bool, reason: str) -> dict[str, Any]:
            return {
                "should_speak": should_speak,
                "reason": reason,
                "spoken_text": spoken_text,
                "dual_output": dual_output,
            }

        if not spoken_text:
            return _decision(False, "empty")
        if cfg["mirror_voice_input"] and (input_is_voice or channel in _VOICE_CHANNELS):
            return _decision(True, "voice_mirror")
        if not cfg["enabled"]:
            return _decision(False, "disabled")
        if cfg["explicit_trigger"] and any(kw in (user_text or "") for kw in _VOICE_REQUEST_KEYWORDS):
            return _decision(True, "explicit_request")
        if _UNSUITABLE_CONTENT.search(reply_text) or (
            sum(bool(_MARKDOWN_LINE.search(ln)) for ln in reply_text.splitlines()) >= 3
        ):
            return _decision(False, "unsuitable_content")
        if not int(cfg["min_chars"]) <= len(spoken_text) <= int(cfg["max_chars"]):
            return _decision(False, "length_out_of_range")

        key = (user_id, channel or "web")
        cur_ts = time.time() if now is None else now
        cooldown = float(cfg["cooldown_seconds"])
        with self._lock:
            last_ts = self._last_voice_ts.get(key)
            if cooldown > 0 and last_ts is not None and cur_ts - last_ts < cooldown:
                return _decision(False, "cooldown")
            high_emotion = bool(cfg["emotion_trigger"]) and (
                bool(_HIGH_EMOTION.search(emotion_label) or _HIGH_EMOTION.search(action))
                or any(h in reply_text.casefold() for h in _EMOTIONAL_REPLY_HINTS)
            )
            prob = float(cfg["emotion_probability"] if high_emotion else cfg["random_probability"])
            roll = rng() if callable(rng) else random.random()
            if roll < prob:
                self._last_voice_ts[key] = cur_ts
                return _decision(True, "emotion_chime" if high_emotion else "random_short")
            return _decision(False, "probability_skip")
