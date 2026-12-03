"""Local companion actions, stickers, and sleep mutters."""

import random
import re
import threading
import time
from html import escape
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent
STICKER_DIR = PROJECT_ROOT / "data" / "stickers"

CANONICAL_ACTIONS = (
    "happy", "angry", "tsundere", "sleepy", "shy", "sad", "surprised", "thinking", "sleep",
)
_ACTION_ALIASES = {
    "happy": ("开心", "高兴", "笑", "joy", "smile"),
    "angry": ("生气", "怒", "气", "mad", "rage"),
    "tsundere": ("傲娇", "哼", "嘟嘴", "pout"),
    "sleepy": ("犯困", "困", "累", "打哈欠", "tired", "yawn"),
    "shy": ("害羞", "脸红", "blush"),
    "sad": ("委屈", "低落", "难过", "unhappy"),
    "surprised": ("惊讶", "震惊", "surprise", "shocked"),
    "thinking": ("思考", "歪头", "think", "ponder"),
    "sleep": ("睡觉", "睡着", "asleep", "sleeping"),
}
_ACTION_BY_ALIAS = {
    alias: action
    for action in CANONICAL_ACTIONS
    for alias in (action, *_ACTION_ALIASES[action])
}
_ACTION_TAG = re.compile(
    r"\[\s*动作\s*[:：]\s*([^\[\]【】\r\n]*)\]"
    r"|【\s*动作\s*[:：]\s*([^\[\]【】\r\n]*)】"
)

_EMOTION_ACTIONS = {
    "正在生气": "angry",
    "有点小脾气": "tsundere",
    "犯困迷糊": "sleepy",
    "有点想你": "sad",
    "很开心": "happy",
    "有点低落": "sad",
}
_STRONG_EMOTIONS = ("生气", "小脾气", "犯困", "想你", "开心")

_STICKER_EXTENSIONS = {".png", ".webp", ".gif", ".svg"}
_STICKER_COOLDOWN_SEC = 180
_sticker_lock = threading.Lock()
_sticker_files_lock = threading.Lock()
_last_sticker_at: float | None = None

# background, accent, kaomoji, and facial expression
_BUILTIN_STICKERS = {
    "happy": (
        "#fff2da", "#de8260", "ヽ(＾▽＾)ﾉ",
        "M87 95q7-11 14 0 M139 95q7-11 14 0 M109 105q11 4 22 0q-2 17-11 17t-11-17Z",
    ),
    "angry": (
        "#ffe5e9", "#d56c85", "(｀へ´)",
        "M86 84l15 7 M154 84l-15 7 M94 95v5 M146 95v5 M112 115q8-11 16 0",
    ),
    "tsundere": (
        "#fce8f4", "#bc72a0", "(¬_¬ )",
        "M86 94h16 M138 94h16 M99 95v5 M151 95v5 M108 111q4 6 10 2q6-4 12 0",
    ),
    "sleepy": (
        "#ebe9ff", "#8d7fc3", "(－_－) zzZ",
        "M87 94q7 8 14 0 M139 94q7 8 14 0 M120 104a7 8 0 1 0 0 16a7 8 0 1 0 0-16Z",
    ),
    "shy": (
        "#ffeced", "#cc7192", "(⁄ ⁄•⁄ω⁄•⁄ ⁄)",
        "M94 93v6 M146 93v6 M110 108q5 7 10 1q5 6 10-1",
    ),
    "sad": (
        "#e7f2ff", "#7499c9", "(｡•́︿•̀｡)",
        "M86 91l15-6 M139 85l15 6 M95 96v5 M145 96v5 M111 116q9-11 18 0",
    ),
}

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
    "sleepy": _LAZY_MUTTERS,
    "sad": _LONELY_MUTTERS,
    "angry": _CLINGY_MUTTERS,
    "tsundere": _CLINGY_MUTTERS,
}
_mutter_lock = threading.Lock()
_last_mutter = ""


def extract_action_tag(text: str) -> tuple[str, str]:
    action = ""

    def remove_tag(match: re.Match[str]) -> str:
        nonlocal action
        value = match[1] if match[1] is not None else match[2]
        action = action or _ACTION_BY_ALIAS.get(value.strip().casefold(), "")
        return ""

    cleaned = _ACTION_TAG.sub(remove_tag, text).replace("\r\n", "\n").replace("\r", "\n")
    return re.sub(r"\n(?:[^\S\n]*\n)+", "\n\n", cleaned.strip()), action


def infer_action_from_emotion(emotion_label: str) -> str:
    return _EMOTION_ACTIONS.get(emotion_label.strip(), "")


def _builtin_svg(action: str) -> str:
    background, accent, kaomoji, expression = _BUILTIN_STICKERS[action]
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 240 210" role="img">
  <title>{escape(kaomoji)}</title>
  <path d="M37 18h166a22 22 0 0 1 22 22v124a22 22 0 0 1-22 22h-77l-24 13 3-13H37a22 22 0 0 1-22-22V40a22 22 0 0 1 22-22Z"
        fill="{background}" stroke="{accent}" stroke-width="2"/>
  <g fill="#fff" opacity=".8">
    <path d="M54 52q0 11 11 11Q54 63 54 74q0-11-11-11 11 0 11-11Z"/>
    <path d="M185 66q0 9 9 9-9 0-9 9 0-9-9-9 9 0 9-9Z"/>
    <circle cx="49" cy="106" r="4"/><circle cx="191" cy="110" r="5"/>
  </g>
  <g stroke="#59445c" stroke-width="2.5" stroke-linejoin="round">
    <path d="M72 85q-13-43 0-48 12-4 34 15h28q22-19 34-15 13 5 0 48Z" fill="{accent}"/>
    <path d="M76 61l-3-15 16 9 M164 61l3-15-16 9" fill="#ffe1e8" stroke="none"/>
    <ellipse cx="120" cy="91" rx="51" ry="42" fill="#fff9f5"/>
    <path d="M70 87q1-38 50-38 43 0 50 34-18 0-32-14-14 16-32 16l5-12q-19 16-41 14Z"
          fill="{accent}"/>
  </g>
  <g fill="#f3a5b5" opacity=".74">
    <ellipse cx="85" cy="107" rx="9" ry="4"/><ellipse cx="155" cy="107" rx="9" ry="4"/>
  </g>
  <path d="{expression}" fill="none" stroke="#59445c" stroke-width="3"
        stroke-linecap="round" stroke-linejoin="round"/>
  <rect x="41" y="146" width="158" height="27" rx="13.5" fill="#fff" opacity=".78"/>
  <text x="120" y="165" text-anchor="middle" fill="#59445c"
        font-family="Segoe UI, Yu Gothic UI, sans-serif" font-size="16">{escape(kaomoji)}</text>
</svg>
'''


def _sticker_images(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    images = [
        path for path in directory.iterdir()
        if path.suffix.lower() in _STICKER_EXTENSIONS and path.is_file()
    ]
    return sorted(images, key=lambda path: path.name.casefold())


def ensure_builtin_stickers(base_dir: Path | None = None) -> dict[str, list[Path]]:
    root = base_dir or STICKER_DIR
    builtin = root / "builtin"
    with _sticker_files_lock:
        builtin.mkdir(parents=True, exist_ok=True)
        for action in _BUILTIN_STICKERS:
            path = builtin / f"{action}.svg"
            try:
                with path.open("x", encoding="utf-8") as file:
                    file.write(_builtin_svg(action))
            except FileExistsError:
                pass

        fallback_images: dict[str, list[Path]] = {}
        for path in _sticker_images(builtin):
            fallback_images.setdefault(path.stem.casefold(), []).append(path)
        stickers = {}
        for action in CANONICAL_ACTIONS:
            images = _sticker_images(root / action) or fallback_images.get(action)
            if images:
                stickers[action] = images
        return stickers


def maybe_pick_sticker(
    action: str,
    emotion_state: dict | None = None,
    *,
    enabled: bool = True,
    force: bool = False,
    base_dir: Path | None = None,
    rng: random.Random | None = None,
) -> dict[str, Any] | None:
    global _last_sticker_at

    if not enabled:
        return None

    root = base_dir or STICKER_DIR
    picker = rng if rng is not None else random
    emotion_label = (emotion_state or {}).get("emotion_label") or ""
    explicit_action = _ACTION_BY_ALIAS.get(action.strip().casefold(), "")
    resolved_action = explicit_action or infer_action_from_emotion(emotion_label) or "happy"
    strong = bool(explicit_action) or any(term in emotion_label for term in _STRONG_EMOTIONS)

    with _sticker_lock:
        if not force:
            if (
                _last_sticker_at is not None
                and time.monotonic() - _last_sticker_at < _STICKER_COOLDOWN_SEC
            ):
                return None
            if picker.random() >= (0.35 if strong else 0.15):
                return None

        try:
            images = ensure_builtin_stickers(root).get(resolved_action)
        except OSError:
            return None
        if not images:
            return None
        chosen = picker.choice(images)
        _last_sticker_at = time.monotonic()

    return {
        "type": "image",
        "path": str(chosen),
        "filename": chosen.name,
        "url": f"/api/stickers/{chosen.relative_to(root).as_posix()}",
        "sticker": True,
        "action": resolved_action,
    }


def pick_sleep_mutter(persona_name: str = "Yui", emotion_state: dict | None = None) -> str:
    global _last_mutter

    emotion_label = (emotion_state or {}).get("emotion_label") or ""
    action = infer_action_from_emotion(emotion_label)
    pool = _MUTTERS_BY_ACTION.get(action, _SLEEP_MUTTERS + _LAZY_MUTTERS)
    with _mutter_lock:
        lines = [line.format(name=persona_name) for line in pool]
        _last_mutter = random.choice([line for line in lines if line != _last_mutter])
        return _last_mutter
