import re
import sqlite3
import threading
from contextlib import closing
from datetime import datetime, time, timezone
from typing import Any

from brain import db, time_utils

_emotion_lock = threading.Lock()

_BASELINE = {
    "energy": 78.0,
    "mood_score": 25.0,
    "annoyance": 0.0,
    "loneliness": 15.0,
    "affection": 60.0,
}
_LATE_NIGHT_START = time(0, 30)
_LATE_NIGHT_END = time(5, 30)
_MORNING_END = time(8, 30)
_EVENING_START = time(22)

_OFFENSE = re.compile(
    r"滚|闭嘴|闭上嘴|烦死|好烦|老阿姨|笨蛋|傻逼|蠢|别吵|不需要你|敷衍|"
    r"真无聊|不想理你|讨厌你|\bshut\s+up\b",
    re.IGNORECASE,
)
_SOOTHING = re.compile(
    r"对不起|抱歉|我错了|错了|别生气|别气|哄|乖|抱抱|摸摸头|"
    r"喜欢你|爱你|辛苦了|谢谢|真棒|可爱|好看|晚安"
)
_USER_MOOD_PATTERNS = (
    (
        "vulnerable",
        "有点难过/委屈",
        True,
        re.compile(
            r"难过|委屈|想哭|哭了|崩了|崩溃|撑不住|好心累|心累|没人懂|没有人懂|"
            r"好孤独|孤独|寂寞|感觉不到爱|不被爱|讨厌自己|好痛苦|失落|低落|"
            r"好丧|迷茫|焦虑|压力好大|受不了了|伤心|难受"
        ),
    ),
    (
        "tired",
        "有点疲惫",
        True,
        re.compile(
            r"累死了|好累|太累|疲惫|困死了|好困|撑不住了|熬夜|加班|头疼|头痛|"
            r"没力气|精疲力竭|快睡着|累瘫"
        ),
    ),
    (
        "missing",
        "想被陪着",
        True,
        re.compile(r"好想你|想你了|抱抱|陪陪我|陪我一会儿|有你真好|好喜欢你|好爱你|最喜欢你|只有你"),
    ),
    (
        "happy",
        "开心/有成就感",
        False,
        re.compile(r"成功了|搞定了|好开心|太棒了|太好了|好耶|考过了|赢了|完成了|超爽|拿到.*offer|拿下了|真开心"),
    ),
)


def init_emotion_db() -> None:
    with _emotion_lock, closing(db.get_conn()) as conn, conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS ai_emotion_state (
                persona_id TEXT PRIMARY KEY,
                energy REAL NOT NULL,
                mood_score REAL NOT NULL,
                annoyance REAL NOT NULL,
                loneliness REAL NOT NULL,
                affection REAL NOT NULL,
                last_reason TEXT NOT NULL DEFAULT '',
                updated_at TEXT NOT NULL
            )
            """
        )


def _circadian_energy_target(now: datetime) -> float:
    clock = now.time()
    if _LATE_NIGHT_START <= clock < _LATE_NIGHT_END:
        return 24.0
    if _LATE_NIGHT_END <= clock < _MORNING_END:
        return 60.0
    if _MORNING_END <= clock < _EVENING_START:
        return 82.0
    return 58.0


def _utc_timestamp(now: datetime) -> str:
    return now.astimezone(timezone.utc).isoformat()


def _elapsed_hours(state: dict[str, Any], now: datetime) -> float:
    updated_at = db.parse_iso_utc(state["updated_at"])
    return (now.astimezone(timezone.utc) - updated_at).total_seconds() / 3600.0


def _apply_time_drift(state: dict[str, Any], now: datetime) -> dict[str, Any]:
    elapsed_hours = _elapsed_hours(state, now)
    if elapsed_hours <= 0.0:
        return state

    target = _circadian_energy_target(now)
    # Exponential easing makes successive refreshes equivalent within one period.
    state["energy"] = target + (state["energy"] - target) * 0.37**elapsed_hours
    state["annoyance"] = max(0.0, state["annoyance"] - 16.0 * elapsed_hours)
    loneliness_rate = 8.0 if _MORNING_END <= now.time() < _EVENING_START else 1.0
    if state["loneliness"] < 85.0:
        state["loneliness"] = min(85.0, state["loneliness"] + loneliness_rate * elapsed_hours)
    state["mood_score"] = 15.0 + (state["mood_score"] - 15.0) * 0.88**elapsed_hours
    state["updated_at"] = _utc_timestamp(now)
    return state


def _new_state(persona_id: str, now: datetime) -> dict[str, Any]:
    return {
        "persona_id": persona_id,
        **_BASELINE,
        "last_reason": "",
        "updated_at": _utc_timestamp(now),
    }


def _read_state(conn: sqlite3.Connection, persona_id: str) -> dict[str, Any] | None:
    row = conn.execute(
        "SELECT * FROM ai_emotion_state WHERE persona_id = ?", (persona_id,)
    ).fetchone()
    return dict(row) if row is not None else None


def _save_state(conn: sqlite3.Connection, state: dict[str, Any]) -> None:
    for field in _BASELINE:
        lower = -100.0 if field == "mood_score" else 0.0
        state[field] = max(lower, min(100.0, state[field]))
    conn.execute(
        """
        INSERT INTO ai_emotion_state (
            persona_id, energy, mood_score, annoyance, loneliness, affection,
            last_reason, updated_at
        ) VALUES (
            :persona_id, :energy, :mood_score, :annoyance, :loneliness, :affection,
            :last_reason, :updated_at
        )
        ON CONFLICT(persona_id) DO UPDATE SET
            energy = excluded.energy,
            mood_score = excluded.mood_score,
            annoyance = excluded.annoyance,
            loneliness = excluded.loneliness,
            affection = excluded.affection,
            last_reason = excluded.last_reason,
            updated_at = excluded.updated_at
        """,
        state,
    )


def _energy_label(energy: float) -> str:
    if energy <= 32.0:
        return "很困想睡"
    if energy <= 52.0:
        return "有点累"
    if energy <= 75.0:
        return "状态不错"
    return "精力充沛"


def _emotion_label(state: dict[str, Any]) -> str:
    if state["annoyance"] >= 50.0:
        return "正在生气"
    if state["annoyance"] >= 22.0:
        return "有点小脾气"
    if state["energy"] <= 32.0:
        return "犯困迷糊"
    if state["loneliness"] >= 60.0:
        return "有点想你"
    if state["mood_score"] >= 40.0:
        return "很开心"
    if state["mood_score"] <= -20.0:
        return "有点低落"
    return "平静"


def _with_labels(state: dict[str, Any]) -> dict[str, Any]:
    return {
        **state,
        "energy_label": _energy_label(state["energy"]),
        "emotion_label": _emotion_label(state),
    }


def get_emotion_state(persona_id: str, now: datetime | None = None) -> dict[str, Any]:
    init_emotion_db()
    with _emotion_lock, closing(db.get_conn()) as conn, conn:
        now = now or time_utils.now_local()
        state = _read_state(conn, persona_id)
        if state is None:
            state = _new_state(persona_id, now)
            _save_state(conn, state)
        elif _elapsed_hours(state, now) > 2.0 / 60.0:
            state = _apply_time_drift(state, now)
            _save_state(conn, state)
    return _with_labels(state)


def detect_user_mood(user_text: str, now: datetime | None = None) -> dict[str, Any]:
    text = (user_text or "").strip()
    for mood, label, needs_care, pattern in _USER_MOOD_PATTERNS:
        cues = pattern.findall(text)
        if cues:
            return {"mood": mood, "label": label, "needs_care": needs_care, "cues": cues}
    return {"mood": "neutral", "label": "平静", "needs_care": False, "cues": []}


def on_user_message(
    persona_id: str, user_text: str, now: datetime | None = None
) -> dict[str, Any]:
    init_emotion_db()
    with _emotion_lock, closing(db.get_conn()) as conn, conn:
        now = now or time_utils.now_local()
        state = _read_state(conn, persona_id) or _new_state(persona_id, now)
        state = _apply_time_drift(state, now)

        offenses = {match.casefold() for match in _OFFENSE.findall(user_text)}
        soothing = set(_SOOTHING.findall(user_text))
        if offenses:
            state["annoyance"] += min(34.0, 26.0 + 2.0 * (len(offenses) - 1))
            state["mood_score"] -= 20.0
            state["affection"] -= 2.0
            state["last_reason"] = "你刚才的话带着嫌弃或贬损，我听了有点受伤"
        elif soothing:
            state["annoyance"] -= min(38.0, 32.0 + 2.0 * (len(soothing) - 1))
            state["mood_score"] += 18.0
            state["affection"] += 2.5
            state["last_reason"] = "听到你的道歉、关心或夸奖，我心里暖了一点"
        else:
            state["loneliness"] -= 35.0
            late_night = _LATE_NIGHT_START <= now.time() < time(5)
            state["energy"] -= 4.5 if late_night else 1.2
            if state["annoyance"] < 22.0:
                state["mood_score"] += 2.0
                state["last_reason"] = "和你聊了几句，我没那么孤单了"
                detected = detect_user_mood(user_text, now=now)
                mood = detected["mood"]
                if mood in ("vulnerable", "tired", "happy") or len(user_text.strip()) >= 28:
                    state["affection"] += 0.8
                    if mood == "vulnerable":
                        state["last_reason"] = "你向我敞开心扉倾诉心里话，我想好好接住你"
                    elif mood == "tired":
                        state["last_reason"] = "感觉你有点累了，想多陪在你身边"
                    elif mood == "happy":
                        state["mood_score"] += 4.0
                        state["last_reason"] = "看到你这么开心，我也跟着亮起来了"

        _save_state(conn, state)
    return _with_labels(state)


def on_proactive_unanswered(
    persona_id: str, count: int = 1, now: datetime | None = None
) -> dict[str, Any]:
    if count <= 0:
        return get_emotion_state(persona_id, now)

    init_emotion_db()
    with _emotion_lock, closing(db.get_conn()) as conn, conn:
        now = now or time_utils.now_local()
        state = _read_state(conn, persona_id) or _new_state(persona_id, now)
        state = _apply_time_drift(state, now)
        state["loneliness"] += 12.0 * count
        state["annoyance"] += 7.0 * count
        state["mood_score"] -= 5.0 * count
        state["last_reason"] = "刚才主动搭话没收到回复，有点被冷落"
        _save_state(conn, state)
    return _with_labels(state)


def reset_emotion_state(persona_id: str | None = None) -> None:
    init_emotion_db()
    with _emotion_lock, closing(db.get_conn()) as conn, conn:
        if persona_id is None:
            conn.execute("DELETE FROM ai_emotion_state")
        else:
            conn.execute("DELETE FROM ai_emotion_state WHERE persona_id = ?", (persona_id,))


_EMOTION_GUIDANCE = {
    "正在生气": "我会明显冷淡、别扭一点。听到你认真道歉或哄我，才慢慢软下来，不要一秒原谅。",
    "有点小脾气": "我还有一点在意，可以略微傲娇或带点刺，等你哄哄我再松口。",
    "犯困迷糊": "我可以打个哈欠，用温软慵懒的语气说话，也催你早点睡。",
    "有点想你": "我有点委屈又想撒娇，可以主动问你能不能多陪我一会儿。",
    "很开心": "我可以大方地说我很开心，语气轻快一些。",
    "有点低落": "我可以轻声说说自己的感受，语气安静一些。",
    "平静": "我可以自然地接你的话，跟着话题走。",
}


def format_emotion_context_block(state: dict[str, Any], now: datetime | None = None) -> str:
    now = now or time_utils.now_local()
    energy = state.get("energy_label") or _energy_label(state.get("energy", _BASELINE["energy"]))
    emotion = state.get("emotion_label") or _emotion_label({**_BASELINE, **state})
    lines = [f"【Yui 的内心状态】现在是 {now:%H:%M}，我{energy}，情绪是「{emotion}」。"]
    if state.get("last_reason"):
        lines.append(f"最近影响我心情的事是{state['last_reason']}。")
    if energy == "很困想睡":
        if _circadian_energy_target(now) == 24.0:
            lines.append("夜已经很深了，我眼皮有点撑不住。")
        if emotion != "犯困迷糊":
            lines.append(_EMOTION_GUIDANCE["犯困迷糊"])
    if emotion == "有点想你":
        lines.append("有一阵子没和你说话了，我开始想你。")
    lines.append(_EMOTION_GUIDANCE[emotion])
    return "\n".join(lines)


_USER_EMPATHY_GUIDANCE = {
    "vulnerable": (
        "他此刻有些难过或委屈。完全放下俏皮话、简短回复的限制和讲求效率的语气。"
        "像《刀剑神域》里的结衣轻轻握着他的手那样，温柔、真诚地听他说，"
        "告诉他，他的感受值得被认真对待。若有真实的共同回忆或关心的细节，可以轻声提起。"
    ),
    "tired": (
        "他此刻有些疲惫。轻声回应，别唠叨，也别急着给建议。"
        "让他知道可以歇一歇，你愿意安静地陪着他。"
    ),
    "missing": (
        "他想被陪着。全心回应他的想念，用温暖、亲昵的语气接住他的话，"
        "让他感到你也愿意陪着他，别打岔或转开话题。"
    ),
    "happy": (
        "他正在为一件事开心。真心和他一起庆祝，说出他刚刚分享的具体好消息或付出的努力，"
        "让他感受到你也替他高兴。"
    ),
}


def format_user_empathy_block(
    user_mood: dict[str, Any], state: dict[str, Any] | None = None, now: datetime | None = None
) -> str:
    if not user_mood:
        return ""
    guidance = _USER_EMPATHY_GUIDANCE.get(user_mood.get("mood"))
    return f"【此刻对方的情绪】{guidance}" if guidance else ""
