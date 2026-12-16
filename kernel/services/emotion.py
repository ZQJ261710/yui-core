"""Per-user circadian emotion engine and user-empathy cues."""

from __future__ import annotations

import re
import sqlite3
import threading
from contextlib import closing
from datetime import datetime, time, timedelta, timezone
from typing import Any, Optional

from kernel import time_utils
from kernel.config import KernelConfig
from kernel.storage.database import KernelDatabase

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
_EVENING_START = time(22, 0)
_SLEEP_CYCLE_START_MORNING_CUTOFF = time(6, 30)
_SLEEP_REST_START = time(23, 0)
_SLEEP_REST_END = time(9, 0)
_MAX_SLEEP_CYCLE_HOURS = 12.0
_DAY_LONELINESS_RATE = 4.0
_NIGHT_LONELINESS_RATE = 0.3
_SLEEP_CYCLE_LONELINESS_RATE = 0.5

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

_EMOTION_GUIDANCE = {
    "正在生气": "我会明显冷淡、别扭一点。听到你认真道歉或哄我，才慢慢软下来，不要一秒原谅。",
    "有点小脾气": "我还有一点在意，可以略微傲娇或带点刺，等你哄哄我再松口。",
    "犯困迷糊": "我可以打个哈欠，用温软慵懒的语气说话，也催你早点睡。",
    "有点想你": "我有点委屈又想撒娇，可以主动问你能不能多陪我一会儿。",
    "很开心": "我可以大方地说我很开心，语气轻快一些。",
    "有点低落": "我可以轻声说说自己的感受，语气安静一些。",
    "平静": "我可以自然地接你的话，跟着话题走。",
}

_USER_EMPATHY_GUIDANCE = {
    "vulnerable": (
        "他此刻有些难过或委屈。完全放下俏皮话、简短回复的限制和讲求效率的语气。"
        "温柔、真诚地听他说，告诉他他的感受值得被认真对待；若有真实的共同记忆或关心细节，可以轻声提起。"
    ),
    "tired": "他此刻有些疲惫。轻声回应，别唠叨，也别急着给建议，让他知道可以歇一歇。",
    "missing": "他想被陪着。全心回应他的想念，用温暖、亲昵的语气接住他的话，别打岔。",
    "happy": "他正在为一件事开心。真心和他一起庆祝，说出他刚刚分享的具体好消息或努力。",
}


def _circadian_energy_target(now_local: datetime) -> float:
    clock = now_local.time()
    if _LATE_NIGHT_START <= clock < _LATE_NIGHT_END:
        return 24.0
    if _LATE_NIGHT_END <= clock < _MORNING_END:
        return 60.0
    if _MORNING_END <= clock < _EVENING_START:
        return 82.0
    return 58.0


def _is_night_rest_clock(clock: time) -> bool:
    return clock >= _SLEEP_REST_START or clock < _SLEEP_REST_END


def _is_sleep_start_clock(clock: time) -> bool:
    return clock >= _SLEEP_REST_START or clock < _SLEEP_CYCLE_START_MORNING_CUTOFF


def _compute_loneliness_delta(start_local: datetime, end_local: datetime) -> float:
    start_utc = start_local.astimezone(timezone.utc)
    end_utc = end_local.astimezone(timezone.utc)
    elapsed_hours = max(0.0, (end_utc - start_utc).total_seconds() / 3600.0)
    if elapsed_hours <= 0.0:
        return 0.0
    if _is_sleep_start_clock(start_local.time()) and elapsed_hours <= _MAX_SLEEP_CYCLE_HOURS:
        return elapsed_hours * _SLEEP_CYCLE_LONELINESS_RATE

    tz = end_local.tzinfo or timezone.utc
    cursor_utc = start_utc
    remaining = min(elapsed_hours, 72.0)
    delta = 0.0
    while remaining > 1e-9:
        step_hours = min(1.0, remaining)
        step_local = cursor_utc.astimezone(tz)
        rate = _NIGHT_LONELINESS_RATE if _is_night_rest_clock(step_local.time()) else _DAY_LONELINESS_RATE
        delta += rate * step_hours
        cursor_utc += timedelta(hours=step_hours)
        remaining -= step_hours
    return delta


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


class EmotionService:
    """User- and persona-isolated emotion state engine."""

    def __init__(self, db: KernelDatabase, config: KernelConfig) -> None:
        self._db = db
        self._config = config
        self._lock = threading.RLock()

    def _local_now(self, tz_name: Optional[str], now: Optional[datetime]) -> datetime:
        zone = time_utils.resolve_timezone(tz_name or self._config.timezone)
        if now is None:
            return datetime.now(zone)
        if now.tzinfo is None:
            return now.replace(tzinfo=zone)
        return now.astimezone(zone)

    @staticmethod
    def _new_state(user_id: str, persona_id: str, now_local: datetime) -> dict[str, Any]:
        return {
            "user_id": user_id,
            "persona_id": persona_id,
            **_BASELINE,
            "last_reason": "",
            "updated_at": now_local.astimezone(timezone.utc).isoformat(),
        }

    @staticmethod
    def _read_state(
        conn: sqlite3.Connection, user_id: str, persona_id: str
    ) -> Optional[dict[str, Any]]:
        row = conn.execute(
            "SELECT * FROM ai_emotion_state WHERE user_id = ? AND persona_id = ?",
            (user_id, persona_id),
        ).fetchone()
        return dict(row) if row is not None else None

    @staticmethod
    def _save_state(conn: sqlite3.Connection, state: dict[str, Any]) -> None:
        for field in _BASELINE:
            lower = -100.0 if field == "mood_score" else 0.0
            state[field] = max(lower, min(100.0, float(state[field])))
        conn.execute(
            """
            INSERT INTO ai_emotion_state (
                user_id, persona_id, energy, mood_score, annoyance, loneliness, affection,
                last_reason, updated_at
            )
            VALUES (
                :user_id, :persona_id, :energy, :mood_score, :annoyance, :loneliness, :affection,
                :last_reason, :updated_at
            )
            ON CONFLICT(user_id, persona_id) DO UPDATE SET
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

    @staticmethod
    def _elapsed_hours(state: dict[str, Any], now_local: datetime) -> float:
        updated_at = time_utils.parse_iso_utc(str(state["updated_at"]))
        return (now_local.astimezone(timezone.utc) - updated_at).total_seconds() / 3600.0

    @classmethod
    def _apply_time_drift(cls, state: dict[str, Any], now_local: datetime) -> dict[str, Any]:
        elapsed = cls._elapsed_hours(state, now_local)
        if elapsed <= 0.0:
            return state
        target = _circadian_energy_target(now_local)
        state["energy"] = target + (state["energy"] - target) * (0.37**elapsed)
        state["annoyance"] = max(0.0, state["annoyance"] - 16.0 * elapsed)
        updated_utc = time_utils.parse_iso_utc(str(state["updated_at"]))
        start_local = updated_utc.astimezone(now_local.tzinfo or timezone.utc)
        loneliness_delta = _compute_loneliness_delta(start_local, now_local)
        if state["loneliness"] < 85.0 and loneliness_delta > 0.0:
            state["loneliness"] = min(85.0, state["loneliness"] + loneliness_delta)
        state["mood_score"] = 15.0 + (state["mood_score"] - 15.0) * (0.88**elapsed)
        state["updated_at"] = now_local.astimezone(timezone.utc).isoformat()
        return state

    def get_state(
        self,
        user_id: str,
        persona_id: str,
        *,
        tz_name: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> dict[str, Any]:
        self._db.init_schema()
        now_loc = self._local_now(tz_name, now)
        with self._lock, closing(self._db.connect()) as conn, conn:
            state = self._read_state(conn, user_id, persona_id)
            if state is None:
                state = self._new_state(user_id, persona_id, now_loc)
                self._save_state(conn, state)
            elif self._elapsed_hours(state, now_loc) > 2.0 / 60.0:
                state = self._apply_time_drift(state, now_loc)
                self._save_state(conn, state)
        return _with_labels(state)

    @staticmethod
    def detect_user_mood(user_text: str) -> dict[str, Any]:
        text = (user_text or "").strip()
        for mood, label, needs_care, pattern in _USER_MOOD_PATTERNS:
            cues = pattern.findall(text)
            if cues:
                return {"mood": mood, "label": label, "needs_care": needs_care, "cues": cues}
        return {"mood": "neutral", "label": "平静", "needs_care": False, "cues": []}

    def on_user_message(
        self,
        user_id: str,
        persona_id: str,
        user_text: str,
        *,
        tz_name: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> dict[str, Any]:
        self._db.init_schema()
        now_loc = self._local_now(tz_name, now)
        with self._lock, closing(self._db.connect()) as conn, conn:
            state = self._read_state(conn, user_id, persona_id) or self._new_state(
                user_id, persona_id, now_loc
            )
            state = self._apply_time_drift(state, now_loc)

            offenses = {m.casefold() for m in _OFFENSE.findall(user_text or "")}
            soothing = set(_SOOTHING.findall(user_text or ""))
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
                late_night = _LATE_NIGHT_START <= now_loc.time() < time(5, 0)
                state["energy"] -= 4.5 if late_night else 1.2
                if state["annoyance"] < 22.0:
                    state["mood_score"] += 2.0
                    state["last_reason"] = "和你聊了几句，我没那么孤单了"
                    detected = self.detect_user_mood(user_text)
                    mood = detected["mood"]
                    if mood in ("vulnerable", "tired", "happy") or len((user_text or "").strip()) >= 28:
                        state["affection"] += 0.8
                        if mood == "vulnerable":
                            state["last_reason"] = "你向我敞开心扉倾诉心里话，我想好好接住你"
                        elif mood == "tired":
                            state["last_reason"] = "感觉你有点累了，想多陪在你身边"
                        elif mood == "happy":
                            state["mood_score"] += 4.0
                            state["last_reason"] = "看到你这么开心，我也跟着亮起来了"

            self._save_state(conn, state)
        return _with_labels(state)

    def on_proactive_unanswered(
        self,
        user_id: str,
        persona_id: str,
        count: int = 1,
        *,
        tz_name: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> dict[str, Any]:
        if count <= 0:
            return self.get_state(user_id, persona_id, tz_name=tz_name, now=now)
        self._db.init_schema()
        now_loc = self._local_now(tz_name, now)
        with self._lock, closing(self._db.connect()) as conn, conn:
            state = self._read_state(conn, user_id, persona_id) or self._new_state(
                user_id, persona_id, now_loc
            )
            state = self._apply_time_drift(state, now_loc)
            if _is_night_rest_clock(now_loc.time()):
                if state["loneliness"] < 50.0:
                    state["loneliness"] = min(50.0, state["loneliness"] + 2.0)
                state["last_reason"] = "夜深了，刚才轻声叫了你一下，等你醒来再回应"
            else:
                eff_count = min(2, int(count))
                if state["loneliness"] < 75.0:
                    state["loneliness"] = min(75.0, state["loneliness"] + 6.0 * eff_count)
                if state["annoyance"] < 18.0:
                    state["annoyance"] = min(18.0, state["annoyance"] + 3.0 * eff_count)
                if state["mood_score"] > -10.0:
                    state["mood_score"] = max(-10.0, state["mood_score"] - 3.0 * eff_count)
                state["last_reason"] = "刚才主动搭话没收到回复，在安静等你"
            self._save_state(conn, state)
        return _with_labels(state)

    def reset_state(self, user_id: str, persona_id: Optional[str] = None) -> None:
        self._db.init_schema()
        with self._lock, closing(self._db.connect()) as conn, conn:
            if persona_id:
                conn.execute(
                    "DELETE FROM ai_emotion_state WHERE user_id = ? AND persona_id = ?",
                    (user_id, persona_id),
                )
            else:
                conn.execute("DELETE FROM ai_emotion_state WHERE user_id = ?", (user_id,))

    @staticmethod
    def format_emotion_context_block(state: dict[str, Any], now_local: datetime) -> str:
        energy = state.get("energy_label") or _energy_label(state.get("energy", _BASELINE["energy"]))
        emotion = state.get("emotion_label") or _emotion_label({**_BASELINE, **state})
        lines = [f"【Yui 的内心状态】现在是 {now_local:%H:%M}，我{energy}，情绪是「{emotion}」。"]
        if state.get("last_reason"):
            lines.append(f"最近影响我心情的事是{state['last_reason']}。")
        if energy == "很困想睡":
            if _circadian_energy_target(now_local) == 24.0:
                lines.append("夜已经很深了，我眼皮有点撑不住。")
            if emotion != "犯困迷糊":
                lines.append(_EMOTION_GUIDANCE["犯困迷糊"])
        if emotion == "有点想你":
            lines.append("有一阵子没和你说话了，我开始想你。")
        lines.append(_EMOTION_GUIDANCE[emotion])
        return "\n".join(lines)

    @staticmethod
    def format_user_empathy_block(user_mood: dict[str, Any]) -> str:
        if not user_mood:
            return ""
        guidance = _USER_EMPATHY_GUIDANCE.get(user_mood.get("mood"))
        return f"【此刻对方的情绪】{guidance}" if guidance else ""
