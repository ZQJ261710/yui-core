"""Deterministic 3D continuous emotion state machine with inertia, trust buffering, and sleep recovery."""

from __future__ import annotations

import re
import sqlite3
import threading
from contextlib import closing
from datetime import datetime, time, timedelta, timezone
from typing import Any, Callable, Optional

from kernel import time_utils
from kernel.config import KernelConfig
from kernel.storage.database import KernelDatabase

_DEFAULTS_3D = {
    "valence": 0.62,
    "energy": 0.78,
    "trust": 0.65,
    "annoyance": 0.0,
    "loneliness": 15.0,
    "cold_streak": 0,
    "conflict_active": 0,
}

_LATE_NIGHT_START = time(0, 30)
_LATE_NIGHT_END = time(5, 30)
_MORNING_END = time(8, 30)
_EVENING_START = time(22, 0)
_SLEEP_REST_START = time(23, 0)
_SLEEP_REST_END = time(9, 0)

_OFFENSE = re.compile(
    r"滚|闭嘴|闭上嘴|烦死|好烦|老阿姨|笨蛋|傻逼|蠢|别吵|不需要你|敷衍|"
    r"真无聊|不想理你|讨厌你|\bshut\s+up\b",
    re.IGNORECASE,
)
_HARD_OFFENSE = re.compile(
    r"滚|闭嘴|闭上嘴|烦死|好烦|老阿姨|笨蛋|傻逼|蠢|别吵|不需要你|"
    r"真无聊|不想理你|讨厌你|\bshut\s+up\b",
    re.IGNORECASE,
)
_APOLOGY = re.compile(
    r"对不起|抱歉|我错了|错了|别生气|别气|别难过|原谅我|是我不好|太敷衍|哄|补偿你"
)
_WARM = re.compile(
    r"喜欢你|爱你|想你|抱抱|摸摸头|辛苦了|谢谢|早安|早上好|晚安|睡醒|"
    r"真棒|可爱|好看|开心|好耶|陪陪我|难过|委屈|好累|太累|累死"
)
_PERFUNCTORY = re.compile(
    r"^(?:哦+|嗯+|呃+|行吧?|好吧|随便|知道了?|算了|呵+|切|无所谓|ok|k|\.+|。+)$",
    re.IGNORECASE,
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

_USER_EMPATHY_GUIDANCE = {
    "vulnerable": (
        "他此刻有些难过或委屈。完全放下俏皮话、简短回复的限制和讲求效率的语气。"
        "温柔、真诚地听他说，告诉他他的感受值得被认真对待；若有真实的共同记忆或关心细节，可以轻声提起。"
    ),
    "tired": "他此刻有些疲惫。轻声回应，别唠叨，也别急着给建议，让他知道可以歇一歇。",
    "missing": "他想被陪着。全心回应他的想念，用温暖、亲昵的语气接住他的话，别打岔。",
    "happy": "他正在为一件事开心。真心和他一起庆祝，说出他刚刚分享的具体好消息或努力。",
}


def _clamp01(val: float) -> float:
    return max(0.0, min(1.0, float(val)))


def _clamp100(val: float, lower: float = 0.0) -> float:
    return max(lower, min(100.0, float(val)))


def _circadian_energy_target(now_local: datetime) -> float:
    clock = now_local.time()
    if _LATE_NIGHT_START <= clock < _LATE_NIGHT_END:
        return 0.26
    if _LATE_NIGHT_END <= clock < _MORNING_END:
        return 0.62
    if _MORNING_END <= clock < _EVENING_START:
        return 0.82
    return 0.56


def _is_night_rest_clock(clock: time) -> bool:
    return clock >= _SLEEP_REST_START or clock < _SLEEP_REST_END


def _is_sleep_window_clock(clock: time) -> bool:
    return clock >= time(22, 0) or clock < time(10, 0)


def _is_waking_clock(clock: time) -> bool:
    return time(9, 0) <= clock < time(23, 0)


def _count_window_hours(
    start_local: datetime,
    end_local: datetime,
    predicate: Callable[[time], bool],
) -> float:
    start_utc = start_local.astimezone(timezone.utc)
    end_utc = end_local.astimezone(timezone.utc)
    remaining = min(72.0, max(0.0, (end_utc - start_utc).total_seconds() / 3600.0))
    if remaining <= 0.0:
        return 0.0
    tz = end_local.tzinfo or timezone.utc
    cursor_utc = start_utc
    hours = 0.0
    while remaining > 1e-9:
        step = min(0.5, remaining)
        mid_local = (cursor_utc + timedelta(hours=step * 0.5)).astimezone(tz)
        if predicate(mid_local.time()):
            hours += step
        cursor_utc += timedelta(hours=step)
        remaining -= step
    return hours


def _energy_label(energy_01: float) -> str:
    if energy_01 <= 0.24:
        return "很困想睡"
    if energy_01 <= 0.42:
        return "有点累"
    if energy_01 <= 0.72:
        return "状态不错"
    return "精力充沛"


def _emotion_label(state: dict[str, Any]) -> str:
    valence = float(state.get("valence", _DEFAULTS_3D["valence"]))
    energy = float(state.get("energy", _DEFAULTS_3D["energy"]))
    annoyance = float(state.get("annoyance", 0.0))
    conflict = bool(state.get("conflict_active", 0))
    if conflict and (annoyance >= 48.0 or valence <= 0.24):
        return "生气"
    if (conflict and valence <= 0.54) or annoyance >= 22.0:
        return "微愠"
    if energy <= 0.24:
        return "安眠"
    if valence <= 0.36:
        return "低落"
    if energy <= 0.42:
        return "微困"
    if valence >= 0.68 and energy >= 0.55:
        return "轻快"
    return "平和"


def _build_behavioral_profile(
    state: dict[str, Any],
    now_local: datetime,
    *,
    turn_rules: Optional[list[str]] = None,
) -> str:
    """Translate continuous 3D dimensions into 1-2 qualitative sentences without raw floats."""
    valence = float(state.get("valence", _DEFAULTS_3D["valence"]))
    energy = float(state.get("energy", _DEFAULTS_3D["energy"]))
    trust = float(state.get("trust", _DEFAULTS_3D["trust"]))
    cold_streak = int(state.get("cold_streak", 0))
    conflict = bool(state.get("conflict_active", 0))
    last_rule = str(state.get("last_rule") or "")
    rules_set = set(turn_rules or ())
    if last_rule:
        rules_set.add(last_rule)
    label = _emotion_label(state)

    if label == "生气":
        core = "语气明显冷淡带刺、心里还有没消的委屈与防备，需要对方真正认真哄一哄才肯慢慢松口。"
    elif label == "微愠":
        core = "心里还留着一点别扭与傲娇感，表面或许克制，但并不打算一秒翻篇，等对方主动给台阶。"
    elif label == "低落":
        if "apology_gradual_repair" in rules_set:
            core = "对方刚服了软，心里那口气松了一点，但连续被敷衍攒下的委屈还没完全散开，语气偏轻偏慢、还在观察对方的诚意。"
        elif "sleep_with_unresolved_conflict" in rules_set or "sleep_with_unresolved_friction" in rules_set:
            core = "休息后精神缓过来一些，但昨晚没解开的心结还在，说话比平时安静、克制，带着淡淡的保留。"
        else:
            core = "心情明显有点沉，像是攒了失落没地方放，说话轻而克制，不会硬挤出热烈迎合。"
    elif label == "安眠":
        core = "已经很困、几乎撑不住眼皮，语速软软慢慢的，适合带着朦胧困意轻声嘱咐早点休息。"
    elif label == "微困":
        core = "精神偏懒散安静、带一点犯困的粘软感，回复不必急促，顺手多给一点温柔照料。"
    elif label == "轻快":
        if "sleep_recovery" in rules_set:
            core = "刚好好睡了一觉，脑子清醒又舒展，心情温暖亮堂，接话时带着自然轻快的朝气。"
        else:
            core = "此刻整个人舒展又明亮，回应自然亲近，可以多带一点轻松的笑意和俏皮劲。"
    else:  # 平和
        if "sleep_recovery" in rules_set:
            core = "刚好好歇过一觉，作息精力已经恢复得饱满安稳，心态松弛平和，顺着眼下的早安或新话题自然往下聊即可。"
        elif "high_trust_absence_buffer" in rules_set:
            core = "虽然对方白天空窗了一阵，但彼此底气稳固，不急不躁，心态笃定而柔和地接住对方回归。"
        elif energy >= 0.72:
            core = "精神清亮饱满、内心平稳舒展，顺着对方当下在做的事温和自然地接话。"
        else:
            core = "心情平稳从容，没有额外的委屈或防备，不急不躁地陪在旁边。"

    if label not in ("生气", "微愠", "低落"):
        if trust >= 0.75:
            stance = "彼此安全感很深，哪怕隔了一段忙碌空档也不用反复试探，保持亲昵自在的松弛感。"
        elif cold_streak >= 2:
            stance = "刚才几句有点简短敷衍，心里悄悄记了一笔观察，语气会稍微收一分。"
        elif trust <= 0.42:
            stance = "眼下心里还保留着一点试探和距离感，会先看清对方态度再慢慢敞开。"
        else:
            stance = ""
    else:
        if trust >= 0.72 and label == "微愠":
            stance = "不过心里还是信着对方，只要感受到耐心和在乎，情绪还是愿意慢慢回温的。"
        elif trust <= 0.42:
            stance = "此刻不太确定对方是不是真的在意，在看到明确耐心前会护着自己的边界。"
        else:
            stance = ""

    if not stance and 0 <= now_local.hour < 5 and energy <= 0.45:
        stance = "夜已经很深了，说话顺手透着一点催人早睡的惦记。"

    return f"【情绪与状态侧写】{core}{stance}"


def _sync_state_fields(state: dict[str, Any]) -> dict[str, Any]:
    """Clamp 3D dimensions and compute deterministic legacy mirrors + labels."""
    valence = _clamp01(state.get("valence", _DEFAULTS_3D["valence"]))
    energy = _clamp01(state.get("energy", _DEFAULTS_3D["energy"]))
    trust = _clamp01(state.get("trust", _DEFAULTS_3D["trust"]))
    annoyance = _clamp100(state.get("annoyance", 0.0))
    loneliness = _clamp100(state.get("loneliness", 15.0))
    cold_streak = max(0, int(state.get("cold_streak", 0)))
    conflict_active = 1 if int(state.get("conflict_active", 0)) else 0

    synced = {
        **state,
        "valence": round(valence, 4),
        "energy": round(energy, 4),
        "energy_norm": round(energy, 4),
        "trust": round(trust, 4),
        "annoyance": round(annoyance, 2),
        "loneliness": round(loneliness, 2),
        "mood_score": round((valence - 0.5) * 200.0, 2),
        "affection": round(trust * 100.0, 2),
        "cold_streak": cold_streak,
        "conflict_active": conflict_active,
        "last_rule": str(state.get("last_rule") or "init"),
        "last_reason": str(state.get("last_reason") or ""),
    }
    return synced


def _enriched_view(
    state: dict[str, Any],
    now_local: datetime,
    *,
    turn_rules: Optional[list[str]] = None,
) -> dict[str, Any]:
    synced = _sync_state_fields(state)
    label = _emotion_label(synced)
    profile_text = _build_behavioral_profile(synced, now_local, turn_rules=turn_rules)
    return {
        **synced,
        "energy_label": _energy_label(synced["energy"]),
        "emotion_label": label,
        "profile_text": profile_text,
    }


def _compact_debug_point(state: dict[str, Any]) -> dict[str, Any]:
    synced = _sync_state_fields(state)
    return {
        "valence": round(float(synced["valence"]), 3),
        "energy": round(float(synced["energy"]), 3),
        "trust": round(float(synced["trust"]), 3),
        "label": _emotion_label(synced),
    }


class EmotionService:
    """User- and persona-isolated continuous 3D emotion state machine."""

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
        return _sync_state_fields(
            {
                "user_id": user_id,
                "persona_id": persona_id,
                **_DEFAULTS_3D,
                "last_rule": "init",
                "last_reason": "",
                "updated_at": now_local.astimezone(timezone.utc).isoformat(),
            }
        )

    @staticmethod
    def _read_state(
        conn: sqlite3.Connection, user_id: str, persona_id: str
    ) -> Optional[dict[str, Any]]:
        row = conn.execute(
            "SELECT * FROM ai_emotion_state WHERE user_id = ? AND persona_id = ?",
            (user_id, persona_id),
        ).fetchone()
        if row is None:
            return None
        raw = dict(row)
        valence = raw.get("valence")
        if valence is None:
            valence = 0.5 + float(raw.get("mood_score", 24.0)) / 200.0
        energy_01 = raw.get("energy_norm")
        if energy_01 is None:
            raw_e = float(raw.get("energy", 78.0))
            energy_01 = raw_e / 100.0 if raw_e > 1.0 else raw_e
        trust = raw.get("trust")
        if trust is None:
            trust = float(raw.get("affection", 65.0)) / 100.0
        return _sync_state_fields(
            {
                "user_id": raw["user_id"],
                "persona_id": raw["persona_id"],
                "valence": float(valence),
                "energy": float(energy_01),
                "trust": float(trust),
                "annoyance": float(raw.get("annoyance") or 0.0),
                "loneliness": float(raw.get("loneliness") or 0.0),
                "cold_streak": int(raw.get("cold_streak") or 0),
                "conflict_active": int(raw.get("conflict_active") or 0),
                "last_rule": str(raw.get("last_rule") or "init"),
                "last_reason": str(raw.get("last_reason") or ""),
                "updated_at": str(raw.get("updated_at") or ""),
            }
        )

    @staticmethod
    def _save_state(conn: sqlite3.Connection, state: dict[str, Any]) -> None:
        synced = _sync_state_fields(state)
        payload = {
            **synced,
            "energy": round(synced["energy"] * 100.0, 2),
        }
        conn.execute(
            """
            INSERT INTO ai_emotion_state (
                user_id, persona_id, energy, mood_score, annoyance, loneliness, affection,
                valence, energy_norm, trust, cold_streak, conflict_active, last_rule,
                last_reason, updated_at
            )
            VALUES (
                :user_id, :persona_id, :energy, :mood_score, :annoyance, :loneliness, :affection,
                :valence, :energy_norm, :trust, :cold_streak, :conflict_active, :last_rule,
                :last_reason, :updated_at
            )
            ON CONFLICT(user_id, persona_id) DO UPDATE SET
                energy = excluded.energy,
                mood_score = excluded.mood_score,
                annoyance = excluded.annoyance,
                loneliness = excluded.loneliness,
                affection = excluded.affection,
                valence = excluded.valence,
                energy_norm = excluded.energy_norm,
                trust = excluded.trust,
                cold_streak = excluded.cold_streak,
                conflict_active = excluded.conflict_active,
                last_rule = excluded.last_rule,
                last_reason = excluded.last_reason,
                updated_at = excluded.updated_at
            """,
            payload,
        )

    @staticmethod
    def _elapsed_hours(state: dict[str, Any], now_local: datetime) -> float:
        updated_at = time_utils.parse_iso_utc(str(state["updated_at"]))
        return (now_local.astimezone(timezone.utc) - updated_at).total_seconds() / 3600.0

    @classmethod
    def _apply_time_drift(
        cls,
        state: dict[str, Any],
        now_local: datetime,
        *,
        desktop_offline_hours: Optional[float] = None,
    ) -> tuple[dict[str, Any], list[str]]:
        state = _sync_state_fields(state)
        elapsed = cls._elapsed_hours(state, now_local)
        if desktop_offline_hours is not None and desktop_offline_hours > elapsed:
            effective_gap = float(desktop_offline_hours)
        else:
            effective_gap = elapsed
        if elapsed <= 0.0 and (desktop_offline_hours is None or desktop_offline_hours <= 0.0):
            return state, []

        updated_utc = time_utils.parse_iso_utc(str(state["updated_at"]))
        tz = now_local.tzinfo or timezone.utc
        start_local = updated_utc.astimezone(tz)
        sleep_hours = _count_window_hours(start_local, now_local, _is_sleep_window_clock)
        waking_hours = _count_window_hours(start_local, now_local, _is_waking_clock)
        rest_hours = max(0.0, min(elapsed, 72.0) - waking_hours)

        rules: list[str] = []
        gap_for_sleep = max(elapsed, effective_gap)
        sleep_detected = 4.0 <= gap_for_sleep <= 16.0 and (
            start_local.hour >= 21 or start_local.hour < 7 or sleep_hours >= 3.5
        )

        if sleep_detected:
            sleep_q = min(1.0, max(0.2, (gap_for_sleep - 3.0) / 5.0))
            if state["conflict_active"] == 0 and state["cold_streak"] < 2:
                e_target = max(_circadian_energy_target(now_local), 0.78 + 0.10 * sleep_q)
                state["energy"] = e_target + (state["energy"] - e_target) * (0.12**sleep_q)
                anchor = 0.60 + 0.06 * (state["trust"] - 0.5)
                state["valence"] = anchor + (state["valence"] - anchor) * (0.45**sleep_q)
                state["annoyance"] = max(0.0, state["annoyance"] - 20.0 * gap_for_sleep)
                state["loneliness"] = max(
                    8.0, min(30.0, state["loneliness"] * 0.55 + gap_for_sleep * 0.4)
                )
                state["cold_streak"] = max(0, state["cold_streak"] - 1)
                state["last_rule"] = "sleep_recovery"
                state["last_reason"] = "安稳休息了一觉，精神缓过来了"
                rules.append("sleep_recovery")
            else:
                # Physical energy recovers, while hurt / coldness carries inertial memory.
                e_target = min(0.84, max(_circadian_energy_target(now_local), 0.74))
                state["energy"] = e_target + (state["energy"] - e_target) * (0.25**sleep_q)
                cooled_annoyance = max(0.0, state["annoyance"] - 1.5 * gap_for_sleep)
                if state["conflict_active"] and state["annoyance"] >= 12.0 and gap_for_sleep < 12.0:
                    cooled_annoyance = max(12.0, cooled_annoyance)
                state["annoyance"] = cooled_annoyance
                if state["annoyance"] < 14.0 and gap_for_sleep >= 12.0:
                    state["conflict_active"] = 0
                if state["valence"] <= 0.42:
                    state["valence"] = min(0.42, state["valence"] + 0.02 * sleep_q)
                else:
                    state["valence"] = max(0.42, state["valence"] - 0.01 * sleep_q)
                rule_name = (
                    "sleep_with_unresolved_conflict"
                    if state["conflict_active"]
                    else "sleep_with_unresolved_friction"
                )
                state["last_rule"] = rule_name
                rules.append(rule_name)
        elif elapsed > 2.0 / 60.0:
            e_target = _circadian_energy_target(now_local)
            state["energy"] = e_target + (state["energy"] - e_target) * (0.45**elapsed)
            state["annoyance"] = max(0.0, state["annoyance"] - 12.0 * elapsed)
            if state["annoyance"] < 10.0 and elapsed >= 24.0:
                state["conflict_active"] = 0

            weighted_waking = waking_hours + 0.10 * rest_hours
            cushion = 1.0 - 0.65 * _clamp01((state["trust"] - 0.40) / 0.60)
            busy_limit = 10.0 if state["trust"] >= 0.60 else 6.0

            if weighted_waking <= busy_limit:
                anchor = 0.58 + 0.05 * (state["trust"] - 0.5)
                if state["conflict_active"] == 0 and state["cold_streak"] < 2:
                    state["valence"] = anchor + (state["valence"] - anchor) * (0.92**weighted_waking)
                elif state["valence"] < 0.40:
                    state["valence"] = min(0.42, state["valence"] + 0.008 * weighted_waking)
                if state["loneliness"] < 55.0:
                    state["loneliness"] = min(
                        55.0, state["loneliness"] + 2.5 * cushion * weighted_waking
                    )
                if weighted_waking >= 3.0 and state["trust"] >= 0.60:
                    rules.append("high_trust_absence_buffer")
                    state["last_rule"] = "high_trust_absence_buffer"
                else:
                    rules.append("circadian_inertia")
            else:
                excess = weighted_waking - busy_limit
                state["valence"] = max(0.30, state["valence"] - 0.015 * cushion * excess)
                state["trust"] = max(0.20, state["trust"] - 0.004 * cushion * excess)
                state["loneliness"] = min(85.0, state["loneliness"] + 3.8 * cushion * excess)
                state["last_rule"] = "prolonged_absence_decay"
                rules.append("prolonged_absence_decay")

        state["updated_at"] = now_local.astimezone(timezone.utc).isoformat()
        return _sync_state_fields(state), rules

    @classmethod
    def _apply_user_signal(
        cls,
        state: dict[str, Any],
        user_text: str,
        now_local: datetime,
    ) -> tuple[dict[str, Any], list[str]]:
        state = _sync_state_fields(state)
        clean = (user_text or "").strip()
        if not clean:
            return state, []

        has_apology = bool(_APOLOGY.search(clean))
        hard_offenses = {m.casefold() for m in _HARD_OFFENSE.findall(clean)}
        offenses = hard_offenses if has_apology else {m.casefold() for m in _OFFENSE.findall(clean)}
        has_warm = bool(_WARM.search(clean))
        is_perfunctory = (
            not offenses
            and not has_apology
            and not has_warm
            and len(clean) <= 6
            and bool(_PERFUNCTORY.fullmatch(clean))
        )

        neg_damp = 1.0 - 0.55 * _clamp01((state["trust"] - 0.35) / 0.65)
        pos_inertia = 0.65 if (state["valence"] < 0.38 or state["conflict_active"]) else 1.0
        late_night = _LATE_NIGHT_START <= now_local.time() < time(5, 0)
        rules: list[str] = []

        if offenses:
            state["conflict_active"] = 1
            state["cold_streak"] += 1
            extra = 2.0 * (len(offenses) - 1)
            state["annoyance"] += (28.0 + extra) * neg_damp
            state["valence"] -= 0.22 * neg_damp
            state["trust"] -= 0.06 * (0.7 + 0.3 * neg_damp)
            state["last_reason"] = "刚才的话有点带刺，我心里不太舒服"
            rule = "conflict_triggered_damped" if state["trust"] >= 0.70 else "conflict_triggered"
            state["last_rule"] = rule
            rules.append(rule)
        elif is_perfunctory:
            state["cold_streak"] += 1
            if state["cold_streak"] == 1 and state["trust"] >= 0.65:
                state["valence"] -= 0.02 * neg_damp
                state["trust"] -= 0.004
                state["loneliness"] = min(85.0, state["loneliness"] + 3.0)
                state["last_reason"] = "回得有点简短，不过你大概正忙"
                state["last_rule"] = "perfunctory_buffered_by_trust"
                rules.append("perfunctory_buffered_by_trust")
            else:
                streak_mult = min(3.0, 0.65 * state["cold_streak"])
                state["valence"] -= 0.065 * streak_mult * neg_damp
                state["trust"] -= 0.028 * min(2.5, 0.55 * state["cold_streak"])
                state["loneliness"] = min(90.0, state["loneliness"] + 6.0 * min(3, state["cold_streak"]))
                state["last_reason"] = "连着几句都被简短敷衍，心里悄悄沉了一点"
                state["last_rule"] = "cold_streak_erosion"
                rules.append("cold_streak_erosion")
        elif has_apology:
            was_hurt = bool(
                state["conflict_active"] or state["valence"] <= 0.42 or state["cold_streak"] >= 3
            )
            state["cold_streak"] = 0
            state["annoyance"] = max(0.0, state["annoyance"] - 32.0)
            if state["annoyance"] < 18.0:
                state["conflict_active"] = 0
            lift = (0.16 if was_hurt else 0.10) * (0.85 if state["valence"] < 0.30 else 1.0)
            state["valence"] += lift
            state["trust"] += 0.07 if was_hurt else 0.03
            state["loneliness"] = max(0.0, state["loneliness"] - 25.0)
            if was_hurt:
                state["last_reason"] = "看到你认真道歉、把话说软了，心里那口气缓过来一点"
                state["last_rule"] = "apology_gradual_repair"
                rules.append("apology_gradual_repair")
            else:
                state["last_reason"] = "收到你的关心与温柔，心里暖了不少"
                state["last_rule"] = "warm_soothing"
                rules.append("warm_soothing")
        elif has_warm:
            state["cold_streak"] = max(0, state["cold_streak"] - 2)
            if state["annoyance"] <= 20.0:
                state["conflict_active"] = 0
            state["valence"] += 0.08 * pos_inertia
            state["trust"] += 0.025 * pos_inertia
            state["loneliness"] = max(0.0, state["loneliness"] - 30.0)
            state["energy"] -= 0.03 if late_night else 0.008
            state["last_reason"] = "和你温柔地聊了几句，心情亮堂起来"
            state["last_rule"] = "warm_interaction_lift"
            rules.append("warm_interaction_lift")
        else:
            state["cold_streak"] = 0
            state["loneliness"] = max(0.0, state["loneliness"] - 22.0)
            state["energy"] -= 0.035 if late_night else 0.01
            state["valence"] += 0.025 * pos_inertia
            state["trust"] += (0.015 if len(clean) >= 28 else 0.008) * pos_inertia
            detected = cls.detect_user_mood(clean)
            mood = detected["mood"]
            if mood == "vulnerable":
                state["last_reason"] = "你向我敞开心扉倾诉心里话，我想好好接住你"
            elif mood == "tired":
                state["last_reason"] = "感觉你有点累了，想多陪在你身边"
            elif mood == "happy":
                state["valence"] += 0.04 * pos_inertia
                state["last_reason"] = "看到你这么开心，我也跟着亮起来了"
            else:
                state["last_reason"] = "和你聊了几句，我没那么孤单了"
            state["last_rule"] = "steady_conversation"
            rules.append("steady_conversation")

        state["updated_at"] = now_local.astimezone(timezone.utc).isoformat()
        return _sync_state_fields(state), rules

    @classmethod
    def simulate_transition(
        cls,
        state: dict[str, Any],
        *,
        now_local: datetime,
        user_text: Optional[str] = None,
        desktop_offline_hours: Optional[float] = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Pure in-memory state transition without DB I/O (used by benchmarks and unit tests)."""
        before_view = _enriched_view(state, now_local)
        before_pt = _compact_debug_point(before_view)
        cur, drift_rules = cls._apply_time_drift(
            before_view, now_local, desktop_offline_hours=desktop_offline_hours
        )
        sig_rules: list[str] = []
        if user_text is not None and user_text.strip():
            cur, sig_rules = cls._apply_user_signal(cur, user_text, now_local)
        rules = [*drift_rules, *sig_rules] or ["steady_baseline"]
        after_view = _enriched_view(cur, now_local, turn_rules=rules)
        debug = {
            "before": before_pt,
            "after": _compact_debug_point(after_view),
            "rules_triggered": rules,
            "profile_text": after_view["profile_text"],
        }
        return after_view, debug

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
                state, _ = self._apply_time_drift(state, now_loc)
                self._save_state(conn, state)
        return _enriched_view(state, now_loc)

    @staticmethod
    def detect_user_mood(user_text: str) -> dict[str, Any]:
        text = (user_text or "").strip()
        for mood, label, needs_care, pattern in _USER_MOOD_PATTERNS:
            cues = pattern.findall(text)
            if cues:
                return {"mood": mood, "label": label, "needs_care": needs_care, "cues": cues}
        return {"mood": "neutral", "label": "平静", "needs_care": False, "cues": []}

    def process_turn(
        self,
        user_id: str,
        persona_id: str,
        user_text: str,
        *,
        tz_name: Optional[str] = None,
        now: Optional[datetime] = None,
        desktop_offline_hours: Optional[float] = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Atomically evaluate time drift + message signal and return (state, emotion_debug)."""
        self._db.init_schema()
        now_loc = self._local_now(tz_name, now)
        with self._lock, closing(self._db.connect()) as conn, conn:
            raw_state = self._read_state(conn, user_id, persona_id) or self._new_state(
                user_id, persona_id, now_loc
            )
            after_view, debug = self.simulate_transition(
                raw_state,
                now_local=now_loc,
                user_text=user_text,
                desktop_offline_hours=desktop_offline_hours,
            )
            self._save_state(conn, after_view)
        return after_view, debug

    def on_user_message(
        self,
        user_id: str,
        persona_id: str,
        user_text: str,
        *,
        tz_name: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> dict[str, Any]:
        state, _ = self.process_turn(
            user_id, persona_id, user_text, tz_name=tz_name, now=now
        )
        return state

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
            state, _ = self._apply_time_drift(state, now_loc)
            if _is_night_rest_clock(now_loc.time()):
                if state["loneliness"] < 50.0:
                    state["loneliness"] = min(50.0, state["loneliness"] + 2.0)
                state["last_rule"] = "proactive_unanswered_night_safe"
                state["last_reason"] = "夜深了，刚才轻声叫了你一下，等你醒来再回应"
            else:
                eff_count = min(2, int(count))
                if state["loneliness"] < 75.0:
                    state["loneliness"] = min(75.0, state["loneliness"] + 6.0 * eff_count)
                if state["annoyance"] < 18.0:
                    state["annoyance"] = min(18.0, state["annoyance"] + 3.0 * eff_count)
                if state["valence"] > 0.46:
                    state["valence"] = max(0.46, state["valence"] - 0.015 * eff_count)
                state["last_rule"] = "proactive_unanswered_damped"
                state["last_reason"] = "刚才主动搭话没收到回复，在安静等你"
            state["updated_at"] = now_loc.astimezone(timezone.utc).isoformat()
            self._save_state(conn, state)
        return _enriched_view(state, now_loc)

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
        """Render qualitative 1-2 sentence behavioral profile (no raw numeric values)."""
        return _build_behavioral_profile(state, now_local)

    @staticmethod
    def format_user_empathy_block(user_mood: dict[str, Any]) -> str:
        if not user_mood:
            return ""
        guidance = _USER_EMPATHY_GUIDANCE.get(user_mood.get("mood"))
        return f"【此刻对方的情绪】{guidance}" if guidance else ""
