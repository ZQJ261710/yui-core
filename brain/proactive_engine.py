import threading
import time
import uuid
from copy import deepcopy
from datetime import datetime
from datetime import time as clock_time
from pathlib import Path
from typing import Any

from brain import activity_digest, bond_engine, chat_store, db, emotion_engine, llm, pc_tools
from brain import screen_watcher, time_utils, webui_store
from brain.cyber import context_assembler, inner_mind
from brain.process_manager import process_manager


class ProactiveEngine:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._started_at = time.monotonic()
        self._current: dict[str, Any] | None = None
        self._prev_focused: dict[str, Any] | None = None
        self._pending_shift: dict[str, Any] | None = None
        self._pending_return_away_sec = 0
        self._return_generation = 0
        self._last_user_chat_at: float | None = None
        self._last_proactive_at: float | None = None
        self._deep_focus_notified_at: float | None = None
        self._last_scene_interest_scene: str = ""
        self._consecutive_unanswered = 0
        self._last_topic_tag = ""
        self._active: tuple[object, float] | None = None
        self._last_result: dict[str, Any] = {}

    def on_heartbeat(self, process_name: str, window_title: str) -> None:
        scene = screen_watcher.classify_scene(process_name, window_title)
        with self._lock:
            previous = self._current
            if previous and (process_name, window_title, scene) == (
                previous["process_name"], previous["window_title"], previous["scene"],
            ):
                return

            now = time.monotonic()
            scene_started_at = now
            if previous and previous["scene"] == scene:
                scene_started_at = previous["scene_started_at"]
            elif previous:
                self._last_scene_interest_scene = ""
                self._pending_shift = None
                scene_duration = now - previous["scene_started_at"]
                if scene_duration >= webui_store.get_proactive_config()["dwell_sec"]:
                    self._prev_focused = {
                        "process_name": previous["process_name"],
                        "window_title": previous["window_title"],
                        "scene": previous["scene"],
                        "duration_sec": scene_duration,
                        "ended_at": now,
                    }
                if scene_duration >= 480 and previous["scene"] in ("coding", "gaming", "general"):
                    self._pending_shift = {
                        "from_scene": previous["scene"],
                        "from_title": previous["window_title"],
                        "from_duration_sec": scene_duration,
                        "to_scene": scene,
                        "to_title": window_title,
                        "at": now,
                    }
            self._current = {
                "process_name": process_name,
                "window_title": window_title,
                "scene": scene,
                "started_at": now,
                "scene_started_at": scene_started_at,
            }

    def on_user_returned(self, away_seconds: int = 0) -> None:
        if away_seconds >= 300:
            with self._lock:
                self._pending_return_away_sec = away_seconds
                self._return_generation += 1

    def on_user_message(self) -> None:
        with self._lock:
            self._consecutive_unanswered = 0
            self._last_user_chat_at = time.monotonic()
            self._pending_return_away_sec = 0
            self._last_scene_interest_scene = ""

    @staticmethod
    def _watchdog_seconds() -> float:
        return max(60.0, llm._get_llm_timeout() + 15.0)

    def _expire_locked(self, now: float, watchdog_sec: float) -> None:
        if self._active and now - self._active[1] > watchdog_sec:
            self._active = None

    def _cooldown_remaining_locked(self, now: float, cooldown: float) -> float:
        if self._last_proactive_at is None:
            return 0.0
        return max(0.0, cooldown - (now - self._last_proactive_at))

    def _interruption_locked(
        self, call_id: object, watchdog_sec: float, force: bool, last_chat: float | None,
    ) -> str:
        self._expire_locked(time.monotonic(), watchdog_sec)
        if not self._active or self._active[0] is not call_id:
            return "watchdog"
        if not force and self._last_user_chat_at != last_chat:
            return "recent_chat"
        return ""

    @staticmethod
    def _screen_watch_spoke_recently() -> bool:
        status = screen_watcher.screen_watcher.get_status()
        if status["global_cooldown_remaining_sec"] > 0:
            return True
        timestamp = time_utils.parse_local_str(status["last_observation"].get("timestamp"))
        return timestamp is not None and 0 <= (time_utils.now_local() - timestamp).total_seconds() < 120

    def _select_trigger_locked(
        self, cfg: dict[str, Any], scene: str, window_dwell: float,
        scene_dwell: float, scene_started_at: float | None, quiet_sec: float, now: float,
        now_loc: datetime, emotion: dict[str, Any], persona_id: str,
    ) -> tuple[str, dict[str, Any] | None, dict[str, Any] | None]:
        triggers = cfg["triggers"]
        min_dwell = cfg["dwell_sec"]
        cooldown = cfg["min_cooldown_sec"]
        if triggers["returned_pc"] and self._pending_return_away_sec >= 300:
            return "returned_pc", None, None
        # A long scene can span multiple windows, including different code projects.
        if window_dwell < min_dwell:
            return "", None, None
        if (
            triggers["activity_shift"]
            and self._pending_shift
            and now - self._pending_shift["at"] <= 180
        ):
            return "activity_shift", None, None
        if (
            triggers["deep_focus"]
            and scene_dwell >= 1800
            and scene in ("coding", "gaming")
            and self._deep_focus_notified_at != scene_started_at
        ):
            return "deep_focus", None, None
        if (
            triggers["scene_interest"]
            and scene != self._last_scene_interest_scene
            and (
                (scene in ("gaming", "video") and scene_dwell >= min_dwell)
                or (scene == "browsing" and scene_dwell >= max(min_dwell, 90))
            )
        ):
            return "scene_interest", None, None
        if scene_dwell >= min_dwell:
            if triggers.get("daily_ritual", False) and quiet_sec >= max(cooldown, 300):
                ritual_slot = bond_engine.check_daily_ritual_slot(persona_id, now=now_loc)
                if ritual_slot is not None:
                    return "daily_ritual", ritual_slot, None
            if triggers.get("memory_followup", False) and quiet_sec >= max(cooldown, 600):
                mem_cfg = webui_store.get_memory_config()
                if mem_cfg["enabled"]:
                    care_candidate = bond_engine.pick_care_followup_candidate(
                        persona_id, share_across_personas=mem_cfg["share_across_personas"], now=now_loc,
                    )
                    if care_candidate is not None:
                        return "memory_followup", None, care_candidate
            if triggers.get("cyber_discovery", True) and quiet_sec >= max(cooldown, 300):
                if inner_mind.list_discoveries(persona_id, only_unshared=True, limit=1):
                    return "cyber_discovery", None, None
        if triggers.get("idle_impulse", True) and scene_dwell >= min_dwell:
            if (
                clock_time(0, 30) <= now_loc.time() < clock_time(5)
                and emotion["energy"] <= 42
                and quiet_sec >= cooldown
            ):
                return "late_night_care", None, None
            idle_threshold = 420 if emotion["loneliness"] >= 55 else max(cooldown, 600)
            if quiet_sec >= idle_threshold:
                return "idle_impulse", None, None
        return "", None, None

    @staticmethod
    def _remove_image(path: Path) -> None:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass

    def _capture_image(self, sw_cfg: dict[str, Any]) -> Path | None:
        focus = screen_watcher.get_foreground_window()
        if not all(focus) or screen_watcher.is_self_immune(*focus, sw_cfg):
            return None
        path = pc_tools.SCREENSHOT_DIR / f"proactive_{uuid.uuid4().hex}.png"
        try:
            pc_tools._capture_screen_png(path, max_width=1024)
            if focus == screen_watcher.get_foreground_window() and path.is_file():
                return path
        except Exception as exc:
            process_manager.add_log("brain", f"[PROACTIVE WARN] Screenshot: {type(exc).__name__}")
        self._remove_image(path)
        return None

    def evaluate_and_chime(self, force: bool = False, trigger_override: str = "") -> dict[str, Any]:
        cfg = webui_store.get_proactive_config()
        sw_cfg = webui_store.get_screen_watch_config()
        ag_cfg = webui_store.get_agent_config()
        if not force:
            if not cfg["enabled"]:
                return {"ok": False, "reason": "disabled"}
            if sw_cfg["sleep_mode"]:
                return {"ok": False, "reason": "sleep_mode"}
            if not llm.has_api_key():
                return {"ok": False, "reason": "no_api_key"}

        screen_cooldown = not force and self._screen_watch_spoke_recently()
        watchdog_sec = self._watchdog_seconds()
        with self._lock:
            now = time.monotonic()
            last_chat = self._last_user_chat_at
            if not force:
                if last_chat is not None and now - last_chat < cfg["min_silence_after_chat_sec"]:
                    return {"ok": False, "reason": "recent_chat"}
                elapsed_since_last = (
                    now - self._last_proactive_at if self._last_proactive_at is not None else 0
                )
                if self._consecutive_unanswered >= cfg["max_unanswered"]:
                    if elapsed_since_last <= max(cfg["min_cooldown_sec"] * 2, 1800):
                        return {"ok": False, "reason": "unanswered_backoff"}
                    self._consecutive_unanswered = max(0, cfg["max_unanswered"] - 1)
                if screen_cooldown or self._cooldown_remaining_locked(now, cfg["min_cooldown_sec"]):
                    return {"ok": False, "reason": "cooldown"}

            self._expire_locked(now, watchdog_sec)
            if self._active:
                return {"ok": False, "reason": "in_flight"}

            current = self._current
            if current:
                proc, title, scene = current["process_name"], current["window_title"], current["scene"]
                window_dwell = now - current["started_at"]
                scene_started_at = current["scene_started_at"]
                scene_dwell = now - scene_started_at
            else:
                proc, title, scene = "", "", "general"
                window_dwell = scene_dwell = 0.0
                scene_started_at = None
            quiet_sec = now - (last_chat if last_chat is not None else self._started_at)
            immune = bool(proc or title) and screen_watcher.is_self_immune(proc, title, sw_cfg)
            if immune and not force:
                return {"ok": False, "reason": "self_immune"}

            now_loc = time_utils.now_local()
            try:
                active_persona = webui_store.get_active_persona()
                persona_id = active_persona["id"]
                emotion_state = emotion_engine.get_emotion_state(persona_id, now=now_loc)
                trigger, ritual_slot, care_candidate = trigger_override, None, None
                if not trigger:
                    trigger, ritual_slot, care_candidate = self._select_trigger_locked(
                        cfg, scene, window_dwell, scene_dwell, scene_started_at, quiet_sec, now,
                        now_loc, emotion_state, persona_id,
                    )
            except Exception as exc:
                process_manager.add_log("brain", f"[PROACTIVE WARN] Trigger selection: {type(exc).__name__}")
                return {"ok": False, "reason": "error"}

            if not trigger and not force:
                return {"ok": False, "reason": "dwell"}
            trigger = trigger or "manual"
            shift = self._pending_shift if trigger == "activity_shift" else None
            away_seconds = self._pending_return_away_sec if trigger == "returned_pc" else 0
            return_generation = self._return_generation
            last_topic_tag = self._last_topic_tag
            call_id = object()
            self._active = (call_id, now)

        image_path = None
        saved = False
        try:
            if force and current is None:
                proc, title = screen_watcher.get_foreground_window()
                scene = screen_watcher.classify_scene(proc, title)
                immune = bool(proc or title) and screen_watcher.is_self_immune(proc, title, sw_cfg)

            history = chat_store.get_recent_messages(limit=16)
            state = db.get_user_state()
            latest_mem = db.get_latest_short_term_memory(minutes=120)
            recent_logs = db.get_recent_activities(minutes=45)
            activity_summary = latest_mem["content"] if latest_mem else ""
            recent_activity = activity_digest.format_activity_digest(recent_logs)
            if not (activity_summary or recent_activity):
                recent_activity = llm._format_logs_natural(recent_logs, limit=4)
            ctx = context_assembler.assemble_proactive_context(
                active_persona, title, recent_activity, activity_summary, history, state, emotion_state,
                active_window={"process_name": proc, "window_title": title, "scene": scene},
                now=now_loc,
            )

            activity_details = [activity_summary, recent_activity]
            if shift:
                activity_details.append(
                    f"刚从 {shift['from_scene']}（{shift['from_title']}，停留 "
                    f"{shift['from_duration_sec'] / 60:.0f} 分钟）切换到 "
                    f"{shift['to_scene']}（{shift['to_title']}）。"
                )
            if away_seconds:
                activity_details.append(f"刚回到电脑前，离开了约 {away_seconds / 60:.0f} 分钟。")
            if last_topic_tag:
                activity_details.append(f"上次主动聊天的话题：{last_topic_tag}。")
            if trigger == "daily_ritual" and ritual_slot is not None:
                slot = ritual_slot["slot"]
                if slot == "milestone":
                    activity_details.append(f"纪念日时段：{ritual_slot['milestone']['title']}。")
                elif slot == "morning":
                    activity_details.append("早安时段：适合道一声早安。")
                elif slot == "evening":
                    activity_details.append("晚安时段：适合道一声晚安。")
            if trigger == "memory_followup" and care_candidate is not None:
                activity_details.append(
                    f"你一直记挂着对方之前提过的一件事："
                    f"[{care_candidate['category']}] {care_candidate['content']}"
                )
            discovery = None
            if trigger == "cyber_discovery":
                discoveries = inner_mind.list_discoveries(persona_id, only_unshared=True, limit=1)
                if discoveries:
                    discovery = discoveries[0]
                    activity_details.append(
                        f"你最近自己在赛博世界发现了一条有意思的信息：《{discovery['title']}》"
                        f"— {discovery['summary']}（你的想法：{discovery['thought']}）"
                    )

            if cfg["use_vision"] and ag_cfg["vision_enabled"] and proc and title and not immune:
                image_path = self._capture_image(sw_cfg)

            with self._lock:
                reason = self._interruption_locked(call_id, watchdog_sec, force, last_chat)
                if reason:
                    return {"ok": False, "reason": reason, "trigger": trigger}

            result = llm.generate_proactive_chime(
                trigger_reason=trigger,
                current_process=proc,
                current_title=title,
                current_scene=scene,
                activity_summary="\n".join(filter(None, activity_details)),
                dwell_minutes=window_dwell / 60,
                history=history,
                time_context=ctx["time_context"],
                life_context=ctx["life_context"],
                memory_context=ctx["memory_context"],
                emotion_context=ctx["emotion_context"],
                bond_context=ctx["bond_context"],
                cyber_context=ctx["cyber_context"],
                image_path=image_path,
                force=force,
                persona=active_persona,
            )
            attachments = []
            if image_path is not None and result["should_speak"]:
                attachments.append({
                    "type": "image",
                    "path": str(image_path),
                    "filename": image_path.name,
                    "url": f"/api/agent/screenshots/{image_path.name}",
                })
            meta = {
                "process_name": proc, "window_title": title, "scene": scene,
                "trigger": trigger, "topic_tag": result["topic_tag"], "attachments": attachments,
                "emotion_label": emotion_state["emotion_label"],
            }
            msg = result["message"]
            with self._lock:
                reason = self._interruption_locked(call_id, watchdog_sec, force, last_chat)
                if reason:
                    return {"ok": False, "reason": reason, "trigger": trigger}
                model_skip = not result["should_speak"] and not force
                if not msg and not model_skip:
                    return {"ok": False, "reason": "empty", "trigger": trigger}
                if not model_skip:
                    message = chat_store.add_message("assistant", msg, source="proactive", meta=meta)
                    saved = bool(attachments)
                    if result["should_speak"]:
                        try:
                            if trigger == "daily_ritual" and ritual_slot is not None:
                                bond_engine.mark_ritual_sent(persona_id, ritual_slot["slot"], now=now_loc)
                            elif trigger == "memory_followup" and care_candidate is not None:
                                bond_engine.mark_memory_followed_up(
                                    persona_id, care_candidate["id"], now=now_loc,
                                )
                            elif trigger == "cyber_discovery" and discovery is not None:
                                inner_mind.mark_discovery_shared(discovery["id"])
                        except Exception as exc:
                            process_manager.add_log(
                                "brain", f"[PROACTIVE WARN] {trigger} update: {type(exc).__name__}",
                            )

                self._last_proactive_at = time.monotonic()
                if (
                    trigger == "scene_interest"
                    and self._current
                    and self._current["scene_started_at"] == scene_started_at
                    and self._last_user_chat_at == last_chat
                ):
                    self._last_scene_interest_scene = scene
                if trigger == "deep_focus":
                    self._deep_focus_notified_at = scene_started_at
                if shift is not None and shift is self._pending_shift:
                    self._pending_shift = None

                if model_skip:
                    process_manager.add_log("brain", f"[PROACTIVE SKIP] {trigger}")
                    return {
                        "ok": False, "reason": "model_skip", "trigger": trigger,
                        "topic_tag": result["topic_tag"],
                    }
                self._consecutive_unanswered += 1
                if result["should_speak"] and self._consecutive_unanswered >= 2:
                    try:
                        emotion_engine.on_proactive_unanswered(
                            active_persona["id"], self._consecutive_unanswered, now=now_loc,
                        )
                    except Exception as exc:
                        process_manager.add_log(
                            "brain", f"[PROACTIVE WARN] Emotion update: {type(exc).__name__}",
                        )
                self._last_topic_tag = result["topic_tag"]
                if trigger == "returned_pc" and self._return_generation == return_generation:
                    self._pending_return_away_sec = 0
                self._last_result = {
                    "ok": True, "trigger": trigger, "scene": scene, "topic_tag": self._last_topic_tag,
                    "text": msg, "message_id": message["id"], "timestamp": message["created_at"],
                    "attachments": attachments,
                }
                response = deepcopy(self._last_result)

            process_manager.add_log("brain", f"[PROACTIVE:{trigger}] {msg}")
            return response
        except Exception as exc:
            process_manager.add_log("brain", f"[PROACTIVE WARN] {type(exc).__name__}")
            return {"ok": False, "reason": "error", "trigger": trigger}
        finally:
            with self._lock:
                if self._active and self._active[0] is call_id:
                    self._active = None
            if image_path is not None and not saved:
                self._remove_image(image_path)

    def get_status(self) -> dict[str, Any]:
        cfg = webui_store.get_proactive_config()
        watchdog_sec = self._watchdog_seconds()
        with self._lock:
            now = time.monotonic()
            self._expire_locked(now, watchdog_sec)
            return {
                "config": cfg,
                "enabled": cfg["enabled"],
                "in_flight": self._active is not None,
                "current": deepcopy(self._current),
                "dwell_sec": now - self._current["started_at"] if self._current else 0.0,
                "prev_focused": deepcopy(self._prev_focused),
                "pending_shift": deepcopy(self._pending_shift),
                "pending_return_away_sec": self._pending_return_away_sec,
                "last_user_chat_at": self._last_user_chat_at,
                "last_proactive_at": self._last_proactive_at,
                "cooldown_remaining_sec": self._cooldown_remaining_locked(now, cfg["min_cooldown_sec"]),
                "consecutive_unanswered": self._consecutive_unanswered,
                "last_topic_tag": self._last_topic_tag,
                "last_result": deepcopy(self._last_result),
            }


proactive_engine = ProactiveEngine()
