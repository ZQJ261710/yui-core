"""Per-user long-term memory recall, lifecycle decay, and budget-gated extraction."""

from __future__ import annotations

import asyncio
import logging
import re
from datetime import datetime
from typing import Any, Optional

from kernel import time_utils
from kernel.config import KernelConfig
from kernel.llm.client import LLMClient
from kernel.llm.prompts import MEMORY_EXTRACT_SYSTEM_PROMPT
from kernel.services.budget import BackgroundBudgetGuard
from kernel.storage.repositories import KernelRepository

_LOGGER = logging.getLogger(__name__)

CATEGORY_LABELS: dict[str, str] = {
    "preference": "偏好习惯",
    "event": "近况经历",
    "promise": "约定计划",
    "relationship": "相处细节",
    "fact": "个人事实",
}
VALID_CATEGORIES = set(CATEGORY_LABELS.keys())
VALID_STATUSES = {"active", "pinned", "archived"}

EXPLICIT_REMEMBER_KEYWORDS = (
    "记住",
    "别忘了",
    "记一下",
    "帮我记",
    "以后记得",
    "记着",
)


def _normalize_category(category: Optional[str]) -> str:
    cat = (category or "").strip().lower()
    return cat if cat in VALID_CATEGORIES else "fact"


def _normalize_status(status: Optional[str]) -> str:
    st = (status or "").strip().lower()
    return st if st in VALID_STATUSES else "active"


def _normalize_importance(value: Any, fallback: float = 0.6) -> float:
    try:
        val = float(value)
    except (TypeError, ValueError):
        return fallback
    return round(min(1.0, max(0.1, val)), 2)


def _normalize_keywords(keywords: Any) -> str:
    if isinstance(keywords, list):
        items = [str(x).strip() for x in keywords if str(x).strip()]
    elif isinstance(keywords, str):
        items = [x.strip() for x in re.split(r"[,，\s]+", keywords) if x.strip()]
    else:
        items = []
    seen: set[str] = set()
    deduped: list[str] = []
    for item in items:
        low = item.lower()
        if low not in seen:
            seen.add(low)
            deduped.append(item)
    return ",".join(deduped[:10])


def _split_keywords(raw: str) -> list[str]:
    return [x.strip() for x in raw.split(",") if x.strip()] if raw else []


def _extract_tokens(text: str) -> set[str]:
    if not text:
        return set()
    low = text.lower()
    tokens: set[str] = set()
    for word in re.findall(r"[a-z0-9_+#.-]{2,}", low):
        tokens.add(word)
    for seg in re.findall(r"[\u4e00-\u9fff]+", low):
        if len(seg) == 1:
            tokens.add(seg)
        else:
            for i in range(len(seg) - 1):
                tokens.add(seg[i : i + 2])
            if len(seg) <= 3:
                tokens.add(seg)
    return tokens


def compute_vitality(
    mem: dict[str, Any],
    *,
    tz_name: str = time_utils.DEFAULT_TIMEZONE,
    now: Optional[datetime] = None,
) -> float:
    status = mem.get("status", "active")
    strength = float(mem.get("strength", 1.0))
    if status == "pinned":
        return round(max(1.5, strength), 3)

    cur = now or time_utils.now_in_tz(tz_name)
    ref_ts = mem.get("last_accessed_at") or mem.get("updated_at") or mem.get("created_at")
    last_dt = time_utils.parse_timestamp(ref_ts, tz_name)
    if last_dt is None:
        return round(strength, 3)

    days = max(0.0, (cur - last_dt).total_seconds() / 86400.0)
    importance = min(1.0, max(0.1, float(mem.get("importance", 0.6))))
    access_count = max(0, int(mem.get("access_count", 0)))
    half_life_days = 7.0 + 28.0 * importance + 5.0 * min(access_count, 10)
    decay = 0.5 ** (days / half_life_days)
    return round(strength * decay, 3)


def _enrich_row(
    row: dict[str, Any],
    *,
    tz_name: str = time_utils.DEFAULT_TIMEZONE,
    now: Optional[datetime] = None,
) -> dict[str, Any]:
    data = dict(row)
    data["vitality"] = compute_vitality(data, tz_name=tz_name, now=now)
    data["keywords_list"] = _split_keywords(data.get("keywords", ""))
    data["category_label"] = CATEGORY_LABELS.get(data.get("category", "fact"), "个人事实")
    return data


def _is_duplicate_content(new_text: str, existing_items: list[dict[str, Any]]) -> bool:
    norm_new = re.sub(r"\s+", "", new_text.lower())
    new_tokens = _extract_tokens(new_text)
    for item in existing_items:
        norm_old = re.sub(r"\s+", "", item["content"].lower())
        if norm_new == norm_old:
            return True
        old_tokens = _extract_tokens(item["content"])
        if new_tokens and old_tokens:
            jaccard = len(new_tokens & old_tokens) / max(1, len(new_tokens | old_tokens))
            if jaccard >= 0.78:
                return True
    return False


class MemoryService:
    """User-isolated long-term memory recall, lifecycle decay, and extraction."""

    def __init__(
        self,
        repo: KernelRepository,
        llm: LLMClient,
        budget: BackgroundBudgetGuard,
        config: KernelConfig,
    ) -> None:
        self._repo = repo
        self._llm = llm
        self._budget = budget
        self._config = config
        self._extract_locks: dict[str, asyncio.Lock] = {}

    def _user_tz(self, user_id: str) -> str:
        profile = self._repo.get_or_create_profile(
            user_id,
            default_persona_id=self._config.default_persona_id,
            default_timezone=self._config.timezone,
        )
        return str(profile.get("timezone") or self._config.timezone)

    @staticmethod
    def _cursor_key(persona_id: str, share_across_personas: bool) -> str:
        return (
            "last_extracted_chat_id:shared"
            if share_across_personas
            else f"last_extracted_chat_id:{persona_id}"
        )

    def list_memories(
        self,
        user_id: str,
        *,
        persona_id: Optional[str] = None,
        status: str = "all",
        category: str = "all",
        share_across_personas: bool = False,
        now: Optional[datetime] = None,
    ) -> list[dict[str, Any]]:
        tz_name = self._user_tz(user_id)
        rows = self._repo.list_memories(
            user_id,
            persona_id=None if share_across_personas else persona_id,
            status=status,
            category=category,
        )
        return [_enrich_row(r, tz_name=tz_name, now=now) for r in rows]

    def create_memory(
        self,
        user_id: str,
        persona_id: str = "default",
        *,
        content: str,
        category: str = "fact",
        keywords: Any = "",
        importance: float = 0.6,
        source_excerpt: str = "",
        status: str = "active",
    ) -> dict[str, Any]:
        clean = (content or "").strip()
        if not clean:
            raise ValueError("记忆内容不能为空")
        clean_pid = (persona_id or "").strip() or "default"
        st = _normalize_status(status)
        created = self._repo.create_memory(
            user_id,
            clean_pid,
            content=clean,
            category=_normalize_category(category),
            source_excerpt=(source_excerpt or "").strip()[:120],
            keywords=_normalize_keywords(keywords),
            importance=_normalize_importance(importance),
            strength=1.5 if st == "pinned" else 1.0,
            status=st,
        )
        return _enrich_row(created, tz_name=self._user_tz(user_id))

    def update_memory(
        self,
        user_id: str,
        memory_id: int,
        *,
        persona_id: Optional[str] = None,
        content: Optional[str] = None,
        category: Optional[str] = None,
        keywords: Any = None,
        importance: Optional[float] = None,
        status: Optional[str] = None,
        source_excerpt: Optional[str] = None,
    ) -> Optional[dict[str, Any]]:
        clean_pid = (persona_id or "").strip() or None
        existing = self._repo.get_memory(user_id, memory_id, persona_id=clean_pid)
        if existing is None:
            return None
        new_status = existing["status"] if status is None else _normalize_status(status)
        new_strength = float(existing["strength"])
        new_last_accessed = existing["last_accessed_at"]
        now_iso = time_utils.to_iso_utc()
        if existing["status"] == "archived" and new_status in ("active", "pinned"):
            new_strength = max(new_strength, 0.85)
            new_last_accessed = now_iso
        elif new_status == "pinned":
            new_strength = max(new_strength, 1.5)

        updated = self._repo.update_memory(
            user_id,
            memory_id,
            persona_id=clean_pid,
            content=(content.strip() or existing["content"]) if content is not None else None,
            category=_normalize_category(category) if category is not None else None,
            keywords=_normalize_keywords(keywords) if keywords is not None else None,
            importance=(
                _normalize_importance(importance, existing["importance"])
                if importance is not None
                else None
            ),
            status=new_status,
            source_excerpt=source_excerpt.strip()[:120] if source_excerpt is not None else None,
            strength=round(new_strength, 3),
            last_accessed_at=new_last_accessed,
        )
        return _enrich_row(updated, tz_name=self._user_tz(user_id)) if updated else None

    def delete_memory(
        self,
        user_id: str,
        memory_id: int,
        *,
        persona_id: Optional[str] = None,
    ) -> bool:
        clean_pid = (persona_id or "").strip() or None
        return self._repo.delete_memory(user_id, memory_id, persona_id=clean_pid)

    def get_stats(
        self, user_id: str, persona_id: str, *, share_across_personas: bool = False
    ) -> dict[str, int]:
        rows = self._repo.list_memories(
            user_id, persona_id=None if share_across_personas else persona_id
        )
        counts = {"active": 0, "pinned": 0, "archived": 0, "total": 0}
        for row in rows:
            st = str(row.get("status") or "active")
            if st in counts:
                counts[st] += 1
            counts["total"] += 1
        last_id = int(
            self._repo.get_memory_meta(
                user_id, self._cursor_key(persona_id, share_across_personas), "0"
            )
            or 0
        )
        counts["unextracted_messages"] = self._repo.count_messages_after(user_id, last_id)
        return counts

    def recall_memories(
        self,
        user_id: str,
        persona_id: str = "default",
        query: str = "",
        *,
        top_k: int = 5,
        share_across_personas: bool = False,
        include_core: bool = False,
        reinforce: bool = True,
        now: Optional[datetime] = None,
    ) -> list[dict[str, Any]]:
        tz_name = self._user_tz(user_id)
        cur = now or time_utils.now_in_tz(tz_name)
        q_clean = (query or "").strip()
        clean_pid = (persona_id or "").strip() or "default"
        effective_pid = None if share_across_personas else clean_pid
        candidate_limit = max(20, int(top_k) * 4)

        candidate_map: dict[int, dict[str, Any]] = {}
        if q_clean:
            for row in self._repo.search_memories_fts(
                user_id,
                q_clean,
                persona_id=effective_pid,
                statuses=("active", "pinned"),
                limit=candidate_limit,
            ):
                candidate_map[int(row["id"])] = row
        if include_core:
            for row in self._repo.list_core_memories(
                user_id,
                persona_id=effective_pid,
                limit=max(12, int(top_k) * 2),
            ):
                candidate_map.setdefault(int(row["id"]), row)

        if not candidate_map and not include_core:
            return []

        candidates = [
            {
                **_enrich_row(r, tz_name=tz_name, now=cur),
                "fts_rank": r.get("fts_rank"),
                "match_source": r.get("match_source"),
            }
            for r in candidate_map.values()
        ]

        q_low = q_clean.lower()
        q_tokens = _extract_tokens(q_clean)
        scored: list[dict[str, Any]] = []

        for mem in candidates:
            kw_list = mem.get("keywords_list", [])
            matched_kw = [
                kw
                for kw in kw_list
                if kw.lower() and (kw.lower() in q_low or kw.lower() in q_tokens)
            ]
            kw_score = (
                min(1.0, len(matched_kw) / max(1, min(len(kw_list), 3))) if kw_list else 0.0
            )
            mem_text = f"{mem['content']} {mem['keywords']} {mem.get('source_excerpt', '')}"
            mem_tokens = _extract_tokens(mem_text)
            if q_tokens and mem_tokens:
                overlap = len(q_tokens & mem_tokens)
                denom = max(1.0, min(len(q_tokens), len(mem_tokens)) ** 0.7)
                bigram_score = min(1.0, overlap / denom)
            else:
                bigram_score = 0.0

            match_source = mem.get("match_source")
            fts_rank = mem.get("fts_rank")
            if match_source == "fts5" and fts_rank is not None:
                fts_score = max(
                    0.35, min(1.0, abs(float(fts_rank)) / (abs(float(fts_rank)) + 1.5))
                )
            elif match_source == "like_fallback":
                fts_score = 0.30
            else:
                fts_score = 0.0

            if fts_score > 0:
                floor = 0.25 if match_source == "fts5" else 0.20
                relevance = min(
                    1.0,
                    max(floor, 0.55 * fts_score + 0.35 * kw_score + 0.30 * bigram_score),
                )
            else:
                relevance = min(1.0, 0.65 * kw_score + 0.55 * bigram_score)

            vitality = float(mem["vitality"])
            importance = float(mem["importance"])
            weight = 0.5 * importance + 0.5 * min(1.0, vitality)
            pinned_bonus = 0.15 if mem["status"] == "pinned" else 0.0
            final_score = round(0.65 * relevance + 0.35 * weight + pinned_bonus, 4)

            include = (
                relevance >= 0.08
                or (mem["status"] == "pinned" and (include_core or relevance > 0))
                or (
                    include_core
                    and mem["category"] in ("promise", "preference")
                    and importance >= 0.7
                )
            )
            if include:
                item = dict(mem)
                item["relevance"] = round(relevance, 3)
                item["recall_score"] = final_score
                item["matched_keywords"] = matched_kw
                scored.append(item)

        if not scored and include_core:
            fallback_rows = [
                m
                for m in self.list_memories(
                    user_id,
                    persona_id=clean_pid,
                    share_across_personas=share_across_personas,
                    now=cur,
                )
                if m["status"] in ("active", "pinned")
            ][:candidate_limit]
            for mem in fallback_rows:
                weight = 0.5 * float(mem["importance"]) + 0.5 * min(1.0, float(mem["vitality"]))
                item = dict(mem)
                item["fts_rank"] = None
                item["match_source"] = None
                item["relevance"] = 0.0
                item["recall_score"] = round(
                    0.35 * weight + (0.15 if mem["status"] == "pinned" else 0.0), 4
                )
                item["matched_keywords"] = []
                scored.append(item)

        scored.sort(key=lambda x: (x["recall_score"], x["importance"], x["id"]), reverse=True)
        selected = scored[: max(1, int(top_k))]

        if reinforce and selected:
            now_iso = time_utils.to_iso_utc()
            for item in selected:
                new_strength = round(min(2.0, float(item["vitality"]) + 0.25), 3)
                if item["status"] == "pinned":
                    new_strength = max(1.5, new_strength)
                new_access = int(item["access_count"]) + 1
                self._repo.update_memory(
                    user_id,
                    item["id"],
                    persona_id=effective_pid,
                    access_count=new_access,
                    strength=new_strength,
                    last_accessed_at=now_iso,
                )
                item["access_count"] = new_access
                item["strength"] = new_strength
                item["last_accessed_at"] = now_iso
                item["vitality"] = compute_vitality(item, tz_name=tz_name, now=cur)

        return selected

    @staticmethod
    def format_memory_context_block(
        recalled: list[dict[str, Any]],
        *,
        tz_name: str = time_utils.DEFAULT_TIMEZONE,
        now: Optional[datetime] = None,
    ) -> str:
        if not recalled:
            return ""
        cur = now or time_utils.now_in_tz(tz_name)
        lines = ["[相关长期记忆]"]
        for item in recalled:
            cat_label = item.get("category_label") or CATEGORY_LABELS.get(
                item.get("category", "fact"), "个人事实"
            )
            pin_tag = " · 核心" if item.get("status") == "pinned" else ""
            ref_dt = time_utils.parse_timestamp(
                item.get("updated_at") or item.get("created_at"), tz_name
            )
            if ref_dt is not None:
                elapsed = max(0.0, (cur - ref_dt).total_seconds())
                age = (
                    "今天刚记下"
                    if elapsed < 3600
                    else f"{time_utils.format_duration_zh(elapsed)}前"
                )
            else:
                age = "过往"
            lines.append(f"- [{cat_label}{pin_tag} · {age}] {item['content']}")
        return "\n".join(lines)

    def should_extract_after_chat(
        self,
        user_id: str,
        persona_id: str,
        *,
        user_text: str = "",
        share_across_personas: bool = False,
        extract_every_messages: int = 10,
    ) -> bool:
        profile = self._repo.get_or_create_profile(user_id)
        if not profile["memory_enabled"] or not self._llm.has_api_key():
            return False
        cursor_key = self._cursor_key(persona_id, share_across_personas)
        last_id = int(self._repo.get_memory_meta(user_id, cursor_key, "0") or 0)
        threshold = max(1, int(extract_every_messages))
        if user_text and any(kw in user_text for kw in EXPLICIT_REMEMBER_KEYWORDS):
            threshold = min(threshold, 2)
        return self._repo.count_messages_after(user_id, last_id) >= threshold

    async def extract_from_recent_chat(
        self,
        user_id: str,
        persona: dict[str, Any],
        *,
        force: bool = False,
        min_messages: Optional[int] = None,
        share_across_personas: bool = False,
        extract_every_messages: int = 10,
        is_background: bool = True,
    ) -> dict[str, Any]:
        lock = self._extract_locks.setdefault(user_id, asyncio.Lock())
        if lock.locked() and not force:
            return {"ok": True, "skipped": "busy", "added": 0, "updated": 0, "archived": 0}

        async with lock:
            profile = self._repo.get_or_create_profile(user_id)
            if not force and not profile["memory_enabled"]:
                return {"ok": True, "skipped": "disabled", "added": 0, "updated": 0, "archived": 0}
            if not self._llm.has_api_key():
                return {"ok": True, "skipped": "no_api_key", "added": 0, "updated": 0, "archived": 0}
            if is_background:
                allowed, reason = self._budget.can_run_background_llm(user_id)
                if not allowed:
                    return {"ok": True, "skipped": reason, "added": 0, "updated": 0, "archived": 0}

            persona_id = persona["id"]
            cursor_key = self._cursor_key(persona_id, share_across_personas)
            last_id = int(self._repo.get_memory_meta(user_id, cursor_key, "0") or 0)
            new_msgs = self._repo.get_messages_after(user_id, last_id, limit=40)
            threshold = 1 if force else (min_messages or extract_every_messages)
            if len(new_msgs) < threshold:
                return {
                    "ok": True,
                    "skipped": "below_threshold",
                    "pending": len(new_msgs),
                    "added": 0,
                    "updated": 0,
                    "archived": 0,
                }

            existing = [
                m
                for m in self.list_memories(
                    user_id,
                    persona_id=persona_id,
                    share_across_personas=share_across_personas,
                )
                if m["status"] in ("active", "pinned")
            ]

            mem_lines = [
                f"[{m['id']}] ({m.get('category', 'fact')}"
                f"{'[置顶]' if m.get('status') == 'pinned' else ''}) {m['content']}"
                for m in existing[:40]
            ]
            dlg_lines = []
            for item in new_msgs[-24:]:
                content = (item.get("content") or "").strip().replace("\n", " ")
                if not content:
                    continue
                who = "用户" if item.get("role") == "user" else str(persona.get("name") or "AI")
                ch = item.get("channel") or ""
                dlg_lines.append(f"- [{ch}] {who}: {content[:180]}")

            user_prompt = (
                f"当前人设：{persona.get('name', 'Yui')}\n\n"
                f"【现有活跃记忆列表】\n"
                + ("\n".join(mem_lines) if mem_lines else "（暂无已有记忆）")
                + "\n\n【最新一段对话记录】\n"
                + ("\n".join(dlg_lines) or "（无内容）")
            )

            try:
                parsed = await self._llm.complete_json(
                    [
                        {"role": "system", "content": MEMORY_EXTRACT_SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    user_id=user_id,
                    channel="system",
                    source="memory_extract",
                    is_background=is_background,
                    temperature=0.2,
                    max_tokens=2048,
                    use_aux=True,
                )
            except Exception as exc:
                _LOGGER.warning("Memory extraction failed for %s: %s", user_id, exc)
                return {"ok": False, "error": str(exc), "added": 0, "updated": 0, "archived": 0}

            added_cnt = updated_cnt = archived_cnt = 0
            existing_ids = {m["id"] for m in existing}

            for item in parsed.get("add") if isinstance(parsed.get("add"), list) else []:
                if not isinstance(item, dict):
                    continue
                content = str(item.get("content") or "").strip()
                if not content or _is_duplicate_content(content, existing):
                    continue
                created = self.create_memory(
                    user_id,
                    persona_id,
                    content=content,
                    category=str(item.get("category") or "fact"),
                    keywords=item.get("keywords", []),
                    importance=item.get("importance", 0.65),
                    source_excerpt=str(item.get("source_excerpt") or ""),
                    status="active",
                )
                existing.append(created)
                existing_ids.add(created["id"])
                added_cnt += 1

            for item in parsed.get("update") if isinstance(parsed.get("update"), list) else []:
                if not isinstance(item, dict):
                    continue
                try:
                    mid = int(item.get("id"))
                except (TypeError, ValueError):
                    continue
                if mid not in existing_ids:
                    continue
                self.update_memory(
                    user_id,
                    mid,
                    persona_id=None if share_across_personas else persona_id,
                    content=item.get("content"),
                    keywords=item.get("keywords"),
                    importance=item.get("importance"),
                )
                updated_cnt += 1

            for raw_id in parsed.get("archive") if isinstance(parsed.get("archive"), list) else []:
                try:
                    mid = int(raw_id)
                except (TypeError, ValueError):
                    continue
                if mid not in existing_ids:
                    continue
                target = next((m for m in existing if m["id"] == mid), None)
                if target and target["status"] == "pinned":
                    continue
                self.update_memory(
                    user_id,
                    mid,
                    persona_id=None if share_across_personas else persona_id,
                    status="archived",
                )
                archived_cnt += 1

            self._repo.set_memory_meta(user_id, cursor_key, str(new_msgs[-1]["id"]))
            return {
                "ok": True,
                "processed": len(new_msgs),
                "added": added_cnt,
                "updated": updated_cnt,
                "archived": archived_cnt,
            }

    def run_lifecycle_maintenance(
        self,
        user_id: str,
        *,
        persona_id: Optional[str] = None,
        archive_threshold: float = 0.22,
        min_age_days: float = 7.0,
        now: Optional[datetime] = None,
    ) -> dict[str, int]:
        tz_name = self._user_tz(user_id)
        cur = now or time_utils.now_in_tz(tz_name)
        active = self.list_memories(
            user_id, persona_id=persona_id, status="active", now=cur
        )
        archived_count = 0
        for mem in active:
            ref = mem.get("last_accessed_at") or mem.get("updated_at") or mem.get("created_at")
            last_dt = time_utils.parse_timestamp(ref, tz_name)
            if last_dt is None:
                continue
            age_days = max(0.0, (cur - last_dt).total_seconds() / 86400.0)
            if age_days < min_age_days:
                continue
            if compute_vitality(mem, tz_name=tz_name, now=cur) < archive_threshold:
                self._repo.update_memory(
                    user_id,
                    mem["id"],
                    persona_id=persona_id,
                    status="archived",
                )
                archived_count += 1
        return {"archived_count": archived_count}
