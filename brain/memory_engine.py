import re
import threading
from datetime import datetime
from typing import Any, Optional

from brain import chat_store, db, llm, time_utils
from brain.process_manager import process_manager
from brain.webui_store import get_active_persona, get_memory_config

_extract_lock = threading.Lock()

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


def init_memory_db() -> None:
    with db.get_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS long_term_memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                persona_id TEXT NOT NULL,
                category TEXT NOT NULL DEFAULT 'fact',
                content TEXT NOT NULL,
                source_excerpt TEXT NOT NULL DEFAULT '',
                keywords TEXT NOT NULL DEFAULT '',
                importance REAL NOT NULL DEFAULT 0.6,
                strength REAL NOT NULL DEFAULT 1.0,
                access_count INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'active',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                last_accessed_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_ltm_persona_status
            ON long_term_memories (persona_id, status);

            CREATE TABLE IF NOT EXISTS memory_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            """
        )


def _now_str(now: Optional[datetime] = None) -> str:
    return (now or time_utils.now_local()).strftime("%Y-%m-%d %H:%M:%S")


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
    if not raw:
        return []
    return [x.strip() for x in raw.split(",") if x.strip()]


def compute_vitality(mem: dict[str, Any], now: Optional[datetime] = None) -> float:
    status = mem.get("status", "active")
    strength = float(mem.get("strength", 1.0))
    if status == "pinned":
        return round(max(1.5, strength), 3)

    cur = now or time_utils.now_local()
    ref_ts = mem.get("last_accessed_at") or mem.get("updated_at") or mem.get("created_at")
    last_dt = time_utils.parse_local_str(ref_ts)
    if last_dt is None:
        return round(strength, 3)

    days = max(0.0, (cur - last_dt).total_seconds() / 86400.0)
    importance = min(1.0, max(0.1, float(mem.get("importance", 0.6))))
    access_count = max(0, int(mem.get("access_count", 0)))
    half_life_days = 7.0 + 28.0 * importance + 5.0 * min(access_count, 10)
    decay = 0.5 ** (days / half_life_days)
    return round(strength * decay, 3)


def _enrich_row(row: Any, now: Optional[datetime] = None) -> dict[str, Any]:
    data = dict(row)
    data["vitality"] = compute_vitality(data, now)
    data["keywords_list"] = _split_keywords(data.get("keywords", ""))
    data["category_label"] = CATEGORY_LABELS.get(data.get("category", "fact"), "个人事实")
    return data


def get_meta(key: str, default: str = "") -> str:
    init_memory_db()
    with db.get_conn() as conn:
        row = conn.execute(
            "SELECT value FROM memory_meta WHERE key = ?", (key,)
        ).fetchone()
    return str(row["value"]) if row else default


def set_meta(key: str, value: str) -> None:
    init_memory_db()
    with db.get_conn() as conn:
        conn.execute(
            """
            INSERT INTO memory_meta (key, value)
            VALUES (?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value
            """,
            (key, str(value)),
        )


def _cursor_key(persona_id: str, share_across_personas: bool) -> str:
    return (
        "last_extracted_chat_id:shared"
        if share_across_personas
        else f"last_extracted_chat_id:{persona_id}"
    )


def get_unextracted_count(persona_id: str, share_across_personas: bool) -> int:
    last_id = int(get_meta(_cursor_key(persona_id, share_across_personas), "0") or 0)
    return chat_store.count_messages_after(last_id)


def list_memories(
    persona_id: str,
    status: str = "all",
    category: str = "all",
    share_across_personas: bool = False,
    now: Optional[datetime] = None,
) -> list[dict[str, Any]]:
    init_memory_db()
    cur = now or time_utils.now_local()
    clauses: list[str] = []
    params: list[Any] = []

    if not share_across_personas:
        clauses.append("persona_id = ?")
        params.append(persona_id)

    if status and status != "all":
        clauses.append("status = ?")
        params.append(_normalize_status(status))

    if category and category != "all":
        clauses.append("category = ?")
        params.append(_normalize_category(category))

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    with db.get_conn() as conn:
        rows = conn.execute(
            f"""
            SELECT *
            FROM long_term_memories
            {where_sql}
            ORDER BY
                CASE status WHEN 'pinned' THEN 0 WHEN 'active' THEN 1 ELSE 2 END,
                id DESC
            """,
            params,
        ).fetchall()
    return [_enrich_row(r, cur) for r in rows]


def get_memory(memory_id: int, now: Optional[datetime] = None) -> Optional[dict[str, Any]]:
    init_memory_db()
    with db.get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM long_term_memories WHERE id = ?", (memory_id,)
        ).fetchone()
    return _enrich_row(row, now) if row else None


def create_memory(
    persona_id: str,
    content: str,
    category: str = "fact",
    keywords: Any = "",
    importance: float = 0.6,
    source_excerpt: str = "",
    status: str = "active",
    now: Optional[datetime] = None,
) -> dict[str, Any]:
    init_memory_db()
    clean_content = (content or "").strip()
    if not clean_content:
        raise ValueError("记忆内容不能为空")

    cur_str = _now_str(now)
    cat = _normalize_category(category)
    st = _normalize_status(status)
    imp = _normalize_importance(importance)
    kw = _normalize_keywords(keywords)
    excerpt = (source_excerpt or "").strip()[:120]
    strength = 1.5 if st == "pinned" else 1.0

    with db.get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO long_term_memories (
                persona_id, category, content, source_excerpt, keywords,
                importance, strength, access_count, status,
                created_at, updated_at, last_accessed_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?)
            """,
            (
                persona_id,
                cat,
                clean_content,
                excerpt,
                kw,
                imp,
                strength,
                st,
                cur_str,
                cur_str,
                cur_str,
            ),
        )
        mem_id = int(cur.lastrowid)

    created = get_memory(mem_id, now)
    assert created is not None
    return created


def update_memory(
    memory_id: int,
    content: Optional[str] = None,
    category: Optional[str] = None,
    keywords: Any = None,
    importance: Optional[float] = None,
    status: Optional[str] = None,
    source_excerpt: Optional[str] = None,
    now: Optional[datetime] = None,
) -> dict[str, Any]:
    existing = get_memory(memory_id, now)
    if existing is None:
        raise KeyError("未找到指定记忆")

    cur_str = _now_str(now)
    new_content = existing["content"] if content is None else (content.strip() or existing["content"])
    new_cat = existing["category"] if category is None else _normalize_category(category)
    new_kw = existing["keywords"] if keywords is None else _normalize_keywords(keywords)
    new_imp = existing["importance"] if importance is None else _normalize_importance(importance, existing["importance"])
    new_status = existing["status"] if status is None else _normalize_status(status)
    new_excerpt = existing["source_excerpt"] if source_excerpt is None else source_excerpt.strip()[:120]

    new_strength = float(existing["strength"])
    new_last_accessed = existing["last_accessed_at"]
    if existing["status"] == "archived" and new_status in ("active", "pinned"):
        new_strength = max(new_strength, 0.85)
        new_last_accessed = cur_str
    elif new_status == "pinned":
        new_strength = max(new_strength, 1.5)

    with db.get_conn() as conn:
        conn.execute(
            """
            UPDATE long_term_memories
            SET category = ?, content = ?, source_excerpt = ?, keywords = ?,
                importance = ?, strength = ?, status = ?, updated_at = ?, last_accessed_at = ?
            WHERE id = ?
            """,
            (
                new_cat,
                new_content,
                new_excerpt,
                new_kw,
                new_imp,
                round(new_strength, 3),
                new_status,
                cur_str,
                new_last_accessed,
                memory_id,
            ),
        )

    updated = get_memory(memory_id, now)
    assert updated is not None
    return updated


def delete_memory(memory_id: int) -> bool:
    init_memory_db()
    with db.get_conn() as conn:
        cur = conn.execute("DELETE FROM long_term_memories WHERE id = ?", (memory_id,))
        return cur.rowcount > 0


def get_memory_stats(persona_id: str, share_across_personas: bool = False) -> dict[str, int]:
    init_memory_db()
    where_sql = "" if share_across_personas else "WHERE persona_id = ?"
    params: list[Any] = [] if share_across_personas else [persona_id]
    counts = {"active": 0, "pinned": 0, "archived": 0, "total": 0}
    with db.get_conn() as conn:
        rows = conn.execute(
            f"SELECT status, COUNT(*) AS cnt FROM long_term_memories {where_sql} GROUP BY status",
            params,
        ).fetchall()
        for row in rows:
            st = row["status"]
            cnt = int(row["cnt"])
            if st in counts:
                counts[st] = cnt
            counts["total"] += cnt
    counts["unextracted_messages"] = get_unextracted_count(persona_id, share_across_personas)
    return counts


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


def recall_memories(
    query: str,
    persona_id: str,
    top_k: int = 5,
    share_across_personas: bool = False,
    include_core: bool = False,
    reinforce: bool = True,
    now: Optional[datetime] = None,
) -> list[dict[str, Any]]:
    init_memory_db()
    cur = now or time_utils.now_local()
    candidates = [
        m
        for m in list_memories(
            persona_id=persona_id,
            status="all",
            category="all",
            share_across_personas=share_across_personas,
            now=cur,
        )
        if m["status"] in ("active", "pinned")
    ]
    if not candidates:
        return []

    q_clean = (query or "").strip()
    q_low = q_clean.lower()
    q_tokens = _extract_tokens(q_clean)

    scored: list[dict[str, Any]] = []
    for mem in candidates:
        kw_list = mem.get("keywords_list", [])
        matched_kw: list[str] = []
        for kw in kw_list:
            kw_low = kw.lower()
            if kw_low and (kw_low in q_low or any(tok == kw_low for tok in q_tokens)):
                matched_kw.append(kw)
        kw_score = min(1.0, len(matched_kw) / max(1, min(len(kw_list), 3))) if kw_list else 0.0

        mem_text = f"{mem['content']} {mem['keywords']} {mem.get('source_excerpt', '')}"
        mem_tokens = _extract_tokens(mem_text)
        if q_tokens and mem_tokens:
            overlap = len(q_tokens & mem_tokens)
            denom = max(1.0, min(len(q_tokens), len(mem_tokens)) ** 0.7)
            bigram_score = min(1.0, overlap / denom)
        else:
            bigram_score = 0.0

        relevance = min(1.0, 0.65 * kw_score + 0.55 * bigram_score)
        vitality = float(mem["vitality"])
        importance = float(mem["importance"])
        weight = 0.5 * importance + 0.5 * min(1.0, vitality)
        pinned_bonus = 0.15 if mem["status"] == "pinned" else 0.0
        final_score = round(0.65 * relevance + 0.35 * weight + pinned_bonus, 4)

        include = False
        if relevance >= 0.08:
            include = True
        elif mem["status"] == "pinned" and (include_core or relevance > 0):
            include = True
        elif include_core and mem["category"] in ("promise", "preference") and importance >= 0.7:
            include = True

        if include:
            item = dict(mem)
            item["relevance"] = round(relevance, 3)
            item["recall_score"] = final_score
            item["matched_keywords"] = matched_kw
            scored.append(item)

    if not scored and include_core:
        # Fallback for sparse voice greeting queries: surface top highest-weight items
        for mem in candidates:
            vitality = float(mem["vitality"])
            importance = float(mem["importance"])
            weight = 0.5 * importance + 0.5 * min(1.0, vitality)
            item = dict(mem)
            item["relevance"] = 0.0
            item["recall_score"] = round(0.35 * weight + (0.15 if mem["status"] == "pinned" else 0.0), 4)
            item["matched_keywords"] = []
            scored.append(item)

    scored.sort(key=lambda x: (x["recall_score"], x["importance"], x["id"]), reverse=True)
    selected = scored[: max(1, top_k)]

    if reinforce and selected:
        cur_str = _now_str(cur)
        with db.get_conn() as conn:
            for item in selected:
                new_strength = round(min(2.0, float(item["vitality"]) + 0.25), 3)
                if item["status"] == "pinned":
                    new_strength = max(1.5, new_strength)
                new_access = int(item["access_count"]) + 1
                conn.execute(
                    """
                    UPDATE long_term_memories
                    SET access_count = ?, strength = ?, last_accessed_at = ?
                    WHERE id = ?
                    """,
                    (new_access, new_strength, cur_str, item["id"]),
                )
                item["access_count"] = new_access
                item["strength"] = new_strength
                item["last_accessed_at"] = cur_str
                item["vitality"] = compute_vitality(item, cur)

    return selected


def format_memory_context_block(
    recalled: list[dict[str, Any]], now: Optional[datetime] = None
) -> str:
    if not recalled:
        return ""
    cur = now or time_utils.now_local()
    lines = ["[相关长期记忆]"]
    for item in recalled:
        cat_label = item.get("category_label") or CATEGORY_LABELS.get(item.get("category", "fact"), "个人事实")
        pin_tag = " · 核心" if item.get("status") == "pinned" else ""
        ref_dt = time_utils.parse_local_str(item.get("updated_at") or item.get("created_at"))
        if ref_dt is not None:
            elapsed = max(0.0, (cur - ref_dt).total_seconds())
            age = "今天刚记下" if elapsed < 3600 else f"{time_utils.format_duration_zh(elapsed)}前"
        else:
            age = "过往"
        lines.append(f"- [{cat_label}{pin_tag} · {age}] {item['content']}")
    return "\n".join(lines)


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


def extract_from_recent_chat(
    force: bool = False, min_messages: Optional[int] = None
) -> dict[str, Any]:
    init_memory_db()
    acquired = _extract_lock.acquire(blocking=force)
    if not acquired:
        return {"ok": True, "skipped": "busy", "added": 0, "updated": 0, "archived": 0}

    try:
        cfg = get_memory_config()
        if not force and not cfg["enabled"]:
            return {"ok": True, "skipped": "disabled", "added": 0, "updated": 0, "archived": 0}
        if not llm.has_api_key():
            return {"ok": True, "skipped": "no_api_key", "added": 0, "updated": 0, "archived": 0}

        persona = get_active_persona()
        persona_id = persona["id"]
        share = cfg["share_across_personas"]
        cursor_key = _cursor_key(persona_id, share)
        last_id = int(get_meta(cursor_key, "0") or 0)

        new_msgs = chat_store.get_messages_after(last_id, limit=40)
        threshold = 1 if force else (min_messages or cfg["extract_every_messages"])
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
            for m in list_memories(
                persona_id=persona_id,
                status="all",
                category="all",
                share_across_personas=share,
            )
            if m["status"] in ("active", "pinned")
        ]

        result = llm.extract_long_term_memories(
            persona=persona,
            new_messages=new_msgs,
            existing_memories=existing[:40],
        )

        added_cnt = 0
        updated_cnt = 0
        archived_cnt = 0
        existing_ids = {m["id"] for m in existing}

        for item in result.get("add", []):
            content = str(item.get("content") or "").strip()
            if not content or _is_duplicate_content(content, existing):
                continue
            created = create_memory(
                persona_id=persona_id,
                content=content,
                category=item.get("category", "fact"),
                keywords=item.get("keywords", []),
                importance=item.get("importance", 0.65),
                source_excerpt=item.get("source_excerpt", ""),
                status="active",
            )
            existing.append(created)
            existing_ids.add(created["id"])
            added_cnt += 1

        for item in result.get("update", []):
            try:
                mid = int(item.get("id"))
            except (TypeError, ValueError):
                continue
            if mid not in existing_ids:
                continue
            update_memory(
                memory_id=mid,
                content=item.get("content"),
                keywords=item.get("keywords"),
                importance=item.get("importance"),
            )
            updated_cnt += 1

        for raw_id in result.get("archive", []):
            try:
                mid = int(raw_id)
            except (TypeError, ValueError):
                continue
            if mid not in existing_ids:
                continue
            target = next((m for m in existing if m["id"] == mid), None)
            if target and target["status"] == "pinned":
                continue
            update_memory(memory_id=mid, status="archived")
            archived_cnt += 1

        set_meta(cursor_key, str(new_msgs[-1]["id"]))
        if added_cnt or updated_cnt or archived_cnt:
            process_manager.add_log(
                "brain",
                f"[MEMORY] 自动整理完成：新增 {added_cnt} / 更新 {updated_cnt} / 归档 {archived_cnt}",
            )
        else:
            process_manager.add_log(
                "brain",
                f"[MEMORY] 已扫描 {len(new_msgs)} 条新消息，无新增长期记忆",
            )
        return {
            "ok": True,
            "processed": len(new_msgs),
            "added": added_cnt,
            "updated": updated_cnt,
            "archived": archived_cnt,
        }
    except Exception as exc:
        process_manager.add_log("brain", f"[MEMORY WARN] 长期记忆提炼失败: {exc}")
        return {"ok": False, "error": str(exc), "added": 0, "updated": 0, "archived": 0}
    finally:
        _extract_lock.release()


def maybe_schedule_extraction(
    user_text: str = "", force_min_messages: Optional[int] = None
) -> None:
    cfg = get_memory_config()
    if not cfg["enabled"] or not llm.has_api_key():
        return

    persona = get_active_persona()
    share = cfg["share_across_personas"]
    last_id = int(get_meta(_cursor_key(persona["id"], share), "0") or 0)

    threshold = force_min_messages or cfg["extract_every_messages"]
    if user_text and any(kw in user_text for kw in EXPLICIT_REMEMBER_KEYWORDS):
        threshold = min(threshold, 2)

    if chat_store.count_messages_after(last_id) < threshold:
        return

    t = threading.Thread(
        target=extract_from_recent_chat,
        kwargs={"force": False, "min_messages": threshold},
        daemon=True,
    )
    t.start()


def run_lifecycle_maintenance(
    persona_id: Optional[str] = None,
    archive_threshold: float = 0.22,
    min_age_days: float = 7.0,
    now: Optional[datetime] = None,
) -> dict[str, int]:
    init_memory_db()
    cur = now or time_utils.now_local()
    where_sql = "WHERE status = 'active'"
    params: list[Any] = []
    if persona_id:
        where_sql += " AND persona_id = ?"
        params.append(persona_id)

    archived_ids: list[int] = []
    with db.get_conn() as conn:
        rows = conn.execute(
            f"SELECT * FROM long_term_memories {where_sql}", params
        ).fetchall()
        for row in rows:
            mem = dict(row)
            last_dt = time_utils.parse_local_str(
                mem.get("last_accessed_at") or mem.get("updated_at") or mem.get("created_at")
            )
            if last_dt is None:
                continue
            age_days = max(0.0, (cur - last_dt).total_seconds() / 86400.0)
            if age_days < min_age_days:
                continue
            if compute_vitality(mem, cur) < archive_threshold:
                archived_ids.append(int(mem["id"]))

        if archived_ids:
            cur_str = _now_str(cur)
            placeholders = ",".join("?" for _ in archived_ids)
            conn.execute(
                f"UPDATE long_term_memories SET status = 'archived', updated_at = ? WHERE id IN ({placeholders})",
                [cur_str, *archived_ids],
            )

    if archived_ids:
        process_manager.add_log(
            "brain", f"[MEMORY] 生命周期维护：自然衰减归档 {len(archived_ids)} 条冷记忆"
        )
    return {"archived_count": len(archived_ids)}
