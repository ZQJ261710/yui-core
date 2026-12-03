import json
import re
from datetime import timedelta
from typing import Any, Optional

from brain import db, llm, pc_tools, reminder_engine, time_utils, webui_store
from brain.computer_use import computer_use_engine
from brain.process_manager import process_manager
from brain.webui_store import get_agent_config

APPROVE_TOKENS = {
    "确认",
    "确认执行",
    "同意",
    "执行",
    "批准",
    "好",
    "好的",
    "可以",
    "行",
    "准了",
    "ok",
    "yes",
    "y",
    "!approve",
}

REJECT_TOKENS = {
    "取消",
    "拒绝",
    "算了",
    "不要",
    "不用了",
    "不行",
    "停止",
    "no",
    "n",
    "!deny",
}


def init_agent_db() -> None:
    with db.get_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS agent_actions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                tool_name TEXT NOT NULL,
                tool_group TEXT NOT NULL,
                risk TEXT NOT NULL,
                summary TEXT NOT NULL,
                args_json TEXT NOT NULL,
                status TEXT NOT NULL,
                result_json TEXT NOT NULL DEFAULT '',
                source TEXT NOT NULL DEFAULT 'webui',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_agent_actions_status
            ON agent_actions (status, id);
            """
        )


def _now_str() -> str:
    return time_utils.now_local().strftime("%Y-%m-%d %H:%M:%S")


def _safe_json_loads(raw: Any, default: Any) -> Any:
    if not raw or not isinstance(raw, str):
        return default
    try:
        return json.loads(raw)
    except Exception:
        return default


def _row_to_dict(row: Any) -> dict[str, Any]:
    data = dict(row)
    data["args"] = _safe_json_loads(data.get("args_json"), {})
    data["result"] = _safe_json_loads(data.get("result_json"), {})
    return data


def expire_stale_pending(ttl_minutes: int = 5) -> int:
    init_agent_db()
    now = time_utils.now_local()
    cutoff = (now - timedelta(minutes=ttl_minutes)).strftime("%Y-%m-%d %H:%M:%S")
    now_s = now.strftime("%Y-%m-%d %H:%M:%S")
    with db.get_conn() as conn:
        cur = conn.execute(
            """
            UPDATE agent_actions
            SET status = 'expired', updated_at = ?
            WHERE status = 'pending' AND created_at < ?
            """,
            (now_s, cutoff),
        )
        return int(cur.rowcount or 0)


def list_actions(limit: int = 30, status: str = "all") -> list[dict[str, Any]]:
    expire_stale_pending()
    sql = "SELECT * FROM agent_actions"
    params: list[Any] = []
    if status and status != "all":
        sql += " WHERE status = ?"
        params.append(status)
    sql += " ORDER BY id DESC LIMIT ?"
    params.append(max(1, min(limit, 200)))
    with db.get_conn() as conn:
        rows = conn.execute(sql, params).fetchall()
    return [_row_to_dict(r) for r in rows]


def get_action(action_id: int) -> Optional[dict[str, Any]]:
    init_agent_db()
    with db.get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM agent_actions WHERE id = ?", (action_id,)
        ).fetchone()
    return _row_to_dict(row) if row else None


def get_latest_pending_action() -> Optional[dict[str, Any]]:
    expire_stale_pending()
    with db.get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM agent_actions WHERE status = 'pending' ORDER BY id DESC LIMIT 1"
        ).fetchone()
    return _row_to_dict(row) if row else None


def parse_confirmation_intent(user_text: str) -> Optional[str]:
    clean = re.sub(r"[\s，。！？!?,.\"'`~～]+", "", (user_text or "").strip().lower())
    if not clean:
        return None
    if clean in APPROVE_TOKENS:
        return "approve"
    if clean in REJECT_TOKENS:
        return "reject"
    return None


def _create_reminder(args: dict[str, Any], _cfg: dict[str, Any]) -> dict[str, Any]:
    try:
        row = reminder_engine.create_reminder(
            title=args.get("title", ""),
            delay_minutes=args.get("delay_minutes"),
            due_at=args.get("due_at", ""),
            repeat_rule=args.get("repeat_rule", "none"),
            note=args.get("note", ""),
        )
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}
    return {"ok": True, "reminder": row}


def _list_reminders(args: dict[str, Any], _cfg: dict[str, Any]) -> dict[str, Any]:
    return {
        "ok": True,
        "reminders": reminder_engine.list_reminders(status=args.get("status", "pending")),
    }


def _cancel_reminder(args: dict[str, Any], _cfg: dict[str, Any]) -> dict[str, Any]:
    try:
        row = reminder_engine.cancel_reminder(int(args["reminder_id"]))
    except (KeyError, ValueError) as exc:
        return {"ok": False, "error": str(exc)}
    return {"ok": True, "reminder": row}


def _start_computer_use(
    args: dict[str, Any], _cfg: dict[str, Any], *, source: str = "webui"
) -> dict[str, Any]:
    task = computer_use_engine.start_task(
        str(args["goal"]), source=source, max_steps=int(args.get("max_steps", 12)), wait_seconds=20.0
    )
    attachments = []
    if screenshot_url := task.get("screenshot_url"):
        filename = screenshot_url.rsplit("/", 1)[-1]
        attachments.append(
            {
                "type": "image",
                "path": str(pc_tools.SCREENSHOT_DIR / filename),
                "filename": filename,
                "url": screenshot_url,
            }
        )
    return {
        "ok": task["status"] in ("completed", "running", "awaiting_confirmation"),
        "task": task,
        "summary": task.get("final_summary") or f"桌面自主任务状态：{task.get('status')}",
        "attachments": attachments,
    }


def _double_click(args: dict[str, Any], _cfg: dict[str, Any]) -> dict[str, Any]:
    return pc_tools.gui_double_click(int(args["x"]), int(args["y"]), str(args.get("button", "left")))


def _move_mouse(args: dict[str, Any], _cfg: dict[str, Any]) -> dict[str, Any]:
    return pc_tools.gui_mouse_move(int(args["x"]), int(args["y"]))


def _drag_mouse(args: dict[str, Any], _cfg: dict[str, Any]) -> dict[str, Any]:
    return pc_tools.gui_mouse_drag(
        int(args["x1"]),
        int(args["y1"]),
        int(args["x2"]),
        int(args["y2"]),
        str(args.get("button", "left")),
        int(args.get("duration_ms", 260)),
    )


def _wait_for_gui(args: dict[str, Any], _cfg: dict[str, Any]) -> dict[str, Any]:
    return pc_tools.gui_wait(float(args.get("seconds", 1.0)))


_AGENT_TOOLS: dict[str, dict[str, Any]] = {
    "yui_create_reminder": {
        "name": "yui_create_reminder",
        "group": "system",
        "risk": "safe",
        "label": "设置提醒",
        "description": "设置提醒。请提供延迟分钟数或本地提醒时间。",
        "parameters": {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "delay_minutes": {"type": "number"},
                "due_at": {"type": "string", "description": "本地时间 YYYY-MM-DD HH:MM 或 HH:MM"},
                "repeat_rule": {
                    "type": "string",
                    "enum": ["none", "daily", "weekdays", "weekly"],
                    "default": "none",
                },
                "note": {"type": "string"},
            },
            "required": ["title"],
        },
        "handler": _create_reminder,
    },
    "yui_list_reminders": {
        "name": "yui_list_reminders",
        "group": "system",
        "risk": "safe",
        "label": "查看提醒",
        "description": "按状态列出提醒，默认列出待触发的提醒。",
        "parameters": {
            "type": "object",
            "properties": {
                "status": {
                    "type": "string",
                    "enum": ["pending", "fired", "cancelled", "all"],
                    "default": "pending",
                },
            },
            "required": [],
        },
        "handler": _list_reminders,
    },
    "yui_cancel_reminder": {
        "name": "yui_cancel_reminder",
        "group": "system",
        "risk": "safe",
        "label": "取消提醒",
        "description": "按提醒 ID 取消提醒。",
        "parameters": {
            "type": "object",
            "properties": {"reminder_id": {"type": "integer"}},
            "required": ["reminder_id"],
        },
        "handler": _cancel_reminder,
    },
    "pc_computer_use": {
        "name": "pc_computer_use",
        "group": "gui",
        "risk": "medium",
        "label": "执行桌面自主任务",
        "description": "观察桌面画面并自主完成需要多步操作的任务。",
        "parameters": {
            "type": "object",
            "properties": {
                "goal": {"type": "string", "description": "清楚说明要在桌面完成的任务及预期结果"},
                "max_steps": {"type": "integer", "default": 12},
            },
            "required": ["goal"],
        },
        "handler": _start_computer_use,
    },
    "gui_double_click": {
        "name": "gui_double_click",
        "group": "gui",
        "risk": "confirm",
        "label": "鼠标双击屏幕坐标",
        "description": "在指定物理屏幕像素坐标双击鼠标。",
        "parameters": {
            "type": "object",
            "properties": {
                "x": {"type": "integer"},
                "y": {"type": "integer"},
                "button": {"type": "string", "enum": ["left", "right", "middle"], "default": "left"},
            },
            "required": ["x", "y"],
        },
        "handler": _double_click,
    },
    "gui_mouse_move": {
        "name": "gui_mouse_move",
        "group": "gui",
        "risk": "safe",
        "label": "移动鼠标指针",
        "description": "将鼠标指针移到指定物理屏幕像素坐标。",
        "parameters": {
            "type": "object",
            "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}},
            "required": ["x", "y"],
        },
        "handler": _move_mouse,
    },
    "gui_mouse_drag": {
        "name": "gui_mouse_drag",
        "group": "gui",
        "risk": "confirm",
        "label": "拖动鼠标",
        "description": "按住鼠标按键，从 (x1, y1) 拖到 (x2, y2) 后松开，使用物理屏幕像素坐标。",
        "parameters": {
            "type": "object",
            "properties": {
                "x1": {"type": "integer"},
                "y1": {"type": "integer"},
                "x2": {"type": "integer"},
                "y2": {"type": "integer"},
                "button": {"type": "string", "enum": ["left", "right", "middle"], "default": "left"},
                "duration_ms": {"type": "integer", "default": 260},
            },
            "required": ["x1", "y1", "x2", "y2"],
        },
        "handler": _drag_mouse,
    },
    "gui_wait": {
        "name": "gui_wait",
        "group": "gui",
        "risk": "safe",
        "label": "等待界面变化",
        "description": "等待指定秒数，让桌面界面完成加载或更新。",
        "parameters": {
            "type": "object",
            "properties": {"seconds": {"type": "number", "default": 1.0}},
            "required": [],
        },
        "handler": _wait_for_gui,
    },
}


_PC_TOOL_DESCRIPTIONS = {
    "pc_open_app": (
        "启动 Windows 应用或打开本地文件/文件夹。支持中英文应用别名，例如微信/WeChat、QQ、"
        "网易云音乐/NetEase Cloud Music、Chrome、记事本/Notepad、计算器/Calc。"
        "可按名称自动从 Windows 开始菜单快捷方式和注册表 App Paths 查找已安装的应用。"
    ),
    "pc_screenshot": (
        "截取当前桌面画面，可发送给用户或在开启识图时分析。gui_mouse_click 使用物理屏幕像素坐标。"
        "从缩略图定位时，先把坐标从 width × height 缩放到 orig_width × orig_height，"
        "再分别加上 screen_left 和 screen_top。"
    ),
    "gui_type_text": (
        "通过 Win32 SendInput 向当前聚焦的窗口直接输入中文和其他 Unicode 文本，可选输入后按回车。"
    ),
    "gui_focus_window": (
        "按标题关键词匹配桌面窗口，若该窗口已最小化则先还原，再将其切换到前台。"
    ),
}


def get_active_tools() -> list[dict[str, Any]]:
    cfg = get_agent_config()
    if not cfg["enabled"]:
        return []
    schemas = pc_tools.get_openai_tool_schemas(cfg["groups"])
    for schema in schemas:
        function = schema["function"]
        if description := _PC_TOOL_DESCRIPTIONS.get(function["name"]):
            function["description"] = description
    for spec in _AGENT_TOOLS.values():
        if cfg["groups"].get(spec["group"], False):
            schemas.append(
                {
                    "type": "function",
                    "function": {
                        "name": spec["name"],
                        "description": spec["description"],
                        "parameters": spec["parameters"],
                    },
                }
            )
    return schemas


def _run_tool_now(
    spec: dict[str, Any], args: dict[str, Any], cfg: dict[str, Any], *, source: str = "webui"
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if spec["name"] == "pc_computer_use":
        result = spec["handler"](args, cfg, source=source)
        attachments = result.pop("attachments")
        return result, attachments

    raw_res = spec["handler"](args, cfg)
    res = dict(raw_res) if isinstance(raw_res, dict) else {"value": raw_res}

    attachments: list[dict[str, Any]] = []
    att = res.pop("_attachment", None)
    if isinstance(att, dict):
        attachments.append(att)

    question = str(res.pop("_question", "") or "").strip()

    if spec["name"] == "pc_screenshot" and att and att.get("path"):
        sw_cfg = webui_store.get_screen_watch_config()
        vision_on = bool(cfg.get("vision_enabled")) or (
            bool(sw_cfg.get("enabled")) and bool(sw_cfg.get("use_vision"))
        )
        if vision_on and llm.has_api_key():
            try:
                analysis = llm.analyze_image_with_vision(
                    att["path"],
                    question or "请简明描述这张电脑桌面截图里正在显示什么窗口和主要内容。",
                )
                res["vision_analysis"] = analysis
            except Exception as exc:
                res["vision_note"] = f"截图已保存并发送给用户，但当前模型暂不支持直接识图（{exc}）"
        else:
            res["vision_note"] = "截图已保存并发送给用户（当前未开启模型识图功能）"

    return res, attachments


def _insert_action(
    tool_name: str,
    tool_group: str,
    risk: str,
    summary: str,
    args: dict[str, Any],
    status: str,
    result: Optional[dict[str, Any]],
    source: str,
) -> dict[str, Any]:
    init_agent_db()
    now_s = _now_str()
    args_json = json.dumps(args, ensure_ascii=False)
    result_json = json.dumps(result or {}, ensure_ascii=False) if result is not None else ""
    with db.get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO agent_actions (
                tool_name, tool_group, risk, summary, args_json,
                status, result_json, source, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                tool_name,
                tool_group,
                risk,
                summary,
                args_json,
                status,
                result_json,
                source,
                now_s,
                now_s,
            ),
        )
        aid = int(cur.lastrowid)
    row = get_action(aid)
    assert row is not None
    return row


def _update_action_status(
    action_id: int, status: str, result: Optional[dict[str, Any]] = None
) -> dict[str, Any]:
    now_s = _now_str()
    result_json = json.dumps(result or {}, ensure_ascii=False) if result is not None else ""
    with db.get_conn() as conn:
        conn.execute(
            """
            UPDATE agent_actions
            SET status = ?, result_json = ?, updated_at = ?
            WHERE id = ?
            """,
            (status, result_json, now_s, action_id),
        )
    row = get_action(action_id)
    assert row is not None
    return row


def handle_tool_call(
    tool_name: str, args: dict[str, Any], source: str = "webui"
) -> dict[str, Any]:
    cfg = get_agent_config()
    if not cfg["enabled"]:
        return {
            "ok": False,
            "status": "blocked",
            "error": "电脑控制总开关当前已关闭，请先在 WebUI「电脑控制」页开启。",
            "attachments": [],
        }

    agent_spec = _AGENT_TOOLS.get(tool_name)
    spec = agent_spec or pc_tools.get_tool_spec(tool_name)
    if spec is None:
        return {
            "ok": False,
            "status": "error",
            "error": f"未知工具：{tool_name}",
            "attachments": [],
        }

    group = spec["group"]
    if not cfg["groups"].get(group, False):
        return {
            "ok": False,
            "status": "blocked",
            "error": f"能力组「{group}」当前已在 WebUI 权限配置中禁用。",
            "attachments": [],
        }

    clean_args = args if isinstance(args, dict) else {}
    if tool_name == "yui_create_reminder":
        summary = f"设置提醒：{clean_args.get('title', '')}"
    elif agent_spec:
        summary = spec["label"]
    else:
        summary = pc_tools.summarize_action(tool_name, clean_args)
    risk = spec["risk"]
    auth_mode = cfg["auth_mode"]

    if auth_mode == "tiered" and risk == "confirm":
        action_row = _insert_action(
            tool_name=tool_name,
            tool_group=group,
            risk=risk,
            summary=summary,
            args=clean_args,
            status="pending",
            result={"message": "等待用户确认"},
            source=source,
        )
        process_manager.add_log(
            "brain", f"[AGENT PENDING #{action_row['id']}] {summary}"
        )
        return {
            "ok": True,
            "status": "needs_confirmation",
            "action_id": action_row["id"],
            "summary": summary,
            "pending_action": {
                "id": action_row["id"],
                "tool_name": tool_name,
                "summary": summary,
                "status": "pending",
            },
            "message": f"该操作属于高风险动作（{summary}），请等待用户回复“确认”或点击批准按钮后再执行。",
            "attachments": [],
        }

    try:
        result, attachments = _run_tool_now(spec, clean_args, cfg, source=source)
        ok = True
        if tool_name == "pc_computer_use":
            ok = result["ok"]
            summary = result["summary"]
        status = "executed" if ok else "error"
        action_row = _insert_action(
            tool_name=tool_name,
            tool_group=group,
            risk=risk,
            summary=summary,
            args=clean_args,
            status=status,
            result=result,
            source=source,
        )
        outcome = "成功" if ok else "失败"
        process_manager.add_log("brain", f"[AGENT #{action_row['id']}] {summary} -> {outcome}")
        return {
            "ok": ok,
            "status": status,
            "action_id": action_row["id"],
            "summary": summary,
            "result": result,
            "attachments": attachments,
        }
    except Exception as exc:
        err_res = {"error": str(exc)}
        action_row = _insert_action(
            tool_name=tool_name,
            tool_group=group,
            risk=risk,
            summary=summary,
            args=clean_args,
            status="error",
            result=err_res,
            source=source,
        )
        process_manager.add_log(
            "brain", f"[AGENT ERROR #{action_row['id']}] {summary} -> {exc}"
        )
        return {
            "ok": False,
            "status": "error",
            "action_id": action_row["id"],
            "summary": summary,
            "error": str(exc),
            "attachments": [],
        }


def approve_action(action_id: int) -> dict[str, Any]:
    expire_stale_pending()
    action = get_action(action_id)
    if action is None:
        raise KeyError("未找到指定操作记录")
    if action["status"] != "pending":
        raise ValueError(f"该操作当前状态为「{action['status']}」，无法重复批准")

    spec = _AGENT_TOOLS.get(action["tool_name"]) or pc_tools.get_tool_spec(action["tool_name"])
    if spec is None:
        updated = _update_action_status(action_id, "error", {"error": "工具已不存在"})
        return {"ok": False, "action": updated, "result": {"error": "工具已不存在"}, "attachments": []}

    cfg = get_agent_config()
    try:
        result, attachments = _run_tool_now(spec, action["args"], cfg)
        updated = _update_action_status(action_id, "executed", result)
        process_manager.add_log("brain", f"[AGENT APPROVED #{action_id}] {action['summary']} -> 成功")
        return {"ok": True, "action": updated, "result": result, "attachments": attachments}
    except Exception as exc:
        err_res = {"error": str(exc)}
        updated = _update_action_status(action_id, "error", err_res)
        process_manager.add_log("brain", f"[AGENT APPROVED #{action_id}] {action['summary']} -> 失败: {exc}")
        return {"ok": False, "action": updated, "result": err_res, "attachments": []}


def reject_action(action_id: int) -> dict[str, Any]:
    expire_stale_pending()
    action = get_action(action_id)
    if action is None:
        raise KeyError("未找到指定操作记录")
    if action["status"] != "pending":
        raise ValueError(f"该操作当前状态为「{action['status']}」，无法取消")

    updated = _update_action_status(action_id, "rejected", {"message": "用户已取消"})
    process_manager.add_log("brain", f"[AGENT REJECTED #{action_id}] {action['summary']}")
    return {"ok": True, "action": updated, "result": {"rejected": True}, "attachments": []}
