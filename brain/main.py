from contextlib import asynccontextmanager
from datetime import timedelta
from typing import Literal, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel

load_dotenv()

from brain import chat_store, db, llm
from brain.process_manager import process_manager
from brain.webui_api import register_webui
from brain.webui_store import get_cooldown_minutes

COOLDOWN_MINUTES = 10


@asynccontextmanager
async def lifespan(_: FastAPI):
    db.init_db()
    chat_store.init_chat_db()
    yield


app = FastAPI(title="Yui-Core Brain", version="0.1.0", lifespan=lifespan)
register_webui(app)


@app.middleware("http")
async def add_utf8_charset(request: Request, call_next):
    response = await call_next(request)
    if response.headers.get("content-type", "").lower() == "application/json":
        response.headers["content-type"] = "application/json; charset=utf-8"
    return response


class HeartbeatPayload(BaseModel):
    process_name: str
    window_title: str
    timestamp: Optional[str] = None


class EventPayload(BaseModel):
    event: Literal["USER_LEFT_PC", "USER_RETURNED_PC"]
    idle_seconds: int = 0
    timestamp: Optional[str] = None


class GreetPayload(BaseModel):
    channel_name: str = "private-room"
    timestamp: Optional[str] = None
    force: bool = False


class ChatPayload(BaseModel):
    message: str
    source: str = "webui"
    channel_name: str = ""


@app.get("/health")
def health():
    return {"ok": True, "state": db.get_user_state()}


@app.post("/pc/heartbeat")
def pc_heartbeat(payload: HeartbeatPayload):
    ts = payload.timestamp or db.to_iso_utc()
    db.log_activity(payload.process_name, payload.window_title, ts)
    return {"ok": True}


@app.post("/pc/event")
def pc_event(payload: EventPayload):
    ts = payload.timestamp or db.to_iso_utc()
    if payload.event == "USER_LEFT_PC":
        db.set_user_away(ts)
        logs = db.get_recent_activities(minutes=60)
        summary = llm.summarize_activities(logs) if logs else ""
        if summary:
            db.add_memory(summary, memory_type="short_term", created_at=ts)
        return {"ok": True, "summary": summary}

    db.set_user_returned(ts)
    return {"ok": True, "summary": ""}


@app.post("/voice/greet")
def voice_greet(payload: GreetPayload):
    now = db.now_utc()
    ts = payload.timestamp or db.to_iso_utc(now)
    state = db.get_user_state()

    cooldown = get_cooldown_minutes(COOLDOWN_MINUTES)
    if not payload.force and cooldown > 0 and state.get("last_greeted_at"):
        last_greet = db.parse_iso_utc(state["last_greeted_at"])
        if now - last_greet < timedelta(minutes=cooldown):
            return {"should_speak": False, "reason": "cooldown", "text": ""}

    latest_mem = db.get_latest_short_term_memory(minutes=60)
    summary = latest_mem["content"] if latest_mem else None
    recent_logs = [] if summary else db.get_recent_activities(minutes=60)

    greeting = llm.generate_greeting(summary, recent_logs, payload.channel_name)
    db.update_last_greeted(ts)

    return {"should_speak": True, "reason": "ok", "text": greeting}


@app.post("/chat")
def chat_endpoint(payload: ChatPayload):
    user_text = payload.message.strip()
    if not user_text:
        raise HTTPException(status_code=400, detail="消息不能为空")

    latest_mem = db.get_latest_short_term_memory(minutes=60)
    summary = latest_mem["content"] if latest_mem else None
    recent_logs = db.get_recent_activities(minutes=30)
    history = chat_store.get_recent_messages(limit=20)

    try:
        reply = llm.generate_chat_reply(
            user_message=user_text,
            history=history,
            summary=summary,
            recent_logs=recent_logs,
            source=payload.source,
        )
    except Exception as exc:
        process_manager.add_log("brain", f"[CHAT ERROR] {exc}")
        raise HTTPException(status_code=500, detail=f"生成回复失败: {exc}")

    if not reply:
        reply = "（刚才走神了一下，你再说一遍？）"

    user_msg = chat_store.add_message("user", user_text, source=payload.source)
    bot_msg = chat_store.add_message("assistant", reply, source=payload.source)
    process_manager.add_log("brain", f"[CHAT:{payload.source}] 你: {user_text}")
    process_manager.add_log("brain", f"[CHAT:{payload.source}] AI: {reply}")

    return {"ok": True, "reply": reply, "user_message": user_msg, "assistant_message": bot_msg}


@app.get("/chat/history")
def chat_history(limit: int = 50):
    return {"messages": chat_store.get_recent_messages(limit=min(max(1, limit), 200))}


@app.post("/chat/clear")
def chat_clear():
    chat_store.clear_messages()
    process_manager.add_log("brain", "[CHAT] 已清空对话记忆")
    return {"ok": True}