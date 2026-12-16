"""Pydantic schemas and shared protocol enums for the /v1/* API and WS bus."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


class ActionEnum(str, Enum):
    NEUTRAL = "neutral"
    HAPPY = "happy"
    ANGRY = "angry"
    TSUNDERE = "tsundere"
    SLEEPY = "sleepy"
    SHY = "shy"
    SAD = "sad"
    SURPRISED = "surprised"
    THINKING = "thinking"
    SLEEP = "sleep"


class RiskLevel(str, Enum):
    SAFE = "safe"
    CONFIRM = "confirm"


class ImageAttachment(BaseModel):
    data_b64: str
    mime_type: str = "image/png"
    filename: str = "image.png"


class ChatRequest(BaseModel):
    user_id: str = "owner"
    channel: str = "web"
    persona_id: Optional[str] = None
    message: str = ""
    images: list[ImageAttachment] = Field(default_factory=list)
    context: dict[str, Any] = Field(default_factory=dict)
    stream: bool = False
    input_is_voice: bool = False


class ToolTraceItem(BaseModel):
    tool: str
    status: str
    summary: str = ""


class PendingApprovalItem(BaseModel):
    id: int
    tool_name: str
    target_device_id: str = ""
    summary: str
    status: str = "pending"


class ChatResponse(BaseModel):
    ok: bool = True
    reply: str
    action: ActionEnum = ActionEnum.NEUTRAL
    emotion: dict[str, Any] = Field(default_factory=dict)
    emotion_debug: dict[str, Any] = Field(default_factory=dict)
    voice_hint: dict[str, Any] = Field(default_factory=dict)
    attachments: list[dict[str, Any]] = Field(default_factory=list)
    pending_approvals: list[PendingApprovalItem] = Field(default_factory=list)
    tool_trace: list[ToolTraceItem] = Field(default_factory=list)
    message_id: Optional[int] = None
    usage: dict[str, Any] = Field(default_factory=dict)


class EventRequest(BaseModel):
    user_id: str = "owner"
    channel: str = "unknown"
    device_id: str = ""
    event_type: str
    payload: dict[str, Any] = Field(default_factory=dict)
    timestamp: Optional[str] = None


class DesktopPerceptionRequest(BaseModel):
    user_id: str = "owner"
    persona_id: str = "default"
    device_id: str = ""
    device_name: str = ""
    platform: str = "Windows"
    process_name: str = ""
    window_title: str = ""
    idle_seconds: float = 0.0
    status: str = ""
    is_private: bool = False
    battery_pct: Optional[int] = None
    charging: Optional[bool] = None
    timestamp: Optional[str] = None


class DeviceCapabilitySchema(BaseModel):
    name: str
    description: str = ""
    parameters: dict[str, Any] = Field(
        default_factory=lambda: {"type": "object", "properties": {}}
    )
    risk: RiskLevel = RiskLevel.SAFE


class WsAuthFrame(BaseModel):
    type: Literal["auth"] = "auth"
    token: str = ""
    user_id: str = "owner"
    channel: str = "ws"
    device_id: str = ""
    device_name: str = ""
    device_type: str = ""
    platform: str = ""
    topics: list[str] = Field(default_factory=lambda: ["*"])
    capabilities: list[DeviceCapabilitySchema] = Field(default_factory=list)


class WsRegisterCapabilitiesFrame(BaseModel):
    type: Literal["register_capabilities"] = "register_capabilities"
    device_id: str
    device_name: str = ""
    device_type: str = ""
    platform: str = ""
    capabilities: list[DeviceCapabilitySchema] = Field(default_factory=list)


class WsInvokeResultFrame(BaseModel):
    type: Literal["invoke_result"] = "invoke_result"
    request_id: str
    ok: bool = True
    result: Any = Field(default_factory=dict)
    error: str = ""


class WsApprovalDecisionFrame(BaseModel):
    type: Literal["approval_decision"] = "approval_decision"
    approval_id: int
    approve: bool


class WsServerEvent(BaseModel):
    type: str
    event_id: str
    ts: str
    user_id: str
    channel: Optional[str] = None
    payload: dict[str, Any] = Field(default_factory=dict)


class StatePatchRequest(BaseModel):
    user_id: str = "owner"
    persona_id: Optional[str] = None
    timezone: Optional[str] = None
    city: Optional[str] = None
    sleep_mode: Optional[bool] = None
    proactive_enabled: Optional[bool] = None
    memory_enabled: Optional[bool] = None
    reset_emotion: bool = False
    reset_life: bool = False


class MemoryCreateRequest(BaseModel):
    user_id: str = "owner"
    persona_id: Optional[str] = None
    content: str
    category: str = "fact"
    keywords: str | list[str] = ""
    importance: float = 0.7
    source_excerpt: str = ""
    status: str = "active"


class MemoryUpdateRequest(BaseModel):
    user_id: str = "owner"
    persona_id: Optional[str] = None
    content: Optional[str] = None
    category: Optional[str] = None
    keywords: str | list[str] | None = None
    importance: Optional[float] = None
    source_excerpt: Optional[str] = None
    status: Optional[str] = None


class MemoryRecallRequest(BaseModel):
    user_id: str = "owner"
    persona_id: Optional[str] = None
    query: str
    top_k: int = 5


class ReminderCreateRequest(BaseModel):
    user_id: str = "owner"
    channel: str = "all"
    title: str
    delay_minutes: Optional[float] = None
    due_at: str = ""
    repeat_rule: str = "none"
    note: str = ""


class PersonaCreateRequest(BaseModel):
    id: str
    name: str
    system_prompt: str
    description: str = ""
    life_profile: str = ""
    existence_mode: str = "digital_ai"


class PersonaPatchRequest(BaseModel):
    name: Optional[str] = None
    system_prompt: Optional[str] = None
    description: Optional[str] = None
    life_profile: Optional[str] = None
    existence_mode: Optional[str] = None


class ApprovalDecisionRequest(BaseModel):
    user_id: str = "owner"
    channel: str = "web"
    approve: bool


class TtsRequest(BaseModel):
    text: str
    format: str = "mp3"
    voice: Optional[str] = None
    provider: Optional[str] = None


class AuthRegisterRequest(BaseModel):
    username: str
    password: str
    invite_code: str
    timezone: Optional[str] = None
    device_name: str = "Web Client"


class AuthLoginRequest(BaseModel):
    username: str
    password: str
    device_name: str = "Web Client"


class PairCreateRequest(BaseModel):
    user_id: Optional[str] = None
    scopes: list[str] = Field(default_factory=lambda: ["perception:write"])
    ttl_seconds: int = 180


class PairExchangeRequest(BaseModel):
    code: str
    device_name: str = "Desktop Probe"


class InviteCreateRequest(BaseModel):
    code: Optional[str] = None
    max_uses: int = 1
    expires_in_hours: Optional[float] = None
