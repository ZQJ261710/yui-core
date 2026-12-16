"""Async event bus, WebSocket fan-out, and Layer-2 dynamic device RPC registry."""

from __future__ import annotations

import asyncio
import inspect
import logging
import uuid
from collections import deque
from dataclasses import dataclass, field
from itertools import islice
from threading import RLock
from typing import Any, Callable, Iterable, Optional

from kernel import time_utils
from kernel.schemas import DeviceCapabilitySchema

_LOGGER = logging.getLogger(__name__)


def _enqueue_bounded(
    queue: asyncio.Queue[Optional[dict[str, Any]]],
    item: Optional[dict[str, Any]],
) -> None:
    if queue.full():
        try:
            queue.get_nowait()
        except asyncio.QueueEmpty:
            pass
    try:
        queue.put_nowait(item)
    except asyncio.QueueFull:
        pass


@dataclass(slots=True)
class WsConnection:
    conn_id: str
    user_id: str
    channel: str
    device_id: str
    topics: set[str]
    queue: asyncio.Queue[Optional[dict[str, Any]]]
    loop: asyncio.AbstractEventLoop
    connected_at: str = field(default_factory=time_utils.to_iso_utc)


@dataclass(slots=True)
class OnlineDeviceRecord:
    conn_id: str
    user_id: str
    device_id: str
    device_name: str
    device_type: str
    platform: str
    capabilities: dict[str, DeviceCapabilitySchema]
    registered_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "conn_id": self.conn_id,
            "user_id": self.user_id,
            "device_id": self.device_id,
            "device_name": self.device_name,
            "device_type": self.device_type,
            "platform": self.platform,
            "registered_at": self.registered_at,
            "capabilities": [
                {
                    "name": cap.name,
                    "description": cap.description,
                    "parameters": cap.parameters,
                    "risk": cap.risk.value,
                }
                for cap in sorted(self.capabilities.values(), key=lambda c: c.name)
            ],
        }


class DeviceCapabilityRegistry:
    """Manage Layer-2 dynamic device capabilities and WS reverse RPC calls."""

    def __init__(self, bus: "EventBus") -> None:
        self._bus = bus
        self._lock = RLock()
        self._devices: dict[tuple[str, str], OnlineDeviceRecord] = {}
        self._conn_devices: dict[str, set[tuple[str, str]]] = {}
        self._pending_rpcs: dict[
            str, tuple[str, asyncio.AbstractEventLoop, asyncio.Future[dict[str, Any]]]
        ] = {}

    def register_capabilities(
        self,
        conn_id: str,
        user_id: str,
        device_id: str,
        capabilities: Iterable[DeviceCapabilitySchema | dict[str, Any]],
        *,
        device_name: str = "",
        device_type: str = "",
        platform: str = "",
    ) -> dict[str, Any]:
        clean_user = (user_id or "").strip()
        clean_device = (device_id or "").strip()
        if not clean_user or not clean_device:
            raise ValueError("user_id and device_id are required to register capabilities")

        cap_map: dict[str, DeviceCapabilitySchema] = {}
        for item in capabilities:
            cap = (
                item
                if isinstance(item, DeviceCapabilitySchema)
                else DeviceCapabilitySchema.model_validate(item)
            )
            name = cap.name.strip()
            if not name:
                continue
            if name != cap.name:
                cap = cap.model_copy(update={"name": name})
            cap_map[name] = cap

        key = (clean_user, clean_device)
        now_iso = time_utils.to_iso_utc()
        record = OnlineDeviceRecord(
            conn_id=conn_id,
            user_id=clean_user,
            device_id=clean_device,
            device_name=(device_name or "").strip() or clean_device,
            device_type=(device_type or "").strip(),
            platform=(platform or "").strip(),
            capabilities=cap_map,
            registered_at=now_iso,
        )

        stale_rpcs: list[tuple[asyncio.AbstractEventLoop, asyncio.Future[dict[str, Any]]]] = []
        with self._lock:
            existing = self._devices.get(key)
            if existing is not None and existing.conn_id != conn_id:
                old_keys = self._conn_devices.get(existing.conn_id)
                if old_keys is not None:
                    old_keys.discard(key)
                for req_id, (rpc_conn_id, rpc_loop, fut) in list(self._pending_rpcs.items()):
                    if rpc_conn_id == existing.conn_id:
                        self._pending_rpcs.pop(req_id, None)
                        stale_rpcs.append((rpc_loop, fut))
            self._devices[key] = record
            self._conn_devices.setdefault(conn_id, set()).add(key)

        for rpc_loop, fut in stale_rpcs:
            self._fail_future(rpc_loop, fut, ConnectionError("Device reconnected on a new session"))

        return record.to_dict()

    def unregister_connection(self, conn_id: str) -> list[str]:
        removed_device_ids: list[str] = []
        failed_rpcs: list[tuple[asyncio.AbstractEventLoop, asyncio.Future[dict[str, Any]]]] = []

        with self._lock:
            keys = self._conn_devices.pop(conn_id, set())
            for key in keys:
                rec = self._devices.get(key)
                if rec is not None and rec.conn_id == conn_id:
                    del self._devices[key]
                    removed_device_ids.append(key[1])
            for req_id, (rpc_conn_id, rpc_loop, fut) in list(self._pending_rpcs.items()):
                if rpc_conn_id == conn_id:
                    self._pending_rpcs.pop(req_id, None)
                    failed_rpcs.append((rpc_loop, fut))

        for rpc_loop, fut in failed_rpcs:
            self._fail_future(rpc_loop, fut, ConnectionError("Device disconnected"))

        return sorted(removed_device_ids)

    def list_online_devices(self, user_id: str) -> list[dict[str, Any]]:
        clean_user = (user_id or "").strip()
        with self._lock:
            records = [
                rec.to_dict()
                for (uid, _), rec in sorted(self._devices.items(), key=lambda item: item[0][1])
                if uid == clean_user
            ]
        return records

    def get_device(self, user_id: str, device_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            rec = self._devices.get(((user_id or "").strip(), (device_id or "").strip()))
            return rec.to_dict() if rec is not None else None

    def get_capability(
        self, user_id: str, device_id: str, capability_name: str
    ) -> Optional[DeviceCapabilitySchema]:
        with self._lock:
            rec = self._devices.get(((user_id or "").strip(), (device_id or "").strip()))
            if rec is None:
                return None
            return rec.capabilities.get((capability_name or "").strip())

    def format_online_capabilities_context(self, user_id: str) -> str:
        """Render a compact passive device capability index for trailing injection ONLY."""
        devices = self.list_online_devices(user_id)
        if not devices:
            return ""
        lines = [
            "[当前在线设备与动态能力]（被动索引：仅当用户明确提出对应操作需求时调用 invoke_device_action；日常闲聊严禁主动推销、提及或暗示这些功能）"
        ]
        for dev in devices:
            label = f"{dev['device_name']} ({dev['device_id']})"
            caps = dev.get("capabilities") or []
            if not caps:
                lines.append(f"- {label}: 在线（无注册能力）")
                continue
            cap_bits: list[str] = []
            for cap in caps:
                params = cap.get("parameters") or {}
                props = params.get("properties") if isinstance(params, dict) else {}
                arg_specs: list[str] = []
                if isinstance(props, dict):
                    for k in sorted(props.keys()):
                        prop = props.get(k)
                        enum_vals = prop.get("enum") if isinstance(prop, dict) else None
                        if isinstance(enum_vals, list) and enum_vals:
                            arg_specs.append(f"{k}={'|'.join(str(v) for v in enum_vals[:8])}")
                        else:
                            arg_specs.append(str(k))
                args_hint = f"({', '.join(arg_specs)})" if arg_specs else ""
                cap_bits.append(f"{cap['name']} [{cap['risk']}]{args_hint}")
            lines.append(f"- {label}: {'; '.join(cap_bits)}")
        return "\n".join(lines)

    async def invoke_device_action(
        self,
        user_id: str,
        device_id: str,
        capability: str,
        arguments: Optional[dict[str, Any]] = None,
        *,
        timeout_sec: float = 30.0,
    ) -> dict[str, Any]:
        clean_user = (user_id or "").strip()
        clean_device = (device_id or "").strip()
        clean_cap = (capability or "").strip()

        with self._lock:
            rec = self._devices.get((clean_user, clean_device))
            if rec is None:
                return {
                    "ok": False,
                    "error": f"Device '{clean_device}' is offline for user '{clean_user}'",
                }
            if clean_cap not in rec.capabilities:
                return {
                    "ok": False,
                    "error": f"Device '{clean_device}' does not expose capability '{clean_cap}'",
                }
            target_conn_id = rec.conn_id

        loop = asyncio.get_running_loop()
        request_id = uuid.uuid4().hex
        future: asyncio.Future[dict[str, Any]] = loop.create_future()

        with self._lock:
            # Re-verify connection is still mapped before dispatching.
            rec_check = self._devices.get((clean_user, clean_device))
            if rec_check is None or rec_check.conn_id != target_conn_id:
                return {"ok": False, "error": f"Device '{clean_device}' disconnected before dispatch"}
            self._pending_rpcs[request_id] = (target_conn_id, loop, future)

        envelope = {
            "type": "device_invoke",
            "event_id": uuid.uuid4().hex,
            "ts": time_utils.to_iso_utc(),
            "user_id": clean_user,
            "channel": "ws",
            "payload": {
                "request_id": request_id,
                "device_id": clean_device,
                "capability": clean_cap,
                "arguments": arguments if isinstance(arguments, dict) else {},
            },
        }

        if not self._bus.send_to_connection(target_conn_id, envelope):
            with self._lock:
                self._pending_rpcs.pop(request_id, None)
            return {"ok": False, "error": f"Device '{clean_device}' WebSocket connection is unavailable"}

        try:
            return await asyncio.wait_for(future, timeout=max(0.05, float(timeout_sec)))
        except TimeoutError:
            return {
                "ok": False,
                "error": f"Device action '{clean_cap}' on '{clean_device}' timed out after {timeout_sec}s",
            }
        except ConnectionError as exc:
            return {"ok": False, "error": str(exc)}
        finally:
            with self._lock:
                self._pending_rpcs.pop(request_id, None)

    def resolve_invoke_result(
        self,
        conn_id: str,
        request_id: str,
        *,
        ok: bool,
        result: Any = None,
        error: str = "",
    ) -> bool:
        with self._lock:
            entry = self._pending_rpcs.get(request_id)
            if entry is None:
                return False
            expected_conn_id, rpc_loop, future = entry
            if expected_conn_id != conn_id:
                return False
            self._pending_rpcs.pop(request_id, None)

        payload = {
            "ok": bool(ok),
            "result": result if result is not None else {},
            "error": (error or "").strip(),
        }

        def _set() -> None:
            if not future.done():
                future.set_result(payload)

        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None

        if running is rpc_loop:
            _set()
        else:
            try:
                rpc_loop.call_soon_threadsafe(_set)
            except RuntimeError:
                pass
        return True

    @staticmethod
    def _fail_future(
        rpc_loop: asyncio.AbstractEventLoop,
        future: asyncio.Future[dict[str, Any]],
        exc: BaseException,
    ) -> None:
        def _set() -> None:
            if not future.done():
                future.set_exception(exc)

        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None

        if running is rpc_loop:
            _set()
        else:
            try:
                rpc_loop.call_soon_threadsafe(_set)
            except RuntimeError:
                pass


class EventBus:
    """Thread-safe async event bus with per-user WebSocket fan-out and bounded history."""

    def __init__(self, *, queue_maxsize: int = 128, history_maxlen: int = 200) -> None:
        self._lock = RLock()
        self._queue_maxsize = max(8, int(queue_maxsize))
        self._history: deque[dict[str, Any]] = deque(maxlen=max(10, int(history_maxlen)))
        self._subscribers: dict[str, dict[object, Callable[[dict[str, Any]], Any]]] = {}
        self._ws_connections: dict[str, WsConnection] = {}
        self.devices = DeviceCapabilityRegistry(self)

    def connect_ws(
        self,
        user_id: str,
        *,
        channel: str = "ws",
        device_id: str = "",
        topics: Optional[Iterable[str]] = None,
        loop: Optional[asyncio.AbstractEventLoop] = None,
    ) -> WsConnection:
        clean_user = (user_id or "").strip() or "owner"
        target_loop = loop or asyncio.get_running_loop()
        topic_set = {t.strip() for t in (topics or ("*",)) if isinstance(t, str) and t.strip()}
        if not topic_set:
            topic_set = {"*"}
        conn = WsConnection(
            conn_id=uuid.uuid4().hex,
            user_id=clean_user,
            channel=(channel or "ws").strip() or "ws",
            device_id=(device_id or "").strip(),
            topics=topic_set,
            queue=asyncio.Queue(maxsize=self._queue_maxsize),
            loop=target_loop,
        )
        with self._lock:
            self._ws_connections[conn.conn_id] = conn
        return conn

    def disconnect_ws(self, conn_id: str) -> list[str]:
        with self._lock:
            conn = self._ws_connections.pop(conn_id, None)
        removed_devices = self.devices.unregister_connection(conn_id)
        if conn is not None:
            self._deliver_to_conn(conn, None)
        return removed_devices

    def has_online_ws(self, user_id: str) -> bool:
        clean_user = (user_id or "").strip()
        with self._lock:
            return any(conn.user_id == clean_user for conn in self._ws_connections.values())

    def list_online_ws(self, user_id: Optional[str] = None) -> list[dict[str, Any]]:
        clean_user = (user_id or "").strip() if user_id is not None else None
        with self._lock:
            conns = [
                {
                    "conn_id": conn.conn_id,
                    "user_id": conn.user_id,
                    "channel": conn.channel,
                    "device_id": conn.device_id,
                    "topics": sorted(conn.topics),
                    "connected_at": conn.connected_at,
                }
                for conn in self._ws_connections.values()
                if clean_user is None or conn.user_id == clean_user
            ]
        return conns

    def send_to_connection(self, conn_id: str, event: dict[str, Any]) -> bool:
        with self._lock:
            conn = self._ws_connections.get(conn_id)
        if conn is None:
            return False
        return self._deliver_to_conn(conn, event)

    def subscribe(
        self, topic: str, callback: Callable[[dict[str, Any]], Any]
    ) -> Callable[[], None]:
        token = object()
        with self._lock:
            bucket = self._subscribers.setdefault(topic, {})
            bucket[token] = callback

        def unsubscribe() -> None:
            with self._lock:
                bucket = self._subscribers.get(topic)
                if bucket is not None:
                    bucket.pop(token, None)
                    if not bucket:
                        self._subscribers.pop(topic, None)

        return unsubscribe

    def publish(
        self,
        event_type: str,
        payload: Optional[dict[str, Any]] = None,
        *,
        user_id: str,
        channel: Optional[str] = None,
    ) -> dict[str, Any]:
        clean_user = (user_id or "").strip() or "owner"
        envelope: dict[str, Any] = {
            "type": event_type,
            "event_id": uuid.uuid4().hex,
            "ts": time_utils.to_iso_utc(),
            "user_id": clean_user,
            "channel": channel,
            "payload": payload if payload is not None else {},
        }

        with self._lock:
            self._history.append(envelope)
            callbacks = list(self._subscribers.get(event_type, {}).values())
            if event_type != "*":
                callbacks.extend(self._subscribers.get("*", {}).values())
            targets = [
                conn
                for conn in self._ws_connections.values()
                if conn.user_id == clean_user
                and ("*" in conn.topics or event_type in conn.topics)
            ]

        for conn in targets:
            self._deliver_to_conn(conn, envelope)

        for callback in callbacks:
            self._invoke_subscriber(callback, envelope)

        return envelope

    def recent(
        self,
        limit: int = 30,
        *,
        user_id: Optional[str] = None,
        event_type: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        clean_limit = max(0, int(limit))
        with self._lock:
            filtered = (
                item
                for item in reversed(self._history)
                if (user_id is None or item["user_id"] == user_id)
                and (event_type is None or item["type"] == event_type)
            )
            return list(islice(filtered, clean_limit))

    def clear_history(self) -> None:
        with self._lock:
            self._history.clear()

    def close_all(self) -> None:
        with self._lock:
            conn_ids = list(self._ws_connections.keys())
        for conn_id in conn_ids:
            self.disconnect_ws(conn_id)

    def _deliver_to_conn(
        self, conn: WsConnection, item: Optional[dict[str, Any]]
    ) -> bool:
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None

        if running is conn.loop:
            _enqueue_bounded(conn.queue, item)
            return True

        try:
            conn.loop.call_soon_threadsafe(_enqueue_bounded, conn.queue, item)
            return True
        except RuntimeError:
            with self._lock:
                self._ws_connections.pop(conn.conn_id, None)
            self.devices.unregister_connection(conn.conn_id)
            return False

    @staticmethod
    def _invoke_subscriber(
        callback: Callable[[dict[str, Any]], Any], envelope: dict[str, Any]
    ) -> None:
        try:
            result = callback(envelope)
            if inspect.isawaitable(result):
                try:
                    loop = asyncio.get_running_loop()
                    loop.create_task(result)
                except RuntimeError:
                    _LOGGER.debug("Skipping async bus callback with no running event loop")
        except Exception:
            _LOGGER.exception("EventBus subscriber failed for event %s", envelope.get("type"))
