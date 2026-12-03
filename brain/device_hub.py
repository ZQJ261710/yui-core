"""Store device registrations and publish live device updates."""

import asyncio
import hashlib
import ipaddress
import json
import secrets
import socket
import sqlite3
from collections.abc import AsyncIterator
from contextlib import closing
from datetime import datetime, timedelta
from threading import Lock
from typing import Any

from brain import db

_PAIRING_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
_pairing_codes: dict[str, datetime] = {}
_pairing_lock = Lock()

_subscribers: set[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]] = set()
_subscriber_lock = Lock()

_TAILSCALE_NETWORK = ipaddress.IPv4Network("100.64.0.0/10")
_LAN_NETWORKS = tuple(
    ipaddress.IPv4Network(network)
    for network in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")
)


def init_devices_db() -> None:
    """Create the device table in the configured SQLite database."""
    with closing(db.get_conn()) as conn, conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS devices (
                device_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                device_type TEXT NOT NULL,
                platform TEXT DEFAULT '',
                token_hash TEXT DEFAULT '',
                status TEXT DEFAULT 'active',
                current_app TEXT DEFAULT '',
                window_title TEXT DEFAULT '',
                battery_pct INTEGER,
                charging INTEGER,
                network TEXT DEFAULT '',
                location_hint TEXT DEFAULT '',
                capabilities TEXT DEFAULT '[]',
                meta TEXT DEFAULT '{}',
                last_seen TEXT NOT NULL,
                created_at TEXT NOT NULL,
                revoked INTEGER DEFAULT 0
            )
            """
        )


def hash_token(token: str) -> str:
    """Return the SHA-256 digest of a device token."""
    return hashlib.sha256(token.strip().encode("utf-8")).hexdigest()


def _prune_pairing_codes(now: datetime) -> None:
    """Remove expired codes while the pairing lock is held."""
    for code, expires_at in list(_pairing_codes.items()):
        if expires_at <= now:
            del _pairing_codes[code]


def create_pairing_code(ttl_seconds: int = 300, label: str = "") -> dict[str, Any]:
    """Create a single-use pairing code with a limited lifetime."""
    with _pairing_lock:
        now = db.now_utc()
        _prune_pairing_codes(now)
        expires_at = now + timedelta(seconds=ttl_seconds)
        while True:
            code = "".join(secrets.choice(_PAIRING_ALPHABET) for _ in range(6))
            if code not in _pairing_codes:
                _pairing_codes[code] = expires_at
                break
    return {
        "code": code,
        "expires_at": expires_at.isoformat(),
        "ttl_seconds": ttl_seconds,
        "label": label,
    }


def redeem_pairing_code(
    code: str,
    *,
    name: str,
    device_type: str = "mobile_web",
    platform: str = "",
    device_id: str | None = None,
    capabilities: list[str] | None = None,
) -> dict[str, Any]:
    """Consume a valid pairing code and register the device."""
    normalized_code = code.strip().upper() if code else ""
    with _pairing_lock:
        _prune_pairing_codes(db.now_utc())
        expires_at = _pairing_codes.pop(normalized_code, None)
    if expires_at is None:
        raise ValueError("Invalid or expired pairing code")

    try:
        return register_device_with_master_token(
            name=name,
            device_type=device_type,
            platform=platform,
            device_id=device_id,
            capabilities=capabilities,
        )
    except sqlite3.Error:
        with _pairing_lock:
            if expires_at > db.now_utc():
                _pairing_codes.setdefault(normalized_code, expires_at)
        raise


def _device_from_row(row: sqlite3.Row) -> dict[str, Any]:
    device = dict(row)
    device.pop("token_hash")
    device["capabilities"] = json.loads(device["capabilities"])
    device["meta"] = json.loads(device["meta"])
    if device["charging"] is not None:
        device["charging"] = bool(device["charging"])
    device["revoked"] = bool(device["revoked"])
    return device


def register_device_with_master_token(
    *,
    name: str,
    device_type: str = "mobile_web",
    platform: str = "",
    device_id: str | None = None,
    capabilities: list[str] | None = None,
) -> dict[str, Any]:
    """Register a device or rotate its token after authorization by the caller."""
    device_id = (device_id or "").strip() or f"dev_{secrets.token_hex(6)}"
    token = f"yui_dev_{secrets.token_hex(16)}"
    now = db.to_iso_utc()
    capabilities_json = json.dumps(capabilities) if capabilities is not None else None
    with closing(db.get_conn()) as conn, conn:
        row = conn.execute(
            """
            INSERT INTO devices (
                device_id, name, device_type, platform, token_hash,
                capabilities, last_seen, created_at
            )
            VALUES (?, ?, ?, ?, ?, COALESCE(?, '[]'), ?, ?)
            ON CONFLICT(device_id) DO UPDATE SET
                name = excluded.name,
                device_type = excluded.device_type,
                platform = excluded.platform,
                token_hash = excluded.token_hash,
                status = 'active',
                capabilities = COALESCE(?, devices.capabilities),
                last_seen = excluded.last_seen,
                revoked = 0
            RETURNING *
            """,
            (device_id, name, device_type, platform, hash_token(token),
             capabilities_json, now, now, capabilities_json),
        ).fetchone()

    device = _device_from_row(row)
    publish_event("device_update", {"device": device})
    return {"device_id": device_id, "device_token": token, "device": device}


def verify_device_token(token: str) -> dict[str, Any] | None:
    """Return the device associated with a valid, unrevoked token."""
    if not token.strip():
        return None
    with closing(db.get_conn()) as conn:
        row = conn.execute(
            "SELECT * FROM devices WHERE token_hash = ? AND revoked = 0",
            (hash_token(token),),
        ).fetchone()
    return _device_from_row(row) if row else None


def upsert_device_heartbeat(
    device_id: str,
    *,
    name: str | None = None,
    device_type: str | None = None,
    platform: str | None = None,
    status: str = "active",
    current_app: str = "",
    window_title: str = "",
    battery_pct: int | None = None,
    charging: bool | None = None,
    network: str = "",
    location_hint: str = "",
    capabilities: list[str] | None = None,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Record current status while keeping omitted registration details."""
    now = db.to_iso_utc()
    values = {
        "device_id": device_id,
        "name": name,
        "device_type": device_type,
        "platform": platform,
        "status": status,
        "current_app": current_app,
        "window_title": window_title,
        "battery_pct": battery_pct,
        "charging": charging,
        "network": network,
        "location_hint": location_hint,
        "capabilities": json.dumps(capabilities) if capabilities is not None else None,
        "meta": json.dumps(meta) if meta is not None else None,
        "now": now,
    }
    with closing(db.get_conn()) as conn, conn:
        row = conn.execute(
            """
            INSERT INTO devices (
                device_id, name, device_type, platform, status, current_app, window_title,
                battery_pct, charging, network, location_hint, capabilities, meta,
                last_seen, created_at
            )
            VALUES (
                :device_id, COALESCE(:name, :device_id), COALESCE(:device_type, 'unknown'),
                COALESCE(:platform, ''), :status, :current_app, :window_title,
                :battery_pct, :charging, :network, :location_hint,
                COALESCE(:capabilities, '[]'), COALESCE(:meta, '{}'), :now, :now
            )
            ON CONFLICT(device_id) DO UPDATE SET
                name = COALESCE(:name, devices.name),
                device_type = COALESCE(:device_type, devices.device_type),
                platform = COALESCE(:platform, devices.platform),
                status = excluded.status,
                current_app = excluded.current_app,
                window_title = excluded.window_title,
                battery_pct = excluded.battery_pct,
                charging = excluded.charging,
                network = excluded.network,
                location_hint = excluded.location_hint,
                capabilities = COALESCE(:capabilities, devices.capabilities),
                meta = COALESCE(:meta, devices.meta),
                last_seen = excluded.last_seen
            RETURNING *
            """,
            values,
        ).fetchone()

    device = _device_from_row(row)
    publish_event("device_update", {"device": device})
    return device


def list_devices(online_window_seconds: int = 90) -> list[dict[str, Any]]:
    """Return devices ordered by last contact and mark their online state."""
    with closing(db.get_conn()) as conn:
        rows = conn.execute("SELECT * FROM devices ORDER BY last_seen DESC").fetchall()
    now = db.now_utc()
    devices = []
    for row in rows:
        device = _device_from_row(row)
        age = (now - db.parse_iso_utc(device["last_seen"])).total_seconds()
        device["seconds_ago"] = max(0, int(age))
        device["online"] = not device["revoked"] and device["seconds_ago"] <= online_window_seconds
        devices.append(device)
    return devices


def get_device(device_id: str) -> dict[str, Any] | None:
    """Return the matching device without authentication secrets."""
    with closing(db.get_conn()) as conn:
        row = conn.execute("SELECT * FROM devices WHERE device_id = ?", (device_id,)).fetchone()
    return _device_from_row(row) if row else None


def revoke_device(device_id: str) -> bool:
    """Revoke the device's token and report whether the row exists."""
    with closing(db.get_conn()) as conn, conn:
        result = conn.execute(
            "UPDATE devices SET revoked = 1, token_hash = '' WHERE device_id = ?",
            (device_id,),
        )
        return result.rowcount > 0


def delete_device(device_id: str) -> bool:
    """Delete a device and report whether a row was removed."""
    with closing(db.get_conn()) as conn, conn:
        result = conn.execute("DELETE FROM devices WHERE device_id = ?", (device_id,))
        return result.rowcount > 0


def get_active_device_summary(online_window_seconds: int = 180) -> str:
    """Format the current device context for a Chinese language prompt."""
    devices = list_devices(online_window_seconds)
    if not devices:
        return ""

    online = []
    recently_offline = []
    for device in devices:
        if device["revoked"]:
            continue
        name = f"{device['name']}（{device['device_type']}）"
        if not device["online"]:
            if device["seconds_ago"] <= 3600:
                recently_offline.append(name)
            continue

        details = [name]
        if device["current_app"]:
            details.append(f"正在使用 {device['current_app']}")
        if device["location_hint"]:
            details.append(f"位置 {device['location_hint']}")
        if device["battery_pct"] is not None:
            battery = f"电量 {device['battery_pct']}%"
            if device["charging"]:
                battery += "(充电中)"
            if device["battery_pct"] <= 20:
                battery += "，低电量"
            details.append(battery)
        elif device["charging"]:
            details.append("充电中")
        online.append("，".join(details))

    summary = ["在线设备：" + ("；".join(online) if online else "无")]
    if recently_offline:
        summary.append("最近离线：" + "、".join(recently_offline[:3]))
    return "\n".join(summary)


def discover_lan_urls(port: int = 8000) -> list[dict[str, str]]:
    """Find IPv4 addresses usable from Tailscale, the LAN, or this machine."""
    addresses = {"127.0.0.1"}
    try:
        addresses.update(socket.gethostbyname_ex(socket.gethostname())[2])
    except OSError:
        pass
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as route:
            route.connect(("192.0.2.1", 9))
            addresses.add(route.getsockname()[0])
    except OSError:
        pass

    results: dict[str, list[dict[str, str]]] = {"tailscale": [], "lan": [], "local": []}
    for ip in sorted(addresses):
        address = ipaddress.IPv4Address(ip)
        if address in _TAILSCALE_NETWORK:
            kind, label = "tailscale", "Tailscale"
        elif any(address in network for network in _LAN_NETWORKS):
            kind, label = "lan", "局域网"
        elif ip == "127.0.0.1":
            kind, label = "local", "本机"
        else:
            continue
        results[kind].append({"kind": kind, "ip": ip, "url": f"http://{ip}:{port}", "label": label})
    return results["tailscale"] + results["lan"] + results["local"]


def is_loopback_host(host: str | None) -> bool:
    """Recognize local host names and loopback addresses."""
    normalized = (host or "").strip().lower()
    if normalized in {"", "localhost", "testclient"}:
        return True
    try:
        ip = ipaddress.ip_address(normalized)
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        return ip.ipv4_mapped.is_loopback
    return ip.is_loopback


def _enqueue_event(queue: asyncio.Queue[dict[str, Any] | None], event: dict[str, Any] | None) -> None:
    if queue.full():
        queue.get_nowait()
    queue.put_nowait(event)


def publish_event(event_type: str, payload: dict[str, Any]) -> None:
    """Schedule an event on each listening loop without waiting on consumers."""
    event = {"type": event_type, "ts": db.to_iso_utc(), "payload": payload}
    with _subscriber_lock:
        subscribers = tuple(_subscribers)
    for loop, queue in subscribers:
        try:
            loop.call_soon_threadsafe(_enqueue_event, queue, event)
        except RuntimeError:
            with _subscriber_lock:
                _subscribers.discard((loop, queue))


def close_all_event_subscribers() -> None:
    """Signal all open SSE subscribers to exit cleanly on server shutdown."""
    with _subscriber_lock:
        subscribers = tuple(_subscribers)
    for loop, queue in subscribers:
        try:
            loop.call_soon_threadsafe(_enqueue_event, queue, None)
        except RuntimeError:
            with _subscriber_lock:
                _subscribers.discard((loop, queue))


async def subscribe_events() -> AsyncIterator[dict[str, Any]]:
    """Subscribe to live events until the consumer closes the stream."""
    queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue(maxsize=100)
    subscriber = (asyncio.get_running_loop(), queue)
    with _subscriber_lock:
        _subscribers.add(subscriber)
    try:
        while True:
            item = await queue.get()
            if item is None:
                break
            yield item
    finally:
        with _subscriber_lock:
            _subscribers.discard(subscriber)
