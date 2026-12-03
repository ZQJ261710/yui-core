import json
import os
import subprocess
import sys
import threading
import time
from collections import deque
from contextlib import suppress
from datetime import datetime
from pathlib import Path
from typing import Any

from brain.webui_store import (
    PROJECT_ROOT,
    build_dsh_pet_env,
    build_proactive_env,
    build_tts_env,
    build_voice_env,
    load_config,
)

CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_MANAGED_SCRIPT_MARKERS = (
    "windows_probe.py",
    "voice_ptt.py",
    "dsh_pet_bridge.py",
    "voice_discord\\bot.py",
    "voice_discord/bot.py",
)
_SERVER_MARKER = "brain.main:app"


def _terminate_process_tree(pid: int) -> None:
    """Terminate a process and all child processes on Windows."""
    if pid <= 0 or os.name != "nt":
        return
    subprocess.run(
        ["taskkill", "/PID", str(pid), "/T", "/F"],
        capture_output=True,
        text=True,
        creationflags=CREATE_NO_WINDOW,
        timeout=10,
    )


def _query_python_processes() -> list[dict[str, Any]]:
    if os.name != "nt":
        return []
    ps_cmd = (
        "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; "
        "Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" | "
        "Select-Object ProcessId,ParentProcessId,CommandLine | ConvertTo-Json -Compress"
    )
    result = subprocess.run(
        ["powershell", "-NoProfile", "-Command", ps_cmd],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=CREATE_NO_WINDOW,
        timeout=10,
    )
    raw = (result.stdout or "").strip()
    if result.returncode != 0 or not raw:
        return []
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return []
    rows = parsed if isinstance(parsed, list) else ([parsed] if isinstance(parsed, dict) else [])
    return [row for row in rows if isinstance(row, dict)]


def cleanup_stale_yui_processes(
    tracked_pids: set[int] | None = None, *, include_server: bool = False
) -> int:
    """Terminate stale yui-core Python processes without disturbing current or tracked PIDs."""
    if os.name != "nt":
        return 0
    safe_pids = set(tracked_pids or ())
    safe_pids.add(os.getpid())
    with suppress(Exception):
        ppid = os.getppid()
        if isinstance(ppid, int) and ppid > 0:
            safe_pids.add(ppid)

    project_marker = str(PROJECT_ROOT).casefold()
    markers = list(_MANAGED_SCRIPT_MARKERS)
    if include_server:
        markers.append(_SERVER_MARKER)

    killed = 0
    for row in _query_python_processes():
        cmd = str(row.get("CommandLine") or "")
        cmd_lower = cmd.casefold()
        if project_marker not in cmd_lower and not (include_server and _SERVER_MARKER in cmd_lower):
            continue
        if not any(marker.casefold() in cmd_lower for marker in markers):
            continue
        pid = row.get("ProcessId")
        ppid = row.get("ParentProcessId")
        if not isinstance(pid, int) or pid <= 0:
            continue
        if pid in safe_pids or (isinstance(ppid, int) and ppid in safe_pids):
            continue
        with suppress(Exception):
            _terminate_process_tree(pid)
            killed += 1
    return killed


class ManagedService:
    def __init__(self, key: str, label: str):
        self.key = key
        self.label = label
        self.proc: subprocess.Popen | None = None
        self.started_at: float | None = None
        self.last_exit_code: int | None = None

    @property
    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None


class ProcessManager:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._logs: deque[dict[str, Any]] = deque(maxlen=500)
        self._log_seq = 0
        self._services: dict[str, ManagedService] = {
            "probe": ManagedService("probe", "Windows 感知探针"),
            "discord": ManagedService("discord", "Discord 语音端"),
            "ptt": ManagedService("ptt", "全局热键语音 (PTT)"),
            "dsh_pet": ManagedService("dsh_pet", "DSH 桌宠桥接"),
        }

    def add_log(self, service: str, text: str) -> None:
        line = text.rstrip("\r\n")
        if not line:
            return
        with self._lock:
            self._log_seq += 1
            self._logs.append(
                {
                    "id": self._log_seq,
                    "time": datetime.now().strftime("%H:%M:%S"),
                    "service": service,
                    "text": line,
                }
            )

    def _build_command(self, name: str) -> tuple[list[str], Path]:
        cfg = load_config()
        if name == "probe":
            script = PROJECT_ROOT / "probe_pc" / "windows_probe.py"
            idle_sec = max(5, int(cfg.get("probe", {}).get("idle_sec", 15)))
            return [sys.executable, "-u", str(script), "--idle-sec", str(idle_sec)], script
        if name == "discord":
            script = PROJECT_ROOT / "voice_discord" / "bot.py"
            return [sys.executable, "-u", str(script)], script
        if name == "ptt":
            script = PROJECT_ROOT / "probe_pc" / "voice_ptt.py"
            return [sys.executable, "-u", str(script)], script
        if name == "dsh_pet":
            script = PROJECT_ROOT / "probe_pc" / "dsh_pet_bridge.py"
            return [sys.executable, "-u", str(script)], script
        raise ValueError(f"未知服务: {name}")

    def _build_env(self) -> dict[str, str]:
        cfg = load_config()
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"
        env.update(build_tts_env(cfg))
        env.update(build_proactive_env(cfg))
        env.update(build_voice_env(cfg))
        env.update(build_dsh_pet_env(cfg))
        if cfg.get("llm", {}).get("api_key"):
            env["LLM_API_KEY"] = cfg["llm"]["api_key"]
        env["DISCORD_BOT_TOKEN"] = cfg["discord"].get("bot_token", "")
        env["TARGET_USER_ID"] = str(cfg["discord"].get("target_user_id", ""))
        env["BRAIN_BASE_URL"] = cfg["discord"].get("brain_base_url", "http://127.0.0.1:8000")
        env["DISCORD_CHAT_CHANNEL_IDS"] = str(cfg["discord"].get("chat_channel_ids", ""))
        return env

    def _stream_reader(self, svc: ManagedService, proc: subprocess.Popen) -> None:
        try:
            assert proc.stdout is not None
            for raw in proc.stdout:
                self.add_log(svc.key, raw)
        except Exception as exc:
            self.add_log(svc.key, f"[MANAGER] 日志读取异常: {exc}")
        finally:
            code = proc.poll()
            svc.last_exit_code = code
            self.add_log(svc.key, f"[MANAGER] 进程已退出 (code={code})")

    def start(self, name: str) -> dict[str, Any]:
        with self._lock:
            svc = self._services.get(name)
            if not svc:
                raise ValueError(f"未知服务: {name}")
            if svc.running:
                return self.get_service_status(name)

            cmd, script_path = self._build_command(name)
            if not script_path.exists():
                msg = f"脚本不存在: {script_path}"
                self.add_log(name, f"[ERROR] {msg}")
                raise FileNotFoundError(msg)

            if name == "discord":
                cfg = load_config()
                if not cfg["discord"].get("bot_token") or not cfg["discord"].get("target_user_id"):
                    msg = "尚未配置 DISCORD_BOT_TOKEN 或 TARGET_USER_ID，请在「平台与感知」页填写后再启动"
                    self.add_log(name, f"[WARN] {msg}")
                    raise ValueError(msg)

            proc = subprocess.Popen(
                cmd,
                cwd=str(PROJECT_ROOT),
                env=self._build_env(),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=CREATE_NO_WINDOW,
            )
            svc.proc = proc
            svc.started_at = time.time()
            svc.last_exit_code = None
            self.add_log(name, f"[MANAGER] 已启动 (PID={proc.pid})")

            t = threading.Thread(
                target=self._stream_reader,
                args=(svc, proc),
                daemon=True,
            )
            t.start()
            return self.get_service_status(name)

    def stop(self, name: str) -> dict[str, Any]:
        with self._lock:
            svc = self._services.get(name)
            if not svc:
                raise ValueError(f"未知服务: {name}")
            proc = svc.proc
            if proc and proc.poll() is None:
                self.add_log(name, f"[MANAGER] 正在停止 (PID={proc.pid})...")
                if os.name == "nt":
                    with suppress(Exception):
                        _terminate_process_tree(proc.pid)
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        self.add_log(name, "[MANAGER] 进程超时，已强制结束")
                with suppress(Exception):
                    proc.wait(timeout=2)
            svc.proc = None
            svc.started_at = None
            return self.get_service_status(name)

    def restart(self, name: str) -> dict[str, Any]:
        self.stop(name)
        time.sleep(0.3)
        return self.start(name)

    def cleanup_orphan_services(self) -> int:
        """Clean up stale untracked yui-core service processes left by earlier wrapper exits."""
        if os.name != "nt":
            return 0
        with self._lock:
            tracked_pids = {
                svc.proc.pid for svc in self._services.values() if svc.proc is not None and svc.running
            }
        killed = cleanup_stale_yui_processes(tracked_pids=tracked_pids, include_server=False)
        if killed:
            self.add_log("brain", f"[MANAGER] 已清理 {killed} 个遗留后台子进程")
        return killed

    def auto_start_enabled(self) -> None:
        if "unittest" not in sys.modules:
            with suppress(Exception):
                self.cleanup_orphan_services()
        cfg = load_config()
        self.add_log("brain", "[MANAGER] WebUI 管理核心已就绪")
        if cfg.get("probe", {}).get("auto_start", True):
            try:
                self.start("probe")
            except Exception as exc:
                self.add_log("probe", f"[WARN] 自动启动跳过: {exc}")
        if cfg.get("discord", {}).get("auto_start", True):
            try:
                self.start("discord")
            except Exception as exc:
                self.add_log("discord", f"[WARN] 自动启动跳过: {exc}")
        if cfg.get("voice", {}).get("ptt_auto_start", False):
            try:
                self.start("ptt")
            except Exception as exc:
                self.add_log("ptt", f"[WARN] 自动启动跳过: {exc}")
        if cfg.get("dsh_pet", {}).get("auto_start", False):
            try:
                self.start("dsh_pet")
            except Exception as exc:
                self.add_log("dsh_pet", f"[WARN] 自动启动跳过: {exc}")

    def stop_all(self) -> None:
        for name in list(self._services.keys()):
            try:
                self.stop(name)
            except Exception:
                pass

    def get_service_status(self, name: str) -> dict[str, Any]:
        svc = self._services[name]
        running = svc.running
        uptime = int(time.time() - svc.started_at) if running and svc.started_at else 0
        return {
            "key": svc.key,
            "label": svc.label,
            "running": running,
            "pid": svc.proc.pid if running and svc.proc else None,
            "uptime_sec": uptime,
            "last_exit_code": svc.last_exit_code,
        }

    def status_all(self) -> dict[str, Any]:
        return {name: self.get_service_status(name) for name in self._services}

    def get_logs(self, service: str = "all", limit: int = 200) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._logs)
        if service and service != "all":
            items = [x for x in items if x["service"] == service]
        return items[-limit:]

    def clear_logs(self) -> None:
        with self._lock:
            self._logs.clear()


process_manager = ProcessManager()


if __name__ == "__main__":
    if "--cleanup-all" in sys.argv:
        cleaned = cleanup_stale_yui_processes(include_server=True)
        print(f"[Yui] Cleaned {cleaned} stale background processes.")
