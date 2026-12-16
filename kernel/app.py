"""FastAPI application factory and lifespan manager for the headless Yui-Core v2 kernel."""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, AsyncIterator, Optional

from fastapi import Depends, FastAPI

from kernel import __version__
from kernel.auth import make_scoped_auth_dependency
from kernel.bus import EventBus
from kernel.config import KernelConfig, load_config
from kernel.llm.client import LLMClient
from kernel.routes import (
    audio_router,
    chat_router,
    memory_router,
    perception_router,
    protected_auth_router,
    public_auth_router,
    reminders_router,
    state_router,
    usage_router,
    ws_router,
)
from kernel.scheduler import KernelScheduler
from kernel.services import (
    AudioForwardService,
    AuthService,
    BackgroundBudgetGuard,
    BackgroundTaskManager,
    BondService,
    ChatService,
    DesktopPerceptionService,
    EmotionService,
    HabitatService,
    InnerMindService,
    LifeService,
    MemoryService,
    MutterAndVoiceService,
    ProactiveService,
    ReminderService,
    UsageService,
    UserLockManager,
)
from kernel.storage.auth_store import AuthStore
from kernel.storage.database import UserDatabaseManager
from kernel.storage.repositories import KernelRepository
from kernel.tools import PluginLoadReport, ToolRegistry, load_plugins, register_builtin_tools

_LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class KernelRuntime:
    config: KernelConfig
    db: UserDatabaseManager
    auth_store: AuthStore
    repo: KernelRepository
    auth: AuthService
    bus: EventBus
    tools: ToolRegistry
    plugin_report: PluginLoadReport
    llm: Any
    budget: BackgroundBudgetGuard
    tasks: BackgroundTaskManager
    user_locks: UserLockManager
    emotion: EmotionService
    habitat: HabitatService
    memory: MemoryService
    life: LifeService
    bond: BondService
    inner_mind: InnerMindService
    reminders: ReminderService
    mutter: MutterAndVoiceService
    proactive: ProactiveService
    usage: UsageService
    desktop: DesktopPerceptionService
    chat: ChatService
    scheduler: KernelScheduler
    audio: Any

    def get_user_lock(self, user_id: str) -> asyncio.Lock:
        return self.user_locks.get(user_id)


def _build_runtime(
    cfg: KernelConfig,
    *,
    llm_client: Any = None,
    audio_service: Any = None,
) -> KernelRuntime:
    db = UserDatabaseManager(
        cfg.db_path,
        cfg.effective_users_data_dir,
        owner_user_id=cfg.default_user_id,
        per_user_isolation=(cfg.auth_mode == "multi_user"),
        max_open=cfg.db_pool_max_open,
        idle_timeout_sec=cfg.db_pool_idle_sec,
    )
    db.init_schema()
    repo = KernelRepository(db)
    repo.ensure_ready()
    repo.ensure_default_persona(cfg.default_persona_id)

    auth_store = AuthStore(cfg.effective_registry_db_path)
    auth_service = AuthService(cfg, auth_store, repo)
    auth_service.bootstrap()

    bus = EventBus()
    tools = ToolRegistry()
    register_builtin_tools(tools)
    plugin_report = load_plugins(tools, cfg)

    llm = llm_client if llm_client is not None else LLMClient(cfg, repo=repo)
    budget = BackgroundBudgetGuard(cfg, repo, bus)
    tasks = BackgroundTaskManager()
    user_locks = UserLockManager()

    emotion = EmotionService(db, cfg)
    habitat = HabitatService(repo, bus, cfg)
    memory = MemoryService(repo, llm, budget, cfg)
    life = LifeService(
        db,
        repo,
        memory,
        llm,
        budget,
        cfg,
        user_locks=user_locks,
    )
    bond = BondService(db, repo, emotion, memory, llm, budget, bus, cfg)
    inner_mind = InnerMindService(
        db, repo, habitat, memory, llm, tools, budget, bus, cfg
    )
    reminders = ReminderService(repo, llm, budget, bus, cfg)
    mutter = MutterAndVoiceService(bus)
    desktop = DesktopPerceptionService(repo, cfg)
    proactive = ProactiveService(
        repo,
        llm,
        budget,
        bus,
        cfg,
        emotion=emotion,
        habitat=habitat,
        memory=memory,
        life=life,
        bond=bond,
        inner_mind=inner_mind,
        desktop=desktop,
        user_locks=user_locks,
    )
    usage = UsageService(repo, cfg, budget)
    chat = ChatService(
        repo,
        llm,
        tools,
        bus,
        cfg,
        tasks,
        emotion=emotion,
        habitat=habitat,
        memory=memory,
        life=life,
        bond=bond,
        inner_mind=inner_mind,
        proactive=proactive,
        mutter=mutter,
        desktop=desktop,
        user_locks=user_locks,
    )
    scheduler = KernelScheduler(
        repo,
        cfg,
        bus,
        budget,
        tasks,
        reminders=reminders,
        proactive=proactive,
        life=life,
        inner_mind=inner_mind,
        memory=memory,
        emotion=emotion,
        mutter=mutter,
        desktop=desktop,
    )
    audio = audio_service if audio_service is not None else AudioForwardService(cfg)

    return KernelRuntime(
        config=cfg,
        db=db,
        auth_store=auth_store,
        repo=repo,
        auth=auth_service,
        bus=bus,
        tools=tools,
        plugin_report=plugin_report,
        llm=llm,
        budget=budget,
        tasks=tasks,
        user_locks=user_locks,
        emotion=emotion,
        habitat=habitat,
        memory=memory,
        life=life,
        bond=bond,
        inner_mind=inner_mind,
        reminders=reminders,
        mutter=mutter,
        proactive=proactive,
        usage=usage,
        desktop=desktop,
        chat=chat,
        scheduler=scheduler,
        audio=audio,
    )


def create_app(
    config: Optional[KernelConfig] = None,
    *,
    llm_client: Any = None,
    audio_service: Any = None,
    start_scheduler: Optional[bool] = None,
) -> FastAPI:
    """Build the FastAPI kernel application without touching disk/network until lifespan starts."""

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
        cfg = config if config is not None else load_config()
        runtime = _build_runtime(
            cfg, llm_client=llm_client, audio_service=audio_service
        )
        fastapi_app.state.runtime = runtime

        should_start = cfg.scheduler_enabled if start_scheduler is None else bool(start_scheduler)
        if should_start:
            runtime.scheduler.start()

        _LOGGER.info(
            "Yui-Core v2 kernel started on %s:%s (auth_mode=%s, tz=%s, plugins=%s; "
            "deploy single-worker '--workers 1' for in-memory perception & rate limiters)",
            cfg.host,
            cfg.port,
            cfg.auth_mode,
            cfg.timezone,
            runtime.plugin_report.loaded,
        )
        try:
            yield
        finally:
            await runtime.scheduler.stop(timeout=5.0)
            runtime.bus.close_all()
            for client in (runtime.llm, runtime.audio):
                aclose = getattr(client, "aclose", None)
                if callable(aclose):
                    try:
                        res = aclose()
                        if asyncio.iscoroutine(res):
                            await res
                    except Exception:
                        _LOGGER.exception("Error closing runtime client %s", client)
            runtime.db.close_all()
            fastapi_app.state.runtime = None

    application = FastAPI(
        title="Yui-Core Headless Kernel",
        version=__version__,
        lifespan=lifespan,
    )

    def _get_auth_svc() -> Optional[AuthService]:
        rt: Optional[KernelRuntime] = getattr(application.state, "runtime", None)
        return rt.auth if rt is not None else None

    chat_scope_dep = make_scoped_auth_dependency(
        _get_auth_svc, required_scopes=("chat:all",)
    )
    perception_scope_dep = make_scoped_auth_dependency(
        _get_auth_svc, required_scopes=("perception:write", "chat:all")
    )

    @application.get("/health", tags=["system"])
    async def health() -> dict[str, Any]:
        rt: Optional[KernelRuntime] = getattr(application.state, "runtime", None)
        if rt is None:
            return {
                "ok": False,
                "service": "yui-core-v2",
                "version": __version__,
                "ready": False,
            }
        return {
            "ok": True,
            "service": "yui-core-v2",
            "version": __version__,
            "ready": True,
            "auth_mode": rt.config.auth_mode,
            "timezone": rt.config.timezone,
            "online_ws": len(rt.bus.list_online_ws()),
            "plugins_loaded": list(rt.plugin_report.loaded),
            "plugins_failed": dict(rt.plugin_report.failed),
            "pending_tasks": rt.tasks.pending_count(),
        }

    protected_chat = [Depends(chat_scope_dep)]
    protected_perception = [Depends(perception_scope_dep)]
    application.include_router(public_auth_router)
    application.include_router(protected_auth_router, dependencies=protected_chat)
    application.include_router(chat_router, dependencies=protected_chat)
    application.include_router(state_router, dependencies=protected_chat)
    application.include_router(memory_router, dependencies=protected_chat)
    application.include_router(perception_router, dependencies=protected_perception)
    application.include_router(reminders_router, dependencies=protected_chat)
    application.include_router(usage_router, dependencies=protected_chat)
    application.include_router(audio_router, dependencies=protected_chat)
    application.include_router(ws_router)
    return application


app = create_app()
