"""FastAPI application factory and lifespan manager for the headless Yui-Core v2 kernel."""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, AsyncIterator, Optional

from fastapi import Depends, FastAPI

from kernel import __version__
from kernel.auth import make_http_auth_dependency
from kernel.bus import EventBus
from kernel.config import KernelConfig, load_config
from kernel.llm.client import LLMClient
from kernel.routes import (
    audio_router,
    chat_router,
    memory_router,
    perception_router,
    reminders_router,
    state_router,
    usage_router,
    ws_router,
)
from kernel.scheduler import KernelScheduler
from kernel.services import (
    AudioForwardService,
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
)
from kernel.storage.database import KernelDatabase
from kernel.storage.repositories import KernelRepository
from kernel.tools import PluginLoadReport, ToolRegistry, load_plugins, register_builtin_tools

_LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class KernelRuntime:
    config: KernelConfig
    db: KernelDatabase
    repo: KernelRepository
    bus: EventBus
    tools: ToolRegistry
    plugin_report: PluginLoadReport
    llm: Any
    budget: BackgroundBudgetGuard
    tasks: BackgroundTaskManager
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


def _build_runtime(
    cfg: KernelConfig,
    *,
    llm_client: Any = None,
    audio_service: Any = None,
) -> KernelRuntime:
    db = KernelDatabase(cfg.db_path)
    db.init_schema()
    repo = KernelRepository(db)
    repo.ensure_ready()
    repo.ensure_default_persona(cfg.default_persona_id)

    bus = EventBus()
    tools = ToolRegistry()
    register_builtin_tools(tools)
    plugin_report = load_plugins(tools, cfg)

    llm = llm_client if llm_client is not None else LLMClient(cfg, repo=repo)
    budget = BackgroundBudgetGuard(cfg, repo, bus)
    tasks = BackgroundTaskManager()

    emotion = EmotionService(db, cfg)
    habitat = HabitatService(repo, bus, cfg)
    memory = MemoryService(repo, llm, budget, cfg)
    life = LifeService(db, repo, memory, llm, budget, cfg)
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
        repo=repo,
        bus=bus,
        tools=tools,
        plugin_report=plugin_report,
        llm=llm,
        budget=budget,
        tasks=tasks,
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
            "Yui-Core v2 kernel started on %s:%s (tz=%s, plugins=%s)",
            cfg.host,
            cfg.port,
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
            fastapi_app.state.runtime = None

    application = FastAPI(
        title="Yui-Core Headless Kernel",
        version=__version__,
        lifespan=lifespan,
    )

    auth_dep = make_http_auth_dependency(
        lambda: getattr(getattr(application.state, "runtime", None), "config", config or KernelConfig()).core_token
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
            "timezone": rt.config.timezone,
            "online_ws": len(rt.bus.list_online_ws()),
            "plugins_loaded": list(rt.plugin_report.loaded),
            "plugins_failed": dict(rt.plugin_report.failed),
            "pending_tasks": rt.tasks.pending_count(),
        }

    protected = [Depends(auth_dep)]
    application.include_router(chat_router, dependencies=protected)
    application.include_router(state_router, dependencies=protected)
    application.include_router(memory_router, dependencies=protected)
    application.include_router(perception_router, dependencies=protected)
    application.include_router(reminders_router, dependencies=protected)
    application.include_router(usage_router, dependencies=protected)
    application.include_router(audio_router, dependencies=protected)
    application.include_router(ws_router)
    return application


app = create_app()
