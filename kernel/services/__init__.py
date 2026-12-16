"""Service layer package for the headless Yui-Core v2 kernel."""

from kernel.services.activity import (
    build_time_awareness_block,
    classify_scene,
    clean_window_activity,
    filter_fresh_events,
    format_activity_digest,
)
from kernel.services.audio import AudioForwardService, AudioServiceError
from kernel.services.auth_service import (
    AuthError,
    AuthQuotaExceededError,
    AuthRateLimitError,
    AuthService,
)
from kernel.services.bond import BondService, compute_bond_level
from kernel.services.budget import BackgroundBudgetGuard
from kernel.services.chat_service import ChatService
from kernel.services.desktop_perception import DesktopPerceptionService
from kernel.services.emotion import EmotionService
from kernel.services.habitat import HabitatService
from kernel.services.inner_mind import InnerMindService
from kernel.services.life import LifeService
from kernel.services.locks import UserLockManager
from kernel.services.memory import MemoryService
from kernel.services.mutter import MutterAndVoiceService, clean_text_for_voice
from kernel.services.proactive import ProactiveService
from kernel.services.reminders import ReminderService
from kernel.services.tasks import BackgroundTaskManager
from kernel.services.usage import UsageService

__all__ = [
    "AudioForwardService",
    "AudioServiceError",
    "AuthError",
    "AuthQuotaExceededError",
    "AuthRateLimitError",
    "AuthService",
    "BackgroundBudgetGuard",
    "BackgroundTaskManager",
    "BondService",
    "ChatService",
    "DesktopPerceptionService",
    "EmotionService",
    "HabitatService",
    "InnerMindService",
    "LifeService",
    "MemoryService",
    "MutterAndVoiceService",
    "ProactiveService",
    "ReminderService",
    "UsageService",
    "UserLockManager",
    "build_time_awareness_block",
    "classify_scene",
    "clean_text_for_voice",
    "clean_window_activity",
    "compute_bond_level",
    "filter_fresh_events",
    "format_activity_digest",
]
