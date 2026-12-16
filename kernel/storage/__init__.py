"""Unified SQLite WAL storage, central auth registry, and per-user DB pool."""

from kernel.storage.auth_store import (
    AuthStore,
    InviteInvalidError,
    RegistryError,
    UsernameTakenError,
)
from kernel.storage.database import (
    KernelDatabase,
    UserDatabaseManager,
    validate_user_id_for_path,
)
from kernel.storage.repositories import KernelRepository

__all__ = [
    "AuthStore",
    "InviteInvalidError",
    "KernelDatabase",
    "KernelRepository",
    "RegistryError",
    "UserDatabaseManager",
    "UsernameTakenError",
    "validate_user_id_for_path",
]
