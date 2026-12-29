"""Database connection profiles for plugin boxes (SDK 1.2).

    from AiTawan.sdk import connections

    profile = connections.get_profile(self.get_param("connection"), kind="postgres")   # ProfileError if missing
    profile.host, profile.port, profile.database, profile.user, profile.password, profile.options

    names = connections.profile_names("postgres")

A plugin that can open a kind of connection registers a tester; the Database Connections dialog's
"Test" button then runs it in the Engine (driver code stays in the plugin):

    connections.register_tester("postgres", test_profile)      # test_profile(profile) -> "Connected: ..."
"""

from __future__ import annotations

import threading
from typing import Callable, Optional

from AiTawan.messages.connection_profiles import (
    KINDS,
    ConnectionProfile,
    ProfileError,
    get_profile,
    load_profiles,
    profile_names,
)

Tester = Callable[[ConnectionProfile], str]
_TESTERS: dict[str, Tester] = {}
_LOCK = threading.Lock()


def register_tester(kind: str, tester: Tester) -> None:
    """Register (or replace, e.g. after a plugin reload) the connection test for ``kind``."""
    with _LOCK:
        _TESTERS[str(kind)] = tester


def get_tester(kind: str) -> Optional[Tester]:
    with _LOCK:
        return _TESTERS.get(str(kind))


__all__ = [
    "KINDS", "ConnectionProfile", "ProfileError", "get_profile", "load_profiles", "profile_names",
    "register_tester", "get_tester",
]
