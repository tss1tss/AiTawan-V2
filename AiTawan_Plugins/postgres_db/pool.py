"""Connection pools: ONE pool per connection profile, shared by every box that uses that profile.

This is the only state shared between boxes (on purpose: one database = one set of connections, like a
Node-RED config node). It is reference-counted: ``lease(profile)`` / ``give_back(pool)``; the pool closes
its connections when the last box gives it back. A profile edited in Tools > Database Connections gets a NEW
pool (the key contains the profile's fingerprint) the next time a box leases it (flow Off -> On).

All methods are blocking: call them from a worker thread (``run_blocking`` / the background writer).
"""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from typing import Any, Iterator

from . import driver

PING_AFTER_IDLE_S = 30.0          # an idle connection older than this is checked with SELECT 1 before use
MAX_CONNECTIONS = 4               # per profile (all boxes together)


def _close_quietly(conn: Any) -> None:
    try:
        conn.close()
    except Exception:
        pass


def _usable(conn: Any) -> bool:
    return not getattr(conn, "closed", False) and not getattr(conn, "broken", False)


class Pool:
    def __init__(self, profile: Any, max_size: int = MAX_CONNECTIONS) -> None:
        self.profile = profile
        self.max_size = max_size
        self._idle: list[tuple[Any, float]] = []
        self._lock = threading.Lock()
        self._slots = threading.BoundedSemaphore(max_size)
        self._closed = False

    @property
    def name(self) -> str:
        return self.profile.name

    def acquire(self, timeout: float = 15.0) -> Any:
        if not self._slots.acquire(timeout=timeout):
            raise TimeoutError(f"connection '{self.name}': all {self.max_size} connections busy for {timeout:.0f} s")
        try:
            while True:
                with self._lock:
                    item = self._idle.pop() if self._idle else None
                if item is None:
                    return driver.connect(self.profile)
                conn, since = item
                if not _usable(conn):
                    _close_quietly(conn)
                    continue
                if time.monotonic() - since > PING_AFTER_IDLE_S:
                    try:
                        conn.execute("SELECT 1")
                        conn.rollback()
                    except Exception:
                        _close_quietly(conn)
                        continue
                return conn
        except BaseException:
            self._slots.release()
            raise

    def release(self, conn: Any, reusable: bool = True) -> None:
        try:
            with self._lock:
                if reusable and not self._closed and _usable(conn):
                    self._idle.append((conn, time.monotonic()))
                    conn = None
            if conn is not None:
                _close_quietly(conn)
        finally:
            self._slots.release()

    @contextmanager
    def connection(self, timeout: float = 15.0) -> Iterator[Any]:
        """``with pool.connection() as conn:`` - rolled back on an exception; the caller commits."""
        conn = self.acquire(timeout)
        reusable = True
        try:
            yield conn
        except BaseException as exc:
            try:
                conn.rollback()
            except Exception:
                reusable = False
            if isinstance(exc, Exception) and driver.is_connection_error(exc):
                reusable = False
            raise
        finally:
            self.release(conn, reusable)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            idle, self._idle = self._idle, []
        for conn, _ in idle:
            _close_quietly(conn)


_registry: dict[tuple[str, str], list[Any]] = {}      # (name, fingerprint) -> [pool, refs]
_registry_lock = threading.Lock()


def lease(profile: Any) -> Pool:
    key = (profile.name, profile.fingerprint())
    with _registry_lock:
        entry = _registry.get(key)
        if entry is None:
            entry = _registry[key] = [Pool(profile), 0]
        entry[1] += 1
        return entry[0]


def give_back(pool: Pool) -> None:
    to_close = None
    with _registry_lock:
        for key, entry in list(_registry.items()):
            if entry[0] is pool:
                entry[1] -= 1
                if entry[1] <= 0:
                    del _registry[key]
                    to_close = pool
                break
    if to_close is not None:
        to_close.close()


def open_pools() -> dict[str, int]:
    """Profile name -> number of boxes using it (tests / diagnostics)."""
    with _registry_lock:
        return {key[0]: entry[1] for key, entry in _registry.items()}
