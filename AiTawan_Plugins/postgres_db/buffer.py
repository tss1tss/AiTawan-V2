"""Protection against data spam (pure Python, no database): duplicate filter + bounded queue.

Kept DB-independent on purpose: a later MongoDB plugin copies this file unchanged.
"""

from __future__ import annotations

import json
import threading
from collections import deque
from typing import Any, Iterable, Optional

ALWAYS_IGNORED = ("timestamp",)       # the Engine adds payload["timestamp"] to EVERY message


def _canonical(row: dict[str, Any], ignore: Iterable[str]) -> str:
    skip = set(ignore) | set(ALWAYS_IGNORED)
    return json.dumps({k: v for k, v in row.items() if k not in skip}, sort_keys=True, default=str)


class Deduper:
    """'Ignore sequential duplicates': a row equal to the LAST ACCEPTED row is dropped unless
    ``window_s`` seconds passed since that row was accepted (then it is accepted and the clock restarts).
    So identical data is written at most once per window (60 / window rows per minute)."""

    def __init__(self) -> None:
        self._last: Optional[str] = None
        self._last_time = 0.0

    def accept(self, row: dict[str, Any], window_s: float, ignore: Iterable[str], now: float) -> bool:
        key = _canonical(row, ignore)
        if key == self._last and now - self._last_time < window_s:
            return False
        self._last, self._last_time = key, now
        return True

    def reset(self) -> None:
        self._last, self._last_time = None, 0.0


class RowQueue:
    """Thread-safe FIFO with a size limit. ``policy``: 'drop_oldest' (keep newest data) or 'drop_newest'."""

    def __init__(self) -> None:
        self._items: deque[Any] = deque()
        self.lock = threading.Condition()
        self.dropped = 0

    def __len__(self) -> int:
        return len(self._items)

    def oldest(self) -> Any:
        return self._items[0] if self._items else None

    def add(self, item: Any, limit: int, policy: str) -> int:
        """Append (caller holds ``lock``). Returns how many items were dropped."""
        if limit > 0 and len(self._items) >= limit:
            if policy == "drop_newest":
                self.dropped += 1
                return 1
            self._items.popleft()
            self.dropped += 1
            self._items.append(item)
            return 1
        self._items.append(item)
        return 0

    def take(self, n: int) -> list[Any]:
        """Remove and return up to n oldest items (caller holds ``lock``)."""
        out = []
        while self._items and len(out) < n:
            out.append(self._items.popleft())
        return out

    def put_back(self, items: list[Any], limit: int, policy: str) -> int:
        """Return items that could not be written to the FRONT (they are older). Trims to the limit."""
        for item in reversed(items):
            self._items.appendleft(item)
        dropped = 0
        while limit > 0 and len(self._items) > limit:
            if policy == "drop_newest":
                self._items.pop()
            else:
                self._items.popleft()
            dropped += 1
        self.dropped += dropped
        return dropped

    def clear(self) -> int:
        n = len(self._items)
        self._items.clear()
        return n
