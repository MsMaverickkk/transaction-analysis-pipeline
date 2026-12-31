"""Per-user key-value cache: in-memory, thread-safe, TTL plus LRU eviction.

Keys follow the brief: user:{id}:profile, user:{id}:query_history, user:{id}:viz_state.
Finished answers are kept too, under user:{id}:answer:..., so a repeated question is instant.
"""
from __future__ import annotations

import copy
import threading
import time
from collections import OrderedDict
from typing import Any, Callable


class KVStore:
    def __init__(self, max_entries: int, clock: Callable[[], float] = time.monotonic):
        self._data: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self._max, self._clock, self._lock = max_entries, clock, threading.RLock()

    def get(self, key: str) -> Any | None:
        with self._lock:
            entry = self._data.get(key)
            if entry is None:
                return None
            if self._clock() >= entry[0]:
                del self._data[key]
                return None
            self._data.move_to_end(key)
            return copy.deepcopy(entry[1])  # callers must not mutate cached state

    def set(self, key: str, value: Any, ttl_s: float) -> None:
        with self._lock:
            self._data[key] = (self._clock() + ttl_s, copy.deepcopy(value))
            self._data.move_to_end(key)
            while len(self._data) > self._max:
                self._data.popitem(last=False)

    def append(self, key: str, value: Any, ttl_s: float, keep: int) -> None:
        with self._lock:
            self.set(key, ((self.get(key) or []) + [value])[-keep:], ttl_s)

    def delete(self, key: str) -> None:
        with self._lock:
            self._data.pop(key, None)


class UserCache:
    def __init__(self, store: KVStore, profile_ttl_s: float, session_ttl_s: float, history_size: int,
                 answer_ttl_s: float = 3600.0):
        self._kv, self._profile_ttl, self._session_ttl = store, profile_ttl_s, session_ttl_s
        self._history_size, self._answer_ttl = history_size, answer_ttl_s

    @staticmethod
    def key(user_id: str, kind: str) -> str:
        return f"user:{user_id}:{kind}"

    def get_profile(self, user_id: str, fingerprint: str) -> dict | None:
        """A profile only counts as a hit if it was built from the current rows."""
        entry = self._kv.get(self.key(user_id, "profile"))
        return entry["profile"] if entry and entry["fingerprint"] == fingerprint else None

    def set_profile(self, user_id: str, fingerprint: str, profile: dict) -> None:
        self._kv.set(self.key(user_id, "profile"),
                     {"fingerprint": fingerprint, "profile": profile}, self._profile_ttl)

    def history(self, user_id: str) -> list[tuple[str, str, str]]:
        return self._kv.get(self.key(user_id, "query_history")) or []

    def add_history(self, user_id: str, prompt: str, operation: str, summary: str) -> None:
        self._kv.append(self.key(user_id, "query_history"), (prompt, operation, summary),
                        self._session_ttl, self._history_size)

    def viz_state(self, user_id: str) -> dict | None:
        return self._kv.get(self.key(user_id, "viz_state"))

    def set_viz_state(self, user_id: str, state: dict) -> None:
        self._kv.set(self.key(user_id, "viz_state"), state, self._session_ttl)

    def get_answer(self, user_id: str, version: str, prompt: str) -> dict | None:
        return self._kv.get(self._answer_key(user_id, version, prompt))

    def set_answer(self, user_id: str, version: str, prompt: str, answer: dict) -> None:
        self._kv.set(self._answer_key(user_id, version, prompt), answer, self._answer_ttl)

    def _answer_key(self, user_id: str, version: str, prompt: str) -> str:
        """`version` identifies the data, so an answer from older rows can't be found again."""
        same = " ".join(prompt.lower().split()).rstrip("?!. ")
        return self.key(user_id, f"answer:{version}:{same}")

    def invalidate(self, user_id: str) -> None:
        for kind in ("profile", "query_history", "viz_state"):
            self._kv.delete(self.key(user_id, kind))
