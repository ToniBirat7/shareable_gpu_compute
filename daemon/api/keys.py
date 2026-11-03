"""A key per person for the served models (Q4).

The operator token opens everything a pool has, so it is not what a classmate
is handed to try a model. A key opens `/v1/*` and nothing else, names who is
asking - which is what a fair queue and a quota both need - and can be taken
back without touching anybody else's.

Only a key's SHA-256 is kept. A key is 192 random bits, so there is nothing for
a slow hash to protect, and a lookup is one dictionary read rather than a scan.

State lives here in memory and is written through to the store when there is
one: revoking is a dictionary write, so the very next request is refused, and a
coordinator with no database (a test, a manual run) has keys all the same.
"""

from __future__ import annotations

import secrets
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from typing import Any

PREFIX = "dscp-"


@dataclass
class Person:
    """Who a request is from. `key_id` is what a queue and a quota are kept by."""

    key_id: str
    name: str
    daily_tokens: int = 0
    created_at: float = 0.0
    revoked_at: float | None = None


# Not a key: the pool is open, or the operator token was used. Each is one
# person as far as the queue is concerned, so the open pool's many callers
# share a turn - which is the reason to hand out keys.
ANYONE = Person(key_id="anyone", name="anyone")
OPERATOR = Person(key_id="operator", name="operator")


def _digest(key: str) -> str:
    return sha256(key.encode()).hexdigest()


@dataclass
class Hold:
    """Tokens of one day set aside for one request until it is answered (I10)."""

    key_id: str
    day: str
    tokens: int
    settled: bool = False


def _day(at: float) -> str:
    return time.strftime("%Y-%m-%d", time.gmtime(at))


class Keys:
    def __init__(self, store: Any = None, clock: Callable[[], float] = time.time) -> None:
        self._lock = threading.Lock()
        self._store = store
        self._clock = clock
        self._people: dict[str, Person] = {}
        self._by_digest: dict[str, str] = {}
        # (key_id, day) -> [requests, prompt tokens, completion tokens]
        self._used: dict[tuple[str, str], list[int]] = {}
        # (key_id, day) -> tokens set aside for requests not yet answered
        self._held: dict[tuple[str, str], int] = {}
        self._ever: dict[str, list[int]] = {}
        if store is not None:
            for row in store.api_keys():
                self._people[row["key_id"]] = Person(
                    key_id=row["key_id"], name=row["name"],
                    daily_tokens=int(row["daily_tokens"]), created_at=float(row["created_at"]),
                    revoked_at=row["revoked_at"],
                )
                self._by_digest[row["digest"]] = row["key_id"]
            today = _day(clock())
            for row in store.api_usage(today):
                self._used[(row["key_id"], today)] = [
                    int(row["requests"]), int(row["prompt_tokens"]),
                    int(row["completion_tokens"])]
            for row in store.api_usage():
                self._ever[row["key_id"]] = [
                    int(row["requests"]), int(row["prompt_tokens"]),
                    int(row["completion_tokens"])]

    def mint(self, name: str, daily_tokens: int = 0) -> tuple[Person, str]:
        """A new key. The second value is the only time it exists in the clear."""
        key = PREFIX + secrets.token_urlsafe(24)
        person = Person(
            key_id=secrets.token_hex(6), name=name, daily_tokens=max(0, daily_tokens),
            created_at=self._clock(),
        )
        with self._lock:
            self._people[person.key_id] = person
            self._by_digest[_digest(key)] = person.key_id
            if self._store is not None:
                self._store.put_api_key(
                    person.key_id, name, _digest(key), person.daily_tokens, person.created_at)
        return person, key

    def find(self, presented: str) -> Person | None:
        """Whose key this is, or None for one that is unknown or taken back."""
        if not presented.startswith(PREFIX):
            return None
        with self._lock:
            person = self._people.get(self._by_digest.get(_digest(presented), ""))
        return person if person is not None and person.revoked_at is None else None

    def revoke(self, key_id: str) -> bool:
        with self._lock:
            person = self._people.get(key_id)
            if person is None or person.revoked_at is not None:
                return False
            person.revoked_at = self._clock()
            if self._store is not None:
                self._store.revoke_api_key(key_id, person.revoked_at)
        return True

    def reserve(self, person: Person, want: int) -> Hold | None:
        """Up to `want` of what is left of today, set aside for one request.

        None when the key has no limit. What was left used to be read once a
        request and nothing kept, so requests sent at once could each be given
        the whole of it (I10). What the answer does not use comes back when it
        is answered (`spend`), and all of it when it never is (`release`).
        """
        if person.daily_tokens <= 0:
            return None
        with self._lock:
            day = _day(self._clock())
            used = self._used.get((person.key_id, day), [0, 0, 0])
            held = self._held.get((person.key_id, day), 0)
            n = max(0, min(want, person.daily_tokens - used[1] - used[2] - held))
            if n:
                self._held[(person.key_id, day)] = held + n
            return Hold(person.key_id, day, n)

    def release(self, hold: Hold | None) -> None:
        """Give back what a request held. Safe to call twice, and after `spend`."""
        if hold is not None:
            with self._lock:
                self._free(hold)

    def _free(self, hold: Hold) -> None:
        if hold.settled:
            return
        hold.settled = True
        k = (hold.key_id, hold.day)
        left = self._held.get(k, 0) - hold.tokens
        if left > 0:
            self._held[k] = left
        else:
            self._held.pop(k, None)

    def spend(self, key_id: str, prompt: int, completion: int, hold: Hold | None = None) -> None:
        """Count one answered request against whoever asked, and end what it held."""
        with self._lock:
            if hold is not None:
                self._free(hold)
            if key_id not in self._people:
                return
            day = _day(self._clock())
            for used in (self._used.setdefault((key_id, day), [0, 0, 0]),
                         self._ever.setdefault(key_id, [0, 0, 0])):
                used[0] += 1
                used[1] += prompt
                used[2] += completion
            if self._store is not None:
                self._store.add_api_usage(key_id, day, prompt, completion)

    def left_today(self, person: Person) -> int | None:
        """Tokens this person may still use today, or None when there is no limit."""
        if person.daily_tokens <= 0:
            return None
        with self._lock:
            day = _day(self._clock())
            used = self._used.get((person.key_id, day), [0, 0, 0])
            held = self._held.get((person.key_id, day), 0)
        return max(0, person.daily_tokens - used[1] - used[2] - held)

    def listing(self) -> list[dict[str, Any]]:
        with self._lock:
            day = _day(self._clock())
            return [
                {
                    "key_id": p.key_id, "name": p.name, "daily_tokens": p.daily_tokens,
                    "created_at": p.created_at, "revoked_at": p.revoked_at,
                    "today": dict(zip(("requests", "prompt_tokens", "completion_tokens"),
                                      self._used.get((p.key_id, day), [0, 0, 0]), strict=True)),
                    "total": dict(zip(("requests", "prompt_tokens", "completion_tokens"),
                                      self._ever.get(p.key_id, [0, 0, 0]), strict=True)),
                }
                for p in sorted(self._people.values(), key=lambda p: p.created_at)
            ]
