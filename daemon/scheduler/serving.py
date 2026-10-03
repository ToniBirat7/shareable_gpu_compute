"""Requests for a model that is being served, between a client and a first stage.

A serving job (`mode=generate`, `serve=true`) keeps its stages loaded and
answers whatever arrives. Three parties meet here and none of them can call
another:

- a client holds an HTTP request open on the coordinator (`daemon/api/openai.py`);
- the first stage's supervisor asks the coordinator for the next request,
  because a worker dials out and is never dialled (D36);
- the first stage's tokens come back on the progress reports its supervisor
  already sends.

So a request waits in a queue per job until a first stage takes it, and what
that stage says about it is handed to the client's own queue. Nothing here is
stored: a request lives as long as the connection that made it, and a
coordinator that restarts has nobody left to answer.

One lock of its own. This is not `JobQueue` state and never takes its lock, so
a slow client cannot stand between a heartbeat and the scheduler.
"""

from __future__ import annotations

import asyncio
import secrets
import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Any

# Requests one job may have waiting for a stage. Past this a client is told to
# come back rather than left holding a connection nothing will answer soon.
MAX_WAITING = 64
# What a trainer says about a request: a piece of text, then how it ended.
EVENTS = frozenset({"token", "answered"})


class Busy(RuntimeError):
    """This job already has `MAX_WAITING` requests nobody has taken."""


@dataclass
class Ask:
    """One client's request, and where its answer is delivered."""

    id: str
    job_id: str
    payload: dict[str, Any]
    loop: asyncio.AbstractEventLoop
    events: asyncio.Queue[dict[str, Any]] = field(default_factory=asyncio.Queue)
    taken_by: str = ""


class Serving:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._waiting: dict[str, deque[Ask]] = {}
        self._open: dict[str, Ask] = {}

    def ask(self, job_id: str, payload: dict[str, Any]) -> Ask:
        """Queue a request. Called on the event loop that will read the answer."""
        with self._lock:
            line = self._waiting.setdefault(job_id, deque())
            if len(line) >= MAX_WAITING:
                raise Busy(f"{len(line)} requests are already waiting for this model")
            ask = Ask(
                id=f"chatcmpl-{secrets.token_hex(12)}", job_id=job_id,
                payload=payload, loop=asyncio.get_running_loop(),
            )
            line.append(ask)
            self._open[ask.id] = ask
            return ask

    def take(self, job_id: str, node_id: str) -> dict[str, Any] | None:
        """The next request for this job, for the stage that will answer it."""
        with self._lock:
            line = self._waiting.get(job_id)
            if not line:
                return None
            ask = line.popleft()
            ask.taken_by = node_id
            return {"id": ask.id, **ask.payload}

    def deliver(self, node_id: str, events: list[dict[str, Any]]) -> list[str]:
        """Hand a stage's events to their clients. Returns the requests nobody reads.

        Only the stage that took a request may speak for it: an event names the
        request it belongs to, and a name is all another machine would need.
        """
        dropped: list[str] = []
        with self._lock:
            for e in events:
                rid = str(e.get("request", ""))
                ask = self._open.get(rid)
                if ask is None or ask.taken_by != node_id:
                    if rid and rid not in dropped:
                        dropped.append(rid)
                    continue
                if e.get("event") == "answered":
                    del self._open[rid]
                ask.loop.call_soon_threadsafe(ask.events.put_nowait, dict(e))
        return dropped

    def drop(self, ask: Ask) -> None:
        """The client is gone, or was answered. Safe to call twice."""
        with self._lock:
            self._open.pop(ask.id, None)
            line = self._waiting.get(ask.job_id)
            if line and ask in line:
                line.remove(ask)

    def waiting(self, job_id: str) -> int:
        with self._lock:
            return len(self._waiting.get(job_id) or ())

    def forget(self, job_id: str) -> None:
        """A job ended: whoever was waiting on it is told, not left to time out."""
        with self._lock:
            gone = [a for a in self._open.values() if a.job_id == job_id]
            for a in gone:
                del self._open[a.id]
            self._waiting.pop(job_id, None)
        for a in gone:
            a.loop.call_soon_threadsafe(a.events.put_nowait, {
                "event": "answered", "request": a.id,
                "error": "the model stopped being served",
            })
