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
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

# Requests one job may have waiting for a row, and how many of them may be one
# person's. Past either a client is told to come back rather than left holding
# a connection nothing will answer soon; the second is what keeps one person's
# script from being the reason everybody else is told that.
MAX_WAITING = 256
MAX_WAITING_EACH = 16
# What a trainer says about a request: a piece of text, then how it ended.
EVENTS = frozenset({"token", "answered"})


class Busy(RuntimeError):
    """Too many requests are waiting: this person's, or everybody's."""


@dataclass
class Ask:
    """One client's request, and where its answer is delivered."""

    id: str
    job_id: str
    payload: dict[str, Any]
    loop: asyncio.AbstractEventLoop
    # Whose it is (a key's id): what the queue is fair between.
    person: str = "anyone"
    events: asyncio.Queue[dict[str, Any]] = field(default_factory=asyncio.Queue)
    taken_by: str = ""
    # The tokens of a day's quota it holds until answered (`Keys.reserve`).
    hold: Any = None
    # The next piece number the client has not read: a batch sent again after
    # a lost reply carries pieces already delivered.
    heard: int = 0


# People whose last turn is remembered, for the order of the next.
SERVED_KEPT = 4096


class Serving:
    def __init__(self, answered: Callable[[Ask, dict[str, Any]], None] | None = None) -> None:
        self._lock = threading.Lock()
        self._waiting: dict[str, list[Ask]] = {}
        self._open: dict[str, Ask] = {}
        # Requests whose client has gone while a stage was still answering.
        # Kept until the stage says how it ended, so what it generated for
        # them is still counted against whoever asked.
        self._left: dict[str, Ask] = {}
        # When each person was last given a row, as a count of rows given.
        self._turn = 0
        self._served: dict[str, int] = {}
        self._answered = answered
        # Jobs whose first stage has asked for a request since it was placed
        # (I17): it asks only once its trainer is loaded and idle, so this is
        # a model that can answer, where a placement still loading cannot.
        self._ready: set[str] = set()

    def asked(self, job_id: str) -> None:
        """Its first stage asked for a request: it can answer (I17)."""
        with self._lock:
            self._ready.add(job_id)

    def ready(self, job_id: str) -> bool:
        with self._lock:
            return job_id in self._ready

    def ask(self, job_id: str, payload: dict[str, Any], person: str = "anyone") -> Ask:
        """Queue a request. Called on the event loop that will read the answer."""
        with self._lock:
            line = self._waiting.setdefault(job_id, [])
            mine = sum(1 for a in line if a.person == person)
            if mine >= MAX_WAITING_EACH:
                raise Busy(f"{mine} of your requests are already waiting for this model")
            if len(line) >= MAX_WAITING:
                raise Busy(f"{len(line)} requests are already waiting for this model")
            ask = Ask(
                id=f"chatcmpl-{secrets.token_hex(12)}", job_id=job_id,
                payload=payload, loop=asyncio.get_running_loop(), person=person,
            )
            line.append(ask)
            self._open[ask.id] = ask
            return ask

    def take(self, job_id: str, node_id: str) -> dict[str, Any] | None:
        """The next request for this job, for the stage that will answer it.

        Not the oldest: the oldest request of **whoever is being answered
        least**. A row goes to the person with the fewest conversations in
        progress, then to the one who has waited longest for a turn, so a
        person with fifty requests queued holds no more rows than a person
        with one, once the second arrives.
        """
        with self._lock:
            line = self._waiting.get(job_id)
            if not line:
                return None
            talking: dict[str, int] = {}
            for a in self._open.values():
                if a.job_id == job_id and a.taken_by:
                    talking[a.person] = talking.get(a.person, 0) + 1
            ask = min(line, key=lambda a: (
                talking.get(a.person, 0), self._served.get(a.person, -1)))
            line.remove(ask)
            ask.taken_by = node_id
            self._turn += 1
            self._served[ask.person] = self._turn
            if len(self._served) > SERVED_KEPT:
                # The oldest half: a person not answered for that many turns
                # is ordered as one never answered, which is what they are
                # for the people waiting now. One entry per caller otherwise,
                # and on an open pool a caller is an address (D15).
                kept = sorted(self._served.items(), key=lambda kv: kv[1])
                self._served = dict(kept[len(kept) // 2:])
            return {"id": ask.id, **ask.payload}

    def deliver(self, node_id: str, events: list[dict[str, Any]]) -> list[str]:
        """Hand a stage's events to their clients. Returns the requests nobody reads.

        Only the stage that took a request may speak for it: an event names the
        request it belongs to, and a name is all another machine would need.
        """
        dropped: list[str] = []
        done: list[tuple[Ask, dict[str, Any]]] = []
        with self._lock:
            for e in events:
                rid = str(e.get("request", ""))
                ask = self._open.get(rid)
                if ask is None or ask.taken_by != node_id:
                    left = self._left.get(rid)
                    if left is not None and left.taken_by == node_id \
                            and e.get("event") == "answered":
                        del self._left[rid]
                        done.append((left, e))
                    if rid and rid not in dropped:
                        dropped.append(rid)
                    continue
                if e.get("event") == "answered":
                    del self._open[rid]
                    done.append((ask, e))
                elif isinstance(n := e.get("n"), int):
                    if n < ask.heard:
                        continue
                    ask.heard = n + 1
                ask.loop.call_soon_threadsafe(ask.events.put_nowait, dict(e))
        if self._answered is not None:
            for ask, e in done:
                self._answered(ask, e)
        # A request the stage says it has finished is not one to stop: its row
        # is over and its `.drop` already removed, so one written now is read
        # by nobody and stays for the life of the job (review, 2026-11-08).
        over = {str(e.get("request", "")) for e in events if e.get("event") == "answered"}
        return [rid for rid in dropped if rid not in over]

    def drop(self, ask: Ask) -> None:
        """The client is gone, or was answered. Safe to call twice."""
        with self._lock:
            if self._open.pop(ask.id, None) is not None and ask.taken_by:
                self._left[ask.id] = ask
            line = self._waiting.get(ask.job_id)
            if line and ask in line:
                line.remove(ask)

    def waiting(self, job_id: str) -> int:
        with self._lock:
            return len(self._waiting.get(job_id) or ())

    def load(self, job_id: str) -> dict[str, int]:
        """Conversations a stage is answering now and requests still waiting
        for a row (F11): a full model and an idle one read the same without it.
        """
        with self._lock:
            answering = sum(1 for a in self._open.values() if a.job_id == job_id and a.taken_by)
            return {"answering": answering, "waiting": len(self._waiting.get(job_id) or ())}

    def _end(self, gone: list[Ask], why: str, status: int | None = None) -> None:
        for a in gone:
            a.loop.call_soon_threadsafe(a.events.put_nowait, {
                "event": "answered", "request": a.id, "error": why,
                **({"status": status} if status else {}),
            })

    def forget(self, job_id: str) -> None:
        """A job ended: whoever was waiting on it is told, not left to time out."""
        with self._lock:
            gone = [a for a in self._open.values() if a.job_id == job_id]
            for a in gone:
                del self._open[a.id]
            self._waiting.pop(job_id, None)
            self._ready.discard(job_id)
            self._left = {k: a for k, a in self._left.items() if a.job_id != job_id}
        self._end(gone, "the model stopped being served")

    def replaced(self, job_id: str,
                 why: str = "the model moved to other machines mid-answer; ask again") -> None:
        """A job was placed on other machines (I3), or put to sleep (I16). What
        its old first stage was answering will never finish, so it ends now, as
        a 503 a client may retry; what nobody had taken yet stays queued for the
        next first stage."""
        with self._lock:
            gone = [a for a in self._open.values() if a.job_id == job_id and a.taken_by]
            for a in gone:
                del self._open[a.id]
            self._ready.discard(job_id)
            self._left = {k: a for k, a in self._left.items() if a.job_id != job_id}
        self._end(gone, why, 503)

    def forget_person(self, person: str) -> None:
        """A key was taken back: what it had waiting or in progress ends now.

        The stage hears on its next report that nobody is reading, exactly as
        it does when a client hangs up, and stops.
        """
        with self._lock:
            gone = [a for a in self._open.values() if a.person == person]
            for a in gone:
                del self._open[a.id]
                if a.taken_by:
                    self._left[a.id] = a
                line = self._waiting.get(a.job_id)
                if line and a in line:
                    line.remove(a)
        self._end(gone, "this key was revoked")
