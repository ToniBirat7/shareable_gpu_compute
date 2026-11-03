"""Live state, pushed once, instead of asked for by everybody.

The dashboard runs nine SWR pollers at two to eight seconds each. Twenty
students watching on phones is on the order of a hundred requests a second
against **one** coordinator (D26) - and it contends with the outer averaging,
which is already the busiest the orchestrator gets and already makes it
unreachable for a minute or two per boundary.

Server-sent events, not WebSockets: everything here is one-directional, a
browser gets `EventSource` reconnection for free, and there is no second
protocol to authenticate.

## The rule that shapes all of it

**Publishing never happens under the shared lock.** Every `JobQueue` method
takes one RLock, `Dispatcher.tick` is `@guarded`, and `accept_sync` is a
module-level function *specifically* so the averaging cannot run inside it. A
hub that fanned out from inside `record_progress` would hold that lock across
every subscriber, so one phone on a stalled TCP window would stall every
heartbeat behind it - and the phi-accrual detector would read that as the pool
dying.

So the publish calls live at the *call sites*, after the locked work returns,
and never inside the guarded methods themselves. Nothing in this module
acquires that lock or knows it exists.

## Two threads

The dispatcher runs on its own `threading.Thread`; routes run on the event
loop. `asyncio.Queue` is not thread-safe, so a publish from off the loop is
scheduled onto it with `call_soon_threadsafe`. Getting that wrong is not a
visible failure - it is a queue that is *usually* fine and occasionally
corrupts, which is the worst kind.

## A slow reader is dropped, not waited for

Each subscriber has a bounded queue. A client that has not drained 64 events is
either gone or on a connection that cannot keep up, and neither is worth the
coordinator's memory: it is unsubscribed and its stream ends. This is the same
argument `auth.py` makes for HMAC tokens over a table of live credentials -
unbounded state kept on behalf of somebody who may never come back is the thing
to avoid, not the reconnection.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from typing import Any

from daemon.utils.logging import get_logger

log = get_logger(__name__)

# How many events a subscriber may fall behind by before it is dropped.
#
# Sized against a burst rather than a rate: an outer step closing publishes one
# event per group, a re-plan one per stage, and a dispatcher tick can do both at
# once. 64 absorbs any of that with room over; a client that has not drained it
# is not slow, it is gone.
QUEUE_DEPTH = 64

# How long a stream waits before sending a comment nobody reads.
#
# **Load-bearing on a campus network.** An idle HTTP connection is dropped by
# NAT, by any reverse proxy in front of this, and by several corporate Wi-Fi
# controllers - typically between 30 and 120 seconds. A stream that is correct
# and silent looks exactly like one that has died.
KEEPALIVE_S = 15.0

# An event and not a comment, so a page can tell a quiet stream from a dead one.
# A comment is never shown to `EventSource`, and the dashboard's proxy (a Next
# rewrite) keeps the browser's side of a stream open after the coordinator's
# has gone (2026-10-08): the page saw neither an error nor a ping, and waited.
# A client with no listener for `ping` drops it, as it drops any unnamed kind.
PING = "event: ping\ndata: {}\n\n"


def frame(kind: str, data: dict[str, Any]) -> str:
    """One event, on the wire.

    `at` is added here rather than by each caller, because a consumer wants to
    know when the orchestrator said it - not when a browser happened to read it,
    which after a reconnect can be much later.
    """
    body = json.dumps({"at": time.time(), **data}, default=str)
    return f"event: {kind}\ndata: {body}\n\n"


class EventHub:
    """Who is listening, and what they have not read yet."""

    def __init__(self, depth: int = QUEUE_DEPTH) -> None:
        self.depth = depth
        self._subscribers: set[asyncio.Queue[str]] = set()
        self._loop: asyncio.AbstractEventLoop | None = None
        self.published = 0
        self.dropped = 0

    # ───────────────────────── subscribing ─────────────────────────

    def subscribe(self) -> asyncio.Queue[str]:
        """A queue for one stream. Call it from the loop; the stream is on it."""
        self._loop = asyncio.get_running_loop()
        q: asyncio.Queue[str] = asyncio.Queue(maxsize=self.depth)
        self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[str]) -> None:
        """Idempotent, because the drop path and the disconnect path both call it."""
        self._subscribers.discard(q)

    @property
    def subscribers(self) -> int:
        return len(self._subscribers)

    # ───────────────────────── publishing ─────────────────────────

    def publish(self, kind: str, data: dict[str, Any]) -> None:
        """Send one event to everybody listening. Never blocks, never raises.

        **Never raises** is the contract that matters. Every caller is a piece of
        the orchestrator doing something more important than telling a browser
        about it - settling a job, closing an outer step, condemning a machine -
        and a hub that could throw would turn a cosmetic failure into one of
        those.
        """
        if not self._subscribers:
            return
        try:
            payload = frame(kind, data)
        except (TypeError, ValueError) as exc:
            # A value that will not serialise is this module's bug, not the
            # caller's problem. Say so and carry on.
            log.warning("event could not be serialised", kind=kind, why=str(exc))
            return

        loop = self._loop
        if loop is None:
            return
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is loop:
            self._fan_out(payload)
        else:
            # Off the loop - the dispatcher's own thread. `asyncio.Queue` is not
            # thread-safe, and the failure mode of pretending otherwise is a
            # queue that is usually fine.
            # The loop closing is the one way this fails, and it means the
            # process is going down. There is nobody to tell.
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(self._fan_out, payload)

    def _fan_out(self, payload: str) -> None:
        """On the loop, always. Drops whoever cannot keep up."""
        dead = []
        for q in self._subscribers:
            try:
                q.put_nowait(payload)
            except asyncio.QueueFull:
                dead.append(q)
        for q in dead:
            self._subscribers.discard(q)
            self.dropped += 1
        if dead:
            log.info(
                "dropped a subscriber that stopped reading",
                behind_by=self.depth, subscribers=len(self._subscribers),
            )
        self.published += 1

    async def stream(self, is_disconnected: Any = None) -> Any:
        """The body of one SSE response.

        `is_disconnected` is Starlette's `request.is_disconnected`, injected so
        this is testable without a client - and awaited only between events,
        because a disconnect noticed a keepalive late costs nothing and one
        checked in a tight loop is a busy wait.
        """
        q = self.subscribe()
        try:
            while True:
                if q not in self._subscribers:
                    # Dropped by `_fan_out`. What is still queued is stale, and
                    # a stream that went on pinging would tell the page it is
                    # live while nothing reaches it again (D8). Ending it makes
                    # the browser reconnect and the page ask everything once.
                    return
                try:
                    yield await asyncio.wait_for(q.get(), timeout=KEEPALIVE_S)
                except TimeoutError:
                    yield PING
                    if is_disconnected is not None and await is_disconnected():
                        return
        finally:
            # A generator that is closed - the client went away mid-yield -
            # lands here too, which is what stops a subscriber outliving its
            # stream and holding a queue nobody drains.
            self.unsubscribe(q)


_hub = EventHub()


def hub() -> EventHub:
    return _hub


def reset() -> None:
    """Forget every subscriber. For tests, and for `reset_state`."""
    global _hub
    _hub = EventHub()
