"""Live state pushed once, instead of asked for by everybody (F.4).

Nine SWR pollers at two to eight seconds each, times twenty students on phones,
is about a hundred requests a second against one coordinator - contending with
the outer averaging that already makes it unreachable for a minute a boundary.

What these defend is mostly the ways a push hub goes wrong in a way polling
cannot: a subscriber that stops reading and is paid for forever, a stream that
is correct and silent until a NAT drops it, a publish from the dispatcher's
thread touching an `asyncio.Queue` that belongs to the loop, and a hub that can
raise inside the orchestrator doing something more important.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from daemon.api import events
from daemon.scheduler.progress import JobProgress

pytestmark = pytest.mark.asyncio


@pytest.fixture(autouse=True)
def _fresh():
    events.reset()
    yield
    events.reset()


def parse(payload: str) -> tuple[str, dict]:
    """`event: kind\\ndata: {...}\\n\\n` back into its two halves."""
    kind, data, blank = payload.split("\n", 2)
    assert blank == "\n", "an SSE frame ends with a blank line or nothing parses it"
    return kind.removeprefix("event: "), json.loads(data.removeprefix("data: "))


# ───────────────────────── delivery ─────────────────────────


async def test_an_event_reaches_everybody_listening():
    hub = events.EventHub()
    a, b = hub.subscribe(), hub.subscribe()
    hub.publish("job_progress", {"job_id": "j", "step": 12})

    for q in (a, b):
        kind, data = parse(q.get_nowait())
        assert kind == "job_progress"
        assert data["job_id"] == "j" and data["step"] == 12


async def test_job_progress_event_carries_the_reporting_groups_throughput(monkeypatch):
    from daemon.api import orchestrator

    progress = JobProgress()
    progress.track("solo", 0, 0)
    progress.accept("solo", {"event": "ready", "tokens_per_step": 128})
    progress.accept("solo", {"event": "step", "step": 0, "ms": 100})
    job = SimpleNamespace(
        job_id="j", state=SimpleNamespace(value="running"), model_name="m",
        steps=10, plan=None, restarts=0, seq_len=16, progress=progress,
    )
    hub = events.EventHub()
    q = hub.subscribe()
    monkeypatch.setattr(events, "hub", lambda: hub)

    orchestrator._publish_progress(job, "solo")
    kind, data = parse(q.get_nowait())
    assert kind == "job_progress"
    assert data["group_id"] == 0
    assert data["throughput"] == {
        "steps_s": 10.0, "samples_s": 80.0, "tokens_s": 1280.0,
    }


async def test_every_event_is_stamped_by_the_orchestrator():
    """When it was said, not when a browser read it - which after a reconnect
    can be much later."""
    hub = events.EventHub()
    q = hub.subscribe()
    hub.publish("cluster", {"registered": 3})
    _, data = parse(q.get_nowait())
    assert isinstance(data["at"], float) and data["at"] > 0


async def test_publishing_to_nobody_is_free_and_silent():
    hub = events.EventHub()
    hub.publish("job_state", {"job_id": "j"})
    assert hub.published == 0 and hub.subscribers == 0


async def test_a_value_with_no_json_form_is_stringified_rather_than_dropped():
    """`default=str`, and it earns its place: enums, `Path`s and timestamps all
    arrive as something readable instead of costing the whole event.

    The cost is that a genuinely wrong value - a set, here - reaches a browser
    as its `repr` rather than as an error. That is the right way round: the
    event is a fact about a run, and losing it to make a type mistake louder
    would be paying with the thing somebody is watching.
    """
    hub = events.EventHub()
    q = hub.subscribe()
    hub.publish("job_state", {"bad": {1, 2, 3}})
    _, data = parse(q.get_nowait())
    assert data["bad"] == "{1, 2, 3}"


async def test_a_structure_json_cannot_walk_is_dropped_and_never_raised():
    """Every caller is doing something more important than telling a browser
    about it - settling a job, closing an outer step, condemning a machine - so
    a hub that could throw would turn a cosmetic failure into one of those.
    `default=str` does not save a circular reference; this does."""
    hub = events.EventHub()
    q = hub.subscribe()
    loop: dict = {}
    loop["self"] = loop
    hub.publish("job_state", loop)
    assert q.empty()

    hub.publish("job_state", {"good": 1})
    assert not q.empty(), "one bad event killed the hub"


# ───────────────────────── the slow reader ─────────────────────────


async def test_a_subscriber_that_stops_reading_is_dropped_not_carried():
    """Unbounded state kept for somebody who may never come back is the thing to
    avoid - the same argument `auth.py` makes for tokens over a table."""
    hub = events.EventHub(depth=4)
    slow = hub.subscribe()
    fast = hub.subscribe()

    for i in range(4):
        hub.publish("job_progress", {"step": i})
        fast.get_nowait()                      # keeping up

    assert hub.subscribers == 2
    hub.publish("job_progress", {"step": 99})  # the fifth, with four unread
    assert hub.subscribers == 1, "a client four events behind was kept"
    assert hub.dropped == 1
    assert slow.qsize() == 4                   # and nothing was forced into it

    # The one still reading is unaffected.
    _, data = parse(fast.get_nowait())
    assert data["step"] == 99


async def test_dropping_one_subscriber_does_not_disturb_the_others():
    hub = events.EventHub(depth=1)
    doomed = hub.subscribe()
    alive = hub.subscribe()
    hub.publish("cluster", {"n": 1})
    alive.get_nowait()
    hub.publish("cluster", {"n": 2})           # doomed is full
    alive.get_nowait()
    assert hub.subscribers == 1
    assert doomed.qsize() == 1


# ───────────────────────── the stream ─────────────────────────


async def test_a_stream_yields_what_is_published_to_it():
    hub = events.EventHub()
    stream = hub.stream()
    task = asyncio.create_task(anext(stream))   # type: ignore[arg-type]
    await asyncio.sleep(0)                      # let it subscribe
    hub.publish("job_state", {"job_id": "j", "state": "running"})
    kind, data = parse(await asyncio.wait_for(task, timeout=1.0))
    assert kind == "job_state" and data["state"] == "running"
    await stream.aclose()


async def test_an_idle_stream_says_something_before_a_nat_drops_it(monkeypatch):
    """A stream that is correct and silent looks exactly like one that died.
    Campus NAT and any reverse proxy drop an idle connection in 30-120 s.

    An event, not a comment: `EventSource` never shows a page a comment, and
    behind the dashboard's proxy a dead coordinator left the page's stream open
    and silent, so the page could not tell (2026-10-08)."""
    monkeypatch.setattr(events, "KEEPALIVE_S", 0.01)
    hub = events.EventHub()
    stream = hub.stream()
    got = await asyncio.wait_for(anext(stream), timeout=1.0)  # type: ignore[arg-type]
    assert got == events.PING
    kind, _ = parse(got)
    assert kind == "ping", "a keepalive must be an event a page can see"
    await stream.aclose()


async def test_a_disconnected_client_ends_its_stream(monkeypatch):
    """Checked at the keepalive rather than in a tight loop: a disconnect
    noticed fifteen seconds late costs nothing, and one checked continuously is
    a busy wait on every connected browser."""
    monkeypatch.setattr(events, "KEEPALIVE_S", 0.01)

    async def gone() -> bool:
        return True

    hub = events.EventHub()
    stream = hub.stream(gone)
    # The keepalive comes first - the stream does not know yet - and the
    # disconnect is noticed immediately after it.
    assert await asyncio.wait_for(anext(stream), timeout=1.0) == events.PING  # type: ignore[arg-type]
    with pytest.raises(StopAsyncIteration):
        await asyncio.wait_for(anext(stream), timeout=1.0)  # type: ignore[arg-type]
    assert hub.subscribers == 0, "a disconnected client kept its queue"


async def test_a_dropped_subscriber_s_stream_ends(monkeypatch):
    """Dropped means the response ends. It used to drain what was queued and
    then send a ping every 15 s forever, so the page's watchdog kept hearing a
    live stream that would never carry another event, and every query stayed
    at the slow interval for the rest of the session (D8, U3). Ending it is
    what makes the browser reconnect and the page ask everything once."""
    monkeypatch.setattr(events, "KEEPALIVE_S", 0.01)
    hub = events.EventHub(depth=2)
    stream = hub.stream()
    task = asyncio.create_task(anext(stream))   # type: ignore[arg-type]
    await asyncio.sleep(0)                      # subscribed, waiting
    hub.publish("job_progress", {"step": 0})
    await asyncio.wait_for(task, timeout=1.0)   # read one, then stopped reading
    for step in range(1, 4):
        hub.publish("job_progress", {"step": step})
    assert hub.dropped == 1
    with pytest.raises(StopAsyncIteration):
        await asyncio.wait_for(anext(stream), timeout=1.0)  # type: ignore[arg-type]


async def test_closing_a_stream_unsubscribes_it():
    """The client went away mid-yield. Without the `finally` the subscriber
    outlives its stream and holds a queue nobody drains."""
    hub = events.EventHub()
    stream = hub.stream()
    task = asyncio.create_task(anext(stream))   # type: ignore[arg-type]
    await asyncio.sleep(0)
    assert hub.subscribers == 1
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    await stream.aclose()
    assert hub.subscribers == 0


# ───────────────────────── two threads ─────────────────────────


async def test_a_publish_from_another_thread_lands_on_the_loop():
    """The dispatcher runs on its own `threading.Thread`. `asyncio.Queue` is not
    thread-safe, and the failure mode of pretending otherwise is a queue that is
    usually fine and occasionally corrupts."""
    hub = events.EventHub()
    q = hub.subscribe()

    await asyncio.to_thread(hub.publish, "job_state", {"job_id": "from-a-thread"})
    # Scheduled onto the loop rather than touched from the thread, so it lands
    # on the next pass rather than immediately.
    got = await asyncio.wait_for(q.get(), timeout=1.0)
    _, data = parse(got)
    assert data["job_id"] == "from-a-thread"


async def test_a_publish_before_anybody_subscribed_is_not_an_error():
    """`_loop` is captured on the first subscribe. A dispatcher tick that fires
    before any browser connects must not raise inside the loop that notices
    machines dying."""
    hub = events.EventHub()
    await asyncio.to_thread(hub.publish, "cluster", {"registered": 0})
    assert hub.subscribers == 0


def test_a_state_published_while_a_report_lands_reads_the_stages_whole():
    """`_publish_state` read the stages without the lock its callers do not
    hold, while a report adds to them under it: "dictionary changed size
    during iteration" out of a cancel or a tick (D19)."""
    import threading
    import time

    from daemon.api import orchestrator
    from daemon.scheduler.jobs import JobState
    from daemon.scheduler.progress import StageProgress

    job = SimpleNamespace(
        job_id="j", state=JobState.RUNNING, model_name="m", steps=10, plan=None,
        restarts=0, reason="", progress=SimpleNamespace(stages={}),
    )
    for i in range(20_000):
        job.progress.stages[f"n{i}"] = StageProgress(f"n{i}", 0, 0, step=i)
    stop = threading.Event()

    def reports():
        i = 0
        while not stop.is_set():
            with orchestrator._registry.lock:
                job.progress.stages[f"x{i}"] = StageProgress(f"x{i}", 0, 0, step=1)
                time.sleep(0.0001)      # a report is more than one statement long
                job.progress.stages.pop(f"x{i}")
            i += 1

    import sys

    # Threads take turns every 5 ms, longer than one read of the stages takes;
    # a loaded machine gives a report its turn in the middle of one.
    was = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    t = threading.Thread(target=reports)
    t.start()
    try:
        for _ in range(300):
            orchestrator._publish_state(job)
    finally:
        stop.set()
        t.join()
        sys.setswitchinterval(was)
