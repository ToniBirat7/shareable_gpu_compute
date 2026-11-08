"""Who is answered next on a served model, and what that remembers (I11, D15)."""

from __future__ import annotations


def test_the_turns_kept_are_bounded(monkeypatch):
    import asyncio

    from daemon.scheduler import serving

    monkeypatch.setattr(serving, "SERVED_KEPT", 8)
    s = serving.Serving()

    async def go():
        for i in range(100):
            s.ask("j", {}, person=f"p{i}")
            assert s.take("j", "lab0") is not None
    asyncio.run(go())
    assert len(s._served) <= 8


def test_a_served_model_says_how_many_it_is_answering_and_how_many_wait():
    """The serving card said how many conversations a model takes at once and
    not how many it had, so a person could not tell a full model from an idle
    one (F11)."""
    import asyncio

    from daemon.scheduler import serving

    s = serving.Serving()

    async def go():
        for i in range(3):
            s.ask("j", {}, person=f"p{i}")
        assert s.take("j", "lab0") is not None
    asyncio.run(go())
    assert s.load("j") == {"answering": 1, "waiting": 2}
    assert s.load("another") == {"answering": 0, "waiting": 0}


def test_a_request_the_stage_finished_is_not_dropped_again():
    """Its client hung up, the stage ended the row and said so, and the
    `answered` was answered with a drop: a `.drop` file nobody reads, one per
    hung-up request for the life of the job (review, 2026-11-08)."""
    import asyncio

    from daemon.scheduler import serving

    s = serving.Serving()

    async def go():
        ask = s.ask("j", {}, person="p")
        rid = s.take("j", "lab0")["id"]
        s.drop(ask)
        assert s.deliver("lab0", [{"event": "token", "text": "x", "request": rid}]) == [rid]
        assert s.deliver("lab0", [{"event": "answered", "request": rid}]) == []
        assert s.deliver("lab0", [{"event": "answered", "request": "never-seen"}]) == []
    asyncio.run(go())


def test_a_batch_sent_again_after_a_lost_reply_is_not_read_twice():
    """The supervisor keeps a batch whose reply it did not hear and sends it
    again; when the first had arrived, the client read every piece of it twice,
    words repeated in the middle of an answer (serving review, 2026-11-08). The
    trainer numbers each piece of a request, and a number already delivered is
    not delivered again."""
    import asyncio

    from daemon.scheduler import serving

    s = serving.Serving()

    async def go():
        ask = s.ask("j", {}, person="p")
        rid = s.take("j", "lab0")["id"]
        first = [{"event": "token", "request": rid, "text": "Hel", "n": 0},
                 {"event": "token", "request": rid, "text": "lo", "n": 1}]
        s.deliver("lab0", first)
        s.deliver("lab0", first)
        s.deliver("lab0", [*first[1:], {"event": "token", "request": rid, "text": " you", "n": 2},
                           {"event": "answered", "request": rid}])
        await asyncio.sleep(0)
        got = []
        while not ask.events.empty():
            got.append(ask.events.get_nowait())
        assert "".join(e.get("text", "") for e in got) == "Hello you"
        assert [e["event"] for e in got][-1] == "answered"
    asyncio.run(go())
