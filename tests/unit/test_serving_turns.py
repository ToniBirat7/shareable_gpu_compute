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
