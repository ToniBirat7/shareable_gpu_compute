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
