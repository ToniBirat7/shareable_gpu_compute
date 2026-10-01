"""`daemon/utils/memory.py`: the orchestrator asks glibc for one malloc arena."""

from __future__ import annotations

import ast
from pathlib import Path

from daemon.utils import memory


def test_it_takes_on_glibc_and_never_raises_elsewhere(monkeypatch):
    assert memory.one_malloc_arena() in (True, False)

    def no_libc(_name):
        raise OSError("no such library")

    monkeypatch.setattr(memory.ctypes, "CDLL", no_libc)
    assert memory.one_malloc_arena() is False


def test_the_orchestrator_asks_before_it_serves():
    """Before `create_app`, so before any thread exists. Checked by reading
    the launcher, because starting it would bind a port."""
    src = (Path(__file__).parents[2] / "scripts/ops/orchestrator.py").read_text()
    main = next(n for n in ast.parse(src).body
                if isinstance(n, ast.FunctionDef) and n.name == "main")
    calls = [c.func.id for c in ast.walk(main)
             if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)]
    assert calls.index("one_malloc_arena") < calls.index("create_app"), calls
