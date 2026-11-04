"""One catalogue of problems, the same everywhere (ZERO_SETUP 4.6).

Every condition a person can act on has a stable code, a sentence and a
remedy, written once in `problems.json` beside this file. The coordinator
reads it here; the worker compiles the same file in (`worker/src/problems.rs`),
so the terminal, the app and the page cannot say three different things about
one condition.

Three kinds:

- `fixing-itself`: shown, and asks for nothing.
- `one-action`: shown with the one thing to do, which is the remedy.
- `cannot-run`: said once, with what would change it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

KINDS = ("fixing-itself", "one-action", "cannot-run")
# What the desktop app can do itself for a `one-action` problem, as a button
# beside the remedy (F16): empty the downloads, restart the worker it runs
# (which builds a failed runtime again), or join from Settings. The page does
# none of them; a laptop's disk is not the page's to free.
ACTIONS = ("free-space", "restart-worker", "join")
CATALOGUE: dict[str, dict[str, str]] = json.loads(
    Path(__file__).with_name("problems.json").read_text(encoding="utf-8")
)
# What a worker's report may hold, since a page ends up showing it.
MAX_REPORTED = 16
MAX_TEXT = 400


def say(code: str, **fields: Any) -> dict[str, str]:
    """The problem `code`, with its sentence and remedy filled in."""
    entry = CATALOGUE[code]
    return {
        "code": code,
        "kind": entry["kind"],
        "sentence": entry["sentence"].format(**fields),
        "remedy": entry["remedy"].format(**fields),
    }


def reported(raw: Any) -> list[dict[str, str]]:
    """What a worker said is wrong with it, kept only where it is ours to show.

    A code this catalogue does not have is dropped: the sentence beside it is
    text from another machine, and the catalogue is what makes it one of ours.
    The sentence itself is the worker's (it holds the numbers), bounded.
    """
    out: list[dict[str, str]] = []
    if not isinstance(raw, list):
        return out
    for item in raw[:MAX_REPORTED]:
        if not isinstance(item, dict):
            continue
        code = item.get("code")
        if not isinstance(code, str) or code not in CATALOGUE:
            continue
        out.append({
            "code": code,
            "kind": CATALOGUE[code]["kind"],
            "sentence": str(item.get("sentence", ""))[:MAX_TEXT],
            "remedy": str(item.get("remedy", ""))[:MAX_TEXT],
        })
    return out
