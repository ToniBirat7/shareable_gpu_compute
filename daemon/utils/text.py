"""Text another machine chose, made safe to keep and to show.

A Tier 2 laptop names its GPU, its runtime and what went wrong on its stage,
and those strings end up in the store, on the dashboard and in the operator's
terminal. A terminal reads escape sequences in them as commands: a forged
hyperlink, a cleared screen, a clipboard write (UI review, 2026-11-08).
"""

from __future__ import annotations

import unicodedata


def printable(text: object, limit: int) -> str:
    """`text` without control or format characters, at most `limit` long.

    Unicode category C covers the C0 and C1 controls (ESC, BEL, the OSC
    introducer), the bidirectional overrides that reorder what a reader sees,
    and unassigned code points. Newlines and tabs go too: every caller shows
    one line.
    """
    s = text if isinstance(text, str) else str(text)
    return "".join(c for c in s[: limit * 2] if not unicodedata.category(c).startswith("C"))[:limit]
