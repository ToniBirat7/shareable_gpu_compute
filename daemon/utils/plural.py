"""Counts as a person writes them, for reasons and warnings a page shows.

"anchored on 2 Tier 1 machine(s)" reads as a log line on a job's page; the
coordinator says "1 machine" and "2 machines" instead.
"""

from __future__ import annotations

from collections.abc import Sequence


def counted(n: int, noun: str) -> str:
    """`1 group`, `2 groups`."""
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


def listed(noun: str, items: Sequence[object]) -> str:
    """`group 1`, `groups 0, 2`."""
    return f"{noun if len(items) == 1 else noun + 's'} {', '.join(map(str, items))}"
