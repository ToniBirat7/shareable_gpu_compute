"""Who should coordinate, if the coordinator were gone (D37, `design/ZERO_SETUP.md` 4.12).

Every machine votes for the best candidate it can dial, and "best" has to be
the same answer on every machine or a vote is a coin. So it is a rule over
facts every machine holds in its copy of the pool's state, and nothing else:
no measurement taken at the moment, no local opinion.

The rule is in two places, here and in `worker/src/succession.rs`, because the
coordinator shows the order and the machines vote by it. `daemon/succession.json`
is the cases both are held to; a change to the rule is a change to that file.

Reachability is deliberately not in it. Whether *this* machine can dial a
candidate is what makes it a vote and not a formula: the voter takes the first
in this order that it can reach.
"""

from __future__ import annotations

from typing import Any

# Room for the database, its copies and the files of the jobs a standby holds
# (D39 caps those at 2 GB a job).
MIN_FREE_GB = 5.0
# Two machines booted in the same hour have been up equally long. Finer than
# that is a difference in when each read its clock.
UPTIME_GRAIN_S = 3600


def able(entry: dict[str, Any]) -> bool:
    """Whether this machine could coordinate at all.

    It has to be reachable, which only a dial-back that succeeded shows, so a
    machine never tested is not able. It has to hold a copy of the pool's
    state, and have room to keep one.
    """
    term, seq = entry.get("replica") or (0, 0)
    return (
        entry.get("dialable") is True
        and float(entry.get("free_gb") or 0) >= MIN_FREE_GB
        and (int(term), int(seq)) > (0, 0)
    )


def _key(entry: dict[str, Any]) -> tuple[Any, ...]:
    term, seq = entry.get("replica") or (0, 0)
    return (
        # An anchor is a machine its owner said stays on (D16).
        int(entry.get("tier", 2)) != 1,
        # The coordinator is the hub of every outer sync.
        not entry.get("wired"),
        # A battery is a lid that closes.
        bool(entry.get("battery")),
        # The winner must not have forgotten what the others remember.
        -int(term), -int(seq),
        # Up longest is likeliest to stay up.
        int(entry.get("boot_at") or 0) // UPTIME_GRAIN_S,
        # And something, so that two equal machines are still in one order.
        str(entry["id"]),
    )


def rank(roster: list[dict[str, Any]]) -> list[str]:
    """The ids of the machines that could coordinate, best first."""
    return [e["id"] for e in sorted((e for e in roster if able(e)), key=_key)]


def unable(roster: list[dict[str, Any]]) -> list[str]:
    """The ids of the machines that could not, sorted."""
    return sorted(e["id"] for e in roster if not able(e))
