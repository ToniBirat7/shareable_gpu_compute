#!/usr/bin/env python3
"""Measure the design system's contrast instead of asserting it.

    uv run scripts/ops/contrast.py            # fail on anything below the bar
    uv run scripts/ops/contrast.py --all      # print every pair, passing or not

Sprint G's audit was described as "measured" and had never been measured: the
tokens were chosen by eye on one monitor, in a dark theme, and the light theme
was authored separately rather than flipped - so a value that reads well in one
says nothing about the other. This reads `dashboard/app/globals.css`, resolves
both themes, and computes the WCAG 2.1 ratio for the pairs the components
actually use.

**What the bar is, and why it is not one number.** 4.5:1 for body text, 3.0:1
for large text and for anything that is a *shape* rather than a glyph - a border,
a gauge fill, a span segment. `--ink-muted` is held to the shape bar on purpose:
it is used for placeholder text and disabled labels, which WCAG exempts, and
holding it to 4.5 would mean deleting the distinction between it and `--ink-3`.

It parses the stylesheet rather than taking a list of colours, so a token edited
in one theme and forgotten in the other is caught here rather than on a
projector.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CSS = REPO / "dashboard/app/globals.css"

BODY = 4.5
SHAPE = 3.0

# The pairs the components actually produce, read off them rather than
# generated. A cross product of every token against every surface reports
# combinations nothing renders - `--ink-muted` on `--surface-3` is not a defect
# if no component ever puts it there - and burying the real failures in
# imaginary ones is how an audit gets ignored.
#
#   `.card` is `--surface`; the page ground is `--bg`; `--surface-2` is tiles and
#   inputs; `--surface-3` is the neutral chip, the rail's active row, and the
#   track behind every span and gauge.
TEXT_GROUNDS = ("bg", "bg-2", "surface", "surface-2")
TEXT = ("ink", "ink-2", "ink-3", "ink-muted")

# Chip text on its own soft ground. `signal` uses `--signal-ink` and not
# `--signal`: the chip was authored that way precisely because the signal hue is
# too bright to read at 11px, and testing `--signal` there would report a
# failure no user can see while missing one they can.
CHIPS = (
    ("good", "good-soft"), ("warn", "warn-soft"), ("crit", "crit-soft"),
    ("hot", "hot-soft"), ("signal-ink", "signal-soft"), ("ink-3", "surface-3"),
)

# Shapes with a job. Span segments and gauge fills sit on the track, which is
# `--surface-3` and not the card. `--line-strong` draws the input border and the
# ghost button's hover edge - boundaries WCAG requires to be findable - while
# `--line` separates cards and is exempt.
FILLS = ("signal", "hot", "good", "warn", "crit") + tuple(f"cat-{i}" for i in range(1, 9))
BOUNDARY_GROUNDS = ("surface", "surface-2")


def parse(css: str) -> tuple[dict[str, str], dict[str, str]]:
    """The dark tokens, and the light ones with dark as their base.

    Light overrides a subset - `--radius-card` and the easing are declared once -
    so the light theme is the dark map updated, which is also what the browser
    computes. Reading the light block alone would report a missing token as a
    parse failure instead of as the inheritance it is.
    """
    blocks = re.findall(r"(:root(?:\[data-theme=\"light\"\])?)\s*\{(.*?)\n\}", css, re.S)
    dark: dict[str, str] = {}
    light: dict[str, str] = {}
    for selector, body in blocks:
        into = light if "light" in selector else dark
        for name, value in re.findall(r"--([a-z0-9-]+)\s*:\s*([^;]+);", body):
            into[name] = value.strip()
    return dark, {**dark, **light}


def rgb(value: str) -> tuple[float, float, float]:
    h = value.strip().lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))  # type: ignore[return-value]


def luminance(value: str) -> float:
    def channel(c: float) -> float:
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = (channel(c) for c in rgb(value))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def ratio(fg: str, bg: str) -> float:
    a, b = luminance(fg), luminance(bg)
    lo, hi = sorted((a, b))
    return (hi + 0.05) / (lo + 0.05)


def pairs(tokens: dict[str, str]) -> list[tuple[str, str, float, float]]:
    """Foreground, ground, measured ratio, the bar it is held to."""
    out = []
    for ground in TEXT_GROUNDS:
        for fg in TEXT:
            out.append((fg, ground, ratio(tokens[fg], tokens[ground]), BODY))
    # The rail's active row is the one place a text token meets `--surface-3`
    # other than the neutral chip.
    out.append(("ink", "surface-3", ratio(tokens["ink"], tokens["surface-3"]), BODY))
    for fg, bg in CHIPS:
        out.append((fg, bg, ratio(tokens[fg], tokens[bg]), BODY))
    for fg in FILLS:
        out.append((fg, "surface-3", ratio(tokens[fg], tokens["surface-3"]), SHAPE))
    for ground in BOUNDARY_GROUNDS:
        out.append(("line-strong", ground, ratio(tokens["line-strong"], tokens[ground]), SHAPE))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="print passing pairs too")
    ap.add_argument("--css", default=str(CSS))
    args = ap.parse_args()

    dark, light = parse(Path(args.css).read_text())
    failures = 0
    for name, tokens in (("dark", dark), ("light", light)):
        rows = pairs(tokens)
        bad = [r for r in rows if r[2] < r[3]]
        print(f"\n  {name}: {len(rows)} pairs, {len(bad)} below the bar")
        for fg, bg, got, bar in rows if args.all else bad:
            mark = "ok  " if got >= bar else "FAIL"
            print(f"    {mark} {fg:<12} on {bg:<12} {got:5.2f}:1  (needs {bar})")
        failures += len(bad)

    print(f"\n  {failures} failing pair(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
