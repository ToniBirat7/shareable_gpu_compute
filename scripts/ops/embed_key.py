#!/usr/bin/env python3
"""Write a public key into install.sh, between its markers.

`install.sh` is fetched with curl and piped to sh, so it cannot read a key from
a file next to it - the key has to be *in* the script. That makes it generated
content, and this is the one place that generates it.

Shared by `release.sh keygen` and by the installer's own test, which patches a
throwaway key into a copy of the script so it can exercise every branch without
the real signing key. Two implementations of this would drift, and the way that
drift shows up is an installer that trusts a key nothing signs with.
"""

from __future__ import annotations

import pathlib
import sys

START = "# ---8<--- release-key ---8<---\n"
END = "# ---8<--- end release-key ---8<---\n"


def embed(script: pathlib.Path, pem: str) -> None:
    text = script.read_text()
    try:
        i, j = text.index(START), text.index(END)
    except ValueError:
        raise SystemExit(f"{script} has no release-key markers") from None
    script.write_text(text[:i] + START + f"PUBKEY='{pem.strip()}'\n" + text[j:])


def current(script: pathlib.Path) -> str:
    """The key the script carries today, for a drift check."""
    text = script.read_text()
    i, j = text.index(START) + len(START), text.index(END)
    return text[i:j].strip().removeprefix("PUBKEY='").removesuffix("'")


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "--show":
        print(current(pathlib.Path(sys.argv[2])))
        return
    if len(sys.argv) != 3:
        raise SystemExit(
            "usage: embed_key.py <release-key.pub> <install.sh>\n"
            "       embed_key.py --show <install.sh>"
        )
    embed(pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[1]).read_text())


if __name__ == "__main__":
    main()
