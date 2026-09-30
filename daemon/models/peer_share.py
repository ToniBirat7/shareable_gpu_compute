"""The arithmetic a worker runs during a peer outer sync (`docs/design/PEER_SYNC.md`).

    python -m daemon.models.peer_share share OUT NAMES_JSON PART [PART ...]
    python -m daemon.models.peer_share stitch OUT SHARE [SHARE ...]

The supervisor moves the bytes (D4) and calls this for the two steps that are
arithmetic, so a worker averages with exactly the functions the orchestrator
does. `share` averages the tensors named in the JSON file, a list, across the
members' parts given in the plan's order; `stitch` joins shares into one file.
Exit status 0 on success; on failure, 1 and the reason on stderr.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from daemon.models import diloco


def main(argv: list[str]) -> int:
    if argv[:1] == ["share"] and len(argv) >= 4:
        names = json.loads(Path(argv[2]).read_text())
        diloco.mean_share_to([Path(p) for p in argv[3:]], names, Path(argv[1]))
    elif argv[:1] == ["stitch"] and len(argv) >= 3:
        diloco.stitch_to([Path(p) for p in argv[2:]], Path(argv[1]))
    else:
        print(__doc__, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except (diloco.SyncError, OSError, ValueError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
