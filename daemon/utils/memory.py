"""Keep a long-lived orchestrator's resident memory flat.

glibc gives each thread that allocates its own malloc arena, up to eight per
core, and an arena returns memory to the kernel only from its top. The
orchestrator serves and receives shards of megabytes on a pool of forty
threads, so every upload leaves its buffer's worth of freed pages stranded in
whichever arena handled it.

Measured on the pilot rehearsal, 2026-10-01, two compressed days of a LoRA job
with 5-10 MB shards: 108 MB on the first night and 150 MB two mornings later
with the default, 90 and 92 MB with one arena, on the same code. The growth
followed groups joining, which is when weights are served, and none of it was
Python's: one arena has nowhere to strand them.
"""

from __future__ import annotations

import ctypes
import ctypes.util

# <malloc.h>
M_ARENA_MAX = -8


def one_malloc_arena() -> bool:
    """Ask glibc for a single arena. Call before any thread is started.

    Returns whether it took: False on a libc that is not glibc (musl, macOS,
    Windows), where the problem this solves does not exist in this form.
    """
    try:
        libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6")
        return bool(libc.mallopt(M_ARENA_MAX, 1))
    except (OSError, AttributeError):
        return False
