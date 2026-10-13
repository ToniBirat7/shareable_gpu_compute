"""Being asked to stop where there is no SIGTERM to send.

A supervisor on Linux sends its trainer SIGTERM, and the trainer's handler
walks out through the path an ordinary exit takes, so torch tears down the CUDA
context. Windows has no such signal: what one process can do to another there
is end it where it stands, which is the outcome the handler exists to prevent.

So the supervisor names a file (`DSCP_STOP_FILE`) and makes it when the trainer
should stop, and a thread here takes the file's appearing as SIGTERM arriving:
the handler the process installed for that signal runs, in the main thread, as
it would have.

A main thread waiting inside a call that does not return to Python is not
woken by this, as a real signal would wake it. The supervisor's grace period
and what follows it are for that case, on every system.
"""

from __future__ import annotations

import _thread
import signal
import threading
import time
from pathlib import Path


def watch(path: Path, every_s: float = 0.5) -> threading.Thread:
    """Take `path` appearing as SIGTERM. Returns the thread that waits for it."""

    def wait() -> None:
        while not path.exists():
            time.sleep(every_s)
        _thread.interrupt_main(signal.SIGTERM)

    thread = threading.Thread(target=wait, name="stop-file", daemon=True)
    thread.start()
    return thread
