"""Process isolation wrapper — runs untrusted model code in a subprocess."""

from __future__ import annotations

import logging
import os
import resource
import subprocess
import sys

logger = logging.getLogger(__name__)

_NOBODY_UID = 65534  # standard nobody UID on Linux


def _set_child_limits() -> None:
    resource.setrlimit(resource.RLIMIT_CPU, (30, 60))
    resource.setrlimit(resource.RLIMIT_AS, (8 * 2**30, 8 * 2**30))
    resource.setrlimit(resource.RLIMIT_FSIZE, (100 * 2**20, 100 * 2**20))
    if os.getuid() == 0:
        os.setuid(_NOBODY_UID)


def run_isolated(script: str, timeout: float = 60.0) -> tuple[int, str, str]:
    """Execute `script` in a fresh Python interpreter and return (returncode, stdout, stderr)."""
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=timeout,
        preexec_fn=_set_child_limits,
        env={},
    )
    return result.returncode, result.stdout, result.stderr
