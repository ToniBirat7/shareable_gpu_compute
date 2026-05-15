"""Process isolation wrapper — runs untrusted model code in a subprocess."""
from __future__ import annotations

import logging
import subprocess
import sys

logger = logging.getLogger(__name__)


def run_isolated(script: str, timeout: float = 60.0) -> tuple[int, str, str]:
    """Execute `script` in a fresh Python interpreter and return (returncode, stdout, stderr)."""
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    return result.returncode, result.stdout, result.stderr
