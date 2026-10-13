"""A trainer asked to stop by a file, as a supervisor on Windows asks it."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

# What `trainer.py` does with SIGTERM, and a loop standing in for training.
TRAINER = """
import signal, sys, time
from pathlib import Path
from daemon.utils import stop

def asked(signum, _frame):
    raise SystemExit(f"stopped by signal {signum}")

signal.signal(signal.SIGTERM, asked)
stop.watch(Path(sys.argv[1]), every_s=0.05)
print("ready", flush=True)
try:
    while True:
        time.sleep(0.05)
finally:
    print("cleaned up", flush=True)
"""


def test_a_stop_file_stops_a_trainer_the_way_sigterm_does(tmp_path: Path) -> None:
    asked = tmp_path / "stop"
    proc = subprocess.Popen([sys.executable, "-c", TRAINER, str(asked)], cwd=REPO,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        assert proc.stdout is not None
        assert proc.stdout.readline().strip() == "ready"
        time.sleep(0.3)
        assert proc.poll() is None, "it stopped before it was asked"
        asked.write_bytes(b"")
        out, err = proc.communicate(timeout=10)
    finally:
        proc.kill()
    # Through the handler and the `finally`, not ended where it stood.
    assert "cleaned up" in out
    assert "stopped by signal" in err
    assert proc.returncode == 1
