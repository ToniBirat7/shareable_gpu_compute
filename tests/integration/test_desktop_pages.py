"""The desktop app's pages, read in a real browser from the demo pool.

The app's window is the page Vite serves from `desktop/`, and in a browser its
dev bridge (`desktop/vite.config.ts`) answers what the Rust side answers inside
the app, from the same files: the agent's `status.json` in a scratch
`DSCP_HOME`, and the demo pool's coordinator for everything under `/api/v1`.
So what is checked here is what a person sees in the window, against a real
coordinator, with no agent and no GPU. Chromium is driven by `dom.mjs`.

    uv run --extra dev pytest tests/integration/test_desktop_pages.py -q

Skipped where there is no Node, no Chromium or no `desktop/node_modules`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from tests.integration.test_pages import BROWSER, DOM, DemoPool, _free_port

ROOT = Path(__file__).resolve().parents[2]
DESK = ROOT / "desktop"
VITE = DESK / "node_modules" / ".bin" / "vite"
# A laptop of the demo pool that holds no stage: the run took the two lab
# machines, so it stands by for the next sync.
ME = "asha-laptop"
STANDING_BY = "Standing by: a run takes new machines at its next sync"

ready = BROWSER is not None and shutil.which("node") and VITE.exists()
pytestmark = pytest.mark.skipif(not ready, reason="needs Node, Chromium and desktop/node_modules")

# Opens a page from the side bar, then waits for every one of `want`.
GO = """(async (label, want) => {
  const b = [...document.querySelectorAll('nav button')].find((e) => e.textContent.startsWith(label));
  b.click();
  for (let i = 0; i < 80 && !want.every((w) => document.documentElement.outerHTML.includes(w)); i++)
    await new Promise((r) => setTimeout(r, 250));
  return document.documentElement.outerHTML;
})(%s, %s)"""


class Desk:
    """The desktop's page on a free port, reading `home` and the demo pool."""

    def __init__(self, pool: DemoPool, home: Path) -> None:
        self.pool = pool
        self.home = home
        self.port = _free_port()
        self.url = f"http://127.0.0.1:{self.port}/"
        env = {**os.environ, "DSCP_HOME": str(home), "DSCP_ORCHESTRATOR": pool.url}
        self._log = open(pool.work / "vite.log", "wb")  # noqa: SIM115 - closed in close()
        self._proc = subprocess.Popen(
            [str(VITE), "--port", str(self.port), "--strictPort", "--host", "127.0.0.1"],
            cwd=DESK, env=env, stdout=self._log, stderr=subprocess.STDOUT,
        )
        for _ in range(200):
            assert self._proc.poll() is None, (pool.work / "vite.log").read_text()
            try:
                if httpx.get(self.url, timeout=1).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.3)
        raise TimeoutError((pool.work / "vite.log").read_text())

    def close(self) -> None:
        self._proc.terminate()
        try:
            self._proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            self._proc.kill()
        self._log.close()

    def agent(self, **fields: Any) -> dict[str, Any]:
        """Write the status a live, connected, idle agent on `ME` writes,
        changed by `fields`, as `worker/src/status.rs` does."""
        now = int(time.time())
        status: dict[str, Any] = {
            "schema": 1, "version": "0.12.10", "pid": 4242, "started_at": now - 600, "updated_at": now,
            "node_id": ME, "device_id": "", "orchestrator": self.pool.url, "pin": "", "aligned_from": "",
            "tier": 2, "state": "idle", "connected": True, "last_contact": now, "yielded": False,
            "yield_reason": "", "stopped": False, "job": None,
            "gpu_name": "NVIDIA GeForce RTX 4060 Laptop GPU", "vram_total_gb": 8.0, "vram_free_gb": 7.6,
            "interfaces": [], "pairing": None, "problems": [], "reach_checked": True, "problem": "",
            "storage": None, "runtime_build": None,
        }
        status.update(fields)
        (self.home / "status.json").write_text(json.dumps(status))
        return status

    def page(self, label: str, *want: str, ms: int = 30000) -> str:
        """The window's DOM on the page named `label` in the side bar, as soon
        as it holds every one of `want`, else after twenty seconds."""
        assert BROWSER is not None
        expr = GO % (json.dumps(label), json.dumps(list(want)))
        with tempfile.TemporaryDirectory(dir=self.pool.work) as profile:
            out = subprocess.run(
                ["node", str(DOM), BROWSER, profile, self.url, "Shared compute", str(ms), "1100", expr],
                capture_output=True, timeout=90, check=True,
            )
        return str(json.loads(out.stdout.decode()))


@pytest.fixture(scope="module")
def desk(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Desk]:
    work = tmp_path_factory.mktemp("desk")
    home = work / "agent"
    home.mkdir()
    with DemoPool(work) as pool:
        # The dispatcher names why a machine waits on its tick, a few seconds
        # after the run is placed: until then a laptop has no reason yet.
        deadline = time.monotonic() + 60
        while {w["node_id"]: w.get("idle_reason") for w in pool.api.get("/workers").json()["workers"]} != {
                "lab-a": None, "lab-b": None, ME: "standing-by", "bikash-laptop": "standing-by"}:
            assert time.monotonic() < deadline, pool.api.get("/workers").text
            time.sleep(0.5)
        d = Desk(pool, home)
        try:
            yield d
        finally:
            d.close()


def test_the_pool_page_says_why_a_machine_has_no_work(desk: Desk) -> None:
    """A row said a laptop was Healthy and nothing else, so its owner could not
    tell a pool with no job from one that had no room for them (F20)."""
    desk.agent()
    dom = desk.page("Pool", STANDING_BY)
    # The two laptops stand by; the two lab machines hold the run's stages,
    # and a machine at work has no line.
    assert dom.count(STANDING_BY) == 2


def test_this_machine_says_why_it_has_no_work(desk: Desk) -> None:
    """"Nothing running" with a promise that work appears when a job fits was
    all an idle machine said, whatever kept it idle (F20)."""
    desk.agent()
    dom = desk.page("This machine", STANDING_BY)
    assert STANDING_BY in dom
    assert "When a job fits this GPU" not in dom
