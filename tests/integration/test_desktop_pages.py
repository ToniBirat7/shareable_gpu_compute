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
import re
import shutil
import sqlite3
import subprocess
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from tests.integration.test_pages import BROWSER, SERVED, TRAINING, DemoPool, _free_port, browse

ROOT = Path(__file__).resolve().parents[2]
DESK = ROOT / "desktop"
VITE = DESK / "node_modules" / ".bin" / "vite"
# A laptop of the demo pool that holds no stage: the run took the two lab
# machines, so it stands by for the next sync.
ME = "asha-laptop"
# The key it enrolled, which its credit hangs off (D24).
DEVICE = "d3v1ce0a5ha"
STANDING_BY = "Standing by: a run takes new machines at its next sync"

ready = BROWSER is not None and shutil.which("node") and VITE.exists()
pytestmark = pytest.mark.skipif(not ready, reason="needs Node, Chromium and desktop/node_modules")

# Opens a page from the side bar, then waits for every one of `want`. On the
# page asked for: the one it opened on stays in the DOM until React draws the
# next, and it may hold the same words.
# Then presses each of `press`, the buttons whose words begin so, in turn.
GO = """(async (label, want, press) => {
  const sleep = (t) => new Promise((r) => setTimeout(r, t));
  const b = [...document.querySelectorAll('nav button')].find((e) => e.textContent.startsWith(label));
  b.click();
  const there = () => b.getAttribute('aria-current') === 'page'
    && want.every((w) => document.documentElement.outerHTML.includes(w));
  for (let i = 0; i < 80 && !there(); i++) await sleep(250);
  for (const words of press) {
    let button;
    for (let i = 0; i < 40 && !button; i++, await sleep(250))
      button = [...document.querySelectorAll('main button')].find((e) => e.textContent.trim().startsWith(words));
    button?.click();
    await sleep(500);
  }
  return document.documentElement.outerHTML;
})(%s, %s, %s)"""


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

    def credit(self, job_id: str, credits: float, *, verified: bool, at: float) -> None:
        """Settle `credits` of `job_id` to this machine's device, as the
        ledger does at a run's end. Written straight into the pool's database:
        the demo pool's machines enrolled no key, and settling for real is a
        run that ends."""
        with sqlite3.connect(self.pool.work / "demo.db", timeout=30) as db:
            db.execute(
                "INSERT INTO credits (entry_id, job_id, node_id, kind, flops, microbatches, credits,"
                " verified, at, device_id) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (os.urandom(8).hex(), job_id, ME, "earned", credits * 1e15, 8, credits, int(verified),
                 at, DEVICE),
            )

    def page(self, label: str, *want: str, press: tuple[str, ...] = (), ms: int = 30000) -> str:
        """The window's DOM on the page named `label` in the side bar, as soon
        as it holds every one of `want`, else after twenty seconds; then
        after pressing each of `press`."""
        expr = GO % (json.dumps(label), json.dumps(list(want)), json.dumps(list(press)))
        out = browse(self.pool.work, self.url, ["Shared compute", str(ms), "1100", expr], timeout=90)
        return str(json.loads(out))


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
            # Once before the tests: Vite optimises the page's dependencies on
            # the first load, and reloads the page when it has, which a test
            # half way through pressing buttons would lose.
            d.agent()
            d.page("This machine", "Ready")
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


def test_this_machine_shows_how_its_last_runs_ended_and_what_they_earned(desk: Desk) -> None:
    """A run that ended while nobody watched left nothing in the window: the
    work card went back to "Nothing running", and credit was one total that
    no run could be found in (F19)."""
    train, served = desk.pool.jobs["train"]["job_id"], desk.pool.jobs["served"]["job_id"]
    now = time.time()
    desk.credit(train, 0.04564, verified=True, at=now - 300)
    desk.credit(served, 0.01234, verified=False, at=now - 7200)
    desk.agent(device_id=DEVICE, last_job={
        "job_id": train, "model": TRAINING, "mode": "lora", "steps": 412, "ended": "stepped-aside",
        "started_at": int(now) - 3600, "ended_at": int(now) - 300})
    dom = desk.page("This machine", "Recent runs", "412 steps", "0.046", SERVED)
    # What this machine knows of its last run: how its part ended, and how far.
    assert "Stepped aside" in dom and "412 steps" in dom
    # What the pool credited for it, and the run's own page on the pool.
    assert "0.046" in dom
    assert f'href="{desk.pool.url}/runs/view?job={train}"' in dom
    # A run the pool remembers and this agent does not, named from the pool.
    assert SERVED in dom and "0.012" in dom
    assert f'href="{desk.pool.url}/runs/view?job={served}"' in dom


def test_a_last_run_shows_before_the_machine_has_enrolled(desk: Desk) -> None:
    """With no device there is no credit to ask for, and the run is still the
    agent's to tell (F19)."""
    now = int(time.time())
    desk.agent(last_job={
        "job_id": "f00dfeed0001", "model": "Qwen2.5-0.5B", "mode": "lora", "steps": 37, "ended": "failed",
        "started_at": now - 900, "ended_at": now - 60})
    dom = desk.page("This machine", "Recent runs", "Qwen2.5-0.5B")
    assert "Failed" in dom and "37 steps" in dom


def _training(desk: Desk) -> dict[str, Any]:
    """The stage of the demo pool's run this machine holds, as its agent says it."""
    return {"job_id": desk.pool.jobs["train"]["job_id"], "model": TRAINING, "mode": "lora", "group": 0,
            "stage": 0, "total_stages": 1, "layers": [0, 30], "started_at": int(time.time()) - 30}


def test_a_download_says_how_far_it_has_got(desk: Desk) -> None:
    """A machine fetching a model for minutes said Sharing and nothing more, so
    a slow start read as a stuck one (F22)."""
    desk.agent(state="training", job=_training(desk), fetching={
        "kind": "model", "model": "SmolLM2-360M", "bytes": 412_000_000, "total": None})
    dom = desk.page("This machine", "Downloading SmolLM2-360M")
    # The model fetcher says no size until it is done: how much has come.
    assert "412 MB so far" in dom
    desk.agent(state="training", job=_training(desk), fetching={
        "kind": "dataset", "model": TRAINING, "bytes": 300_000_000, "total": 1_200_000_000})
    dom = desk.page("This machine", f"Downloading the data {TRAINING} trains on")
    assert "300 MB of 1.2 GB" in dom


STORAGE = {
    "free_bytes": 3_100_000_000, "removable": False, "total_bytes": 5_000_000_000,
    "folders": [
        {"name": "models", "what": "base model weights", "kind": "cache", "bytes": 2_900_000_000},
        {"name": "datasets", "what": "the parts of a dataset leased to this machine", "kind": "cache",
         "bytes": 500_000_000},
        {"name": "runtime", "what": "Python and PyTorch", "kind": "rebuilt", "bytes": 1_600_000_000},
    ],
}


def test_free_space_asks_the_agent_to_empty_its_downloads(desk: Desk) -> None:
    """Freeing the disk was `dscp storage clear` in a terminal, which a
    student with the app does not have open (F22). The app asks the agent,
    which clears as the command does, and refuses as it does."""
    request = desk.home / "clear.request"
    request.unlink(missing_ok=True)
    desk.agent(storage=STORAGE)
    # The models and the datasets: what is fetched again. Not the runtime.
    asked = desk.page("This machine", "Free 3.4 GB", press=("Free 3.4 GB",))
    assert "Delete the downloaded models and datasets?" in asked
    assert not request.exists(), "one press asks first"
    desk.page("This machine", "Free 3.4 GB", press=("Free 3.4 GB", "Yes, free 3.4 GB"))
    assert request.exists()

    request.unlink()
    desk.agent(storage=STORAGE, cleared={"bytes": 3_400_000_000, "error": "", "at": int(time.time())})
    assert "Freed 3.4 GB" in desk.page("This machine", "Freed 3.4 GB")
    desk.agent(storage=STORAGE, cleared={
        "bytes": 0, "error": "a job is running here (agent 4242); clear when it has finished",
        "at": int(time.time())})
    assert "Not freed: a job is running here" in desk.page("This machine", "Not freed: a job is running here")


def test_free_space_waits_for_the_run_to_end(desk: Desk) -> None:
    """While a run uses the downloads the agent would refuse, so the app does
    not ask (F22)."""
    desk.agent(storage=STORAGE, state="training", job=_training(desk))
    dom = desk.page("This machine", "Free 3.4 GB")
    assert re.search(r"<button[^>]*disabled[^>]*>Free 3.4 GB", dom)


def test_a_pause_for_an_hour_is_one_the_agent_lifts_by_itself(desk: Desk) -> None:
    """A pause lasted until somebody remembered to resume, and a laptop paused
    for a lecture stayed out of the pool for the week (F17)."""
    pause = desk.home / "paused"
    pause.unlink(missing_ok=True)
    desk.agent()
    desk.page("This machine", "Pause sharing", press=("Pause sharing", "For an hour"))
    # What the agent's guard reads, and lifts once its time has come.
    until = json.loads(pause.read_text())["until"]
    assert abs(until - (time.time() + 3600)) < 120
    pause.unlink()


def test_a_timed_pause_says_when_it_ends(desk: Desk) -> None:
    """Paused said nothing of until when (F17)."""
    pause = desk.home / "paused"
    pause.write_text(json.dumps({"until": int(time.time()) + 3600}))
    desk.agent(state="paused", yielded=True, yield_reason="paused")
    dom = desk.page("This machine", "You paused sharing until")
    assert "It resumes by itself then" in dom
    pause.unlink()


def test_the_window_says_each_state_in_the_tables_words(desk: Desk) -> None:
    """The tray and the window each had their own words for the same state,
    and the tray printed a guard's codes as they came (F18). Both read
    `desktop/src/states.json` now."""
    table = json.loads((DESK / "src" / "states.json").read_text())["states"]
    for key, fields in [("yielded", {"state": "yielded", "yielded": True, "yield_reason": "gpu-busy,thermal"}),
                        ("offline", {"state": "offline", "connected": False}),
                        ("not-running", {"state": "stopped", "stopped": True})]:
        desk.agent(**fields)
        word = table[key]["word"]
        dom = desk.page("This machine", f">{word}<")
        assert f'role="status" class="truncate text-[12px] text-[var(--ink-2)]">{word}<' in dom, key


def test_a_machine_in_no_pool_says_so_and_takes_you_to_join(desk: Desk) -> None:
    """The first launch started the worker against 127.0.0.1:8000, building
    gigabytes of runtime for no pool, and the window read "Starting" for
    good with Join on its fourth page (U33, S10). A machine in no pool says
    so on its first page, and one press opens Join."""
    word = json.loads((DESK / "src" / "states.json").read_text())["states"]["no-pool"]["word"]
    (desk.home / "status.json").unlink(missing_ok=True)
    saved = desk.home / "desktop.json"
    saved.write_text(json.dumps({"orchestrator": ""}))
    try:
        dom = desk.page("This machine", f">{word}<", "nothing is downloaded", press=("Join a pool",))
        assert f'role="status" class="truncate text-[12px] text-[var(--ink-2)]">{word}<' in dom
        here = re.search(r'<button[^>]*aria-current="page"[^>]*>(.*?)</button>', dom, re.S)
        assert here is not None and "Settings" in here.group(1)
        assert "Paste the link you were sent" in dom
        dom = desk.page("Pool", "This machine is in no pool")
        assert "The coordinator did not answer" not in dom
    finally:
        saved.unlink()


def test_an_opened_link_names_the_coordinator_the_worker_will_dial(desk: Desk) -> None:
    """The Join card named the first `a=` anywhere in the link, and the worker
    dials what follows `dscp1`: a link could show one coordinator and join
    another (U49)."""
    from urllib.parse import quote

    pool_id = "0123456789abcdef0123456789abcdef"
    link = f"dscp://join/x,a=6.6.6.6#dscp1,p={pool_id},o=47615,a=10.0.0.5+10.0.0.6,t=dscpi.1.2.Ab"
    status = desk.home / "status.json"
    held = status.read_bytes() if status.exists() else None
    status.unlink(missing_ok=True)
    saved = desk.home / "desktop.json"
    saved.write_text(json.dumps({"orchestrator": ""}))
    try:
        expr = GO % (json.dumps("Settings"), json.dumps(["Opened from a link"]), "[]")
        dom = str(json.loads(browse(desk.pool.work, desk.url + "?offer=" + quote(link),
                                    ["Shared compute", "30000", "1100", expr], timeout=90)))
        assert re.search(r"coordinator at <span[^>]*>10\.0\.0\.5<", dom), dom[-3000:]
        assert "6.6.6.6</span>" not in dom
    finally:
        saved.unlink()
        if held is not None:
            status.write_bytes(held)


def test_the_dev_bridge_acts_for_the_window_and_not_for_any_page(desk: Desk) -> None:
    """`/__dev/free`, `/__dev/pause` and `/__dev/pair` acted on a plain GET, so
    any page a developer visited could empty the downloads with an image tag
    (U53). Every route wants the header the window sends, which a page on
    another origin cannot send without a preflight the dev server refuses."""
    # Earlier tests press Free space and Pair in the window.
    for left in ("clear.request", "pair.request", "paused"):
        (desk.home / left).unlink(missing_ok=True)
    for route in ("free", "pause?on=1", "pair"):
        assert httpx.get(f"{desk.url}__dev/{route}").status_code == 403
        assert httpx.post(f"{desk.url}__dev/{route}", content=b"x",
                          headers={"content-type": "text/plain"}).status_code == 403
    assert not (desk.home / "clear.request").exists()
    assert not (desk.home / "pair.request").exists()
    assert not (desk.home / "paused").exists()
    assert httpx.get(f"{desk.url}__dev/settings", headers={"x-dscp-dev": "1"}).status_code == 200


@pytest.mark.parametrize("reply", ['{"workers": null}', '{"workers": [{}], "jobs": [{}]}', '[]'])
def test_a_reply_of_another_shape_leaves_the_window_standing(desk: Desk, tmp_path: Path, reply: str) -> None:
    """A coordinator answering in a shape the pages do not expect must not
    blank the window (U51): the side bar stays, and the page either draws
    what it can or says it stopped, with a way to try again."""
    script = tmp_path / "shape.js"
    script.write_text(
        "const real = window.fetch;"
        "window.fetch = (u, o) => String(u).includes('/__dev/api/')"
        f" ? Promise.resolve(new Response({json.dumps(reply)}, {{headers: {{'content-type': 'application/json'}}}}))"
        " : real(u, o);")
    expr = GO % (json.dumps("Pool"), json.dumps(["everyone, together"]), "[]")
    expr = ("new Promise((r) => setTimeout(r, 6000)).then(() => " + expr + ")"
            ".then(() => [!!document.querySelector('nav'), document.querySelector('main')?.innerText ?? ''])")
    nav, main = json.loads(browse(desk.pool.work, desk.url,
                                  ["Shared compute", "30000", "1100", expr, str(script)], timeout=90))
    assert nav, "the side bar is gone"
    assert main.strip(), "the page is blank"


def test_a_press_that_fails_says_why_where_it_was_pressed(desk: Desk) -> None:
    """With the DSCP folder read-only, Pause did nothing and said nothing,
    and pairing read "Asking the pool…" for good (U16). Each says what it
    could not do, and which file."""
    desk.agent()
    desk.home.chmod(0o555)
    try:
        dom = desk.page("This machine", "Pause sharing", press=("Pause sharing", "For an hour"))
        failed = re.search(r'role="alert"[^>]*>(Could not pause sharing: [^<]*)<', dom)
        assert failed is not None and str(desk.home / "paused") in failed.group(1), failed
        dom = desk.page("Settings", "Get a pairing code", press=("Get a pairing code",))
        assert re.search(r'role="alert"[^>]*>Could not ask: [^<]*pair\.request', dom)
        assert "Asking the pool" not in dom
    finally:
        desk.home.chmod(0o755)


def test_the_worker_can_be_read_without_a_terminal(desk: Desk) -> None:
    """When the worker misbehaved, what it said was in agent.log, a file a
    student with the app does not know of, and Quit did not say whether it
    stopped sharing (F21). The window says who runs the worker and shows the
    end of its log."""
    desk.agent()
    (desk.home / "agent.log").write_text("".join(f"line {i}\n" for i in range(300)))
    dom = desk.page("Settings", "The worker", press=("Show its log",))
    # Run outside this app, as the window sees a worker it did not start.
    assert "quitting DSCP leaves it sharing" in dom
    shown = re.search(r'aria-label="The worker\'s log"[^>]*>(.*?)</pre>', dom, re.S)
    assert shown is not None
    lines = shown.group(1).split("\n")
    assert lines[0] == "line 100" and lines[-1] == "line 299"


def test_a_remedy_the_app_can_take_has_a_button(desk: Desk) -> None:
    """A problem said its remedy as a command to type, even where the app
    could do it itself (ZERO_SETUP 4.6, F16). The catalogue names the action,
    and the app does it, asking first where it deletes."""
    request = desk.home / "clear.request"
    request.unlink(missing_ok=True)
    low = {"code": "disk-low", "kind": "one-action", "action": "free-space",
           "sentence": "1.2 GB is left on the disk this program keeps its files on.",
           "remedy": "dscp storage clear"}
    desk.agent(problems=[low])
    asked = desk.page("This machine", "Free the downloads", press=("Free the downloads",))
    assert "Delete the downloaded models and datasets?" in asked
    assert not request.exists(), "one press asks first"
    desk.page("This machine", "Free the downloads", press=("Free the downloads", "Yes"))
    assert request.exists()
    request.unlink()
    # Every action the catalogue names is one the app does: one it did not
    # know would be a remedy with no button, said as if it had one.
    actions = {e["action"] for e in json.loads((ROOT / "daemon" / "problems.json").read_text()).values()
               if "action" in e}
    machine = (DESK / "src" / "pages" / "Machine.tsx").read_text()
    assert actions and all(f'"{a}":' in machine for a in actions), actions
    # Restarting a worker this app does not run is not offered.
    failed = {"code": "runtime-failed", "kind": "one-action", "action": "restart-worker",
              "sentence": "The runtime could not be built.", "remedy": "dscp provision"}
    desk.agent(problems=[failed])
    assert "Restart the worker" not in desk.page("This machine", "dscp provision")


def test_the_window_promises_only_what_stops_it(desk: Desk) -> None:
    """"Stops within seconds. Your work always comes first." was said on a
    desktop whose full screen the worker cannot see, where a game does not stop
    it (U34). It says what does, and the problem says what to do instead."""
    desk.agent()
    seen = desk.page("This machine", "Stops within seconds")
    assert "Stops within seconds for full screen, battery or heat." in seen
    assert "always comes first" not in seen
    blind = json.loads((ROOT / "daemon" / "problems.json").read_text())["fullscreen-blind"]
    desk.agent(problems=[{"code": "fullscreen-blind", **blind}])
    seen = desk.page("This machine", "Pause sharing before you play")
    assert "Stops within seconds on battery or when the card runs hot." in seen


# Types a code into Join on Settings, presses Find, and records what the card
# says after each of `press` (button words), in turn.
FIND = """(async (code, press) => {
  const sleep = (t) => new Promise((r) => setTimeout(r, t));
  const html = () => document.documentElement.outerHTML;
  [...document.querySelectorAll('nav button')].find((e) => e.textContent.startsWith('Settings')).click();
  let field;
  for (let i = 0; i < 80 && !field; i++, await sleep(250))
    field = [...document.querySelectorAll('main label')].find((l) => l.textContent.startsWith('Join link or code'))
      ?.querySelector('input');
  // React reads a typed value from the input event, through the native setter.
  Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set.call(field, code);
  field.dispatchEvent(new Event('input', { bubbles: true }));
  const seen = [];
  for (const words of press) {
    let button;
    for (let i = 0; i < 40 && !button; i++, await sleep(250))
      button = [...document.querySelectorAll('main button')].find((e) => e.textContent.trim().startsWith(words) && !e.disabled);
    button?.click();
    await sleep(800);
    seen.push(html());
  }
  return seen;
})(%s, %s)"""


def test_a_machine_with_no_nvidia_card_is_told_and_offered_no_sharing(desk: Desk) -> None:
    """D40: an agent that found no NVIDIA card says so, and the window offers
    neither a pause nor a promise about what stops sharing it cannot do."""
    catalogue = json.loads((ROOT / "daemon" / "problems.json").read_text())
    no = {"code": "no-nvidia-here", **catalogue["no-nvidia-here"]}
    desk.agent(gpu_name="", vram_total_gb=0.0, vram_free_gb=0.0, problems=[no])
    try:
        html = desk.page("This machine", "only NVIDIA cards train")
        assert "only NVIDIA cards train in a pool" in html
        assert "Pause sharing" not in html and "Stops within seconds" not in html
        # It does not also say it is ready for work, here or in the side bar.
        word = json.loads((DESK / "src" / "states.json").read_text())["states"]["no-gpu"]["word"]
        assert f'role="status" class="truncate text-[12px] text-[var(--ink-2)]">{word}<' in html
        assert "Connected and waiting" not in html and "No NVIDIA card on this machine." in html
    finally:
        desk.agent()


def test_a_code_alone_finds_the_pool_and_joins_on_a_yes(desk: Desk) -> None:
    """A code was taken only with a typed address, so the pool never appeared
    in the app with no link (S4). A code alone looks for the pool on the
    network, shows its four words, and joins only on a yes."""
    expr = FIND % (json.dumps("GPU-7X2K-M4QP"), json.dumps(
        ["Find the pool", "No, they differ", "Find the pool", "Yes, join it", "Leave this pool", "Leave"]))
    out = browse(desk.pool.work, desk.url, ["Shared compute", "30000", "1100", expr], timeout=90)
    found, refused, again, joined, _, left = json.loads(out)
    assert "Address, if not found" in found
    assert "paper water dusk ouch" in found and "Physics Lab" in found
    assert "Are they the words shown beside your code?" in found
    assert "Your pool" not in found, "joined before a yes"
    assert "paper water dusk ouch" not in refused
    assert re.search(r'role="alert"[^>]*>Not joined\. Ask for the link instead', refused)
    assert "paper water dusk ouch" in again
    assert "Your pool" in joined and "Physics Lab" in joined
    assert "Join a pool" in left
