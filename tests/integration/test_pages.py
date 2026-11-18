"""The pages, read in a real browser from a demo pool (F0).

Four machines, a training job hundreds of steps in with a loss spike and
held-out evaluations, a served model queued behind it, an invitation and a key:
the pool the UX review of 2026-11-04 was made on. The coordinator is this
checkout's, serving the static export, and Chromium is driven by `dom.mjs`, so
nothing here needs a package the tests do not already have.

    cd dashboard && DSCP_EXPORT=1 npx next build && cd ..
    uv run --extra dev pytest tests/integration/test_pages.py -q
    uv run --extra dev python tests/integration/test_pages.py   # browse it; Ctrl-C ends it

Skipped where there is no export, no Node or no Chromium, as in the test image.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import random
import re
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from daemon.accounting.commit import commit, evidence_from
from daemon.models.adapter import Tensor, write
from daemon.store.sqlite import Store

ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / "dashboard" / "out"
DOM = Path(__file__).with_name("dom.mjs")
BROWSER = next(
    (b for b in (shutil.which(n) for n in ("chromium", "chromium-browser", "google-chrome")) if b),
    None,
)
CONFIG = ROOT / "tests" / "fixtures" / "configs" / "smollm2-135m.json"
VERSION = "0.12.10"
# A phone held upright, in CSS pixels, and the height of its first screen.
PHONE, SCREEN = 400, 860
# Where the card titled `t` begins on the page, in CSS pixels from the top.
CARD_TOP = ("(t => { const h = [...document.querySelectorAll('h2')].find(e => e.textContent === t);"
            " return h ? h.getBoundingClientRect().top + scrollY : null; })")
# What one laptop's worker says is wrong with it, as a worker says it: the
# catalogue's code, with the sentence and remedy filled in on that machine.
LOW_DISK = {
    "code": "disk-low",
    "sentence": "3.1 GB is left on the disk this program keeps its files on. "
                "A model or a dataset larger than that cannot be fetched here.",
    "remedy": "dscp storage clear",
}

TRAINING = "SmolLM2-135M"
SERVED = "SmolLM2-135M-Instruct"
MACHINES = [
    # node, tier, VRAM GB, GPU, TFLOPS, address
    ("lab-a", 1, 12.0, "NVIDIA GeForce RTX 3060", 12.7, "10.0.0.11"),
    ("lab-b", 1, 12.0, "NVIDIA GeForce RTX 3060", 12.7, "10.0.0.12"),
    ("asha-laptop", 2, 8.0, "NVIDIA GeForce RTX 4060 Laptop GPU", 15.1, "10.0.0.31"),
    ("bikash-laptop", 2, 6.0, "NVIDIA GeForce RTX 3050 Laptop GPU", 9.1, "10.0.0.32"),
]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def browse(work: Path, url: str, args: list[str], timeout: int) -> str:
    """What `dom.mjs` prints of `url`, from a Chromium with a profile of its own in `work`.

    A Chromium child that dies with the browser leaves an empty folder in
    TMPDIR now and then, 900 a run of this file before `dom.mjs` turned its
    fetches off. Only empty ones made since this launch are removed: rmdir
    cannot remove anything that holds a file, in a shared /tmp or anywhere.
    """
    assert BROWSER is not None
    began = time.time()
    with tempfile.TemporaryDirectory(dir=work) as profile:
        out = subprocess.run(
            ["node", str(DOM), BROWSER, profile, url, *args], capture_output=True, timeout=timeout, check=True,
        )
    for left in Path(tempfile.gettempdir()).glob("org.chromium.Chromium.chromium_chrome_url_fetcher_.*"):
        with contextlib.suppress(OSError):
            if left.stat().st_mtime >= began - 1:
                left.rmdir()
    return out.stdout.decode()


class DemoPool:
    """A coordinator on a free port with the demo pool in it, heartbeating."""

    def __init__(self, work: Path, *, operator_token: str = "", seed: bool = True) -> None:
        self.work = work
        # A pool secured with this owner's token, made for this scratch
        # coordinator alone; empty is an open pool, as a checkout runs.
        self.operator_token = operator_token
        self.seed = seed
        self.port = _free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        self.jobs: dict[str, dict[str, Any]] = {}
        self._stop = threading.Event()
        self._proc: subprocess.Popen[bytes] | None = None

    def __enter__(self) -> DemoPool:
        home = self.work / "home"
        home.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, "DSCP_LOAD_MODEL": "0", "DSCP_HOME": str(home),
               "DSCP_OPERATOR_TOKEN": self.operator_token,
               # Operator routes are enforced only once machines must enrol,
               # so a secured pool has both; this one, made up here, admits none.
               "DSCP_ENROLMENT_SECRET": secrets.token_urlsafe(24) if self.operator_token else ""}
        if self.seed:
            self._history()
        self._log = open(self.work / "coordinator.log", "wb")  # noqa: SIM115 - closed in __exit__
        self._proc = subprocess.Popen(
            [sys.executable, "-m", "daemon.coordinator", "--host", "127.0.0.1",
             "--port", str(self.port), "--db", str(self.work / "demo.db"), "--web", str(WEB)],
            cwd=ROOT, env=env, stdout=self._log, stderr=subprocess.STDOUT,
        )
        try:
            self._wait_up()
            self.api = httpx.Client(base_url=self.url + "/api/v1", timeout=30)
            if self.seed:
                self._seed()
        except BaseException:
            self.__exit__()
            raise
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        if self._proc is not None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        self._log.close()

    def _wait_up(self) -> None:
        for _ in range(150):
            assert self._proc is not None and self._proc.poll() is None, (
                (self.work / "coordinator.log").read_text())
            try:
                if httpx.get(self.url + "/health", timeout=1).status_code < 500:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.2)
        raise TimeoutError((self.work / "coordinator.log").read_text())

    def post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        r = self.api.post(path, json=body)
        assert r.status_code < 300, f"{path}: {r.status_code} {r.text}"
        return dict(r.json())

    def _history(self) -> None:
        """An hour of the pool before this one: every machine attached for
        most of it. A pool that began a second ago measures nothing, and so
        cannot show what a page makes of an hour's measurement."""
        store = Store(self.work / "demo.db")
        now = time.time()
        for node, tier, _, gpu, *_ in MACHINES:
            store.open_session(node, now - 3600.0, tier=tier, gpu_name=gpu)
            store.close_session(node, now - 60.0, "detached")
        store.close()

    def _seed(self) -> None:
        rng = random.Random(7)
        for node, tier, vram, gpu, tflops, host in MACHINES:
            self.post("/workers/register", {
                "node_id": node, "tier": tier, "vram_free_gb": vram, "vram_total_gb": vram,
                "tflops": tflops, "gpu_name": gpu, "host": host, "version": VERSION})
        for a, *_ in MACHINES:
            for b, *_ in MACHINES:
                if a != b:
                    lab = a.startswith("lab") and b.startswith("lab")
                    self.post("/workers/link", {"src": a, "dst": b, "mb_s": 110.0 if lab else 22.0})
        self.post("/workers/heartbeat", {
            "node_id": "bikash-laptop", "problems": [LOW_DISK],
            "storage": {"free_bytes": 3_100_000_000, "removable": False,
                        "total_bytes": 256_000_000_000, "folders": []}})
        threading.Thread(target=self._beat, daemon=True).start()

        config = json.loads(CONFIG.read_text())
        train = self.post("/jobs", {"model_name": TRAINING, "config": config, "dtype": "bfloat16",
                                    "seq_len": 512, "steps": 3000, "batch": 4})
        # Submitted after the training job, so the newest job is one that is
        # not training: what a pool with a model being served looks like. On
        # Tier 1 alone, so it waits for the lab machines the run holds (BACKLOG
        # D25) and the laptops stay free to say why they have no work.
        served = self.post("/jobs", {"model_name": SERVED, "config": config, "dtype": "bfloat16",
                                     "seq_len": 1024, "mode": "generate", "serve": True,
                                     "tier1_only": True})
        self.jobs = {"train": train, "served": served}

        nodes = [s["node_id"] for g in (train.get("plan") or {}).get("assignments", [])
                 for s in g["stages"]]
        assert nodes, train
        for n in nodes:
            self.progress(train, n, [{"event": "ready", "microbatches": 2, "tokens_per_step": 2048},
                                     {"event": "connected"}])
        for first in range(0, 900, 100):
            for n in nodes:
                events: list[dict[str, Any]] = []
                for i in range(first, first + 100):
                    loss = 3.1 * math.exp(-i / 380) + 1.55 + rng.uniform(-0.06, 0.06)
                    events.append({"event": "step", "step": i, "loss": round(loss, 4),
                                   "ms": 880 + rng.uniform(-60, 120), "vram_mb": 7100})
                if first % 200 == 0:
                    events.append({"event": "eval", "step": first + 99,
                                   "loss": round(3.1 * math.exp(-(first + 99) / 380) + 1.75, 4)})
                events.append({"event": "synced", "waited_s": rng.uniform(4, 30)})
                self.progress(train, n, events)
        # Each group's checkpoint at its last step, as a run with two groups
        # that average every few steps leaves them: one of the two is the
        # artefact, and either would do.
        shard = write([
            Tensor(name=f"base_model.model.model.layers.{i}.self_attn.q_proj.lora_A.weight",
                   dtype="F32", shape=(2, 2), data=b"\0" * 16)
            for i in range(config["num_hidden_layers"])
        ], {"format": "pt"})
        for n in nodes:
            r = self.api.post(f"/jobs/{train['job_id']}/adapter",
                              params={"node_id": n, "step": 899}, content=shard)
            assert r.status_code == 200, r.text
        self.post("/invites", {"tier": 2})
        self.post("/keys", {"name": "asha", "daily_tokens": 200000})

    def evening(self) -> None:
        """Every machine goes home and says so, as at the evening stop.

        After the dispatcher has seen them: it counts as gone only a machine it
        saw live on a tick, and one that came and went inside a tick is left to
        the stall clock, two minutes on.
        """
        ticks = self.api.get("/dispatcher").json()["ticks"]
        deadline = time.monotonic() + 30
        while self.api.get("/dispatcher").json()["ticks"] <= ticks:
            assert time.monotonic() < deadline, "the dispatcher never ticked"
            time.sleep(0.5)
        self._stop.set()
        for node, *_ in MACHINES:
            self.post(f"/workers/{node}/detach", {"node_id": node, "reason": "shutdown"})

    def fail_a_spot_check(self) -> str:
        """One stage commits to a step, another machine's recomputation does not
        match it, and the run is cancelled, which settles it (#33)."""
        job = self.jobs["train"]["job_id"]
        node = sorted(s["node_id"] for s in self.api.get(f"/jobs/{job}").json()["progress"]["stages"])[0]

        def values(seed: int) -> list[float]:
            rng = random.Random(seed)
            return [rng.gauss(0.0, 1.0) for _ in range(256)]

        def claim(flat: list[float]) -> Any:
            return commit(flat, job_id="", node_id="", step=899, microbatch=0,
                          layer_start=0, layer_end=30, dtype="float32")

        said = claim(values(1)).as_json()
        said.pop("job_id")
        said.pop("node_id")
        self.post(f"/jobs/{job}/commitments?node_id={node}", said)
        recomputed = values(2)
        found = evidence_from(claim(recomputed), recomputed)
        verdict = self.post(f"/jobs/{job}/verdict",
                            {"node_id": node, "step": 899, "microbatch": 0, **found.as_json()})
        assert verdict["ok"] is False, verdict
        r = self.api.delete(f"/jobs/{job}")
        assert r.status_code == 200, r.text
        return node

    def ended(self, job: dict[str, Any]) -> None:
        """What a real agent does once its job has ended: registers again, which
        is how the pool knows the machine is free (BACKLOG D115)."""
        nodes = {s["node_id"] for g in job["plan"]["assignments"] for s in g["stages"]}
        for node, tier, vram, gpu, tflops, host in MACHINES:
            if node in nodes:
                self.post("/workers/register", {
                    "node_id": node, "tier": tier, "vram_free_gb": vram, "vram_total_gb": vram,
                    "tflops": tflops, "gpu_name": gpu, "host": host, "version": VERSION})

    def progress(self, job: dict[str, Any], node: str, events: list[dict[str, Any]]) -> None:
        self.post(f"/jobs/{job['job_id']}/progress", {"node_id": node, "events": events})

    def _beat(self) -> None:
        with httpx.Client(base_url=self.url + "/api/v1", timeout=10) as c:
            while not self._stop.is_set():
                for node, *_ in MACHINES:
                    with contextlib.suppress(httpx.HTTPError):
                        c.post("/workers/heartbeat", json={"node_id": node})
                self._stop.wait(4)

    def dom(self, path: str, *texts: str, ms: int = 20000, width: int = 0, expr: str = "",
            script: Path | None = None) -> str:
        """The page's DOM as soon as it holds every one of `texts`, else after
        `ms`. All of them, not the first: a page fills from several requests.
        Twenty seconds, not eight: this machine is shared, and at a load of 12
        to 36 a page that was right took longer than eight to say so. A page
        that is right returns at once, so only a failure pays for the wait.
        With `width` the window is that wide; with `expr` the result is that
        expression's value, as JSON, instead of the DOM; `script` is run in the
        page before it."""
        assert BROWSER is not None
        args = [str(ms)] + ([str(width), expr] if width or expr or script else [])
        args += [str(script)] if script else []
        return browse(self.work, self.url + path, ["\n".join(texts), *args], timeout=60)

    def measure(self, path: str, expr: str, *texts: str, width: int = PHONE,
                script: Path | None = None) -> Any:
        """What `expr` says of `path` laid out `width` pixels wide, once the
        page holds every one of `texts`."""
        return json.loads(self.dom(path, *texts, width=width, expr=expr, script=script))


ready = WEB.joinpath("index.html").is_file() and BROWSER is not None and shutil.which("node")
pytestmark = pytest.mark.skipif(
    not ready, reason="needs dashboard/out (DSCP_EXPORT=1 npx next build), Node and Chromium")


@pytest.fixture(scope="module")
def pool(tmp_path_factory: pytest.TempPathFactory) -> Iterator[DemoPool]:
    with DemoPool(tmp_path_factory.mktemp("pages")) as p:
        yield p


def test_the_desk_opens_on_the_job_that_is_training(pool: DemoPool) -> None:
    """The Desk picked the newest job, so a served model submitted after a
    training run hid its curve under "Nothing training right now" while it
    trained (U26)."""
    dom = pool.dom("/", f"{TRAINING} loss")
    assert f"{TRAINING} loss" in dom
    assert "Nothing training right now" not in dom


def test_a_job_that_waits_says_for_which_machines(pool: DemoPool) -> None:
    """A second job used to be planned on the machines the first held, and
    one of the two never started (BACKLOG D25). It waits, and says for what."""
    page = pool.dom(f"/jobs/?job={pool.jobs['served']['job_id']}", "which another job holds")
    assert "This job waits for lab-a, lab-b, which another job holds." in page


def test_a_served_model_is_drawn_as_one_and_not_as_a_run(pool: DemoPool) -> None:
    """A served model was a run of "0 / 24 steps" on the board, with a step
    rule, a finish time and a loss curve on its own page, and "No answers yet"
    on the Jobs page for as long as it served (U38)."""
    said = "2 conversations at once, each up to 1,024 tokens"
    board = pool.dom("/runs/", said)
    assert said in board
    assert "0 / 24 steps" not in board
    page = pool.dom(f"/runs/view/?job={pool.jobs['served']['job_id']}", "Conversations at once")
    assert "Conversations at once" in page
    assert "Steps done" not in page and "No curve yet" not in page


def test_groups_that_average_are_not_called_redundant(pool: DemoPool) -> None:
    """Every job of more than one group was told its other groups "ran the same
    data redundantly" and that "nothing all-reduces", beside the outer sync
    that averages them: a healthy run read as wasted (U29)."""
    dom = pool.dom("/jobs/", "averaged every")
    assert "averaged every" in dom
    assert "redundantly" not in dom and "Nothing all-reduces" not in dom


def test_a_machine_shows_what_is_wrong_with_it_and_what_it_runs(pool: DemoPool) -> None:
    """The Fleet card dropped the problems, version and disk `GET /workers`
    sends: a laptop low on disk looked as healthy as the rest, and only that
    machine's own page said why it fetched nothing (U30)."""
    dom = pool.dom("/fleet/", LOW_DISK["sentence"], "dscp storage clear", VERSION, "3.1 GB free")
    assert LOW_DISK["sentence"] in dom and "dscp storage clear" in dom
    assert VERSION in dom and "3.1 GB free" in dom


def _before_any_answer(page: str) -> str:
    """A page's text as the export serves it: what it shows before its first
    request has answered, and for as long as the coordinator does not."""
    html = (WEB / page.strip("/") / "index.html").read_text()
    text = re.sub(r"<[^>]+>", " ", re.sub(r"<script.*?</script>", "", html, flags=re.S))
    return " ".join(text.split())


def test_the_links_measured_are_the_links_between_machines(pool: DemoPool) -> None:
    """"All links measured" sat above cards that each said "to the coordinator:
    not measured yet": the chip counts the links between machines (U42)."""
    dom = pool.dom("/fleet/", "links between machines measured", "to the coordinator")
    assert "all links measured" not in dom


def test_a_refused_machine_is_told_so_on_its_page(pool: DemoPool) -> None:
    """A device the owner turned away read "Not connected, last seen 3h ago"
    on its own page, though the API says `refused`: its person waited for a
    machine that could never join (U37)."""
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    key = Ed25519PrivateKey.generate().public_key().public_bytes_raw()
    device = pool.post("/devices/enrol", {
        "public_key": key.hex(), "node_id": "carol-laptop", "tier": 2,
        "gpu_name": "RTX 3050", "vram_total_mb": 4096, "fingerprint": "cafe" * 8,
    })["device_id"]
    pool.post(f"/devices/{device}/refuse", {"reason": "not a member"})
    dom = pool.dom(f"/me/device/?id={device}", "Turned away")
    assert "Turned away" in dom and "Not connected" not in dom


def test_a_machine_page_is_never_blank(pool: DemoPool) -> None:
    """Your machine's page drew nothing while it asked the browser and then
    the pool, and a machine's page with no id drew nothing for good (U18)."""
    said = pool.measure("/me/device/", "document.body.innerText", "This address names no machine")
    assert "Go to Fleet" in said
    # The first paint, before any script has run: the page as exported.
    assert "Fetching your machine." in httpx.get(f"{pool.url}/me/").text


def test_the_loss_curve_and_what_is_current_are_said_not_only_shown(pool: DemoPool) -> None:
    """The loss chart had no words and no way in by keyboard, its tooltip
    told its lines apart by colour alone, and neither the rail nor the job
    list said which entry was the current one (U21)."""
    curve, focused, tip, words = pool.measure("/", (
        "(async () => {"
        " const sleep = (ms) => new Promise((r) => setTimeout(r, ms));"
        " let svg;"
        " for (let i = 0; i < 200 && !(svg = document.querySelector('svg.recharts-surface')); i++) await sleep(50);"
        " svg.focus();"
        " svg.dispatchEvent(new KeyboardEvent('keydown', {key: 'ArrowRight', bubbles: true}));"
        " await sleep(300);"
        " const tip = document.querySelector('.recharts-tooltip-wrapper')?.innerText ?? '';"
        " const words = [...document.querySelectorAll('.sr-only')].map((e) => e.textContent)"
        ".find((t) => t.startsWith('Loss by step:')) ?? '';"
        " return [svg.querySelector('title')?.textContent, document.activeElement === svg, tip, words];"
        "})()"), f"{TRAINING} loss", width=1280)
    assert curve == "Loss by step" and focused
    assert "group 0 train" in tip and "group 1 train" in tip
    # Three places, and steps from 1, as everywhere else (U22).
    assert re.fullmatch(r"Loss by step: group 0 train \d\.\d{3} at step 1, \d\.\d{3} at step \d+; group 1 .*\.", words)
    assert re.search(r"group 0 train\n\d\.\d{3}\n", tip), tip
    train = pool.jobs["train"]["job_id"]
    dom = pool.dom(f"/jobs/?job={train}", f">{TRAINING}</h2>")
    assert re.search(r'<a[^>]*aria-current="page"[^>]*href="/jobs/?"', dom) or re.search(
        r'<a[^>]*href="/jobs/?"[^>]*aria-current="page"', dom)
    row = re.search(r'<button[^>]*aria-current="true"[^>]*>(.*?)</button>', dom, re.S)
    assert row is not None and train in row.group(1)


def test_a_run_counts_its_steps_one_way_everywhere(tmp_path: Path) -> None:
    """The Jobs page counted a run from its fastest stage and the run's page
    from its slowest, and a stage's own step was counted from 0 where every
    other count is from 1 (U22)."""
    with DemoPool(tmp_path) as p:
        job = p.jobs["train"]
        nodes = [s["node_id"] for g in job["plan"]["assignments"] for s in g["stages"]]
        p.progress(job, nodes[0], [{"event": "step", "step": i, "loss": 1.9, "ms": 900, "vram_mb": 7100}
                                   for i in range(900, 950)])
        run = p.measure(f"/runs/view/?job={job['job_id']}", "document.body.innerText", "Who is carrying it",
                        width=1280)
        jobs = p.dom(f"/jobs/?job={job['job_id']}", f">{TRAINING}</h2>", width=1280)
        stages = p.api.get(f"/jobs/{job['job_id']}").json()["progress"]["stages"]
    assert "step 900 of 3000" in run
    # Time left includes the waits at the outer-sync barriers, which the
    # stages measure: without them the finish was promised early.
    per = max(s["ms"] + 1000 * (s.get("sync_wait_s") or 0) / (s["step"] + 1) for s in stages if s["ms"] > 0)
    assert any(s.get("sync_wait_s") for s in stages)
    hours = (3000 - 900) * per / 3_600_000
    assert (f"{int(hours * 60 + 0.5)}\nmin" if hours < 1 else f"{hours:.1f}\nhours") in run, (hours, run)
    assert 'title="900 of 3000 steps"' in jobs
    # Each machine's own step, from 1: the one ahead, and the ones it waits for.
    assert re.search(rf"{nodes[0]}\nstep 950\n", run) and re.search(rf"{nodes[1]}\nstep 900\n", run), run


def test_a_failed_spot_check_is_drawn_as_a_refusal(tmp_path: Path) -> None:
    """A stage whose recomputed step did not match was paid nothing, and the
    page drew its `rejected` entry as an ordinary green 0, under a footer saying
    nothing recomputes anything; the ledger read it "all" verified (U32)."""
    with DemoPool(tmp_path) as pool:
        pool.fail_a_spot_check()
        job = pool.dom("/jobs/", "spot-check failed", "not paid", "recomputed on another machine")
        assert "nothing recomputes anything" not in job
        ledger = pool.dom("/ledger/", "1 failed a spot-check", "1 refused")
        assert "1 refused" in ledger


def test_every_page_names_its_pool(pool: DemoPool) -> None:
    """No page said which pool it was, and the owner runs two (F3)."""
    name = pool.api.get("/pool").json()["name"]
    dom = pool.dom("/ledger/", name)
    assert name in dom


def _disabled(dom: str, label: str) -> bool:
    return re.search(rf"<button(?=[^>]*\sdisabled)[^>]*>\s*{re.escape(label)}", dom) is not None


def test_a_visitor_is_not_offered_what_only_the_owner_may_do(tmp_path: Path) -> None:
    """On a secured pool every visitor was offered Submit, Cancel and Invite,
    and learned that only the owner may after acting; nothing said whether this
    browser held the owner's token (F3)."""
    token = secrets.token_urlsafe(24)
    with DemoPool(tmp_path, operator_token=token, seed=False) as pool:
        visitor = pool.dom("/jobs/", "Only the pool's owner can do this", "Submit this job")
        assert _disabled(visitor, "Submit this job") and "sign out" not in visitor
        owner = pool.dom(f"/jobs/#operator={token}", "sign out", "Submit this job")
        assert "sign out" in owner and not _disabled(owner, "Submit this job")


@pytest.mark.parametrize(("page", "claims"), [
    ("/ledger/", ["Nothing has settled yet", "Nothing earned yet", "0 FLOP"]),
    ("/chat/", ["Nothing is being served", "nothing is being served"]),
])
def test_a_page_claims_nothing_before_it_has_asked(page: str, claims: list[str]) -> None:
    """The ledger said "Nothing has settled yet" and 0 FLOP, and Chat that
    nothing was being served, while they waited for their first answer: U12's
    class, on the pages U12 missed (U36)."""
    text = _before_any_answer(page)
    assert [c for c in claims if c in text] == []


def test_the_ledger_says_it_is_empty_once_it_has_asked(pool: DemoPool) -> None:
    """And once the answer is in, a ledger with nothing settled says so (U36)."""
    dom = pool.dom("/ledger/", "Nothing has settled yet", "Nothing earned yet")
    assert "Nothing has settled yet" in dom and "Reading the ledger" not in dom


@pytest.fixture
def evening(tmp_path: Path) -> Iterator[DemoPool]:
    with DemoPool(tmp_path) as p:
        p.evening()
        yield p


def test_an_empty_evening_reads_as_a_pool_at_rest(evening: DemoPool) -> None:
    """Every evening the machines leave the registry, and Fleet said "No
    workers have joined" with an invitation while the Desk painted
    "Dispatchable 0" red: the empty room D23 calls normal drawn as a pool
    that had lost its machines (U31)."""
    fleet = evening.dom("/fleet/", "Nobody is attached right now", "1 run is resting", ms=40000)
    assert "Nobody is attached right now" in fleet and "1 run is resting" in fleet
    assert "No workers have joined" not in fleet
    assert "links measured" not in fleet and "links between machines" not in fleet  # no link (U42)
    desk = evening.dom("/", "nobody is attached right now", f"{TRAINING} loss")
    assert "nobody is attached right now" in desk
    # And the run resting for the night keeps its curve on the Desk, ahead of
    # the served model put to sleep after it (U26).
    assert f"{TRAINING} loss" in desk and "Nothing training right now" not in desk
    # A pool at rest is not a new one: it is not told where to start (F28).
    assert "Start here" not in desk


def test_a_new_pool_says_where_to_start(tmp_path: Path) -> None:
    """Every card on a new pool's Desk said what it would show and none what to
    do first, and "Measured between machines" said "all", in green, of a pool
    with no machine (F28)."""
    with DemoPool(tmp_path, seed=False) as p:
        desk = p.measure("/", "document.body.innerText", "Start here")
    assert "Add a machine" in desk and "Submit a job" in desk and "Watch it train" in desk
    assert re.search(r"Measured between machines\s+no two machines yet", desk)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work, DemoPool(Path(work)) as demo:
        print(f"the demo pool is at {demo.url}/ ; Ctrl-C ends it")
        try:
            while True:
                time.sleep(3600)
        except KeyboardInterrupt:
            pass


def test_every_section_is_in_reach_on_a_phone(pool: DemoPool) -> None:
    """The strip of sections ran off a phone's right edge, so Mine and Chat,
    the half a contributor opens on a phone, sat behind a sideways scroll that
    nothing showed was there (F25)."""
    width, scroll, links = pool.measure("/", (
        "[innerWidth, document.documentElement.scrollWidth,"
        " [...document.querySelectorAll('nav[aria-label=Sections] a')]"
        ".map(a => [a.textContent, a.getBoundingClientRect().right])]"), f"{TRAINING} loss")
    assert scroll <= width
    assert {"Mine", "Chat"} <= {name for name, _ in links}
    assert [name for name, right in links if right > width] == []


def test_a_phone_opens_on_the_work_and_not_on_the_form(pool: DemoPool) -> None:
    """On a phone the Desk's training run began below the first screen,
    under four figures stacked one to a row, and Jobs put the form for a new
    job ahead of the job it had open (F25)."""
    desk = pool.measure("/", f"{CARD_TOP}({json.dumps(TRAINING + ' loss')})", f"{TRAINING} loss")
    assert desk is not None and desk < SCREEN
    form, job = pool.measure(
        "/jobs/", f"[{CARD_TOP}('Submit a job'), {CARD_TOP}({json.dumps(TRAINING)})]",
        "Submit a job", f">{TRAINING}</h2>")
    assert job is not None and form is not None and job < form


def test_a_pool_watched_for_minutes_does_not_forecast_from_them(pool: DemoPool) -> None:
    """A pool minutes old forecast a run's days from its minutes of attendance,
    "Days, at 0.0 h/day measured: 188.4". Attendance has a daily rhythm, and
    less than one day of it says nothing about a day."""
    run = pool.dom(f"/runs/view/?job={pool.jobs['train']['job_id']}", "h/day")
    assert "h/day assumed" in run
    assert "h/day measured" not in run
    board = pool.dom("/runs/", "of attendance a day")
    assert "an assumed" in board


def test_a_machine_is_an_anchor_or_a_contributor_wherever_it_is_named(pool: DemoPool) -> None:
    """One kind of machine was a "lab" machine on Fleet, "1 - lab machine" on
    its own page and "an anchor" in the invitation and the app; the other was
    a "volunteer", "2 - personal" and "a contributor". DECISIONS names them
    anchor and contributor, and so does every page now (F23)."""
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    fleet = pool.dom("/fleet/", "lab-a", "asha-laptop", "2 anchors")
    assert "tier 1 anchor" in fleet and "tier 2 contributor" in fleet
    assert "2 anchors, 2 contributors" in fleet
    key = Ed25519PrivateKey.generate().public_key().public_bytes_raw()
    device = pool.post("/devices/enrol", {
        "public_key": key.hex(), "node_id": "dipa-laptop", "tier": 2,
        "gpu_name": "RTX 3050", "vram_total_mb": 4096, "fingerprint": "beef" * 8,
    })["device_id"]
    mine = pool.dom(f"/me/device/?id={device}", "dipa-laptop")
    assert "2 - contributor" in mine
    for page in (fleet, mine):
        assert not re.search(r">[^<]*\b(lab machine|volunteer|personal)\b[^<]*<", page)


def test_a_machine_paused_and_one_that_stepped_aside_are_told_apart(tmp_path: Path) -> None:
    """A machine its owner paused and one whose guard fired were both "Paused"
    on its own page, "paused: gpu-busy" on the board and a raw "yielded ·
    gpu-busy,thermal" on Fleet. The app already said Paused for the first and
    Stepped aside, with the reason in words, for the second; so does every page
    now (F23). The reason sits beside the chip, not in it: in it, it ran out."""
    with DemoPool(tmp_path) as p:
        p.post("/workers/heartbeat", {"node_id": "asha-laptop", "yielded": True, "yield_reason": "paused"})
        p.post("/workers/heartbeat", {"node_id": "bikash-laptop", "yielded": True,
                                      "yield_reason": "gpu-busy,thermal"})
        fleet = p.dom("/fleet/", "asha-laptop", "Stepped aside")
    assert "Paused" in fleet
    assert "another program is using the GPU, running hot" in fleet
    assert not re.search(r">[^<]*\b(yielded|gpu-busy)\b[^<]*<", fleet)


def test_a_figure_says_what_it_measures(pool: DemoPool) -> None:
    """"phi 0.28", "watching · 1234 ticks", "Ledger balances: yes" and
    "Drift 0.001234" each needed the design notes to read (U25, F24)."""
    fleet = pool.dom("/fleet/", "lab-a", "every 10s")
    assert "suspicion 0." in fleet
    assert not re.search(r">phi [0-9]", fleet)
    assert "ticks" not in fleet
    ledger = pool.dom("/ledger/", "Balanced")
    assert ">yes<" not in ledger
    job = pool.dom("/jobs/", "Moved at the last sync")
    assert ">Drift<" not in job


@pytest.mark.parametrize(("path", "note"), [
    ("/fleet/", "Free VRAM rather than total"),
    ("/jobs/", "planned from the model"),
    ("/ledger/", "has negative value"),
])
def test_a_page_opens_on_the_pool_and_keeps_its_reasoning_one_click_away(
        pool: DemoPool, path: str, note: str) -> None:
    """Three pages opened on a paragraph of design reasoning, five lines of it
    on a phone, above anything about the pool (F24). The reasoning is still
    there, closed, under "How this works"."""
    dom = pool.dom(path, "How this works")
    closed = re.search(r"<details(?![^>]*\bopen\b)[^>]*>(.*?)</details>", dom, re.S)
    assert closed is not None and note in closed.group(1)
    if path == "/fleet/":
        dom = pool.dom(path, "lab-a")
        assert dom.index("Worker fleet") < dom.index("Add a machine")


def test_a_job_has_an_address(pool: DemoPool) -> None:
    """Jobs always opened on the job it chose, so a job could not be linked to
    or kept open across a reload, and nothing joined a job to its public page
    (F10)."""
    served = pool.jobs["served"]["job_id"]
    jobs = pool.dom(f"/jobs/?job={served}", f">{SERVED}</h2>")
    assert f">{SERVED}</h2>" in jobs
    assert f'href="/runs/view/?job={served}"' in jobs
    run = pool.dom(f"/runs/view/?job={served}", "Conversations at once")
    assert f'href="/jobs/?job={served}"' in run


def test_a_served_model_and_an_adapter_say_how_to_ask_for_them(pool: DemoPool) -> None:
    """The serving card named /v1/chat/completions but not the address a
    client points at nor the model to ask for, and the adapter card never said
    it could be asked for at all, as `base:job` (F11, F28)."""
    served, trained = pool.jobs["served"]["job_id"], pool.jobs["train"]["job_id"]
    serving = pool.dom(f"/jobs/?job={served}", "Ask for it as")
    assert f"{pool.url}/v1" in serving and f">{SERVED}<" in serving
    adapter = pool.dom(f"/jobs/?job={trained}", "Ask for it as")
    assert f">{TRAINING}:{trained}<" in adapter


def test_a_job_says_what_happened_to_it_and_when(pool: DemoPool) -> None:
    """A job's page said where it stood but not when it was submitted, by whom,
    nor what had happened to it since: the coordinator kept that record and no
    page read it (F2, F10)."""
    trained = pool.jobs["train"]["job_id"]
    shown = pool.measure(f"/jobs/?job={trained}", "document.body.innerText", "What happened")
    assert "Submitted, by the operator" in shown
    assert "Placed on machines, by the dispatcher" in shown
    assert re.search(r"· submitted [0-9]{2}:[0-9]{2}", shown)


def test_an_idle_machine_says_why_it_has_no_work(pool: DemoPool) -> None:
    """A free machine read Idle on Fleet, beside a job that wanted more, and
    nothing said whether it was waiting for a sync, too small, or not wanted
    (F20)."""
    fleet = pool.dom("/fleet/", "lab-a", "Standing by")
    assert "a run takes new machines at its next sync" in fleet


PAIRED =["Workload", "Precision", "Outer steps applied", "Moved at the last sync"]


@pytest.mark.parametrize("width", [768, 1024, 1280])
def test_a_figure_stays_on_the_line_of_its_label(pool: DemoPool, width: int) -> None:
    """A job's rows went to two columns at the window's `sm`, and at 768 and
    1024 px the card was under 500 px wide: "adapters over a frozen base" fell
    to a line of its own, beside a Precision that kept to one, and a drift
    figure did the same at every width under 1440."""
    drops = pool.measure("/jobs/", (
        f"[...document.querySelectorAll('span')].filter(s => {json.dumps(PAIRED)}"
        ".includes(s.textContent)).map(s => [s.textContent,"
        " Math.round(s.nextElementSibling.getBoundingClientRect().top - s.getBoundingClientRect().top)])"),
        *PAIRED, width=width)
    assert sorted(label for label, _ in drops) == sorted(PAIRED)
    assert [label for label, drop in drops if abs(drop) > 4] == []


def test_a_config_that_is_not_json_is_said_under_it(pool: DemoPool) -> None:
    """The parser's own words were the whole message ("Unexpected token"),
    under the submit button, a screen below the field on a phone, and the
    focus stayed on the button.

    The form is in the page's HTML before React owns it, and text typed then
    is lost: React puts its empty value back, and the click meets the
    browser's own check on a required field, which focuses it and sends
    nothing. So the test types once React holds the field."""
    focused, said = pool.measure("/jobs/", (
        "(async () => {"
        " const area = document.querySelector('textarea[aria-describedby]');"
        " for (let i = 0; i < 200 && !Object.keys(area).some((k) => k.startsWith('__reactProps')); i++)"
        " await new Promise((r) => setTimeout(r, 50));"
        " Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value')"
        ".set.call(area, '{\"model_type\": ');"
        " area.dispatchEvent(new Event('input', {bubbles: true}));"
        " await new Promise((r) => setTimeout(r, 100));"
        " [...document.querySelectorAll('button')].find((b) => b.textContent === 'Submit this job').click();"
        " await new Promise((r) => setTimeout(r, 300));"
        " return [document.activeElement === area,"
        " document.getElementById(area.getAttribute('aria-describedby')).textContent];"
        "})()"), "Submit this job")
    assert focused
    assert said.startswith("This is not JSON"), said
    assert "paste the file" in said


def test_a_job_names_the_machines_on_it_and_those_that_left(tmp_path: Path) -> None:
    """A job here is mostly made of machines that have left, and the
    coordinator kept which and when without any page reading it (F5). The ones
    still on it say how fast they go: their group's pace, since a group steps
    together."""
    with DemoPool(tmp_path) as p:
        trained = p.jobs["train"]["job_id"]
        store = Store(p.work / "demo.db")
        now = time.time()
        gone = store.open_session("dipa-laptop", now - 7200.0, tier=2, gpu_name="RTX 3050")
        store.join_session_job(gone, trained, 1, now - 7000.0)
        store.leave_session_job(gone, trained, now - 3600.0)
        for node, group in (("lab-a", 0), ("lab-b", 1)):
            session = store.open_session(node, now - 900.0, tier=1)
            store.join_session_job(session, trained, group, now - 600.0)
        store.close()
        shown = p.measure(f"/jobs/?job={trained}", "document.body.innerText", "Machines on it")
    card = shown[shown.index("Machines on it"):shown.index("What happened")]
    assert card.count("here since") == 2 and "steps/h" in card
    assert "dipa-laptop" in card and "Left" in card


def test_the_queue_shows_the_jobs_in_the_state_asked_for(pool: DemoPool) -> None:
    """A pool's list is mostly runs that ended, and the one being watched was
    somewhere among them (F10)."""
    shown = pool.measure("/jobs/", (
        "(async () => {"
        " const sleep = (ms) => new Promise((r) => setTimeout(r, ms));"
        " const pick = (label) => [...document.querySelectorAll('[aria-label=Show] button')]"
        ".find((b) => b.textContent.startsWith(label));"
        " for (let i = 0; i < 200 && !(pick('Live') && Object.keys(pick('Live')).some((k) => k.startsWith('__reactProps'))); i++)"
        " await sleep(50);"
        " const queue = () => pick('All').closest('section').innerText;"
        " const out = {};"
        " for (const label of ['Live', 'Finished', 'All']) {"
        " pick(label).click(); await sleep(150);"
        " out[label] = [pick(label).getAttribute('aria-pressed'), queue()]; }"
        " return out;"
        "})()"), "Live")
    assert shown["Finished"][0] == "true"
    assert "Nothing has finished yet." in shown["Finished"][1]
    assert TRAINING not in shown["Finished"][1]
    assert TRAINING in shown["Live"][1] and SERVED in shown["Live"][1]
    assert TRAINING in shown["All"][1]


def test_a_finished_job_says_how_it_scored_on_both_its_pages(tmp_path: Path) -> None:
    """A finished run's evaluation was a paragraph under who carried it on the
    run page and nowhere on the job page (F9)."""
    with DemoPool(tmp_path) as p:
        job = p.jobs["train"]
        for n in {s["node_id"] for g in job["plan"]["assignments"] for s in g["stages"]}:
            p.progress(job, n, [{"event": "done", "step": 900}])
        assert p.api.get(f"/jobs/{job['job_id']}").json()["state"] == "done"
        pages = [p.measure(path, "document.body.innerText", "Evaluation")
                 for path in (f"/jobs/?job={job['job_id']}", f"/runs/view/?job={job['job_id']}")]
    for shown in pages:
        # Nothing has scored it yet: the demo pool runs no evaluator.
        assert re.search(r"Evaluation\s+scored by a machine of the pool once the run finished\s+Not evaluated yet\.", shown)


def test_a_served_model_says_how_full_it_is(tmp_path: Path) -> None:
    """The serving card said how many conversations a model takes at once and
    not how many it had, so a full model and an idle one read the same (F11)."""
    with DemoPool(tmp_path) as p:
        # It waits for the lab machines the run holds (BACKLOG D25): the run
        # ends, and the dispatcher's next tick places it.
        assert p.api.delete(f"/jobs/{p.jobs['train']['job_id']}").status_code == 200
        p.ended(p.jobs["train"])
        deadline = time.monotonic() + 60
        while "plan" not in (job := p.api.get(f"/jobs/{p.jobs['served']['job_id']}").json()):
            assert time.monotonic() < deadline, job
            time.sleep(0.5)
        for n in {s["node_id"] for g in job["plan"]["assignments"] for s in g["stages"]}:
            p.progress(job, n, [{"event": "ready"}, {"event": "connected"}])
        shown = p.measure(f"/jobs/?job={job['job_id']}", "document.body.innerText", "being answered")
    assert "0 of 2 conversations being answered, nobody waiting." in shown


def test_a_model_served_while_chat_is_open_is_offered_at_once(tmp_path: Path) -> None:
    """The model list's key was an array, which no event of the stream
    matched, so a model served while Chat was open appeared at the next slow
    poll, 30 s with the stream open (U17)."""
    with DemoPool(tmp_path) as p:
        config = json.loads(CONFIG.read_text())
        posted: list[float] = []

        def serve() -> None:
            posted.append(time.time() * 1000)
            p.post("/jobs", {"model_name": "Late-Model", "config": config, "dtype": "bfloat16",
                             "seq_len": 1024, "mode": "generate", "serve": True})

        later = threading.Timer(8.0, serve)
        later.start()
        try:
            loaded, found = p.measure("/chat/", (
                "(async () => {"
                " const sleep = (ms) => new Promise((r) => setTimeout(r, ms));"
                " const has = () => [...document.querySelectorAll('select option')]"
                ".some((o) => o.value === 'Late-Model');"
                " const loaded = Date.now();"
                " for (let i = 0; i < 700 && !has(); i++) await sleep(50);"
                " return [loaded, has() ? Date.now() : null];"
                "})()"), "Ask it something")
        finally:
            later.cancel()
    # Open, and asked once, before the model was served: else it is in the
    # first answer and says nothing of the stream.
    assert posted and loaded < posted[0], (loaded, posted)
    assert found is not None and found - posted[0] < 5000, (found, posted)


def test_a_model_that_cannot_answer_yet_says_so_where_it_is_chosen(tmp_path: Path) -> None:
    """Every placement was offered alike, and a question to one still loading
    waited minutes (I17). The demo's served model waits for the lab machines
    the run holds, and says so in the list; once its first stage asks for a
    request, it is offered as itself."""
    with DemoPool(tmp_path) as p:
        served = p.jobs["served"]["model_name"]
        options = "[...document.querySelectorAll('select option')].map((o) => o.textContent)"
        assert f"{served} (waiting for machines)" in p.measure("/chat/", options, "Ask it something")
        assert p.api.delete(f"/jobs/{p.jobs['train']['job_id']}").status_code == 200
        p.ended(p.jobs["train"])
        deadline = time.monotonic() + 60
        while "plan" not in (job := p.api.get(f"/jobs/{p.jobs['served']['job_id']}").json()):
            assert time.monotonic() < deadline, job
            time.sleep(0.5)
        first = job["plan"]["assignments"][0]["stages"][0]["node_id"]
        assert f"{served} (loading)" in p.measure("/chat/", options, "Ask it something")
        p.api.get(f"/jobs/{job['job_id']}/requests", params={"node_id": first, "wait": 0})
        assert served in p.measure("/chat/", options, "Ask it something")


def test_a_failed_turn_is_not_sent_again_and_a_cut_answer_says_so(pool: DemoPool) -> None:
    """Failed turns went back as history, so after a context-length refusal
    every later message failed the same way until New chat; and the usage
    chunk, which comes after the finish one, wrote over "stopped at the length
    limit" (I19). The answers are the coordinator's shapes, stubbed in the
    page: what is under test is what the page sends and says."""
    sent, shown = pool.measure("/chat/", (
        "(async () => {"
        " const sleep = (ms) => new Promise((r) => setTimeout(r, ms));"
        " const sent = []; const real = window.fetch;"
        " const data = (o) => 'data: ' + JSON.stringify(o) + '\\n\\n';"
        " window.fetch = async (url, opts) => {"
        "  if (!String(url).includes('/v1/chat/completions')) return real(url, opts);"
        "  sent.push(JSON.parse(opts.body).messages.map((m) => m.role + ':' + m.content));"
        "  if (sent.length === 1) return new Response(JSON.stringify({error: {message:"
        " 'This conversation is longer than the model takes.'}}), {status: 400});"
        "  return new Response(data({choices: [{delta: {content: 'Hi'}}]})"
        "   + data({choices: [{delta: {}, finish_reason: 'length'}]})"
        "   + data({usage: {completion_tokens: 7}}) + 'data: [DONE]\\n\\n', {status: 200});"
        " };"
        " const box = () => document.querySelector('form textarea');"
        " const say = async (text) => {"
        "  for (let i = 0; i < 200 && box().disabled; i++) await sleep(50);"
        "  Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value').set.call(box(), text);"
        "  box().dispatchEvent(new Event('input', {bubbles: true})); await sleep(100);"
        "  box().form.requestSubmit(); };"
        " await say('first');"
        " const talk = () => document.querySelector('ol')?.innerText ?? '';"
        " for (let i = 0; i < 100 && !talk().includes('longer than'); i++) await sleep(50);"
        " await say('second');"
        " for (let i = 0; i < 100 && !talk().includes('tokens in'); i++) await sleep(50);"
        " return [sent, talk()];"
        "})()"), "Ask it something")
    assert sent == [["user:first"], ["user:second"]], sent
    # The refusal stays on the page, beside the question it answered.
    assert "longer than the model takes" in shown and "first" in shown
    assert re.search(r"7 tokens in [0-9.]+ s, stopped at the length limit", shown), shown


def test_the_board_shows_what_ended_a_page_at_a_time(tmp_path: Path) -> None:
    """The board drew every run the pool ever had, at once, under the
    ones running (U24)."""
    with DemoPool(tmp_path, seed=False) as p:
        node, tier, vram, gpu, tflops, host = MACHINES[0]
        p.post("/workers/register", {"node_id": node, "tier": tier, "vram_free_gb": vram, "vram_total_gb": vram,
                                     "tflops": tflops, "gpu_name": gpu, "host": host, "version": VERSION})
        config = json.loads(CONFIG.read_text())
        for _ in range(9):
            job = p.post("/jobs", {"model_name": TRAINING, "config": config, "dtype": "bfloat16",
                                   "seq_len": 512, "steps": 10, "batch": 4})
            assert p.api.delete(f"/jobs/{job['job_id']}").status_code < 300
        before, after = p.measure("/runs/", (
            "(async () => {"
            " const sleep = (ms) => new Promise((r) => setTimeout(r, ms));"
            " const cards = () => document.querySelectorAll('article.card').length;"
            " const more = () => [...document.querySelectorAll('button')]"
            ".find((b) => b.textContent.startsWith('Show '));"
            " for (let i = 0; i < 200 && !(more() && Object.keys(more()).some((k) => k.startsWith('__reactProps')));"
            " i++) await sleep(50);"
            " const before = [cards(), more()?.textContent];"
            " more()?.click();"
            " await sleep(300);"
            " return [before, [cards(), !!more()]];"
            "})()"), "that ended", width=1280)
    assert before == [6, "Show 3 more of the 9 runs that ended"]
    assert after == [9, False]


def test_a_key_is_made_shown_once_and_taken_back(tmp_path: Path) -> None:
    """A key for the served models was `dscp coordinator key add` in a
    terminal, so an owner handed out the operator token, which opens
    everything (F12)."""
    with DemoPool(tmp_path, seed=False) as p:
        said = p.measure("/chat/", (
            "(async () => {"
            " const sleep = (ms) => new Promise((r) => setTimeout(r, ms));"
            " const field = () => document.querySelector('input[placeholder=\"a name you will recognise\"]');"
            " for (let i = 0; i < 200 && !(field() && Object.keys(field()).some((k) => k.startsWith('__reactProps'))); i++)"
            " await sleep(50);"
            " Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set.call(field(), 'asha');"
            " field().dispatchEvent(new Event('input', {bubbles: true}));"
            " await sleep(100);"
            " const button = (t) => [...document.querySelectorAll('button')].find((b) => b.textContent === t);"
            # Pressed while React has not yet taken the name, the button is
            # still disabled and the press does nothing.
            " for (let i = 0; i < 200 && (!button('Make a key') || button('Make a key').disabled); i++)"
            " await sleep(50);"
            " button('Make a key').click();"
            " for (let i = 0; i < 200 && !(document.body.innerText.includes('Copy it now') && button('Take back'));"
            " i++) await sleep(50);"
            " const codes = [...document.querySelectorAll('code')].map((c) => c.textContent);"
            " if (!button('Take back')) return [codes, false, document.body.innerText];"
            " button('Take back').click();"
            " for (let i = 0; i < 200 && !document.body.innerText.includes('Taken back'); i++) await sleep(50);"
            " return [codes, document.body.innerText.includes('Taken back'),"
            " document.body.innerText.includes('Copy it now')];"
            "})()"), "Keys")
        keys = p.api.get("/keys").json()["keys"]
    codes, taken, still = said
    assert len(codes) == 2 and codes[1].count(codes[0]) == 1, (codes, still)
    assert f'base_url="{p.url}/v1"' in codes[1]
    assert taken and not still
    assert [(k["name"], bool(k["revoked_at"])) for k in keys] == [("asha", True)]


def test_an_invitation_handed_out_can_be_taken_back(tmp_path: Path) -> None:
    """An invitation lived only in the coordinator's store: once handed out, a
    code on a projector let machines in for the day whatever happened in the
    room, and nothing listed what was out (F6)."""
    with DemoPool(tmp_path, seed=False) as p:
        p.post("/invites", {"tier": 2, "ttl_s": 3600})
        said = p.measure("/fleet/", (
            "(async () => {"
            " const sleep = (ms) => new Promise((r) => setTimeout(r, ms));"
            " const back = () => [...document.querySelectorAll('button')]"
            ".find((b) => b.textContent === 'Take back');"
            " for (let i = 0; i < 200 && !(back() && Object.keys(back()).some((k) => k.startsWith('__reactProps'))); i++)"
            " await sleep(50);"
            " const left = document.body.innerText.includes('an hour left');"
            " back().click();"
            " for (let i = 0; i < 200 && !document.body.innerText.includes('Taken back'); i++) await sleep(50);"
            " return [left, document.body.innerText.includes('Taken back'), !!back()];"
            "})()"), "Handed out")
        invites = p.api.get("/invites").json()["invites"]
    assert said == [True, True, False]
    assert [i["state"] for i in invites] == ["revoked"]


def test_an_invitation_is_shown_as_its_fields_and_nothing_else(pool: DemoPool) -> None:
    """The join page showed `dscp join <its own URL>` to paste, and a fragment
    keeps `;`, `$` and `|`: an invitation link posted in a chat ran a script
    for whoever pasted it (U48). The command is built from the link's fields,
    each of its own shape, and a link with anything else is no invitation."""
    pool_id = "0123456789abcdef0123456789abcdef"
    good = f"dscp1,p={pool_id},o=47615,a=127.0.0.1+fe80::1,t=dscpi.1799999999.2.Ab-_9,s=47616"
    text = pool.measure("/join/#" + good, "document.body.innerText", "Join with the link", width=1280)
    assert f"dscp join '{good}'" in text, text
    # The page's own install line is a `curl ... | sh`, so the marker is not.
    for bad in (good.replace(",s=47616", ";touch${IFS}pwned"), good + "$(pwned)",
                good.replace("t=", "t=pwned|")):
        text = pool.measure("/join/#" + bad, "document.body.innerText", "Lend your GPU", width=1280)
        assert "pwned" not in text, text
        assert "You have been invited" not in text, text


def test_a_job_is_previewed_before_it_is_made(pool: DemoPool) -> None:
    """Whether a job fitted, on which machines and at what cost was learnt by
    submitting it, and one that did not fit stayed on everyone's list as a
    rejected job (F8). The preview makes nothing, and it goes as soon as the
    form says something else, since it no longer describes what would be
    sent."""
    before = pool.api.get("/jobs").json()["count"]
    said, memory, edited = pool.measure("/jobs/", (
        "(async () => {"
        " const sleep = (ms) => new Promise((r) => setTimeout(r, ms));"
        " const set = (el, v) => { Object.getOwnPropertyDescriptor(Object.getPrototypeOf(el), 'value')"
        ".set.call(el, v); el.dispatchEvent(new Event('input', {bubbles: true})); };"
        " const area = document.querySelector('textarea[aria-describedby]');"
        " for (let i = 0; i < 200 && !Object.keys(area).some((k) => k.startsWith('__reactProps')); i++)"
        " await sleep(50);"
        f" set(area, {json.dumps(CONFIG.read_text())});"
        " await sleep(100);"
        " [...document.querySelectorAll('button')].find((b) => b.textContent === 'Preview').click();"
        " const told = () => [...document.querySelectorAll('p[role=status]')]"
        ".map((p) => p.textContent).find((t) => t.startsWith('It '));"
        " for (let i = 0; i < 200 && !told(); i++) await sleep(50);"
        " const said = told();"
        " const memory = document.body.innerText.includes('Memory each machine needs');"
        " set(document.querySelector('input[placeholder=\"node id\"]'), 'someone-else');"
        " await sleep(100);"
        " return [said, memory, document.body.innerText.includes('Memory each machine needs')];"
        "})()"), "Preview")
    assert said.startswith("It fits now: "), said
    assert memory and not edited
    assert pool.api.get("/jobs").json()["count"] == before


AXE = ROOT / "dashboard" / "node_modules" / "axe-core" / "axe.min.js"
# What a rule engine can decide of WCAG 2.2 A and AA. The rest (keyboard
# order, focus, reflow, target size) was walked by hand on 2026-11-04; this
# keeps what the engine can see from coming back.
WCAG = "['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa', 'wcag22aa']"
# Cards fade in. Read mid-fade, a chip's text is blended into its card and
# fails a contrast it passes at rest. The fades, not the live dot's pulse,
# which never finishes.
AFTER_ANIMATIONS = ("Promise.all(document.getAnimations()"
                    ".filter(a => a.effect?.getTiming().iterations !== Infinity)"
                    ".map(a => a.finished)).then(() => ")
SCANNED = {
    "/": f"{TRAINING} loss",
    "/fleet/": "lab-a",
    "/jobs/": f">{TRAINING}</h2>",
    "/ledger/": "Balanced",
    "/runs/": SERVED,
    "/chat/": "Ask it something",
    "/join/": "Three steps",
    "/me/": "not paired",
    "/me/device/": "This address names no machine",
}


@pytest.mark.skipif(not AXE.is_file(), reason="needs dashboard/node_modules (npm ci in dashboard)")
@pytest.mark.parametrize("width", [PHONE, 1280])
@pytest.mark.parametrize("path", sorted(SCANNED))
def test_no_page_breaks_a_rule_an_engine_can_check(pool: DemoPool, path: str, width: int) -> None:
    """Form fields with no name, a scroll box no keyboard could reach, the
    primary button's text at 3.97:1 in the light theme, and a skipped heading
    level: what axe found on 2026-11-04, fixed, and kept fixed (F26)."""
    found = pool.measure(path, AFTER_ANIMATIONS + (
        f"axe.run(document, {{runOnly: {{type: 'tag', values: {WCAG}}}}}))"
        ".then(r => r.violations.map(v => v.id + ': ' + v.nodes.slice(0, 3)"
        ".map(n => n.target.join(' ')).join(' | ')))"), SCANNED[path], width=width, script=AXE)
    assert found == []


def test_a_run_page_breaks_no_rule_an_engine_can_check(pool: DemoPool) -> None:
    """The same, on a run's own page, the one the board links to."""
    path = f"/runs/view/?job={pool.jobs['train']['job_id']}"
    found = pool.measure(path, AFTER_ANIMATIONS + (
        f"axe.run(document, {{runOnly: {{type: 'tag', values: {WCAG}}}}}))"
        ".then(r => r.violations.map(v => v.id))"), "Who is carrying it", script=AXE)
    assert found == []


def test_answers_are_asked_for_apart_from_the_job_that_made_them(tmp_path: Path) -> None:
    """A page watching a generation job asked for its whole record at every
    event, every answer in it: 1.2 MB a second for 40 (D12b). The record
    comes without them, and the answers once each time their count changes."""
    with DemoPool(tmp_path) as p:
        config = json.loads(CONFIG.read_text())
        job = p.post("/jobs", {"model_name": "Batch-Model", "config": config, "dtype": "bfloat16",
                               "seq_len": 512, "mode": "generate",
                               "prompts": ["The capital of France is", "A lamp needs"],
                               "max_new_tokens": 16})
        node = next(s["node_id"] for g in job["plan"]["assignments"] for s in g["stages"])
        p.progress(job, node, [
            {"event": "generated", "index": 0, "text": " Paris.", "tokens": 3,
             "ttft_ms": 38.0, "tok_s": 60.0, "prompt": "The capital of France is"},
            {"event": "generated", "index": 1, "text": " a bulb and a switch", "tokens": 6,
             "ttft_ms": 40.0, "tok_s": 55.0, "prompt": "A lamp needs"},
        ])
        asked = p.measure(f"/jobs/?job={job['job_id']}", (
            "performance.getEntriesByType('resource').map((e) => e.name)"
            ".filter((n) => n.includes('/jobs/'))"), "a bulb and a switch", width=1280)
    whole = [u for u in asked if u.split("?")[0].endswith(f"/jobs/{job['job_id']}")]
    assert whole and all("outputs=false" in u for u in whole), asked
    assert any(u.endswith(f"/jobs/{job['job_id']}/outputs") for u in asked), asked
