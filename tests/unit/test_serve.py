"""A served model's stages, run on the CPU: two of them over a real link.

`serve()` was proven on a GPU and nowhere else, so nothing caught a later
stage dying over one conversation's adapter, which ended the model for
everybody (I5). Here each stage is the trainer's own loop in a thread, the
link between them is the wire over a socket pair, and the test plays both
supervisors: it puts requests where the first stage looks for them, and
delivers (or refuses) the adapter files a stage asks for.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

torch = pytest.importorskip("torch", reason="run with ./scripts/ops/test.sh --torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("safetensors")

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "worker"))

import trainer  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

from daemon.models.boundary import find_decoder_layers  # noqa: E402
from daemon.net.channel import Channel  # noqa: E402

TINY = dict(
    hidden_size=64, intermediate_size=128, num_hidden_layers=4,
    num_attention_heads=4, num_key_value_heads=2, vocab_size=256,
    max_position_embeddings=256, tie_word_embeddings=False,
    pad_token_id=0, bos_token_id=1, eos_token_id=2,
)
CUT = 2
WAIT_S = 20.0


class Tok:
    """A tokenizer with no template: a character is a token."""

    chat_template = None

    def __call__(self, text: str, return_tensors: str = "pt", add_special_tokens: bool = True):
        return SimpleNamespace(input_ids=torch.tensor([[1] + [3 + ord(c) % 250 for c in text]]))

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return "".join(chr(97 + i % 26) for i in ids)


def _adapter(model, path: Path) -> None:
    """A small adapter over every q_proj, in PEFT's naming."""
    g = torch.Generator().manual_seed(7)
    tensors = {}
    for name, mod in model.named_modules():
        if name.endswith("q_proj"):
            tensors[f"base_model.model.{name}.lora_A.weight"] = torch.randn(
                4, mod.in_features, generator=g) * 0.1
            tensors[f"base_model.model.{name}.lora_B.weight"] = torch.randn(
                mod.out_features, 4, generator=g) * 0.1
    save_file(tensors, str(path))


class Pool:
    """Two stages of one served model, and the supervisors around them.

    `adapters` says what each stage's supervisor does when its trainer asks
    for an adapter: "give" delivers it at once, "refuse" says the fetch
    failed, and "hold" keeps it until `release` is called.
    """

    def __init__(self, tmp: Path, monkeypatch, adapters: dict[int, str]) -> None:
        torch.manual_seed(0)
        cfg = transformers.AutoConfig.for_model("llama", **TINY)
        self.model = transformers.AutoModelForCausalLM.from_config(cfg).eval()
        self.adapter = tmp / "adapter.safetensors"
        _adapter(self.model, self.adapter)
        self.policy = adapters
        self.held: list[Path] = []
        self.events: list[dict[str, Any]] = []
        self.lock = threading.Lock()
        self.queue: list[dict[str, Any]] = []
        self.errors: dict[int, BaseException] = {}
        self.inbox = [tmp / f"serve{i}" for i in range(2)]
        for d in self.inbox:
            d.mkdir()
        monkeypatch.setattr(trainer, "emit", self._emit)
        a, b = socket.socketpair()
        self.links = (Channel(a), Channel(b))
        self.stopping = False
        self.threads = [
            threading.Thread(target=self._stage, args=(i,), daemon=True) for i in range(2)]
        self.feeder = threading.Thread(target=self._feed, daemon=True)
        for t in (*self.threads, self.feeder):
            t.start()

    def _stage(self, i: int) -> None:
        args = SimpleNamespace(
            job_id="j", stage_idx=i, total_stages=2, batch=2, serve_dir=str(self.inbox[i]),
            layer_start=0 if i == 0 else CUT, layer_end=CUT if i == 0 else TINY["num_hidden_layers"])
        model = self.model if i == 0 else __import__("copy").deepcopy(self.model)
        layers = find_decoder_layers(model)[1]
        spec = {"serve": True, "slots": 2, "context": 64}
        up, down = (None, self.links[0]) if i == 0 else (self.links[1], None)
        device = torch.device("cpu")
        try:
            with torch.no_grad():
                trainer.serve(args, device, model, layers, Tok() if i == 0 else None, {2},
                              spec, up, down, trainer.time_account(device), lambda: None)
        except BaseException as exc:  # noqa: BLE001 - the test reads it
            self.errors[i] = exc

    def _emit(self, **fields: Any) -> None:
        with self.lock:
            self.events.append(fields)
        if self.stopping and threading.current_thread() is self.threads[0]:
            raise SystemExit("stopped by the test")
        if fields.get("event") == "adapter_want":
            stage = int(fields["stage"])
            into = Path(str(fields["into"]))
            what = self.policy.get(stage, "give")
            if what == "give":
                self._deliver(into)
            elif what == "refuse":
                into.with_suffix(".failed").write_text("the digest did not match")
            else:
                self.held.append(into)

    @staticmethod
    def _deliver(into: Path) -> None:
        part = into.with_suffix(".part")
        shutil.copy(into.parent.parent.parent / "adapter.safetensors", part)
        os.replace(part, into)

    def release(self) -> None:
        for into in self.held:
            self._deliver(into)
        self.held.clear()

    def _feed(self) -> None:
        """The first stage's supervisor: one request at a time where it looks."""
        waiting = self.inbox[0] / "next.json"
        while not self.stopping:
            with self.lock:
                req = self.queue.pop(0) if self.queue and not waiting.exists() else None
            if req is not None:
                part = waiting.with_suffix(".part")
                part.write_text(json.dumps(req))
                os.replace(part, waiting)
            time.sleep(0.005)

    def ask(self, rid: str, adapter: str = "", content: str = "hi", **over: Any) -> None:
        with self.lock:
            self.queue.append({
                "id": rid, "messages": [{"role": "user", "content": content}],
                "max_tokens": 6, "temperature": 0.0,
                **({"adapter": {"id": adapter, "alpha": 8}} if adapter else {}),
                **over,
            })

    def answer(self, rid: str, within: float = WAIT_S) -> dict[str, Any] | None:
        deadline = time.monotonic() + within
        while time.monotonic() < deadline:
            with self.lock:
                for e in self.events:
                    if e.get("event") == "answered" and e.get("request") == rid:
                        return e
            if self.errors:
                return None
            time.sleep(0.01)
        return None

    def said(self, rid: str) -> str:
        with self.lock:
            return "".join(str(e.get("text", "")) for e in self.events
                           if e.get("event") == "token" and e.get("request") == rid)

    def wanted(self, stage: int) -> bool:
        with self.lock:
            return any(e.get("event") == "adapter_want" and e.get("stage") == stage
                       for e in self.events)

    def close(self) -> None:
        self.stopping = True
        self.ask("stop")                       # the first stage's next emit ends it
        self._feed_once()
        self.threads[0].join(WAIT_S)
        for ch in self.links:
            ch.close()
        self.threads[1].join(WAIT_S)

    def _feed_once(self) -> None:
        waiting = self.inbox[0] / "next.json"
        with self.lock:
            req = self.queue.pop(0) if self.queue else None
        if req is not None and not waiting.exists():
            waiting.write_text(json.dumps(req))


@pytest.fixture
def pool(tmp_path, monkeypatch):
    made: list[Pool] = []

    def make(adapters: dict[int, str]) -> Pool:
        p = Pool(tmp_path, monkeypatch, adapters)
        made.append(p)
        return p

    yield make
    for p in made:
        p.close()


def test_two_stages_answer_a_request(pool):
    p = pool({})
    p.ask("r1")
    got = p.answer("r1")
    assert got is not None, p.errors
    assert got.get("finish") in ("stop", "length") and not got.get("error"), got
    # Each piece is numbered from 0, so a batch sent again is told from new text.
    with p.lock:
        ns = [e["n"] for e in p.events if e.get("event") == "token" and e.get("request") == "r1"]
    assert ns == list(range(len(ns))), ns


def test_a_completion_and_a_template_without_tools_are_each_answered_as_asked(pool):
    """`/v1/completions` sends a prompt, not messages; and tools offered to a
    model whose template never mentions them are refused, not dropped."""
    p = pool({})
    p.ask("r1", prompt="Once upon a time")
    p.ask("r2", tools=[{"type": "function", "function": {"name": "f", "parameters": {}}}])
    got = p.answer("r1")
    assert got is not None and not got.get("error"), (got, p.errors)
    refused = p.answer("r2")
    assert refused is not None and refused.get("status") == 400, (refused, p.errors)
    assert "takes no tools" in refused["error"]


def test_a_later_stage_that_cannot_load_an_adapter_refuses_that_request_only(pool):
    """The second stage's fetch failed. `AttachError` was uncaught there, so the
    stage's trainer ended, the first stage waited on it for good, and the
    model was gone for everybody over one conversation's adapter (I5)."""
    p = pool({1: "refuse"})
    p.ask("r1", adapter="ad1")
    got = p.answer("r1")
    assert got is not None, p.errors
    assert got.get("status") == 502 and "ad1" in str(got.get("error")), got
    p.ask("r2")
    after = p.answer("r2")
    assert after is not None and not after.get("error"), (after, p.errors)
    assert not p.errors


def test_an_adapter_being_fetched_holds_up_no_other_conversation(pool):
    """The first stage waited up to two minutes for an adapter with every other
    conversation stopped behind it, and a later stage only started its own
    fetch after that (I5). Now every stage fetches at once, and the request
    waits on its own."""
    p = pool({0: "hold", 1: "hold"})
    p.ask("r1", adapter="ad1")
    deadline = time.monotonic() + WAIT_S
    while not (p.wanted(0) and p.wanted(1)) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert p.wanted(1), "the second stage only asks once the first has it"
    p.ask("r2")
    other = p.answer("r2")
    assert other is not None and not other.get("error"), (other, p.errors)
    assert p.answer("r1", within=0.2) is None, "answered without its adapter"
    p.release()
    got = p.answer("r1")
    assert got is not None and not got.get("error"), (got, p.errors)


def test_a_later_stage_still_fetching_refuses_the_row_and_the_retry_is_answered(
        pool, monkeypatch):
    """A later stage's fetch started with the first stage's, so it waits only
    for the difference. Past that the row is refused rather than every
    conversation held behind it; its fetch carries on, so asking again works."""
    monkeypatch.setattr(trainer, "ADAPTER_LATE_WAIT_S", 0.3)
    p = pool({1: "hold"})
    p.ask("r1", adapter="ad1")
    got = p.answer("r1")
    assert got is not None, p.errors
    assert got.get("status") == 502 and "ask again" in str(got.get("error")), got
    p.release()
    p.ask("r2", adapter="ad1")
    again = p.answer("r2")
    assert again is not None and not again.get("error"), (again, p.errors)
    assert not p.errors


def test_a_prompt_longer_than_a_chunk_is_answered_as_it_is_whole(pool, monkeypatch):
    """A prompt's prefill was one frame, so the longest prompt a pipeline could
    take was what one frame holds (16,384 tokens at hidden 8192), whatever
    context the placement was sized for (I8b). Now it goes down in chunks, and
    the answer is the one the whole prompt gets."""
    p = pool({})
    prompt = "the quick brown fox jumps over"
    p.ask("whole", content=prompt)
    whole = p.answer("whole")
    assert whole is not None and not whole.get("error"), (whole, p.errors)
    monkeypatch.setattr(trainer, "PREFILL_CHUNK", 4)
    p.ask("chunked", content=prompt)
    chunked = p.answer("chunked")
    assert chunked is not None and not chunked.get("error"), (chunked, p.errors)
    assert chunked["prompt_tokens"] == whole["prompt_tokens"] > 4 * 3
    assert p.said("chunked") == p.said("whole") != ""
    assert not p.errors


def test_a_long_prefill_reports_before_the_stall_clock_runs_out(monkeypatch):
    """A 29,951-token prompt took node-b's GTX 1650 Ti over 108 s: 15 chunks,
    and a report only every 16 passes, so none came, and the coordinator moved
    the job to node-a mid-answer at its 120 s stall clock (2026-11-09)."""
    events: list[dict[str, Any]] = []
    monkeypatch.setattr(trainer, "emit", lambda **f: events.append(f))
    now = [0.0]
    report = trainer.PassReporter(SimpleNamespace(job_id="j", stage_idx=0), torch.device("cpu"),
                                  None, None, clock=lambda: now[0])
    heard = [0.0]
    for _ in range(15):
        now[0] += 7.2
        report()
        if events and events[-1]["event"] == "step" and events[-1]["step"] == len(heard) - 1:
            heard.append(now[0])
    steps = [e["step"] for e in events if e["event"] == "step"]
    assert steps == list(range(len(steps))) and steps, steps
    gaps = [b - a for a, b in zip(heard, heard[1:], strict=False)]
    assert max(gaps) < trainer.REPORT_AT_LEAST_S + 7.2 + 1e-9, gaps
    # A fast decode still reports every `GENERATE_REPORT_EVERY` passes, no more.
    events.clear()
    for _ in range(2 * trainer.GENERATE_REPORT_EVERY):
        now[0] += 0.01
        report()
    assert len([e for e in events if e["event"] == "step"]) == 2
    assert report.passes == 15 + 2 * trainer.GENERATE_REPORT_EVERY
