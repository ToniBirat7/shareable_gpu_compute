#!/usr/bin/env python3
"""An unmodified OpenAI client against a model this pool serves, on this machine's GPU.

    uv run --with openai scripts/ops/serve_check.py [--model Qwen2.5-0.5B-Instruct]

One coordinator from this checkout and one agent (`DSCP_WORKER`, running this
checkout's trainer through `DSCP_REPO`), a served job, then the `openai`
package as anybody would use it: a tool loop (the call, the tool's answer
sent back, the final words), the same call streamed, a plain stream, and a
`/v1/completions`. What each returned, and its tokens a second, goes to
`<run>/serve-check.json`; any check that fails ends it non-zero.

The model is a folder under `$DSCP_DATA/dscp/models` whose chat template
takes tools. Nothing is left running: the job is cancelled and both
processes are stopped by their own pids, whatever happened.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("DSCP_DATA", "/run/media/tonibirat/New Volume"))
WORKER_BIN = Path(os.environ.get(
    "DSCP_WORKER", DATA / "dscp" / "target" / "release" / "dscp-worker"))
PORT = 47790
# The operator token of a pool that exists for this run only.
TOKEN = "serve-check-" + "0" * 20
WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "The current weather in a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                   "required": ["city"]}}}


def api(path: str, body: dict[str, Any] | None = None, method: str | None = None) -> Any:
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}{path}",
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {TOKEN}"},
        method=method or ("POST" if body is not None else "GET"))
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


def until(what: str, check: Any, within: float) -> Any:
    deadline = time.monotonic() + within
    while time.monotonic() < deadline:
        try:
            got = check()
            if got:
                return got
        except Exception:  # noqa: BLE001 - not up yet
            pass
        time.sleep(1)
    raise TimeoutError(f"{what} within {within:.0f} s")


def home(run: Path) -> Path:
    h = run / "home"
    for d in ("adapters", "data", "logs", "tmp"):
        (h / d).mkdir(parents=True, exist_ok=True)
    for d in ("bin", "models", "runtime", "datasets"):
        if (DATA / "dscp" / d).exists() and not (h / d).exists():
            (h / d).symlink_to(DATA / "dscp" / d)
    return h


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen2.5-0.5B-Instruct")
    ap.add_argument("--seq-len", type=int, default=2048)
    args = ap.parse_args()
    from openai import OpenAI

    cfg = DATA / "dscp" / "models" / args.model / "config.json"
    run = DATA / "dscp" / "tmp" / f"serve-check-{int(time.time())}"
    run.mkdir(parents=True)
    env = {**os.environ, "DSCP_ENROLMENT_SECRET": TOKEN, "DSCP_LOAD_MODEL": "0"}
    procs: list[subprocess.Popen[bytes]] = []
    results: dict[str, Any] = {"model": args.model, "worker": str(WORKER_BIN)}
    failed: list[str] = []
    job_id = ""

    def check(name: str, ok: bool, said: Any) -> None:
        results[name] = {"ok": ok, "said": said}
        print(f"  {'PASS' if ok else 'FAIL'} {name}: {json.dumps(said)[:300]}", flush=True)
        if not ok:
            failed.append(name)

    try:
        procs.append(subprocess.Popen(
            [sys.executable, str(REPO / "scripts/ops/orchestrator.py"), "--host", "127.0.0.1",
             "--port", str(PORT), "--db", str(run / "orchestrator.db")],
            env=env, stdout=open(run / "orchestrator.log", "w"),  # noqa: SIM115
            stderr=subprocess.STDOUT, cwd=REPO))
        until("the coordinator answering", lambda: api("/api/v1/workers") is not None, 60)
        procs.append(subprocess.Popen(
            [str(WORKER_BIN), "agent"],
            env={**env, "DSCP_HOME": str(home(run)), "DSCP_NODE_ID": "node-a", "DSCP_TIER": "1",
                 "DSCP_REPO": str(REPO), "DSCP_GUARD": "0",
                 "DSCP_ORCHESTRATOR": f"http://127.0.0.1:{PORT}"},
            stdout=open(run / "worker.log", "w"),  # noqa: SIM115
            stderr=subprocess.STDOUT, cwd=REPO))
        until("the agent registering",
              lambda: any(w.get("node_id") == "node-a"
                          for w in api("/api/v1/workers").get("workers", [])), 120)
        job = api("/api/v1/jobs", {
            "model_name": args.model, "config": json.loads(cfg.read_text()),
            "mode": "generate", "serve": True, "dtype": "bfloat16",
            "seq_len": args.seq_len, "batch": 2})
        job_id = job["job_id"]
        print(f"serving {args.model} as job {job_id}", flush=True)
        until("the model loading", lambda: any(
            m["id"] == args.model and m["status"] == "ready"
            for m in api("/v1/models")["data"]), 900)

        client = OpenAI(base_url=f"http://127.0.0.1:{PORT}/v1", api_key=TOKEN, timeout=300)
        ask = [{"role": "system", "content": "Use the tools you are given when they help."},
               {"role": "user", "content": "What is the weather in Kathmandu right now?"}]

        t = time.monotonic()
        first = client.chat.completions.create(
            model=args.model, messages=ask, tools=[WEATHER], temperature=0, max_tokens=128)
        took = time.monotonic() - t
        msg = first.choices[0].message
        calls = msg.tool_calls or []
        called = calls[0].function if calls else None
        check("a tool is called", first.choices[0].finish_reason == "tool_calls"
              and called is not None and called.name == "get_weather"
              and "kathmandu" in json.loads(called.arguments).get("city", "").lower(),
              {"finish": first.choices[0].finish_reason, "content": msg.content,
               "calls": [c.model_dump() for c in calls], "s": round(took, 2),
               "usage": first.usage.model_dump() if first.usage else None})

        if calls:
            back = [*ask, msg.model_dump(exclude_none=True),
                    {"role": "tool", "tool_call_id": calls[0].id,
                     "content": json.dumps({"city": "Kathmandu", "temp_c": 18, "sky": "clear"})}]
            second = client.chat.completions.create(
                model=args.model, messages=back, tools=[WEATHER], temperature=0, max_tokens=96)
            words = second.choices[0].message.content or ""
            check("the tool's answer is used", second.choices[0].finish_reason == "stop"
                  and "18" in words, {"content": words})

        t = time.monotonic()
        pieces, deltas, finish = [], [], None
        for ch in client.chat.completions.create(
                model=args.model, messages=ask, tools=[WEATHER], temperature=0,
                max_tokens=128, stream=True):
            if not ch.choices:
                continue
            d = ch.choices[0].delta
            pieces.append(d.content or "")
            deltas.extend(d.tool_calls or [])
            finish = ch.choices[0].finish_reason or finish
        check("a streamed call arrives whole", finish == "tool_calls" and len(deltas) == 1
              and deltas[0].function.name == "get_weather",
              {"finish": finish, "text": "".join(pieces),
               "calls": [x.model_dump() for x in deltas], "s": round(time.monotonic() - t, 2)})

        t, n = time.monotonic(), 0
        text = []
        for ch in client.chat.completions.create(
                model=args.model, temperature=0, max_tokens=64, stream=True,
                messages=[{"role": "user", "content": "Name three rivers of Nepal."}]):
            if ch.choices and ch.choices[0].delta.content:
                text.append(ch.choices[0].delta.content)
                n += 1
        took = time.monotonic() - t
        check("a plain stream answers", bool("".join(text).strip()),
              {"text": "".join(text), "pieces": n, "pieces_per_s": round(n / took, 1)})

        done = client.completions.create(
            model=args.model, prompt="The capital of Nepal is", max_tokens=8, temperature=0)
        check("a completion continues the prompt",
              done.object == "text_completion" and "Kathmandu" in done.choices[0].text,
              {"text": done.choices[0].text, "finish": done.choices[0].finish_reason})
    except Exception as exc:  # noqa: BLE001 - said, and the run still cleans up
        check("the run", False, f"{type(exc).__name__}: {exc}")
    finally:
        if job_id:
            try:
                api(f"/api/v1/jobs/{job_id}", method="DELETE")
            except Exception as exc:  # noqa: BLE001
                print(f"  job {job_id} not cancelled: {exc}", flush=True)
        for p in reversed(procs):
            p.send_signal(signal.SIGTERM)
            try:
                p.wait(60)
            except subprocess.TimeoutExpired:
                p.kill()
        (run / "serve-check.json").write_text(json.dumps(results, indent=2))
        print(f"{len(results) - 2 - len(failed)} passed, {len(failed)} failed; {run}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
