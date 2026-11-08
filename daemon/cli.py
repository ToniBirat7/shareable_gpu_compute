"""DSCP client CLI — interact with a running daemon node."""

from __future__ import annotations

import argparse
import json
import os
import sys
import unicodedata
from typing import Any

import httpx

_DEFAULT_URL = "http://localhost:8000"
_TIMEOUT = 10.0
_INFER_TIMEOUT = 300.0


def _base(args: argparse.Namespace) -> str:
    return str(args.url).rstrip("/")


def _owner() -> dict[str, str]:
    """The operator token, which a node with one asks of whatever changes it."""
    token = os.environ.get("DSCP_OPERATOR_TOKEN", "")
    return {"authorization": f"Bearer {token}"} if token else {}


def _die(msg: str) -> None:
    print(f"error: {msg}", file=sys.stderr)
    sys.exit(1)


# ── subcommand handlers ──────────────────────────────────────────────────────


def _version(args: argparse.Namespace) -> None:
    try:
        data = httpx.get(f"{_base(args)}/version", timeout=_TIMEOUT).raise_for_status().json()
    except Exception as exc:
        _die(str(exc))
    uptime = data.get("uptime_seconds")
    print(f"version       : {data['version']}")
    print(f"node_id       : {data.get('node_id', '?')}")
    print(f"python        : {data.get('python', '?')}")
    print(f"platform      : {data.get('platform', '?')} / {data.get('arch', '?')}")
    print(f"git_commit    : {data.get('git_commit', '?')}")
    print(f"api_endpoints : {data.get('api_endpoints', '?')}")
    print(f"uptime        : {f'{uptime:.1f}s' if uptime is not None else '—'}")


def _status(args: argparse.Namespace) -> None:
    try:
        data: dict[str, Any] = (
            httpx.get(f"{_base(args)}/health", timeout=_TIMEOUT).raise_for_status().json()
        )
    except Exception as exc:
        _die(str(exc))
    hw = data.get("hardware", {})
    print(f"node_id   : {data['node_id']}")
    print(f"version   : {data['version']}")
    print(f"role      : {data['role']}")
    print(f"network   : {data['network_id']}")
    print(f"uptime    : {data['uptime_seconds']:.1f}s")
    print(
        f"readiness : {data.get('readiness', 'loaded' if data['model_loaded'] else 'not loaded')}"
    )
    print(f"peers     : {data['peer_count']}")
    print(f"tasks     : {data['active_tasks']}")
    if hw:
        print(f"gpu       : {hw.get('gpu_name', '?')} — {hw.get('vram_free_gb', '?'):.1f} GB free")


def _peers(args: argparse.Namespace) -> None:
    peer_params: dict[str, Any] = {}
    if getattr(args, "min_vram", None) is not None:
        peer_params["min_vram"] = args.min_vram
    if getattr(args, "max_latency", None) is not None:
        peer_params["max_latency"] = args.max_latency
    if getattr(args, "max_failures", None) is not None:
        peer_params["max_failures"] = args.max_failures
    if getattr(args, "min_reliability", None) is not None:
        peer_params["min_reliability"] = args.min_reliability
    if getattr(args, "sort", None) is not None:
        peer_params["sort"] = args.sort
    try:
        data = httpx.get(f"{_base(args)}/peers", params=peer_params or None, timeout=_TIMEOUT).raise_for_status().json()
    except Exception as exc:
        _die(str(exc))
    print(f"peers: {data['count']}")
    for p in data["peers"]:
        addr = p.get("api_url") or p.get("multiaddr") or "?"
        vram = p.get("vram_free_gb")
        vram_str = f"{vram:.1f} GB free" if vram is not None else ""
        print(f"  {p.get('node_id', '?'):<40} {addr}  {vram_str}")


def _metrics(args: argparse.Namespace) -> None:
    try:
        data = httpx.get(f"{_base(args)}/metrics", timeout=_TIMEOUT).raise_for_status().json()
    except Exception as exc:
        _die(str(exc))
    print(f"gpu_util  : {data['gpu_utilization_pct']:.1f}%")
    print(f"vram_used : {data['vram_used_gb']:.2f} GB")
    print(f"vram_free : {data['vram_free_gb']:.2f} GB")
    print(f"tasks     : {data['active_tasks']}")
    print(f"credits   : {data['total_credits']:.6f}")


def _models(args: argparse.Namespace) -> None:
    try:
        data = httpx.get(f"{_base(args)}/models", timeout=_TIMEOUT).raise_for_status().json()
    except Exception as exc:
        _die(str(exc))
    print(f"configured : {data['configured']} ({'loaded' if data['loaded'] else 'not loaded'})")
    print(f"quantization: {data['quantization']}")
    print()
    for m in data["models"]:
        marker = "▶" if m.get("loaded") else " "
        print(
            f"  {marker} {m['name']:<45} {m['min_vram_gb']:.1f} GB min  {m['total_layers']} layers"
        )


def _node_stop(args: argparse.Namespace) -> None:
    try:
        resp = httpx.post(f"{_base(args)}/node/stop", headers=_owner(), timeout=_TIMEOUT).raise_for_status().json()
    except Exception as exc:
        _die(str(exc))
    print(f"status: {resp['status']}")


def _config(args: argparse.Namespace) -> None:
    try:
        data = httpx.get(f"{_base(args)}/config", timeout=_TIMEOUT).raise_for_status().json()
    except Exception as exc:
        _die(str(exc))
    for key, val in data.items():
        print(f"{key:<30} {val}")


# ───────────────────────── the training surface ─────────────────────────
#
# This file was 1419 lines and made **zero** `/api/v1` calls: there was no
# command-line path to the training system at all, only to the superseded
# inference one. These are the three questions an operator actually has.


def _api(args: argparse.Namespace) -> str:
    return f"{_base(args)}/api/v1"


def _get(url: str) -> Any:
    try:
        return httpx.get(url, timeout=_TIMEOUT).raise_for_status().json()
    except Exception as exc:
        _die(str(exc))


def _jobs(args: argparse.Namespace) -> None:
    data = _get(f"{_api(args)}/jobs")
    jobs = data.get("jobs") or []
    if not jobs:
        print("no jobs")
        return
    print(f"{'job':<14}{'state':<11}{'model':<24}{'steps':>7}  reason")
    for j in jobs:
        stages = j.get("progress", {}).get("stages") or []
        step = max((s.get("step", -1) for s in stages), default=-1)
        print(
            f"{j['job_id']:<14}{j['state']:<11}{j['model_name'][:23]:<24}"
            f"{max(step, 0):>7}  {j.get('reason', '')[:40]}"
        )


def _job(args: argparse.Namespace) -> None:
    j = _get(f"{_api(args)}/jobs/{args.job_id}")
    print(f"job       : {j['job_id']}  ({j['state']})")
    print(f"model     : {j['model_name']}  {j['layers']} layers")
    print(f"reason    : {j.get('reason', '')}")
    print(f"data      : {(j.get('dataset') or {}).get('source', 'smoke-corpus')}"
          f"   privacy {j.get('dataset_privacy')}  tier1_only {j.get('tier1_only')}")
    print(f"memory    : recompute {j.get('recompute')}  loss_chunk {j.get('loss_chunk')}")
    if j.get("restarts"):
        print(f"restarts  : {j['restarts']}  (resume step {j.get('resume_step')})")
    for w in j.get("warnings") or []:
        print(f"  warning : {w}")
    stages = j.get("progress", {}).get("stages") or []
    if stages:
        print(f"\nstages ({len(stages)}):")
        for st in stages:
            print(f"  {st['node_id']:<20} g{st['group']} s{st['stage']}  "
                  f"{st['state']:<10} step {st.get('step', -1):>5}  "
                  f"{st.get('vram_mb', 0):.0f} MB")
    # Both curves, because the only reason to have both is to compare them: a
    # training loss falling while the held-out one flattens is memorisation.
    losses = j.get("progress", {}).get("losses") or {}
    evals = j.get("progress", {}).get("eval_losses") or {}
    for gid in sorted(losses):
        pts = losses[gid].get("points") or []
        ev = {p["step"]: p["loss"] for p in (evals.get(gid) or {}).get("points", [])}
        if not pts:
            continue
        print(f"\nloss, group {gid}:")
        for pt in pts[-8:]:
            held = f"   held-out {ev[pt['step']]:.4f}" if pt["step"] in ev else ""
            print(f"  step {pt['step']:>5}  {pt['loss']:.6f}{held}")


def _workers(args: argparse.Namespace) -> None:
    data = _get(f"{_api(args)}/workers")
    rows = data.get("workers") or []
    if not rows:
        print("no workers registered")
        return
    print(f"{'node':<22}{'tier':>5}{'health':>11}{'vram free':>11}  gpu")
    for w in rows:
        print(f"{w['node_id']:<22}{w['tier']:>5}{w['health']:>11}"
              f"{w['vram_free_gb']:>9.1f} GB  {w.get('gpu_name', '')}")


def _pool_credits(args: argparse.Namespace) -> None:
    """The training ledger. D14 meters FLOPs of finished work, not attachment time."""
    data = _get(f"{_api(args)}/credits")
    print(f"unit      : {data.get('unit', 'flops')}   surface: {data.get('surface')}")
    print(f"nodes     : {data['nodes']}")
    print(f"net       : {data['net']:.9f}")
    if data.get("unbilled"):
        print(f"unbilled  : {data['unbilled']:.9f}   (jobs with no submitter bill no one)")
    rows = data.get("balances") or []
    if rows:
        print(f"\n{'node':<22}{'balance':>14}{'verified':>14}")
        for r in rows:
            print(f"{str(r['node_id']):<22}{r['balance']:>14.6f}"
                  f"{r.get('verified_credits', 0):>14.6f}")


def _credits(args: argparse.Namespace) -> None:
    try:
        data = httpx.get(f"{_base(args)}/credits", timeout=_TIMEOUT).raise_for_status().json()
    except Exception as exc:
        _die(str(exc))
    print(f"node_id   : {data['node_id']}")
    print(f"total     : {data['total_credits']:.6f} DSCP  (GPU-seconds)")
    print(f"rate      : {data['price_per_gpu_second']:.4f} DSCP/GPU-sec")
    # There are two credit systems in this process, in different units. Saying
    # which one this is costs a line and stops a number being read as the other.
    print("surface   : inference, superseded. D14 meters training in FLOPs of")
    print("            finished work - see `dscp pool-credits`.")
    callers = data.get("by_caller") or []
    if callers:
        print(f"\nby caller ({len(callers)}):")
        for row in callers:
            print(f"  {row.get('caller_node_id', 'anonymous'):<40} {row['total_credits']:.6f}")
    stmt = data.get("statement") or []
    if stmt:
        print(f"\nlast {min(len(stmt), 5)} tasks:")
        for row in stmt[-5:]:
            print(
                f"  {row.get('task_id', '?')[:8]}  {row.get('task_type', '?'):<12}"
                f"  {row.get('gpu_seconds', 0):.2f}s  {row.get('credits_earned', 0):.6f}"
            )


def _peer(args: argparse.Namespace) -> None:
    try:
        data = (
            httpx.get(f"{_base(args)}/peers/{args.node_id}", timeout=_TIMEOUT)
            .raise_for_status()
            .json()
        )
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 404:
            _die(f"peer not found: {args.node_id!r}")
        _die(str(exc))
    except Exception as exc:
        _die(str(exc))
    for key, val in data.items():
        print(f"{key:<30} {val}")


def _peer_evict(args: argparse.Namespace) -> None:
    try:
        data = (
            httpx.delete(f"{_base(args)}/peers/{args.node_id}", headers=_owner(), timeout=_TIMEOUT)
            .raise_for_status()
            .json()
        )
    except Exception as exc:
        _die(str(exc))
    evicted = data.get("evicted", False)
    print(f"{'evicted' if evicted else 'not found (no history)'}: {data.get('node_id')}")


def _shard_stats(args: argparse.Namespace) -> None:
    if getattr(args, "summary", False):
        ss_sum_params: dict[str, Any] = {}
        if getattr(args, "model", None) is not None:
            ss_sum_params["model"] = args.model
        if getattr(args, "caller", None) is not None:
            ss_sum_params["caller"] = args.caller
        if getattr(args, "since", None) is not None:
            ss_sum_params["since"] = args.since
        try:
            data = httpx.get(f"{_base(args)}/shard/stats/summary", params=ss_sum_params or None, timeout=_TIMEOUT).raise_for_status().json()
        except Exception as exc:
            _die(str(exc))
        print(f"count         : {data['count']}")
        print(f"avg latency   : {_fmt_latency(data.get('avg_latency_ms'))}")
        print(f"p50 latency   : {_fmt_latency(data.get('p50_latency_ms'))}")
        print(f"p95 latency   : {_fmt_latency(data.get('p95_latency_ms'))}")
        print(f"p99 latency   : {_fmt_latency(data.get('p99_latency_ms'))}")
        print(f"min latency   : {_fmt_latency(data.get('min_latency_ms'))}")
        print(f"max latency   : {_fmt_latency(data.get('max_latency_ms'))}")
        print(f"total latency : {_fmt_latency(data.get('total_latency_ms'))}")
        print(f"top caller    : {data.get('top_caller') or '—'}")
        print(f"total served  : {data.get('total_shards_served', 0)}")
        return
    if getattr(args, "by_caller", False):
        bc_params: dict[str, Any] = {}
        if getattr(args, "min_count", None) is not None:
            bc_params["min_count"] = args.min_count
        if getattr(args, "sort", None) is not None:
            bc_params["sort"] = args.sort
        if getattr(args, "since", None) is not None:
            bc_params["since"] = args.since
        if getattr(args, "model", None) is not None:
            bc_params["model"] = args.model
        if getattr(args, "caller", None) is not None:
            bc_params["caller"] = args.caller
        try:
            data = httpx.get(f"{_base(args)}/shard/stats/by-caller", params=bc_params, timeout=_TIMEOUT).raise_for_status().json()
        except Exception as exc:
            _die(str(exc))
        rows = data.get("rows", [])
        print(f"shard stats by caller: {data['callers']} caller(s)")
        for r in rows:
            avg = f"{r['avg_latency_ms']:.1f} ms" if r["avg_latency_ms"] is not None else "—"
            p50 = f"{r['p50_latency_ms']:.1f} ms" if r.get("p50_latency_ms") is not None else "—"
            p95 = f"{r['p95_latency_ms']:.1f} ms" if r.get("p95_latency_ms") is not None else "—"
            p99 = f"{r['p99_latency_ms']:.1f} ms" if r.get("p99_latency_ms") is not None else "—"
            mn = f"{r['min_latency_ms']:.1f} ms" if r.get("min_latency_ms") is not None else "—"
            mx = f"{r['max_latency_ms']:.1f} ms" if r.get("max_latency_ms") is not None else "—"
            print(f"  {r['caller_node_id']:<40} {r['count']:>4} shard(s)  avg={avg}  p50={p50}  p95={p95}  p99={p99}  min={mn}  max={mx}")
        return
    if getattr(args, "by_model", False):
        bm_ss_params: dict[str, Any] = {}
        if getattr(args, "min_count", None) is not None:
            bm_ss_params["min_count"] = args.min_count
        if getattr(args, "sort", None) is not None:
            bm_ss_params["sort"] = args.sort
        if getattr(args, "since", None) is not None:
            bm_ss_params["since"] = args.since
        if getattr(args, "model", None) is not None:
            bm_ss_params["model"] = args.model
        if getattr(args, "caller", None) is not None:
            bm_ss_params["caller"] = args.caller
        try:
            data = httpx.get(f"{_base(args)}/shard/stats/by-model", params=bm_ss_params, timeout=_TIMEOUT).raise_for_status().json()
        except Exception as exc:
            _die(str(exc))
        rows = data.get("rows", [])
        print(f"shard stats by model: {data['models']} model(s)")
        for r in rows:
            avg = f"{r['avg_latency_ms']:.1f} ms" if r["avg_latency_ms"] is not None else "—"
            p50 = f"{r['p50_latency_ms']:.1f} ms" if r.get("p50_latency_ms") is not None else "—"
            p95 = f"{r['p95_latency_ms']:.1f} ms" if r.get("p95_latency_ms") is not None else "—"
            p99 = f"{r['p99_latency_ms']:.1f} ms" if r.get("p99_latency_ms") is not None else "—"
            mn = f"{r['min_latency_ms']:.1f} ms" if r.get("min_latency_ms") is not None else "—"
            mx = f"{r['max_latency_ms']:.1f} ms" if r.get("max_latency_ms") is not None else "—"
            print(f"  {r['model']:<50} {r['count']:>4} shard(s)  avg={avg}  p50={p50}  p95={p95}  p99={p99}  min={mn}  max={mx}")
        return
    if getattr(args, "by_hour", False):
        bh_params: dict[str, Any] = {}
        if getattr(args, "hours", None) is not None:
            bh_params["hours"] = args.hours
        if getattr(args, "caller", None) is not None:
            bh_params["caller"] = args.caller
        if getattr(args, "model", None) is not None:
            bh_params["model"] = args.model
        if getattr(args, "since", None) is not None:
            bh_params["since"] = args.since
        try:
            data = httpx.get(f"{_base(args)}/shard/stats/by-hour", params=bh_params, timeout=_TIMEOUT).raise_for_status().json()
        except Exception as exc:
            _die(str(exc))
        import datetime as _dt
        hours_list = data.get("hours", [])
        print(f"shard stats by hour: {data['buckets']} bucket(s)")
        for h in hours_list:
            ts = h["hour_ts"]
            label = _dt.datetime.utcfromtimestamp(ts).strftime("%Y-%m-%d %H:00Z")
            avg = f"{h['avg_latency_ms']:.1f} ms" if h["avg_latency_ms"] is not None else "—"
            p50 = f"{h['p50_latency_ms']:.1f} ms" if h.get("p50_latency_ms") is not None else "—"
            p95 = f"{h['p95_latency_ms']:.1f} ms" if h.get("p95_latency_ms") is not None else "—"
            p99 = f"{h['p99_latency_ms']:.1f} ms" if h.get("p99_latency_ms") is not None else "—"
            mn = f"{h['min_latency_ms']:.1f} ms" if h.get("min_latency_ms") is not None else "—"
            mx = f"{h['max_latency_ms']:.1f} ms" if h.get("max_latency_ms") is not None else "—"
            print(f"  {label}  {h['count']:>4} shard(s)  avg={avg}  p50={p50}  p95={p95}  p99={p99}  min={mn}  max={mx}")
        return
    if getattr(args, "by_layer", False):
        bl_params: dict[str, Any] = {}
        if getattr(args, "model", None) is not None:
            bl_params["model"] = args.model
        if getattr(args, "caller", None) is not None:
            bl_params["caller"] = args.caller
        if getattr(args, "since", None) is not None:
            bl_params["since"] = args.since
        try:
            data = httpx.get(f"{_base(args)}/shard/stats/by-layer", params=bl_params or None, timeout=_TIMEOUT).raise_for_status().json()
        except Exception as exc:
            _die(str(exc))
        rows = data.get("rows", [])
        print(f"shard stats by layer: {data['ranges']} range(s)")
        for r in rows:
            ls = r.get("layer_start")
            le = r.get("layer_end")
            avg = f"{r['avg_latency_ms']:.1f} ms" if r["avg_latency_ms"] is not None else "—"
            p50 = f"{r['p50_latency_ms']:.1f} ms" if r.get("p50_latency_ms") is not None else "—"
            p95 = f"{r['p95_latency_ms']:.1f} ms" if r.get("p95_latency_ms") is not None else "—"
            p99 = f"{r['p99_latency_ms']:.1f} ms" if r.get("p99_latency_ms") is not None else "—"
            mn = f"{r['min_latency_ms']:.1f} ms" if r.get("min_latency_ms") is not None else "—"
            mx = f"{r['max_latency_ms']:.1f} ms" if r.get("max_latency_ms") is not None else "—"
            print(f"  layers {ls}-{le}:  {r['count']:>4} shard(s)  avg={avg}  p50={p50}  p95={p95}  p99={p99}  min={mn}  max={mx}")
        return
    try:
        ss_main_params: dict[str, Any] = {}
        if getattr(args, "model", None) is not None:
            ss_main_params["model"] = args.model
        if getattr(args, "caller", None) is not None:
            ss_main_params["caller"] = args.caller
        if getattr(args, "since", None) is not None:
            ss_main_params["since"] = args.since
        data = httpx.get(f"{_base(args)}/shard/stats", params=ss_main_params or None, timeout=_TIMEOUT).raise_for_status().json()
    except Exception as exc:
        _die(str(exc))
    avg = data.get("avg_latency_ms")
    recent_avg = data.get("recent_avg_latency_ms")
    p50 = data.get("recent_p50_latency_ms")
    p95 = data.get("recent_p95_latency_ms")
    p99 = data.get("recent_p99_latency_ms")
    window = data.get("recent_window", 0)
    rec_min = data.get("recent_min_latency_ms")
    rec_max = data.get("recent_max_latency_ms")
    print(f"shards served : {data.get('total_shards_served', 0)}")
    print(f"caller count  : {data.get('caller_count', 0)}")
    print(f"avg latency   : {_fmt_latency(avg)}")
    print(f"recent avg    : {_fmt_latency(recent_avg)} (last {window} shards)")
    print(f"recent min    : {_fmt_latency(rec_min)}")
    print(f"recent p50    : {_fmt_latency(p50)}")
    print(f"recent max    : {_fmt_latency(rec_max)}")
    print(f"recent p95    : {_fmt_latency(p95)}")
    print(f"recent p99    : {_fmt_latency(p99)}")
    print(f"total latency : {data.get('total_latency_ms', 0):.1f} ms")


def _rate_limit(args: argparse.Namespace) -> None:
    params: dict[str, str] = {}
    if args.caller:
        params["caller"] = args.caller
    try:
        data = (
            httpx.get(f"{_base(args)}/rate-limit/status", params=params, timeout=_TIMEOUT)
            .raise_for_status()
            .json()
        )
    except Exception as exc:
        _die(str(exc))
    if not data.get("enabled"):
        print("rate limiting: disabled")
        return
    if "caller" in data:
        # single caller response
        lim = data["limit"]
        unlimited_str = " (unlimited)" if data.get("unlimited") else ""
        print(
            f"caller     : {data['caller']}\n"
            f"limit      : {lim}{unlimited_str}\n"
            f"used       : {data['used']}\n"
            f"remaining  : {data['remaining'] if data['remaining'] is not None else 'unlimited'}\n"
            f"window     : {data.get('window_seconds', 60):.0f}s"
        )
    else:
        callers = data.get("callers", [])
        print(f"rate limiting: {data['limit']} req/{data.get('window_seconds', 60):.0f}s")
        print(f"active callers: {len(callers)}")
        for c in callers:
            print(f"  {c['caller']:<45}  used={c['used']}  remaining={c['remaining']}")


def _history(args: argparse.Namespace) -> None:
    if getattr(args, "job_id", None):
        try:
            j = (
                httpx.get(f"{_base(args)}/inference/history/{args.job_id}", timeout=_TIMEOUT)
                .raise_for_status()
                .json()
            )
        except Exception as exc:
            _die(str(exc))
        for key, val in j.items():
            print(f"{key:<25} {val}")
        return
    if getattr(args, "by_model", False):
        by_model_params: dict[str, Any] = {}
        if getattr(args, "min_count", None) is not None:
            by_model_params["min_count"] = args.min_count
        if getattr(args, "sort", None) is not None:
            by_model_params["sort"] = args.sort
        if getattr(args, "since", None) is not None:
            by_model_params["since"] = args.since
        if getattr(args, "caller", None) is not None:
            by_model_params["caller"] = args.caller
        if getattr(args, "model", None) is not None:
            by_model_params["model"] = args.model
        try:
            data = httpx.get(f"{_base(args)}/inference/history/by-model", params=by_model_params, timeout=_TIMEOUT).raise_for_status().json()
        except Exception as exc:
            _die(str(exc))
        rows = data.get("rows", [])
        print(f"inference by model: {data['models']} model(s)")
        for r in rows:
            avg = f"{r['avg_latency_ms']:.1f} ms" if r["avg_latency_ms"] is not None else "—"
            p50 = f"{r['p50_latency_ms']:.1f} ms" if r.get("p50_latency_ms") is not None else "—"
            p95 = f"{r['p95_latency_ms']:.1f} ms" if r.get("p95_latency_ms") is not None else "—"
            p99 = f"{r['p99_latency_ms']:.1f} ms" if r.get("p99_latency_ms") is not None else "—"
            mn = f"{r['min_latency_ms']:.1f} ms" if r.get("min_latency_ms") is not None else "—"
            mx = f"{r['max_latency_ms']:.1f} ms" if r.get("max_latency_ms") is not None else "—"
            print(f"  {r['model']:<30} {r['count']:>4} job(s)  avg={avg}  p50={p50}  p95={p95}  p99={p99}  min={mn}  max={mx}")
        return
    if getattr(args, "by_caller", False):
        by_caller_params: dict[str, Any] = {}
        if getattr(args, "min_count", None) is not None:
            by_caller_params["min_count"] = args.min_count
        if getattr(args, "sort", None) is not None:
            by_caller_params["sort"] = args.sort
        if getattr(args, "since", None) is not None:
            by_caller_params["since"] = args.since
        if getattr(args, "model", None) is not None:
            by_caller_params["model"] = args.model
        if getattr(args, "caller", None) is not None:
            by_caller_params["caller"] = args.caller
        try:
            data = httpx.get(f"{_base(args)}/inference/history/by-caller", params=by_caller_params, timeout=_TIMEOUT).raise_for_status().json()
        except Exception as exc:
            _die(str(exc))
        rows = data.get("rows", [])
        print(f"inference by caller: {data['callers']} caller(s)")
        for r in rows:
            avg = f"{r['avg_latency_ms']:.1f} ms" if r["avg_latency_ms"] is not None else "—"
            p50 = f"{r['p50_latency_ms']:.1f} ms" if r.get("p50_latency_ms") is not None else "—"
            p95 = f"{r['p95_latency_ms']:.1f} ms" if r.get("p95_latency_ms") is not None else "—"
            p99 = f"{r['p99_latency_ms']:.1f} ms" if r.get("p99_latency_ms") is not None else "—"
            mn = f"{r['min_latency_ms']:.1f} ms" if r.get("min_latency_ms") is not None else "—"
            mx = f"{r['max_latency_ms']:.1f} ms" if r.get("max_latency_ms") is not None else "—"
            print(f"  {r['caller_node_id']:<40} {r['count']:>4} job(s)  avg={avg}  p50={p50}  p95={p95}  p99={p99}  min={mn}  max={mx}")
        return
    if getattr(args, "by_status", False):
        bs_hist_params: dict[str, Any] = {}
        if getattr(args, "model", None) is not None:
            bs_hist_params["model"] = args.model
        if getattr(args, "since", None) is not None:
            bs_hist_params["since"] = args.since
        if getattr(args, "caller", None) is not None:
            bs_hist_params["caller"] = args.caller
        try:
            data = httpx.get(f"{_base(args)}/inference/history/by-status", params=bs_hist_params, timeout=_TIMEOUT).raise_for_status().json()
        except Exception as exc:
            _die(str(exc))
        print(f"inference by status: {data['total']} total")
        for st in ("passed", "failed", "unchecked"):
            cnt = data.get(st, 0)
            avg = data.get(f"avg_latency_ms_{st}")
            p50 = data.get(f"p50_latency_ms_{st}")
            p95 = data.get(f"p95_latency_ms_{st}")
            p99 = data.get(f"p99_latency_ms_{st}")
            mn = data.get(f"min_latency_ms_{st}")
            mx = data.get(f"max_latency_ms_{st}")
            avg_s = f"{avg:.1f}" if avg is not None else "—"
            p50_s = f"{p50:.1f}" if p50 is not None else "—"
            p95_s = f"{p95:.1f}" if p95 is not None else "—"
            p99_s = f"{p99:.1f}" if p99 is not None else "—"
            mn_s = f"{mn:.1f}" if mn is not None else "—"
            mx_s = f"{mx:.1f}" if mx is not None else "—"
            print(f"  {st:<12} {cnt:>4}  avg={avg_s} p50={p50_s} p95={p95_s} p99={p99_s} min={mn_s} max={mx_s} ms")
        return
    if getattr(args, "by_node", False):
        by_node_params: dict[str, Any] = {}
        if getattr(args, "min_count", None) is not None:
            by_node_params["min_count"] = args.min_count
        if getattr(args, "sort", None) is not None:
            by_node_params["sort"] = args.sort
        if getattr(args, "since", None) is not None:
            by_node_params["since"] = args.since
        if getattr(args, "model", None) is not None:
            by_node_params["model"] = args.model
        if getattr(args, "caller", None) is not None:
            by_node_params["caller"] = args.caller
        try:
            data = httpx.get(f"{_base(args)}/inference/history/by-node", params=by_node_params, timeout=_TIMEOUT).raise_for_status().json()
        except Exception as exc:
            _die(str(exc))
        rows = data.get("rows", [])
        print(f"inference by node: {data['nodes']} node(s)")
        for r in rows:
            avg = f"{r['avg_latency_ms']:.1f} ms" if r["avg_latency_ms"] is not None else "—"
            p50 = f"{r['p50_latency_ms']:.1f} ms" if r.get("p50_latency_ms") is not None else "—"
            p95 = f"{r['p95_latency_ms']:.1f} ms" if r.get("p95_latency_ms") is not None else "—"
            p99 = f"{r['p99_latency_ms']:.1f} ms" if r.get("p99_latency_ms") is not None else "—"
            mn = f"{r['min_latency_ms']:.1f} ms" if r.get("min_latency_ms") is not None else "—"
            mx = f"{r['max_latency_ms']:.1f} ms" if r.get("max_latency_ms") is not None else "—"
            print(f"  {r['node_id']:<40} {r['count']:>4} job(s)  avg={avg}  p50={p50}  p95={p95}  p99={p99}  min={mn}  max={mx}")
        return
    if getattr(args, "by_hour", False):
        by_hour_params: dict[str, Any] = {}
        if getattr(args, "hours", None) is not None:
            by_hour_params["hours"] = args.hours
        if getattr(args, "caller", None) is not None:
            by_hour_params["caller"] = args.caller
        if getattr(args, "model", None) is not None:
            by_hour_params["model"] = args.model
        if getattr(args, "since", None) is not None:
            by_hour_params["since"] = args.since
        try:
            data = httpx.get(f"{_base(args)}/inference/history/by-hour", params=by_hour_params, timeout=_TIMEOUT).raise_for_status().json()
        except Exception as exc:
            _die(str(exc))
        hours = data.get("hours", [])
        print(f"inference by hour: {data['buckets']} bucket(s)")
        for h in hours:
            import datetime as _dt
            ts = h["hour_ts"]
            label = _dt.datetime.utcfromtimestamp(ts).strftime("%Y-%m-%d %H:00Z")
            avg = f"{h['avg_latency_ms']:.1f} ms" if h["avg_latency_ms"] is not None else "—"
            p50 = f"{h['p50_latency_ms']:.1f} ms" if h.get("p50_latency_ms") is not None else "—"
            p95 = f"{h['p95_latency_ms']:.1f} ms" if h.get("p95_latency_ms") is not None else "—"
            p99 = f"{h['p99_latency_ms']:.1f} ms" if h.get("p99_latency_ms") is not None else "—"
            mn = f"{h['min_latency_ms']:.1f} ms" if h.get("min_latency_ms") is not None else "—"
            mx = f"{h['max_latency_ms']:.1f} ms" if h.get("max_latency_ms") is not None else "—"
            print(f"  {label}  {h['count']:>4} job(s)  avg={avg}  p50={p50}  p95={p95}  p99={p99}  min={mn}  max={mx}")
        return
    if getattr(args, "export", False):
        try:
            exp_params: dict[str, Any] = {}
            if getattr(args, "model", None) is not None:
                exp_params["model"] = args.model
            if getattr(args, "caller", None) is not None:
                exp_params["caller"] = args.caller
            if getattr(args, "since", None) is not None:
                exp_params["since"] = args.since
            resp = httpx.get(f"{_base(args)}/inference/history/export", params=exp_params or None, timeout=_TIMEOUT)
            resp.raise_for_status()
        except Exception as exc:
            _die(str(exc))
        print(resp.text, end="")
        return
    if getattr(args, "minimal", False):
        try:
            min_params: dict[str, Any] = {"limit": args.limit}
            if getattr(args, "model", None) is not None:
                min_params["model"] = args.model
            if getattr(args, "caller", None) is not None:
                min_params["caller"] = args.caller
            if getattr(args, "since", None) is not None:
                min_params["since"] = args.since
            data = (
                httpx.get(
                    f"{_base(args)}/inference/history/minimal",
                    params=min_params or None,
                    timeout=_TIMEOUT,
                )
                .raise_for_status()
                .json()
            )
        except Exception as exc:
            _die(str(exc))
        jobs = data.get("jobs", [])
        print(f"inference history (minimal): {data['count']} job(s)")
        for j in jobs:
            lat = f"{j['latency_ms']:.0f} ms" if j.get("latency_ms") is not None else "—"
            status = j.get("status") or "unchecked"
            print(f"  {(j.get('job_id') or '?')[:8]}  {(j.get('model') or '?'):<30}  {lat}  [{status}]")
        return
    params: dict[str, Any] = {"limit": args.limit}
    if getattr(args, "model", None):
        params["model"] = args.model
    if getattr(args, "since", None) is not None:
        params["since"] = args.since
    if getattr(args, "status", None) is not None:
        params["status"] = args.status
    if getattr(args, "node_path", None) is not None:
        params["node_path"] = args.node_path
    if getattr(args, "caller", None) is not None:
        params["caller"] = args.caller
    if getattr(args, "min_latency", None) is not None:
        params["min_latency"] = args.min_latency
    if getattr(args, "max_latency", None) is not None:
        params["max_latency"] = args.max_latency
    if getattr(args, "sort", None) is not None:
        params["sort"] = args.sort
    try:
        data = (
            httpx.get(f"{_base(args)}/inference/history", params=params, timeout=_TIMEOUT)
            .raise_for_status()
            .json()
        )
    except Exception as exc:
        _die(str(exc))
    jobs = data.get("jobs", [])
    print(f"inference history: {data['count']} job(s)")
    for j in jobs:
        path = " → ".join(j.get("node_path") or ["local"])
        sc = j.get("spot_check_passed")
        sc_str = " ✓" if sc is True else (" ✗" if sc is False else "")
        print(
            f"  {j.get('job_id', '?')[:8]}  {j.get('model_name', '?'):<30}"
            f"  {j.get('latency_ms', 0):.0f} ms  {path}{sc_str}"
        )


def _network_peers(args: argparse.Namespace) -> None:
    params: dict[str, Any] = {}
    if getattr(args, "min_vram", None) is not None:
        params["min_vram"] = args.min_vram
    if getattr(args, "sort", None) is not None:
        params["sort"] = args.sort
    if getattr(args, "limit", None) is not None:
        params["limit"] = args.limit
    try:
        data = httpx.get(f"{_base(args)}/network/peers", params=params, timeout=_TIMEOUT).raise_for_status().json()
    except Exception as exc:
        _die(str(exc))
    peers = data.get("peers", [])
    print(f"network peers: {data['count']} peer(s)")
    for p in peers:
        vram = f"{p['vram_free_gb']:.1f} GB" if p.get("vram_free_gb") is not None else "?"
        print(f"  {(p.get('node_id') or '?'):<36} vram={vram}  model={p.get('model_loaded', '?')}")


def _tracker(args: argparse.Namespace) -> None:
    params: dict[str, Any] = {"sort": getattr(args, "sort", "reliability")}
    if getattr(args, "min_reliability", None) is not None:
        params["min_reliability"] = args.min_reliability
    if getattr(args, "max_latency", None) is not None:
        params["max_latency"] = args.max_latency
    if getattr(args, "max_failures", None) is not None:
        params["max_failures"] = args.max_failures
    try:
        data = httpx.get(f"{_base(args)}/tracker/scores", params=params, timeout=_TIMEOUT).raise_for_status().json()
    except Exception as exc:
        _die(str(exc))
    nodes = data.get("nodes", [])
    print(f"tracker: {data['count']} node(s) with history")
    for n in nodes:
        avg = f"{n['avg_latency_ms']:.1f}" if n.get("avg_latency_ms") is not None else "—"
        p50 = f"{n['p50_latency_ms']:.1f}" if n.get("p50_latency_ms") is not None else "—"
        p99 = f"{n['p99_latency_ms']:.1f}" if n.get("p99_latency_ms") is not None else "—"
        mn = f"{n['min_latency_ms']:.1f}" if n.get("min_latency_ms") is not None else "—"
        mx = f"{n['max_latency_ms']:.1f}" if n.get("max_latency_ms") is not None else "—"
        total = f"{n['total_latency_ms']:.1f}" if n.get("total_latency_ms") is not None else "—"
        print(
            f"  {n['node_id']:<40}  "
            f"fail={n['failures']}  rel={n['reliability']:.3f}  "
            f"avg={avg} p50={p50} p99={p99} min={mn} max={mx} total={total} ms  samples={n['sample_count']}"
        )


def _network_health(args: argparse.Namespace) -> None:
    try:
        data = httpx.get(f"{_base(args)}/network/health", timeout=_TIMEOUT).raise_for_status().json()
    except Exception as exc:
        _die(str(exc))
    status = data.get("status", "?")
    print(f"status        : {status}")
    print(f"readiness     : {data.get('readiness', '?')}")
    print(f"peers         : {data.get('peer_count', 0)} / min {data.get('min_peers', 0)}")
    print(f"peers met     : {data.get('peers_met', False)}")


def _peers_summary(args: argparse.Namespace) -> None:
    params: dict[str, Any] = {}
    if getattr(args, "degraded_threshold", None) is not None:
        params["degraded_threshold"] = args.degraded_threshold
    try:
        data = httpx.get(f"{_base(args)}/peers/summary", params=params, timeout=_TIMEOUT).raise_for_status().json()
    except Exception as exc:
        _die(str(exc))
    print(f"peer count    : {data.get('peer_count', 0)}")
    avg = data.get("avg_vram_free_gb")
    print(f"avg vram free : {f'{avg:.2f} GB' if avg is not None else '—'}")
    print(f"best peer     : {data.get('best_peer') or '—'}")
    print(f"worst peer    : {data.get('worst_peer') or '—'}")
    print(f"degraded      : {data.get('degraded_count', 0)} (threshold {data.get('degraded_threshold', 0.8):.0%})")


def _network(args: argparse.Namespace) -> None:
    try:
        data = httpx.get(f"{_base(args)}/network/summary", timeout=_TIMEOUT).raise_for_status().json()
    except Exception as exc:
        _die(str(exc))
    ready_str = "ready" if data.get("network_ready") else "waiting"
    swarm_lat = data.get("swarm_avg_latency_ms")
    swarm_rel = data.get("swarm_avg_reliability")
    print(f"network       : {data.get('network_id', '?')}")
    print(f"role          : {data.get('role', '?')}")
    print(f"peers         : {data.get('peer_count', 0)} / min {data.get('min_peers', 0)}  [{ready_str}]")
    print(f"best peer     : {data.get('best_peer') or 'none'}")
    print(f"swarm avg lat : {f'{swarm_lat:.1f} ms' if swarm_lat is not None else '—'}")
    print(f"swarm avg rel : {f'{swarm_rel:.4f}' if swarm_rel is not None else '—'}")
    infer_p95 = data.get("inference_p95_latency_ms")
    print(f"infer jobs    : {data.get('total_inference_jobs', 0)}")
    print(f"shards served : {data.get('total_shards_served', 0)}")
    print(f"infer p95 lat : {f'{infer_p95:.1f} ms' if infer_p95 is not None else '—'}")
    print(f"best reliab.  : {data.get('max_reliability_peer') or '—'}")
    print(f"worst reliab. : {data.get('min_reliability_peer') or '—'}")
    peers = data.get("peers", [])
    if peers:
        print(f"{'node_id':<40} {'score':>6}  {'reliability':>11}  {'lat':>10}  {'vram':>8}")
        print("-" * 85)
        for p in peers:
            rel = f"{p['reliability']:.3f}" if p.get("reliability") is not None else "—"
            lat = f"{p['avg_latency_ms']:.1f} ms" if p.get("avg_latency_ms") is not None else "—"
            vram = f"{p['vram_free_gb']:.1f} GB" if p.get("vram_free_gb") is not None else "—"
            print(f"  {p['node_id']:<38} {p['routing_score']:>6.3f}  {rel:>11}  {lat:>10}  {vram:>8}")


def _peers_refresh(args: argparse.Namespace) -> None:
    try:
        data = httpx.post(f"{_base(args)}/peers/refresh", headers=_owner(), timeout=_TIMEOUT).raise_for_status().json()
    except Exception as exc:
        _die(str(exc))
    print(f"peers refreshed: {data['count']} remote peer(s) discovered")


def _config_set(args: argparse.Namespace) -> None:
    payload: dict[str, Any] = {}
    for kv in args.assignments:
        if "=" not in kv:
            _die(f"invalid assignment {kv!r} — expected key=value")
        key, _, raw = kv.partition("=")
        # coerce: int → float → bool → string
        if raw.lower() == "true":
            payload[key] = True
        elif raw.lower() == "false":
            payload[key] = False
        else:
            try:
                payload[key] = int(raw)
            except ValueError:
                try:
                    payload[key] = float(raw)
                except ValueError:
                    payload[key] = raw
    if not payload:
        _die("no assignments given — usage: dscp config-set key=value ...")
    try:
        data = (
            httpx.patch(f"{_base(args)}/config", json=payload, headers=_owner(), timeout=_TIMEOUT)
            .raise_for_status()
            .json()
        )
    except Exception as exc:
        _die(str(exc))
    print("updated config:")
    for key, val in data.items():
        print(f"  {key:<30} {val}")


def _fmt_latency(v: float | None) -> str:
    return f"{v:.1f} ms" if v is not None else "no data"


def _config_schema(args: argparse.Namespace) -> None:
    try:
        data = httpx.get(f"{_base(args)}/config/schema", timeout=_TIMEOUT).raise_for_status().json()
    except Exception as exc:
        _die(str(exc))
    print(f"{'field':<30} {'type':<10} {'bounds':<15} {'current':<15} description")
    print("-" * 90)
    for f in data.get("fields", []):
        bounds = ""
        if "minimum" in f:
            bounds = f"≥{f['minimum']}"
        elif "enum" in f:
            bounds = "|".join(f["enum"])
        print(
            f"  {f['name']:<28} {f.get('type', '?'):<10} {bounds:<15}"
            f" {str(f.get('current', '')):<15} {f.get('description', '')}"
        )


def _infer_stats(args: argparse.Namespace) -> None:
    if getattr(args, "summary", False):
        sum_params: dict[str, Any] = {}
        if getattr(args, "model", None) is not None:
            sum_params["model"] = args.model
        if getattr(args, "caller", None) is not None:
            sum_params["caller"] = args.caller
        if getattr(args, "since", None) is not None:
            sum_params["since"] = args.since
        try:
            data = httpx.get(f"{_base(args)}/inference/stats/summary", params=sum_params or None, timeout=_TIMEOUT).raise_for_status().json()
        except Exception as exc:
            _die(str(exc))
        sc = data.get("spot_check_pass_rate")
        sc_str = f"{sc * 100:.1f}% ({data.get('spot_check_count', 0)} checked)" if sc is not None else "no data"
        print(f"count         : {data['count']}")
        print(f"avg latency   : {_fmt_latency(data.get('avg_latency_ms'))}")
        print(f"p50 latency   : {_fmt_latency(data.get('p50_latency_ms'))}")
        print(f"p95 latency   : {_fmt_latency(data.get('p95_latency_ms'))}")
        print(f"p99 latency   : {_fmt_latency(data.get('p99_latency_ms'))}")
        print(f"min latency   : {_fmt_latency(data.get('min_latency_ms'))}")
        print(f"max latency   : {_fmt_latency(data.get('max_latency_ms'))}")
        print(f"total latency : {_fmt_latency(data.get('total_latency_ms'))}")
        print(f"spot-check    : {sc_str}")
        print(f"top model     : {data.get('top_model') or '—'}")
        print(f"active callers: {data.get('active_callers', 0)}")
        return
    if getattr(args, "by_status", False):
        bs_params: dict[str, Any] = {}
        if getattr(args, "model", None) is not None:
            bs_params["model"] = args.model
        if getattr(args, "since", None) is not None:
            bs_params["since"] = args.since
        if getattr(args, "caller", None) is not None:
            bs_params["caller"] = args.caller
        try:
            data = httpx.get(f"{_base(args)}/inference/stats/by-status", params=bs_params, timeout=_TIMEOUT).raise_for_status().json()
        except Exception as exc:
            _die(str(exc))
        rows = data.get("rows", [])
        print(f"inference stats by status: {data['total']} total job(s)")
        for r in rows:
            avg = f"{r['avg_latency_ms']:.1f}" if r["avg_latency_ms"] is not None else "—"
            p50 = f"{r['p50_latency_ms']:.1f}" if r.get("p50_latency_ms") is not None else "—"
            p95 = f"{r['p95_latency_ms']:.1f}" if r.get("p95_latency_ms") is not None else "—"
            p99 = f"{r['p99_latency_ms']:.1f}" if r.get("p99_latency_ms") is not None else "—"
            mn = f"{r['min_latency_ms']:.1f}" if r.get("min_latency_ms") is not None else "—"
            mx = f"{r['max_latency_ms']:.1f}" if r.get("max_latency_ms") is not None else "—"
            print(f"  {r['status']:<12} {r['count']:>4}  avg={avg} p50={p50} p95={p95} p99={p99} min={mn} max={mx} ms")
        return
    if getattr(args, "by_caller", False):
        bc_params: dict[str, Any] = {}
        if getattr(args, "min_count", None) is not None:
            bc_params["min_count"] = args.min_count
        if getattr(args, "sort", None) is not None:
            bc_params["sort"] = args.sort
        if getattr(args, "since", None) is not None:
            bc_params["since"] = args.since
        if getattr(args, "model", None) is not None:
            bc_params["model"] = args.model
        if getattr(args, "caller", None) is not None:
            bc_params["caller"] = args.caller
        try:
            data = httpx.get(f"{_base(args)}/inference/stats/by-caller", params=bc_params, timeout=_TIMEOUT).raise_for_status().json()
        except Exception as exc:
            _die(str(exc))
        rows = data.get("rows", [])
        print(f"inference stats by caller: {data['callers']} caller(s)")
        for r in rows:
            avg = f"{r['avg_latency_ms']:.1f} ms" if r["avg_latency_ms"] is not None else "—"
            p50 = f"{r['p50_latency_ms']:.1f} ms" if r.get("p50_latency_ms") is not None else "—"
            p95 = f"{r['p95_latency_ms']:.1f} ms" if r.get("p95_latency_ms") is not None else "—"
            p99 = f"{r['p99_latency_ms']:.1f} ms" if r.get("p99_latency_ms") is not None else "—"
            mn = f"{r['min_latency_ms']:.1f} ms" if r.get("min_latency_ms") is not None else "—"
            mx = f"{r['max_latency_ms']:.1f} ms" if r.get("max_latency_ms") is not None else "—"
            print(f"  {r['caller_node_id']:<40} {r['count']:>4} job(s)  avg={avg}  p50={p50}  p95={p95}  p99={p99}  min={mn}  max={mx}")
        return
    if getattr(args, "by_node", False):
        bn_params: dict[str, Any] = {}
        if getattr(args, "min_count", None) is not None:
            bn_params["min_count"] = args.min_count
        if getattr(args, "sort", None) is not None:
            bn_params["sort"] = args.sort
        if getattr(args, "since", None) is not None:
            bn_params["since"] = args.since
        if getattr(args, "model", None) is not None:
            bn_params["model"] = args.model
        if getattr(args, "caller", None) is not None:
            bn_params["caller"] = args.caller
        try:
            data = httpx.get(f"{_base(args)}/inference/stats/by-node", params=bn_params, timeout=_TIMEOUT).raise_for_status().json()
        except Exception as exc:
            _die(str(exc))
        rows = data.get("rows", [])
        print(f"inference stats by node: {data['nodes']} node(s)")
        for r in rows:
            avg = f"{r['avg_latency_ms']:.1f} ms" if r["avg_latency_ms"] is not None else "—"
            p50 = f"{r['p50_latency_ms']:.1f} ms" if r.get("p50_latency_ms") is not None else "—"
            p95 = f"{r['p95_latency_ms']:.1f} ms" if r.get("p95_latency_ms") is not None else "—"
            p99 = f"{r['p99_latency_ms']:.1f} ms" if r.get("p99_latency_ms") is not None else "—"
            mn = f"{r['min_latency_ms']:.1f} ms" if r.get("min_latency_ms") is not None else "—"
            mx = f"{r['max_latency_ms']:.1f} ms" if r.get("max_latency_ms") is not None else "—"
            print(f"  {r['node_id']:<40} {r['count']:>4} job(s)  avg={avg}  p50={p50}  p95={p95}  p99={p99}  min={mn}  max={mx}")
        return
    if getattr(args, "by_model", False):
        bm_params: dict[str, Any] = {}
        if getattr(args, "min_count", None) is not None:
            bm_params["min_count"] = args.min_count
        if getattr(args, "sort", None) is not None:
            bm_params["sort"] = args.sort
        if getattr(args, "since", None) is not None:
            bm_params["since"] = args.since
        if getattr(args, "caller", None) is not None:
            bm_params["caller"] = args.caller
        try:
            data = httpx.get(f"{_base(args)}/inference/stats/by-model", params=bm_params, timeout=_TIMEOUT).raise_for_status().json()
        except Exception as exc:
            _die(str(exc))
        rows = data.get("rows", [])
        print(f"inference stats by model: {data['models']} model(s)")
        for r in rows:
            avg = f"{r['avg_latency_ms']:.1f} ms" if r["avg_latency_ms"] is not None else "—"
            p50 = f"{r['p50_latency_ms']:.1f} ms" if r.get("p50_latency_ms") is not None else "—"
            p95 = f"{r['p95_latency_ms']:.1f} ms" if r.get("p95_latency_ms") is not None else "—"
            p99 = f"{r['p99_latency_ms']:.1f} ms" if r.get("p99_latency_ms") is not None else "—"
            mn = f"{r['min_latency_ms']:.1f} ms" if r.get("min_latency_ms") is not None else "—"
            mx = f"{r['max_latency_ms']:.1f} ms" if r.get("max_latency_ms") is not None else "—"
            print(f"  {r['model']:<50} {r['count']:>4} job(s)  avg={avg}  p50={p50}  p95={p95}  p99={p99}  min={mn}  max={mx}")
        return
    if getattr(args, "by_hour", False):
        bh_params: dict[str, Any] = {}
        if getattr(args, "hours", None) is not None:
            bh_params["hours"] = args.hours
        if getattr(args, "model", None) is not None:
            bh_params["model"] = args.model
        if getattr(args, "caller", None) is not None:
            bh_params["caller"] = args.caller
        if getattr(args, "since", None) is not None:
            bh_params["since"] = args.since
        try:
            data = httpx.get(f"{_base(args)}/inference/stats/by-hour", params=bh_params, timeout=_TIMEOUT).raise_for_status().json()
        except Exception as exc:
            _die(str(exc))
        import datetime as _dt
        hours_list = data.get("hours", [])
        print(f"inference stats by hour: {data['buckets']} bucket(s)")
        for h in hours_list:
            ts = h["hour_ts"]
            label = _dt.datetime.utcfromtimestamp(ts).strftime("%Y-%m-%d %H:00Z")
            avg = f"{h['avg_latency_ms']:.1f} ms" if h["avg_latency_ms"] is not None else "—"
            p50 = f"{h['p50_latency_ms']:.1f} ms" if h.get("p50_latency_ms") is not None else "—"
            p95 = f"{h['p95_latency_ms']:.1f} ms" if h.get("p95_latency_ms") is not None else "—"
            p99 = f"{h['p99_latency_ms']:.1f} ms" if h.get("p99_latency_ms") is not None else "—"
            mn = f"{h['min_latency_ms']:.1f} ms" if h.get("min_latency_ms") is not None else "—"
            mx = f"{h['max_latency_ms']:.1f} ms" if h.get("max_latency_ms") is not None else "—"
            print(f"  {label}  {h['count']:>4} job(s)  avg={avg}  p50={p50}  p95={p95}  p99={p99}  min={mn}  max={mx}")
        return
    is_params: dict[str, Any] = {}
    if getattr(args, "model", None) is not None:
        is_params["model"] = args.model
    if getattr(args, "caller", None) is not None:
        is_params["caller"] = args.caller
    if getattr(args, "since", None) is not None:
        is_params["since"] = args.since
    try:
        data = httpx.get(f"{_base(args)}/inference/stats", params=is_params or None, timeout=_TIMEOUT).raise_for_status().json()
    except Exception as exc:
        _die(str(exc))
    sc = data.get("spot_check_pass_rate")
    sc_count = data.get("spot_check_count", 0)
    sc_str = f"{sc * 100:.1f}% ({sc_count} checked)" if sc is not None else "no data"
    total_lat = data.get("total_latency_ms")
    print(f"jobs          : {data['count']}")
    print(f"avg latency   : {_fmt_latency(data.get('avg_latency_ms'))}")
    print(f"min latency   : {_fmt_latency(data.get('min_latency_ms'))}")
    print(f"max latency   : {_fmt_latency(data.get('max_latency_ms'))}")
    print(f"p50 latency   : {_fmt_latency(data.get('p50_latency_ms'))}")
    print(f"p95 latency   : {_fmt_latency(data.get('p95_latency_ms'))}")
    print(f"p99 latency   : {_fmt_latency(data.get('p99_latency_ms'))}")
    print(f"total latency : {f'{total_lat:.1f} ms' if total_lat is not None else 'no data'}")
    print(f"spot-check    : {sc_str}")
    by_model = data.get("jobs_by_model") or {}
    if by_model:
        print("by model:")
        for model, count in by_model.items():
            print(f"  {model:<50} {count}")


def _shard_history(args: argparse.Namespace) -> None:
    if getattr(args, "minimal", False):
        try:
            sh_min_params: dict[str, Any] = {"limit": args.limit}
            if getattr(args, "model", None) is not None:
                sh_min_params["model"] = args.model
            if getattr(args, "caller", None) is not None:
                sh_min_params["caller"] = args.caller
            if getattr(args, "since", None) is not None:
                sh_min_params["since"] = args.since
            data = httpx.get(f"{_base(args)}/shard/history/minimal", params=sh_min_params or None, timeout=_TIMEOUT).raise_for_status().json()
        except Exception as exc:
            _die(str(exc))
        shards = data.get("shards", [])
        print(f"shard history (minimal): {data['count']} shard(s)")
        for s in shards:
            lat = f"{s['latency_ms']:.0f} ms" if s.get("latency_ms") is not None else "?"
            print(f"  {(s.get('shard_id') or '?')[:8]}  caller={s.get('caller_node_id') or '?'}  lat={lat}")
        return
    if getattr(args, "export", False):
        try:
            sh_exp_params: dict[str, Any] = {}
            if getattr(args, "model", None) is not None:
                sh_exp_params["model"] = args.model
            if getattr(args, "caller", None) is not None:
                sh_exp_params["caller"] = args.caller
            if getattr(args, "since", None) is not None:
                sh_exp_params["since"] = args.since
            resp = httpx.get(f"{_base(args)}/shard/history/export", params=sh_exp_params or None, timeout=_TIMEOUT)
            resp.raise_for_status()
        except Exception as exc:
            _die(str(exc))
        print(resp.text, end="")
        return
    if getattr(args, "by_caller", False):
        bc_sh_params: dict[str, Any] = {}
        if getattr(args, "min_count", None) is not None:
            bc_sh_params["min_count"] = args.min_count
        if getattr(args, "since", None) is not None:
            bc_sh_params["since"] = args.since
        if getattr(args, "sort", None) is not None:
            bc_sh_params["sort"] = args.sort
        if getattr(args, "model", None) is not None:
            bc_sh_params["model"] = args.model
        if getattr(args, "caller", None) is not None:
            bc_sh_params["caller"] = args.caller
        try:
            data = httpx.get(f"{_base(args)}/shard/history/by-caller", params=bc_sh_params, timeout=_TIMEOUT).raise_for_status().json()
        except Exception as exc:
            _die(str(exc))
        rows = data.get("rows", [])
        print(f"shard by caller: {data['callers']} caller(s)")
        for r in rows:
            avg = f"{r['avg_latency_ms']:.1f} ms" if r["avg_latency_ms"] is not None else "—"
            p50 = f"{r['p50_latency_ms']:.1f} ms" if r.get("p50_latency_ms") is not None else "—"
            p95 = f"{r['p95_latency_ms']:.1f} ms" if r.get("p95_latency_ms") is not None else "—"
            p99 = f"{r['p99_latency_ms']:.1f} ms" if r.get("p99_latency_ms") is not None else "—"
            mn = f"{r['min_latency_ms']:.1f} ms" if r.get("min_latency_ms") is not None else "—"
            mx = f"{r['max_latency_ms']:.1f} ms" if r.get("max_latency_ms") is not None else "—"
            print(f"  {r['caller_node_id']:<40} {r['count']:>4} shard(s)  avg={avg}  p50={p50}  p95={p95}  p99={p99}  min={mn}  max={mx}")
        return
    if getattr(args, "by_model", False):
        bm_sh_params: dict[str, Any] = {}
        if getattr(args, "min_count", None) is not None:
            bm_sh_params["min_count"] = args.min_count
        if getattr(args, "since", None) is not None:
            bm_sh_params["since"] = args.since
        if getattr(args, "sort", None) is not None:
            bm_sh_params["sort"] = args.sort
        if getattr(args, "model", None) is not None:
            bm_sh_params["model"] = args.model
        if getattr(args, "caller", None) is not None:
            bm_sh_params["caller"] = args.caller
        try:
            data = httpx.get(f"{_base(args)}/shard/history/by-model", params=bm_sh_params, timeout=_TIMEOUT).raise_for_status().json()
        except Exception as exc:
            _die(str(exc))
        rows = data.get("rows", [])
        print(f"shard by model: {data['models']} model(s)")
        for r in rows:
            avg = f"{r['avg_latency_ms']:.1f} ms" if r["avg_latency_ms"] is not None else "—"
            p50 = f"{r['p50_latency_ms']:.1f} ms" if r.get("p50_latency_ms") is not None else "—"
            p95 = f"{r['p95_latency_ms']:.1f} ms" if r.get("p95_latency_ms") is not None else "—"
            p99 = f"{r['p99_latency_ms']:.1f} ms" if r.get("p99_latency_ms") is not None else "—"
            mn = f"{r['min_latency_ms']:.1f} ms" if r.get("min_latency_ms") is not None else "—"
            mx = f"{r['max_latency_ms']:.1f} ms" if r.get("max_latency_ms") is not None else "—"
            print(f"  {r['model']:<50} {r['count']:>4} shard(s)  avg={avg}  p50={p50}  p95={p95}  p99={p99}  min={mn}  max={mx}")
        return
    if getattr(args, "by_hour", False):
        bh_params: dict[str, Any] = {}
        if getattr(args, "hours", None) is not None:
            bh_params["hours"] = args.hours
        if getattr(args, "caller", None) is not None:
            bh_params["caller"] = args.caller
        if getattr(args, "model", None) is not None:
            bh_params["model"] = args.model
        if getattr(args, "since", None) is not None:
            bh_params["since"] = args.since
        try:
            data = httpx.get(f"{_base(args)}/shard/history/by-hour", params=bh_params, timeout=_TIMEOUT).raise_for_status().json()
        except Exception as exc:
            _die(str(exc))
        hour_rows = data.get("hours", [])
        print(f"shard by hour: {data['buckets']} bucket(s)")
        for h in hour_rows:
            import datetime as _dt
            ts = h["hour_ts"]
            label = _dt.datetime.utcfromtimestamp(ts).strftime("%Y-%m-%d %H:00Z")
            avg = f"{h['avg_latency_ms']:.1f} ms" if h["avg_latency_ms"] is not None else "—"
            p50 = f"{h['p50_latency_ms']:.1f} ms" if h.get("p50_latency_ms") is not None else "—"
            p95 = f"{h['p95_latency_ms']:.1f} ms" if h.get("p95_latency_ms") is not None else "—"
            p99 = f"{h['p99_latency_ms']:.1f} ms" if h.get("p99_latency_ms") is not None else "—"
            mn = f"{h['min_latency_ms']:.1f} ms" if h.get("min_latency_ms") is not None else "—"
            mx = f"{h['max_latency_ms']:.1f} ms" if h.get("max_latency_ms") is not None else "—"
            print(f"  {label}  {h['count']:>4} shard(s)  avg={avg}  p50={p50}  p95={p95}  p99={p99}  min={mn}  max={mx}")
        return
    sh_params: dict[str, Any] = {"limit": args.limit}
    if getattr(args, "since", None) is not None:
        sh_params["since"] = args.since
    if getattr(args, "caller", None) is not None:
        sh_params["caller"] = args.caller
    if getattr(args, "model", None) is not None:
        sh_params["model"] = args.model
    if getattr(args, "layer_start", None) is not None:
        sh_params["layer_start"] = args.layer_start
    if getattr(args, "layer_end", None) is not None:
        sh_params["layer_end"] = args.layer_end
    if getattr(args, "min_latency", None) is not None:
        sh_params["min_latency"] = args.min_latency
    if getattr(args, "max_latency", None) is not None:
        sh_params["max_latency"] = args.max_latency
    if getattr(args, "sort", None) is not None:
        sh_params["sort"] = args.sort
    try:
        data = (
            httpx.get(
                f"{_base(args)}/shard/history",
                params=sh_params,
                timeout=_TIMEOUT,
            )
            .raise_for_status()
            .json()
        )
    except Exception as exc:
        _die(str(exc))
    shards = data.get("shards", [])
    print(f"shard history: {data['count']} shard(s)")
    for s in shards:
        caller = s.get("caller_node_id") or "unknown"
        layers = f"layers {s.get('layer_start', '?')}-{s.get('layer_end', '?')}"
        print(
            f"  {s.get('shard_id', '?')[:8]}  {layers:<16}"
            f"  {s.get('latency_ms', 0):.1f} ms  caller={caller[:20]}"
        )


def _diagnostics_once(base_url: str) -> None:
    data = httpx.get(f"{base_url}/diagnostics", timeout=_TIMEOUT).raise_for_status().json()
    for key, val in data.items():
        print(f"{key:<30} {val}")


def _diagnostics(args: argparse.Namespace) -> None:
    interval = getattr(args, "watch", 0.0)
    if interval > 0:
        import time as _time

        try:
            while True:
                # Clear screen, cursor home: written past `_Printable`.
                getattr(sys.stdout, "raw", sys.stdout).write("\033[2J\033[H")
                try:
                    _diagnostics_once(_base(args))
                except Exception as exc:
                    print(f"error: {exc}")
                print(f"\n[every {interval:.0f}s — Ctrl-C to stop]")
                _time.sleep(interval)
        except KeyboardInterrupt:
            return
    else:
        try:
            _diagnostics_once(_base(args))
        except Exception as exc:
            _die(str(exc))


def _wait_ready(args: argparse.Namespace) -> None:
    """Poll GET /ready until 200 or timeout. Exits 0 on ready, 1 on timeout."""
    import time as _time

    deadline = _time.monotonic() + args.timeout
    interval = args.interval
    url = f"{_base(args)}/ready"

    while _time.monotonic() < deadline:
        try:
            resp = httpx.get(url, timeout=min(interval, 5.0))
            if resp.status_code == 200:
                print(f"ready ({resp.json().get('status', 'ok')})")
                return
            status = resp.json().get("status", "?")
        except Exception as exc:
            status = str(exc)

        remaining = round(deadline - _time.monotonic())
        print(f"not ready ({status}) — retrying ({remaining}s left)", file=sys.stderr)
        _time.sleep(interval)

    _die(f"timed out after {args.timeout}s waiting for {url}")


def _infer(args: argparse.Namespace) -> None:
    payload = {
        "prompt": args.prompt,
        "model_name": args.model,
        "max_tokens": args.max_tokens,
    }

    if args.stream:
        try:
            with httpx.stream(
                "POST",
                f"{_base(args)}/inference/stream",
                json=payload,
                timeout=_INFER_TIMEOUT,
            ) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line.startswith("data: "):
                        continue
                    event: dict[str, Any] = json.loads(line[6:])
                    if event.get("done"):
                        print()
                        print(f"[{event.get('latency_ms', 0):.0f} ms]", file=sys.stderr)
                    else:
                        print(event.get("token", ""), end="", flush=True)
        except Exception as exc:
            _die(str(exc))
    else:
        try:
            data = (
                httpx.post(f"{_base(args)}/inference", json=payload, headers=_owner(), timeout=_INFER_TIMEOUT)
                .raise_for_status()
                .json()
            )
        except Exception as exc:
            _die(str(exc))
        print(data["text"])
        print(f"[{data['latency_ms']:.0f} ms  model: {data['model_name']}]", file=sys.stderr)


# ── entry point ──────────────────────────────────────────────────────────────


_VERSION = "0.1.0"


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="dscp",
        description="DSCP client — talk to a running daemon node",
    )
    parser.add_argument("--version", action="version", version=f"dscp {_VERSION}")
    parser.add_argument(
        "--url",
        default=_DEFAULT_URL,
        metavar="URL",
        help=f"Daemon base URL (default: {_DEFAULT_URL})",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("status", help="Show node health and hardware info")
    sub.add_parser("version", help="Show daemon version and build info")
    sub.add_parser("network", help="Swarm-centric summary: peers, scores, network readiness")
    sub.add_parser("network-health", help="Single-call swarm health verdict: ok/degraded/offline")
    p_net_peers = sub.add_parser("network-peers", help="Raw swarm peer list (no tracker enrichment; fast)")
    p_net_peers.add_argument("--min-vram", type=float, default=None, dest="min_vram", metavar="GB", help="Only show peers with vram_free_gb >= GB")
    p_net_peers.add_argument("--sort", default=None, choices=["vram"], help="Sort by vram (desc)")
    p_net_peers.add_argument("--limit", type=int, default=None, metavar="N", help="Cap results to N peers")
    p_peers_sum = sub.add_parser("peers-summary", help="Compact peer fleet overview: count, avg VRAM, best/worst peer, degraded count")
    p_peers_sum.add_argument("--degraded-threshold", type=float, default=None, dest="degraded_threshold", metavar="R", help="Reliability below R counts as degraded (default 0.8)")
    p_peers_list = sub.add_parser("peers", help="List peers discovered via DHT")
    p_peers_list.add_argument("--min-vram", dest="min_vram", type=float, default=None, metavar="GB", help="Only show peers with vram_free_gb >= GB")
    p_peers_list.add_argument("--max-latency", dest="max_latency", type=float, default=None, metavar="MS", help="Only show peers with avg_latency_ms <= MS")
    p_peers_list.add_argument("--max-failures", dest="max_failures", type=int, default=None, metavar="N", help="Only show peers with failure count <= N")
    p_peers_list.add_argument("--min-reliability", dest="min_reliability", type=float, default=None, metavar="R", help="Only show peers with reliability >= R")
    p_peers_list.add_argument("--sort", default=None, choices=["routing_score", "vram", "latency"], help="Sort order (default: routing_score desc)")
    sub.add_parser("metrics", help="Show GPU utilization, VRAM, credits")
    sub.add_parser("models", help="List supported models and load status")
    sub.add_parser("credits",
                   help="Inference credit in GPU-seconds (superseded; see pool-credits)")
    sub.add_parser("jobs", help="Training jobs on /api/v1")
    p_job = sub.add_parser("job", help="One training job, its stages and its loss curves")
    p_job.add_argument("job_id")
    sub.add_parser("workers", help="Workers registered with the orchestrator")
    sub.add_parser("pool-credits", help="Training credit in FLOPs of finished work (D14)")
    sub.add_parser("config", help="Show running node configuration")
    sub.add_parser("node-stop", help="Gracefully stop the running daemon")

    p_peer = sub.add_parser("peer", help="Show info for a specific peer by node_id")
    p_peer.add_argument("node_id", help="Target peer node_id")

    sub.add_parser("peers-refresh", help="Force immediate DHT peer discovery (skip 30s background loop)")
    p_tracker = sub.add_parser("tracker", help="Show PeerTracker routing state (latency, failures, reliability)")
    p_tracker.add_argument("--min-reliability", dest="min_reliability", type=float, default=None, metavar="R", help="Filter to nodes with reliability >= R (0.0-1.0)")
    p_tracker.add_argument("--max-latency", dest="max_latency", type=float, default=None, metavar="MS", help="Filter to nodes with avg_latency_ms <= MS")
    p_tracker.add_argument("--max-failures", dest="max_failures", type=int, default=None, metavar="N", help="Filter to nodes with failures <= N")
    p_tracker.add_argument("--sort", default="reliability", choices=["reliability", "latency", "failures"], help="Sort order (default: reliability desc)")

    p_hist = sub.add_parser("history", help="Show recent inference job history")
    p_hist.add_argument("--limit", type=int, default=20, help="Number of jobs to show (max 100, default 20)")
    p_hist.add_argument("--job-id", dest="job_id", default=None, help="Look up a single job by job_id")
    p_hist.add_argument("--export", action="store_true", help="Dump full ring buffer as NDJSON to stdout")
    p_hist.add_argument("--model", default=None, metavar="SUBSTR", help="Filter jobs by model name substring (case-insensitive)")
    p_hist.add_argument("--since", type=float, default=None, metavar="TS", help="Return only jobs completed at or after this unix timestamp")
    p_hist.add_argument("--status", default=None, choices=["passed", "failed", "unchecked"], help="Filter by spot-check result")
    p_hist.add_argument("--by-hour", action="store_true", dest="by_hour", help="Show job counts grouped by hour bucket")
    p_hist.add_argument("--hours", type=int, default=None, metavar="N", help="Limit --by-hour to the last N hours (relative to most recent job)")
    p_hist.add_argument("--by-model", action="store_true", dest="by_model", help="Show job counts grouped by model name")
    p_hist.add_argument("--by-status", action="store_true", dest="by_status", help="Show job counts grouped by spot-check status (passed/failed/unchecked)")
    p_hist.add_argument("--by-node", action="store_true", dest="by_node", help="Show job counts grouped by pipeline node_id (from node_path)")
    p_hist.add_argument("--by-caller", action="store_true", dest="by_caller", help="Show job counts grouped by caller_node_id")
    p_hist.add_argument("--min-count", dest="min_count", type=int, default=None, metavar="N", help="With --by-node or --by-model: suppress entries with fewer than N jobs")
    p_hist.add_argument("--sort", default=None, help="Sort: count|latency for --by-*/--by-node; newest|oldest|latency_asc|latency_desc for main list")
    p_hist.add_argument("--node-path", dest="node_path", default=None, metavar="SUBSTR", help="Filter jobs where node_path contains this substring")
    p_hist.add_argument("--caller", dest="caller", default=None, metavar="SUBSTR", help="Filter jobs by caller_node_id substring (case-insensitive)")
    p_hist.add_argument("--min-latency", dest="min_latency", type=float, default=None, metavar="MS", help="Return only jobs with latency_ms >= MS")
    p_hist.add_argument("--max-latency", dest="max_latency", type=float, default=None, metavar="MS", help="Return only jobs with latency_ms <= MS")
    p_hist.add_argument("--minimal", action="store_true", help="Lightweight view: job_id/model/status/latency_ms/timestamp only")

    p_rl = sub.add_parser("rate-limit", help="Show rate-limit slot usage per caller")
    p_rl.add_argument("--caller", default=None, help="Show usage for a specific caller (node_id or ip:...)")

    p_peer_evict = sub.add_parser(
        "peer-evict", help="Evict a peer from the routing tracker (removes latency/failure history)"
    )
    p_peer_evict.add_argument("node_id", help="node_id to evict")

    p_cfg_set = sub.add_parser(
        "config-set", help="Live-update tunable node settings (key=value pairs)"
    )
    p_cfg_set.add_argument(
        "assignments",
        nargs="+",
        metavar="key=value",
        help="One or more key=value pairs: max_requests_per_minute, max_concurrent_tasks, min_peers, log_level",
    )

    p_shard_stats = sub.add_parser("shard-stats", help="Show shard execution stats (when acting as pipeline worker)")
    p_shard_stats.add_argument("--summary", action="store_true", dest="summary", help="One-shot shard monitoring summary: count, latency percentiles, top caller")
    p_shard_stats.add_argument("--by-layer", action="store_true", dest="by_layer", help="Show shard counts grouped by layer range")
    p_shard_stats.add_argument("--by-caller", action="store_true", dest="by_caller", help="Show count + avg/p95 latency grouped by caller_node_id")
    p_shard_stats.add_argument("--by-hour", action="store_true", dest="by_hour", help="Show count + avg/p95 latency grouped by hour bucket")
    p_shard_stats.add_argument("--by-model", action="store_true", dest="by_model", help="Show count + avg/p95/p99/min/max latency grouped by model_name")
    p_shard_stats.add_argument("--model", default=None, metavar="SUBSTR", help="Filter --by-model to model_name substring (case-insensitive)")
    p_shard_stats.add_argument("--hours", type=int, default=None, metavar="N", help="Limit --by-hour to last N hours")
    p_shard_stats.add_argument("--caller", default=None, metavar="SUBSTR", help="Filter --by-hour to caller_node_id substring")
    p_shard_stats.add_argument("--min-count", type=int, default=None, dest="min_count", metavar="N", help="Only show callers with >= N shards (with --by-caller)")
    p_shard_stats.add_argument("--sort", default=None, choices=["count", "latency"], help="Sort order for --by-caller (default: count desc)")
    p_shard_stats.add_argument("--since", type=float, default=None, metavar="TS", help="With --by-caller: filter to shards completed at or after this unix timestamp")
    p_infer_stats = sub.add_parser("infer-stats", help="Aggregate inference analytics (count, latency percentiles, by-model)")
    p_infer_stats.add_argument("--by-hour", action="store_true", dest="by_hour", help="Show job counts grouped by hour bucket")
    p_infer_stats.add_argument("--hours", type=int, default=None, metavar="N", help="Limit --by-hour to last N hours")
    p_infer_stats.add_argument("--model", default=None, metavar="SUBSTR", help="Filter to model name substring")
    p_infer_stats.add_argument("--caller", default=None, metavar="SUBSTR", help="Filter --by-hour to caller_node_id substring")
    p_infer_stats.add_argument("--summary", action="store_true", dest="summary", help="One-shot monitoring summary: count, latency percentiles, top model, active callers")
    p_infer_stats.add_argument("--by-status", action="store_true", dest="by_status", help="Show count + avg/p95 latency grouped by spot-check status (passed/failed/unchecked)")
    p_infer_stats.add_argument("--by-caller", action="store_true", dest="by_caller", help="Show count + avg/p95 latency grouped by caller_node_id")
    p_infer_stats.add_argument("--by-node", action="store_true", dest="by_node", help="Show count + avg/p95 latency grouped by pipeline node_id")
    p_infer_stats.add_argument("--by-model", action="store_true", dest="by_model", help="Show count + avg/p95/min/max latency grouped by model name")
    p_infer_stats.add_argument("--min-count", type=int, default=None, dest="min_count", metavar="N", help="Only show callers/nodes/models with >= N jobs (with --by-caller/--by-node/--by-model)")
    p_infer_stats.add_argument("--since", type=float, default=None, metavar="TS", help="Filter to jobs completed at or after this unix timestamp (with --by-status)")
    p_infer_stats.add_argument("--sort", default=None, choices=["count", "latency"], help="Sort order for --by-caller/--by-node/--by-model (default: count desc)")
    sub.add_parser("config-schema", help="Show patchable config fields with types, bounds, and current values")
    p_diag = sub.add_parser("diagnostics", help="One-call node diagnostics snapshot (version, uptime, tasks, peers)")
    p_diag.add_argument(
        "--watch", type=float, default=0.0, metavar="N",
        help="Auto-refresh every N seconds (Ctrl-C to stop)",
    )

    p_sh = sub.add_parser("shard-history", help="Show recent shard execution history (pipeline worker view)")
    p_sh.add_argument("--limit", type=int, default=20, help="Number of shards to show (max 50, default 20)")
    p_sh.add_argument("--export", action="store_true", help="Dump full ring buffer as NDJSON to stdout")
    p_sh.add_argument("--by-caller", action="store_true", dest="by_caller", help="Show shard counts grouped by caller_node_id")
    p_sh.add_argument("--by-hour", action="store_true", dest="by_hour", help="Show shard counts grouped by hour bucket")
    p_sh.add_argument("--by-model", action="store_true", dest="by_model", help="Show shard counts grouped by model_name")
    p_sh.add_argument("--model", default=None, metavar="SUBSTR", help="Filter --by-model to model_name substring (case-insensitive)")
    p_sh.add_argument("--hours", type=int, default=None, metavar="N", help="Limit --by-hour to the last N hours")
    p_sh.add_argument("--since", type=float, default=None, metavar="TS", help="Return only shards completed at or after this unix timestamp")
    p_sh.add_argument("--minimal", action="store_true", help="Lightweight view: shard_id/caller/latency_ms/timestamp only")
    p_sh.add_argument("--caller", default=None, metavar="SUBSTR", help="Filter shards by caller_node_id substring (case-insensitive)")
    p_sh.add_argument("--layer-start", dest="layer_start", type=int, default=None, metavar="N", help="Filter shards where layer_start >= N")
    p_sh.add_argument("--layer-end", dest="layer_end", type=int, default=None, metavar="N", help="Filter shards where layer_end <= N")
    p_sh.add_argument("--min-latency", dest="min_latency", type=float, default=None, metavar="MS", help="Return only shards with latency_ms >= MS")
    p_sh.add_argument("--max-latency", dest="max_latency", type=float, default=None, metavar="MS", help="Return only shards with latency_ms <= MS")
    p_sh.add_argument("--min-count", dest="min_count", type=int, default=None, metavar="N", help="With --by-caller: suppress callers with fewer than N shards")
    p_sh.add_argument("--sort", default=None, help="Sort: count|latency for --by-caller; newest|oldest|latency_asc|latency_desc for main list")

    p_wait = sub.add_parser("wait-ready", help="Poll /ready until node is ready (for scripting)")
    p_wait.add_argument(
        "--timeout", type=float, default=120.0, help="Max seconds to wait (default: 120)"
    )
    p_wait.add_argument(
        "--interval", type=float, default=2.0, help="Poll interval in seconds (default: 2)"
    )

    p_infer = sub.add_parser("infer", help="Run inference against a loaded model")
    p_infer.add_argument("prompt", help="Input prompt")
    p_infer.add_argument(
        "--model",
        default="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        help="Model name (default: TinyLlama-1.1B)",
    )
    p_infer.add_argument(
        "--max-tokens", type=int, default=256, dest="max_tokens", help="Max tokens to generate"
    )
    p_infer.add_argument(
        "--stream", action="store_true", help="Stream tokens via SSE (POST /inference/stream)"
    )

    args = parser.parse_args()

    dispatch = {
        "status": _status,
        "version": _version,
        "network": _network,
        "network-health": _network_health,
        "network-peers": _network_peers,
        "peers-summary": _peers_summary,
        "peers": _peers,
        "metrics": _metrics,
        "models": _models,
        "credits": _credits,
        "jobs": _jobs,
        "job": _job,
        "workers": _workers,
        "pool-credits": _pool_credits,
        "config": _config,
        "config-set": _config_set,
        "node-stop": _node_stop,
        "peer": _peer,
        "peer-evict": _peer_evict,
        "peers-refresh": _peers_refresh,
        "tracker": _tracker,
        "history": _history,
        "rate-limit": _rate_limit,
        "shard-stats": _shard_stats,
        "infer-stats": _infer_stats,
        "config-schema": _config_schema,
        "shard-history": _shard_history,
        "diagnostics": _diagnostics,
        "wait-ready": _wait_ready,
        "infer": _infer,
    }
    # Nearly everything printed came from the server, and much of what the
    # server holds a laptop chose: its GPU's name, its stage's error text. A
    # terminal runs the escape sequences in them, so nothing written here
    # carries one but the screen clear this program writes itself (UI review,
    # 2026-11-08).
    sys.stdout, sys.stderr = _Printable(sys.stdout), _Printable(sys.stderr)
    try:
        dispatch[args.command](args)
    finally:
        sys.stdout, sys.stderr = sys.stdout.raw, sys.stderr.raw


class _Printable:
    """A text stream that drops control and format characters, newline and tab kept."""

    def __init__(self, raw: Any) -> None:
        self.raw = raw

    def write(self, text: str) -> int:
        self.raw.write("".join(
            c for c in text if c in "\n\t" or not unicodedata.category(c).startswith("C")))
        return len(text)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.raw, name)


if __name__ == "__main__":
    main()
