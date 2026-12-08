"""The node's shard statistics and history (split out of `server.py`, W25).

Read-only views over the ring buffers `server._state` keeps, read at call time."""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from daemon.api import server as srv

router = APIRouter()


@router.get("/shard/stats/summary")
async def shard_stats_summary(
    model: str | None = None,
    caller: str | None = None,
    since: float | None = None,
) -> dict[str, Any]:
    """One-shot shard stats summary: count, avg/p95/p99/min/max latency, top_caller, recent_window.
    ?model=SUBSTR, ?caller=SUBSTR, ?since=TS apply before aggregation."""
    shards = list(srv._state.shard_history)
    if since is not None:
        shards = [s for s in shards if (s.get("completed_at") or 0.0) >= since]
    if model is not None:
        model_lower = model.lower()
        shards = [s for s in shards if model_lower in (s.get("model_name") or "").lower()]
    if caller is not None:
        caller_lower = caller.lower()
        shards = [s for s in shards if caller_lower in (s.get("caller_node_id") or "").lower()]
    n = len(shards)
    latencies = sorted(s["latency_ms"] for s in shards if "latency_ms" in s)
    _n = len(latencies)
    avg = round(sum(latencies) / _n, 1) if _n else None
    p50 = round(latencies[min(int(_n * 0.50), _n - 1)], 1) if _n else None
    p95 = round(latencies[min(int(_n * 0.95), _n - 1)], 1) if _n else None
    p99 = round(latencies[min(int(_n * 0.99), _n - 1)], 1) if _n else None
    caller_counts: dict[str, int] = {}
    for s in shards:
        cid = s.get("caller_node_id") or "anonymous"
        caller_counts[cid] = caller_counts.get(cid, 0) + 1
    top_caller = max(caller_counts, key=lambda c: caller_counts[c]) if caller_counts else None
    model_counts: dict[str, int] = {}
    for s in shards:
        mn = s.get("model_name") or "unknown"
        model_counts[mn] = model_counts.get(mn, 0) + 1
    top_model = max(model_counts, key=lambda m: model_counts[m]) if model_counts else None
    recent_window = srv._state.shard_count
    return {
        "count": n,
        "avg_latency_ms": avg,
        "p50_latency_ms": p50,
        "p95_latency_ms": p95,
        "p99_latency_ms": p99,
        "min_latency_ms": round(latencies[0], 1) if _n else None,
        "max_latency_ms": round(latencies[-1], 1) if _n else None,
        "total_latency_ms": round(sum(latencies), 1) if latencies else None,
        "top_caller": top_caller,
        "top_model": top_model,
        "model_count": len(model_counts),
        "caller_count": len(caller_counts),
        "total_shards_served": recent_window,
        "model_filter": model,
        "caller_filter": caller,
        "since": since,
    }

@router.get("/shard/stats/by-caller")
async def shard_stats_by_caller(
    min_count: int | None = None,
    since: float | None = None,
    sort: str | None = None,
    model: str | None = None,
    caller: str | None = None,
) -> dict[str, Any]:
    """Aggregate shard stats per caller_node_id. Count + avg/p95/p99/min/max latency.
    ?min_count=N suppresses callers with fewer than N shards. ?since=TS filters by completed_at.
    ?sort=count|latency (default count desc; latency sorts by avg_latency_ms desc). ?model=SUBSTR filters by model_name. ?caller=SUBSTR filters to matching caller_node_id."""
    if sort is not None and sort not in ("count", "latency"):
        raise HTTPException(status_code=422, detail="sort must be 'count' or 'latency'")
    shards = list(srv._state.shard_history)
    if since is not None:
        shards = [s for s in shards if (s.get("completed_at") or 0.0) >= since]
    if model is not None:
        model_lower = model.lower()
        shards = [s for s in shards if model_lower in (s.get("model_name") or "").lower()]
    if caller is not None:
        caller_lower = caller.lower()
        shards = [s for s in shards if caller_lower in (s.get("caller_node_id") or "").lower()]
    caller_map: dict[str, dict[str, Any]] = {}
    for s in shards:
        cid = s.get("caller_node_id") or "anonymous"
        if cid not in caller_map:
            caller_map[cid] = {"caller_node_id": cid, "count": 0, "latencies": [], "models": {}}
        caller_map[cid]["count"] += 1
        if "latency_ms" in s:
            caller_map[cid]["latencies"].append(s["latency_ms"])
        smodel = s.get("model_name") or "unknown"
        caller_map[cid]["models"][smodel] = caller_map[cid]["models"].get(smodel, 0) + 1
    total_count = sum(e["count"] for e in caller_map.values())
    rows = []
    for entry in caller_map.values():
        if min_count is not None and entry["count"] < min_count:
            continue
        lats = sorted(entry["latencies"])
        _n = len(lats)
        tm = max(entry["models"], key=lambda m: entry["models"][m]) if entry["models"] else None
        rows.append({
            "caller_node_id": entry["caller_node_id"],
            "count": entry["count"],
            "count_pct": round(entry["count"] / total_count * 100, 1) if total_count else None,
            "model_count": len(entry["models"]),
            "top_model": tm,
            "avg_latency_ms": round(sum(lats) / _n, 1) if _n else None,
            "p50_latency_ms": round(lats[min(int(_n * 0.50), _n - 1)], 1) if _n else None,
            "p95_latency_ms": round(lats[min(int(_n * 0.95), _n - 1)], 1) if _n else None,
            "p99_latency_ms": round(lats[min(int(_n * 0.99), _n - 1)], 1) if _n else None,
            "min_latency_ms": round(lats[0], 1) if _n else None,
            "max_latency_ms": round(lats[-1], 1) if _n else None,
            "total_latency_ms": round(sum(lats), 1) if lats else None,
        })
    if sort == "latency":
        rows.sort(key=lambda r: (r["avg_latency_ms"] or 0.0), reverse=True)
    else:
        rows.sort(key=lambda r: r["count"], reverse=True)
    return {"callers": len(rows), "total_count": sum(r["count"] for r in rows), "rows": rows, "total_in_buffer": len(srv._state.shard_history), "since": since, "model_filter": model, "caller_filter": caller}

@router.get("/shard/stats/by-hour")
async def shard_stats_by_hour(
    hours: int | None = None,
    caller: str | None = None,
    model: str | None = None,
    since: float | None = None,
) -> dict[str, Any]:
    """Aggregate shard stats grouped by hour bucket (count + avg/p95 latency per hour).
    ?hours=N limits to the last N hours (relative to most recent shard). ?caller=SUBSTR filters by caller_node_id. ?model=SUBSTR filters by model_name. ?since=TS absolute timestamp cutoff."""
    all_shards = [s for s in srv._state.shard_history if s.get("completed_at") is not None]
    if since is not None:
        all_shards = [s for s in all_shards if s["completed_at"] >= since]
    if caller is not None:
        all_shards = [s for s in all_shards if caller.lower() in (s.get("caller_node_id") or "").lower()]
    if model is not None:
        model_lower = model.lower()
        all_shards = [s for s in all_shards if model_lower in (s.get("model_name") or "").lower()]
    if hours is not None and all_shards:
        latest_ts = max(s["completed_at"] for s in all_shards)
        cutoff = latest_ts - hours * 3600
        all_shards = [s for s in all_shards if s["completed_at"] >= cutoff]
    hour_map: dict[int, dict[str, Any]] = {}
    for s in all_shards:
        hour_ts = int(s["completed_at"] // 3600) * 3600
        if hour_ts not in hour_map:
            hour_map[hour_ts] = {"count": 0, "latencies": [], "callers": {}, "models": {}}
        hour_map[hour_ts]["count"] += 1
        if "latency_ms" in s:
            hour_map[hour_ts]["latencies"].append(s["latency_ms"])
        cid = s.get("caller_node_id") or "anonymous"
        hour_map[hour_ts]["callers"][cid] = hour_map[hour_ts]["callers"].get(cid, 0) + 1
        mn = s.get("model_name") or "unknown"
        hour_map[hour_ts]["models"][mn] = hour_map[hour_ts]["models"].get(mn, 0) + 1
    total_count = sum(v["count"] for v in hour_map.values())
    result = []
    for hour_ts in sorted(hour_map):
        lats = sorted(hour_map[hour_ts]["latencies"])
        _n = len(lats)
        cnt = hour_map[hour_ts]["count"]
        callers_h = hour_map[hour_ts]["callers"]
        tc = max(callers_h, key=lambda c: callers_h[c]) if callers_h else None
        models_h = hour_map[hour_ts]["models"]
        tm = max(models_h, key=lambda m: models_h[m]) if models_h else None
        result.append({
            "hour_ts": hour_ts,
            "count": cnt,
            "count_pct": round(cnt / total_count * 100, 1) if total_count else None,
            "caller_count": len(callers_h),
            "model_count": len(models_h),
            "top_caller": tc,
            "top_model": tm,
            "avg_latency_ms": round(sum(lats) / _n, 1) if _n else None,
            "p50_latency_ms": round(lats[min(int(_n * 0.50), _n - 1)], 1) if _n else None,
            "p95_latency_ms": round(lats[min(int(_n * 0.95), _n - 1)], 1) if _n else None,
            "p99_latency_ms": round(lats[min(int(_n * 0.99), _n - 1)], 1) if _n else None,
            "min_latency_ms": round(lats[0], 1) if _n else None,
            "max_latency_ms": round(lats[-1], 1) if _n else None,
            "total_latency_ms": round(sum(lats), 1) if lats else None,
        })
    return {"buckets": len(result), "total_count": sum(b["count"] for b in result), "hours": result, "total_in_buffer": len(srv._state.shard_history), "caller_filter": caller, "model_filter": model, "since": since}

@router.get("/shard/stats/by-layer")
async def shard_stats_by_layer(
    model: str | None = None,
    caller: str | None = None,
    since: float | None = None,
) -> dict[str, Any]:
    """Group shard history by layer range (layer_start, layer_end). Count + avg/p95 latency per range.
    ?model=SUBSTR filters to model_name substring. ?caller=SUBSTR filters to caller_node_id substring.
    ?since=TS filters to shards completed at or after this unix timestamp."""
    shards = list(srv._state.shard_history)
    if since is not None:
        shards = [s for s in shards if (s.get("completed_at") or 0.0) >= since]
    if model is not None:
        model_lower = model.lower()
        shards = [s for s in shards if model_lower in (s.get("model_name") or "").lower()]
    if caller is not None:
        caller_lower = caller.lower()
        shards = [s for s in shards if caller_lower in (s.get("caller_node_id") or "").lower()]
    range_map: dict[tuple[int | None, int | None], dict[str, Any]] = {}
    for s in shards:
        key = (s.get("layer_start"), s.get("layer_end"))
        if key not in range_map:
            range_map[key] = {"layer_start": key[0], "layer_end": key[1], "count": 0, "latencies": [], "callers": {}, "models": {}}
        range_map[key]["count"] += 1
        if "latency_ms" in s:
            range_map[key]["latencies"].append(s["latency_ms"])
        cid = s.get("caller_node_id") or "anonymous"
        range_map[key]["callers"][cid] = range_map[key]["callers"].get(cid, 0) + 1
        mn = s.get("model_name") or "unknown"
        range_map[key]["models"][mn] = range_map[key]["models"].get(mn, 0) + 1
    total_count = sum(e["count"] for e in range_map.values())
    rows = []
    for entry in range_map.values():
        lats = sorted(entry["latencies"])
        _n = len(lats)
        tc = max(entry["callers"], key=lambda c: entry["callers"][c]) if entry["callers"] else None
        tm = max(entry["models"], key=lambda m: entry["models"][m]) if entry["models"] else None
        rows.append({
            "layer_start": entry["layer_start"],
            "layer_end": entry["layer_end"],
            "count": entry["count"],
            "count_pct": round(entry["count"] / total_count * 100, 1) if total_count else None,
            "caller_count": len(entry["callers"]),
            "model_count": len(entry["models"]),
            "top_caller": tc,
            "top_model": tm,
            "avg_latency_ms": round(sum(lats) / _n, 1) if _n else None,
            "p50_latency_ms": round(lats[min(int(_n * 0.50), _n - 1)], 1) if _n else None,
            "p95_latency_ms": round(lats[min(int(_n * 0.95), _n - 1)], 1) if _n else None,
            "p99_latency_ms": round(lats[min(int(_n * 0.99), _n - 1)], 1) if _n else None,
            "min_latency_ms": round(lats[0], 1) if _n else None,
            "max_latency_ms": round(lats[-1], 1) if _n else None,
            "total_latency_ms": round(sum(lats), 1) if lats else None,
        })
    rows.sort(key=lambda r: (r["layer_start"] or 0, r["layer_end"] or 0))
    return {"ranges": len(rows), "total_count": sum(r["count"] for r in rows), "rows": rows, "total_in_buffer": len(srv._state.shard_history), "model_filter": model, "caller_filter": caller, "since": since}

@router.get("/shard/stats/by-model")
async def shard_stats_by_model(
    min_count: int | None = None,
    since: float | None = None,
    sort: str | None = None,
    model: str | None = None,
    caller: str | None = None,
) -> dict[str, Any]:
    """Group shard stats by model_name. Count + avg/p95/p99/min/max latency per model.
    ?caller=SUBSTR filters to caller_node_id substring (case-insensitive)."""
    if sort is not None and sort not in ("count", "latency"):
        raise HTTPException(status_code=422, detail="sort must be count or latency")
    shards = list(srv._state.shard_history)
    if since is not None:
        shards = [s for s in shards if (s.get("completed_at") or 0.0) >= since]
    if model is not None:
        model_lower = model.lower()
        shards = [s for s in shards if model_lower in (s.get("model_name") or "").lower()]
    if caller is not None:
        caller_lower = caller.lower()
        shards = [s for s in shards if caller_lower in (s.get("caller_node_id") or "").lower()]
    model_map: dict[str, dict[str, Any]] = {}
    for s in shards:
        m = s.get("model_name") or "unknown"
        if m not in model_map:
            model_map[m] = {"model": m, "count": 0, "latencies": [], "callers": {}}
        model_map[m]["count"] += 1
        if s.get("latency_ms") is not None:
            model_map[m]["latencies"].append(s["latency_ms"])
        cid = s.get("caller_node_id") or "anonymous"
        model_map[m]["callers"][cid] = model_map[m]["callers"].get(cid, 0) + 1
    total_count = sum(e["count"] for e in model_map.values())
    rows_sm: list[dict[str, Any]] = []
    for entry in model_map.values():
        if min_count is not None and entry["count"] < min_count:
            continue
        lats = sorted(entry["latencies"])
        _n = len(lats)
        tc = max(entry["callers"], key=lambda c: entry["callers"][c]) if entry["callers"] else None
        rows_sm.append({
            "model": entry["model"],
            "count": entry["count"],
            "count_pct": round(entry["count"] / total_count * 100, 1) if total_count else None,
            "caller_count": len(entry["callers"]),
            "top_caller": tc,
            "avg_latency_ms": round(sum(lats) / _n, 1) if _n else None,
            "p50_latency_ms": round(lats[min(int(_n * 0.50), _n - 1)], 1) if _n else None,
            "p95_latency_ms": round(lats[min(int(_n * 0.95), _n - 1)], 1) if _n else None,
            "p99_latency_ms": round(lats[min(int(_n * 0.99), _n - 1)], 1) if _n else None,
            "min_latency_ms": round(lats[0], 1) if _n else None,
            "max_latency_ms": round(lats[-1], 1) if _n else None,
            "total_latency_ms": round(sum(lats), 1) if lats else None,
        })
    if sort == "latency":
        rows_sm.sort(key=lambda r: (r["avg_latency_ms"] or 0.0), reverse=True)
    else:
        rows_sm.sort(key=lambda r: r["count"], reverse=True)
    return {"models": len(rows_sm), "total_count": sum(r["count"] for r in rows_sm), "rows": rows_sm, "total_in_buffer": len(srv._state.shard_history), "since": since, "model_filter": model, "caller_filter": caller}

@router.get("/shard/stats")
async def shard_stats(
    model: str | None = None,
    caller: str | None = None,
    since: float | None = None,
) -> dict[str, Any]:
    """Return shard execution statistics (total requests served as a pipeline worker).
    ?model=SUBSTR, ?caller=SUBSTR, ?since=TS filter the ring buffer for recent_ stats; all-time stats remain global."""
    avg = (
        round(srv._state.shard_total_latency_ms / srv._state.shard_count, 1)
        if srv._state.shard_count > 0
        else None
    )
    ring = list(srv._state.shard_history)
    if since is not None:
        ring = [s for s in ring if (s.get("completed_at") or 0.0) >= since]
    if model is not None:
        model_lower = model.lower()
        ring = [s for s in ring if model_lower in (s.get("model_name") or "").lower()]
    if caller is not None:
        caller_lower = caller.lower()
        ring = [s for s in ring if caller_lower in (s.get("caller_node_id") or "").lower()]
    recent = sorted(s["latency_ms"] for s in ring if "latency_ms" in s)
    _n = len(recent)
    recent_avg = round(sum(recent) / _n, 1) if _n else None
    p50 = round(recent[min(int(_n * 0.50), _n - 1)], 1) if _n else None
    p95 = round(recent[min(int(_n * 0.95), _n - 1)], 1) if _n else None
    p99 = round(recent[min(int(_n * 0.99), _n - 1)], 1) if _n else None
    caller_count = len({s.get("caller_node_id") for s in ring if s.get("caller_node_id")})
    ss_model_counts: dict[str, int] = {}
    ss_caller_counts: dict[str, int] = {}
    for s in ring:
        mn = s.get("model_name") or "unknown"
        ss_model_counts[mn] = ss_model_counts.get(mn, 0) + 1
        cid = s.get("caller_node_id") or "anonymous"
        ss_caller_counts[cid] = ss_caller_counts.get(cid, 0) + 1
    ss_top_model = max(ss_model_counts, key=lambda m: ss_model_counts[m]) if ss_model_counts else None
    ss_top_caller = max(ss_caller_counts, key=lambda c: ss_caller_counts[c]) if ss_caller_counts else None
    return {
        "total_shards_served": srv._state.shard_count,
        "avg_latency_ms": avg,
        "total_latency_ms": round(srv._state.shard_total_latency_ms, 1),
        "recent_avg_latency_ms": recent_avg,
        "recent_p50_latency_ms": p50,
        "recent_min_latency_ms": round(recent[0], 1) if _n else None,
        "recent_max_latency_ms": round(recent[-1], 1) if _n else None,
        "recent_p95_latency_ms": p95,
        "recent_p99_latency_ms": p99,
        "recent_total_latency_ms": round(sum(recent), 1) if recent else None,
        "recent_window": _n,
        "caller_count": caller_count,
        "model_count": len(ss_model_counts),
        "top_model": ss_top_model,
        "top_caller": ss_top_caller,
        "model_filter": model,
        "caller_filter": caller,
        "since": since,
    }

@router.get("/shard/history/minimal")
async def shard_history_minimal(
    limit: int = 20,
    model: str | None = None,
    caller: str | None = None,
    since: float | None = None,
) -> dict[str, Any]:
    """Lightweight shard list: shard_id, caller_node_id, latency_ms, timestamp only."""
    cap = min(max(1, limit), 50)
    shards = list(srv._state.shard_history)
    if since is not None:
        shards = [s for s in shards if (s.get("completed_at") or 0.0) >= since]
    if model is not None:
        model_lower = model.lower()
        shards = [s for s in shards if model_lower in (s.get("model_name") or "").lower()]
    if caller is not None:
        caller_lower = caller.lower()
        shards = [s for s in shards if caller_lower in (s.get("caller_node_id") or "").lower()]
    rows = []
    for s in reversed(shards):
        rows.append({
            "shard_id": s.get("shard_id"),
            "caller_node_id": s.get("caller_node_id"),
            "latency_ms": s.get("latency_ms"),
            "timestamp": s.get("completed_at"),
        })
        if len(rows) >= cap:
            break
    return {"count": len(rows), "shards": rows, "model_filter": model, "caller_filter": caller, "since": since}

@router.get("/shard/history/export")
async def shard_history_export(
    model: str | None = None,
    caller: str | None = None,
    since: float | None = None,
) -> StreamingResponse:
    """Export full shard ring buffer as NDJSON (oldest first). For log ingestion.
    ?model=SUBSTR, ?caller=SUBSTR, ?since=TS filter before export."""
    rows = list(srv._state.shard_history)
    if since is not None:
        rows = [s for s in rows if (s.get("completed_at") or 0.0) >= since]
    if model is not None:
        model_lower = model.lower()
        rows = [s for s in rows if model_lower in (s.get("model_name") or "").lower()]
    if caller is not None:
        caller_lower = caller.lower()
        rows = [s for s in rows if caller_lower in (s.get("caller_node_id") or "").lower()]
    lines = (json.dumps(row) + "\n" for row in rows)
    return StreamingResponse(
        lines,
        media_type="application/x-ndjson",
        headers={"Content-Disposition": "inline; filename=shard_history.ndjson"},
    )

@router.get("/shard/history/by-hour")
async def shard_history_by_hour(
    hours: int | None = None,
    caller: str | None = None,
    model: str | None = None,
    since: float | None = None,
) -> dict[str, Any]:
    """Group shard ring buffer by hour bucket (unix ts floored to 3600s). Oldest-first.
    ?hours=N limits to the last N hours (relative to most recent shard timestamp).
    ?caller=SUBSTR filters to matching caller_node_id before bucketing. ?model=SUBSTR filters by model_name. ?since=TS absolute timestamp cutoff."""
    all_shards = [s for s in srv._state.shard_history if s.get("completed_at") is not None]
    if since is not None:
        all_shards = [s for s in all_shards if s["completed_at"] >= since]
    if caller is not None:
        all_shards = [s for s in all_shards if caller.lower() in (s.get("caller_node_id") or "").lower()]
    if model is not None:
        model_lower = model.lower()
        all_shards = [s for s in all_shards if model_lower in (s.get("model_name") or "").lower()]
    if hours is not None and all_shards:
        latest_ts = max(s["completed_at"] for s in all_shards)
        cutoff = latest_ts - hours * 3600
        all_shards = [s for s in all_shards if s["completed_at"] >= cutoff]
    buckets: dict[int, dict[str, Any]] = {}
    for s in all_shards:
        ts = s["completed_at"]
        hour_ts = int(ts) - (int(ts) % 3600)
        if hour_ts not in buckets:
            buckets[hour_ts] = {"hour_ts": hour_ts, "count": 0, "latencies": [], "callers": {}, "models": {}}
        buckets[hour_ts]["count"] += 1
        if "latency_ms" in s:
            buckets[hour_ts]["latencies"].append(s["latency_ms"])
        cid = s.get("caller_node_id") or "anonymous"
        buckets[hour_ts]["callers"][cid] = buckets[hour_ts]["callers"].get(cid, 0) + 1
        mn = s.get("model_name") or "unknown"
        buckets[hour_ts]["models"][mn] = buckets[hour_ts]["models"].get(mn, 0) + 1
    total_count = sum(b["count"] for b in buckets.values())
    result = []
    for hour_ts in sorted(buckets):
        b = buckets[hour_ts]
        lats = sorted(b["latencies"])
        _n = len(lats)
        callers_b = b["callers"]
        tc = max(callers_b, key=lambda c: callers_b[c]) if callers_b else None
        models_b = b["models"]
        tm = max(models_b, key=lambda m: models_b[m]) if models_b else None
        result.append({
            "hour_ts": hour_ts,
            "count": b["count"],
            "count_pct": round(b["count"] / total_count * 100, 1) if total_count else None,
            "caller_count": len(callers_b),
            "model_count": len(models_b),
            "top_caller": tc,
            "top_model": tm,
            "avg_latency_ms": round(sum(lats) / _n, 1) if _n else None,
            "p50_latency_ms": round(lats[min(int(_n * 0.50), _n - 1)], 1) if _n else None,
            "p95_latency_ms": round(lats[min(int(_n * 0.95), _n - 1)], 1) if _n else None,
            "p99_latency_ms": round(lats[min(int(_n * 0.99), _n - 1)], 1) if _n else None,
            "min_latency_ms": round(lats[0], 1) if _n else None,
            "max_latency_ms": round(lats[-1], 1) if _n else None,
            "total_latency_ms": round(sum(lats), 1) if lats else None,
        })
    return {"buckets": len(result), "total_count": sum(b["count"] for b in result), "hours": result, "total_in_buffer": len(srv._state.shard_history), "caller_filter": caller, "model_filter": model, "since": since}

@router.get("/shard/history/by-caller")
async def shard_history_by_caller(
    min_count: int | None = None,
    since: float | None = None,
    sort: str | None = None,
    model: str | None = None,
    caller: str | None = None,
) -> dict[str, Any]:
    """Group shard ring buffer by caller_node_id (count + avg/p95/p99/min/max latency). Sorted by count desc.
    ?min_count=N suppresses callers with fewer than N shards. ?since=TS filters by completed_at.
    ?sort=count|latency (default count desc; latency sorts by avg_latency_ms desc).
    ?model=SUBSTR filters to model_name substring (case-insensitive). ?caller=SUBSTR filters to caller_node_id substring."""
    if sort is not None and sort not in ("count", "latency"):
        raise HTTPException(status_code=422, detail="sort must be 'count' or 'latency'")
    shards = list(srv._state.shard_history)
    if since is not None:
        shards = [s for s in shards if (s.get("completed_at") or 0.0) >= since]
    if model is not None:
        model_lower = model.lower()
        shards = [s for s in shards if model_lower in (s.get("model_name") or "").lower()]
    if caller is not None:
        caller_lower = caller.lower()
        shards = [s for s in shards if caller_lower in (s.get("caller_node_id") or "").lower()]
    caller_map: dict[str, dict[str, Any]] = {}
    for s in shards:
        cid = s.get("caller_node_id") or "unknown"
        if cid not in caller_map:
            caller_map[cid] = {"caller_node_id": cid, "count": 0, "latencies": [], "models": {}}
        caller_map[cid]["count"] += 1
        if "latency_ms" in s:
            caller_map[cid]["latencies"].append(s["latency_ms"])
        smodel = s.get("model_name") or "unknown"
        caller_map[cid]["models"][smodel] = caller_map[cid]["models"].get(smodel, 0) + 1
    total_count = sum(e["count"] for e in caller_map.values())
    rows = []
    for entry in caller_map.values():
        if min_count is not None and entry["count"] < min_count:
            continue
        lats = sorted(entry["latencies"])
        _n = len(lats)
        tm = max(entry["models"], key=lambda m: entry["models"][m]) if entry["models"] else None
        rows.append({
            "caller_node_id": entry["caller_node_id"],
            "count": entry["count"],
            "count_pct": round(entry["count"] / total_count * 100, 1) if total_count else None,
            "model_count": len(entry["models"]),
            "top_model": tm,
            "avg_latency_ms": round(sum(lats) / _n, 1) if _n else None,
            "p50_latency_ms": round(lats[min(int(_n * 0.50), _n - 1)], 1) if _n else None,
            "p95_latency_ms": round(lats[min(int(_n * 0.95), _n - 1)], 1) if _n else None,
            "p99_latency_ms": round(lats[min(int(_n * 0.99), _n - 1)], 1) if _n else None,
            "min_latency_ms": round(lats[0], 1) if _n else None,
            "max_latency_ms": round(lats[-1], 1) if _n else None,
            "total_latency_ms": round(sum(lats), 1) if lats else None,
        })
    if sort == "latency":
        rows.sort(key=lambda r: (r["avg_latency_ms"] or 0.0), reverse=True)
    else:
        rows.sort(key=lambda r: r["count"], reverse=True)
    return {"callers": len(rows), "total_count": sum(r["count"] for r in rows), "rows": rows, "total_in_buffer": len(srv._state.shard_history), "since": since, "model_filter": model, "caller_filter": caller}

@router.get("/shard/history/by-model")
async def shard_history_by_model(
    min_count: int | None = None,
    since: float | None = None,
    sort: str | None = None,
    model: str | None = None,
    caller: str | None = None,
) -> dict[str, Any]:
    """Group shard history by model_name. Count + avg/p95/p99/min/max latency per model.
    ?caller=SUBSTR filters to caller_node_id substring (case-insensitive)."""
    if sort is not None and sort not in ("count", "latency"):
        raise HTTPException(status_code=422, detail="sort must be count or latency")
    shards = list(srv._state.shard_history)
    if since is not None:
        shards = [s for s in shards if (s.get("completed_at") or 0.0) >= since]
    if model is not None:
        model_lower = model.lower()
        shards = [s for s in shards if model_lower in (s.get("model_name") or "").lower()]
    if caller is not None:
        caller_lower = caller.lower()
        shards = [s for s in shards if caller_lower in (s.get("caller_node_id") or "").lower()]
    model_map: dict[str, dict[str, Any]] = {}
    for s in shards:
        m = s.get("model_name") or "unknown"
        if m not in model_map:
            model_map[m] = {"model": m, "count": 0, "latencies": [], "callers": {}}
        model_map[m]["count"] += 1
        if s.get("latency_ms") is not None:
            model_map[m]["latencies"].append(s["latency_ms"])
        cid = s.get("caller_node_id") or "anonymous"
        model_map[m]["callers"][cid] = model_map[m]["callers"].get(cid, 0) + 1
    total_count = sum(e["count"] for e in model_map.values())
    rows: list[dict[str, Any]] = []
    for entry in model_map.values():
        if min_count is not None and entry["count"] < min_count:
            continue
        lats = sorted(entry["latencies"])
        _n = len(lats)
        tc = max(entry["callers"], key=lambda c: entry["callers"][c]) if entry["callers"] else None
        rows.append({
            "model": entry["model"],
            "count": entry["count"],
            "count_pct": round(entry["count"] / total_count * 100, 1) if total_count else None,
            "caller_count": len(entry["callers"]),
            "top_caller": tc,
            "avg_latency_ms": round(sum(lats) / _n, 1) if _n else None,
            "p50_latency_ms": round(lats[min(int(_n * 0.50), _n - 1)], 1) if _n else None,
            "p95_latency_ms": round(lats[min(int(_n * 0.95), _n - 1)], 1) if _n else None,
            "p99_latency_ms": round(lats[min(int(_n * 0.99), _n - 1)], 1) if _n else None,
            "min_latency_ms": round(lats[0], 1) if _n else None,
            "max_latency_ms": round(lats[-1], 1) if _n else None,
            "total_latency_ms": round(sum(lats), 1) if lats else None,
        })
    if sort == "latency":
        rows.sort(key=lambda r: (r["avg_latency_ms"] or 0.0), reverse=True)
    else:
        rows.sort(key=lambda r: r["count"], reverse=True)
    return {"models": len(rows), "total_count": sum(r["count"] for r in rows), "rows": rows, "total_in_buffer": len(srv._state.shard_history), "since": since, "model_filter": model, "caller_filter": caller}

@router.get("/shard/history")
async def shard_history(
    limit: int = 50,
    since: float | None = None,
    caller: str | None = None,
    model: str | None = None,
    layer_start: int | None = None,
    layer_end: int | None = None,
    min_latency: float | None = None,
    max_latency: float | None = None,
    sort: str = "newest",
) -> dict[str, Any]:
    """Ring buffer of recent shard executions. Default: newest first.
    Filters: ?since, ?caller, ?model=SUBSTR, ?layer_start, ?layer_end, ?min_latency, ?max_latency.
    ?sort=newest|oldest|latency_asc|latency_desc."""
    if sort not in ("newest", "oldest", "latency_asc", "latency_desc"):
        raise HTTPException(status_code=422, detail="sort must be one of: newest, oldest, latency_asc, latency_desc")
    shards = list(srv._state.shard_history)
    if since is not None:
        shards = [s for s in shards if (s.get("completed_at") or 0.0) >= since]
    if caller is not None:
        shards = [s for s in shards if caller.lower() in (s.get("caller_node_id") or "").lower()]
    if model is not None:
        model_lower = model.lower()
        shards = [s for s in shards if model_lower in (s.get("model_name") or "").lower()]
    if layer_start is not None:
        shards = [s for s in shards if (s.get("layer_start") or 0) >= layer_start]
    if layer_end is not None:
        shards = [s for s in shards if (s.get("layer_end") or 0) <= layer_end]
    if min_latency is not None:
        shards = [s for s in shards if (s.get("latency_ms") or 0.0) >= min_latency]
    if max_latency is not None:
        shards = [s for s in shards if s.get("latency_ms") is not None and s["latency_ms"] <= max_latency]
    limit = max(1, min(limit, 50))
    if sort == "newest":
        shards = list(reversed(shards))
    elif sort == "oldest":
        pass
    elif sort == "latency_asc":
        shards = sorted(shards, key=lambda s: s.get("latency_ms") or 0.0)
    elif sort == "latency_desc":
        shards = sorted(shards, key=lambda s: s.get("latency_ms") or 0.0, reverse=True)
    sh_model_counts: dict[str, int] = {}
    sh_caller_counts: dict[str, int] = {}
    for s in shards:
        mn = s.get("model_name") or "unknown"
        sh_model_counts[mn] = sh_model_counts.get(mn, 0) + 1
        cid = s.get("caller_node_id") or "anonymous"
        sh_caller_counts[cid] = sh_caller_counts.get(cid, 0) + 1
    sh_top_model = max(sh_model_counts, key=lambda m: sh_model_counts[m]) if sh_model_counts else None
    sh_top_caller = max(sh_caller_counts, key=lambda c: sh_caller_counts[c]) if sh_caller_counts else None
    rows = shards[:limit]
    return {
        "count": len(rows),
        "total_in_buffer": len(srv._state.shard_history),
        "top_model": sh_top_model,
        "top_caller": sh_top_caller,
        "shards": rows,
    }
