"""The node's inference statistics and history (split out of `server.py`, W25).

Read-only views over the ring buffers `server._state` keeps, read at call time."""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse

from daemon.api import server as srv
from daemon.config import Settings, get_settings

router = APIRouter()


@router.get("/inference/stats")
async def inference_stats(
    model: str | None = None,
    caller: str | None = None,
    since: float | None = None,
) -> dict[str, Any]:
    """Aggregate analytics over the inference ring buffer. ?model=SUBSTR scopes to a model subset.
    ?caller=SUBSTR filters to caller_node_id substring. ?since=TS filters to jobs completed >= TS."""
    jobs = list(srv._state.inference_history)
    if since is not None:
        jobs = [j for j in jobs if (j.get("timestamp") or j.get("completed_at") or 0.0) >= since]
    if model is not None:
        jobs = [j for j in jobs if model.lower() in (j.get("model_name") or "").lower()]
    if caller is not None:
        caller_lower = caller.lower()
        jobs = [j for j in jobs if caller_lower in (j.get("caller_node_id") or "").lower()]
    if not jobs:
        return {
            "count": 0,
            "model_filter": model,
            "caller_filter": caller,
            "since": since,
            "avg_latency_ms": None,
            "p50_latency_ms": None,
            "p95_latency_ms": None,
            "p99_latency_ms": None,
            "min_latency_ms": None,
            "max_latency_ms": None,
            "total_latency_ms": None,
            "model_count": 0,
            "caller_count": 0,
            "jobs_by_model": {},
            "jobs_by_caller": {},
            "jobs_by_status": {"passed": 0, "failed": 0, "unchecked": 0},
            "top_model": None,
            "top_caller": None,
            "spot_check_count": 0,
            "spot_check_pass_rate": None,
        }
    latencies = sorted(j["latency_ms"] for j in jobs if "latency_ms" in j)
    n = len(latencies)
    avg = round(sum(latencies) / n, 1) if n else None
    p50 = round(latencies[int(n * 0.5)], 1) if n else None
    p95 = round(latencies[min(int(n * 0.95), n - 1)], 1) if n else None
    p99 = round(latencies[min(int(n * 0.99), n - 1)], 1) if n else None
    by_model: dict[str, int] = {}
    by_caller: dict[str, int] = {}
    for j in jobs:
        mname = j.get("model_name") or "unknown"
        by_model[mname] = by_model.get(mname, 0) + 1
        cid = j.get("caller_node_id") or "anonymous"
        by_caller[cid] = by_caller.get(cid, 0) + 1
    checked = [j for j in jobs if j.get("spot_check_passed") is not None]
    passed = sum(1 for j in checked if j["spot_check_passed"])
    pass_rate = round(passed / len(checked), 4) if checked else None
    jobs_by_status: dict[str, int] = {"passed": 0, "failed": 0, "unchecked": 0}
    for j in jobs:
        v = j.get("spot_check_passed")
        key = "passed" if v is True else "failed" if v is False else "unchecked"
        jobs_by_status[key] += 1
    top_model = max(by_model, key=lambda m: by_model[m]) if by_model else None
    top_caller = max(by_caller, key=lambda c: by_caller[c]) if by_caller else None
    return {
        "count": len(jobs),
        "model_filter": model,
        "caller_filter": caller,
        "since": since,
        "avg_latency_ms": avg,
        "p50_latency_ms": p50,
        "p95_latency_ms": p95,
        "p99_latency_ms": p99,
        "min_latency_ms": round(latencies[0], 1) if n else None,
        "max_latency_ms": round(latencies[-1], 1) if n else None,
        "total_latency_ms": round(sum(latencies), 1) if latencies else None,
        "jobs_by_model": by_model,
        "jobs_by_caller": by_caller,
        "jobs_by_status": jobs_by_status,
        "model_count": len(by_model),
        "caller_count": len(by_caller),
        "top_model": top_model,
        "top_caller": top_caller,
        "spot_check_count": len(checked),
        "spot_check_pass_rate": pass_rate,
    }

@router.get("/inference/stats/summary")
async def inference_stats_summary(
    model: str | None = None,
    caller: str | None = None,
    since: float | None = None,
) -> dict[str, Any]:
    """One-shot summary: count, avg/p50/p95/p99 latency, top_model, spot_check_pass_rate, active_callers.
    ?model=SUBSTR, ?caller=SUBSTR, ?since=TS apply before aggregation."""
    jobs = list(srv._state.inference_history)
    if since is not None:
        jobs = [j for j in jobs if (j.get("timestamp") or j.get("completed_at") or 0.0) >= since]
    if model is not None:
        model_lower = model.lower()
        jobs = [j for j in jobs if model_lower in (j.get("model_name") or j.get("model") or "").lower()]
    if caller is not None:
        caller_lower = caller.lower()
        jobs = [j for j in jobs if caller_lower in (j.get("caller_node_id") or "").lower()]
    n = len(jobs)
    latencies = sorted(j["latency_ms"] for j in jobs if "latency_ms" in j)
    _n = len(latencies)
    avg = round(sum(latencies) / _n, 1) if _n else None
    p50 = round(latencies[min(int(_n * 0.50), _n - 1)], 1) if _n else None
    p95 = round(latencies[min(int(_n * 0.95), _n - 1)], 1) if _n else None
    p99 = round(latencies[min(int(_n * 0.99), _n - 1)], 1) if _n else None
    model_counts: dict[str, int] = {}
    checked = [j for j in jobs if j.get("spot_check_passed") is not None]
    passed = sum(1 for j in checked if j.get("spot_check_passed") is True)
    pass_rate = round(passed / len(checked), 4) if checked else None
    active_callers = len(srv._state.rate_limiter.all_callers()) if srv._state.rate_limiter else 0
    for j in jobs:
        model_name = j.get("model") or j.get("model_name") or "unknown"
        model_counts[model_name] = model_counts.get(model_name, 0) + 1
    top_model = max(model_counts, key=lambda m: model_counts[m]) if model_counts else None
    caller_counts: dict[str, int] = {}
    for j in jobs:
        cid = j.get("caller_node_id") or "anonymous"
        caller_counts[cid] = caller_counts.get(cid, 0) + 1
    top_caller = max(caller_counts, key=lambda c: caller_counts[c]) if caller_counts else None
    sum_jobs_by_status: dict[str, int] = {"passed": 0, "failed": 0, "unchecked": 0}
    for j in jobs:
        v = j.get("spot_check_passed")
        sk = "passed" if v is True else "failed" if v is False else "unchecked"
        sum_jobs_by_status[sk] += 1
    return {
        "count": n,
        "avg_latency_ms": avg,
        "p50_latency_ms": p50,
        "p95_latency_ms": p95,
        "p99_latency_ms": p99,
        "min_latency_ms": round(latencies[0], 1) if _n else None,
        "max_latency_ms": round(latencies[-1], 1) if _n else None,
        "total_latency_ms": round(sum(latencies), 1) if latencies else None,
        "spot_check_pass_rate": pass_rate,
        "spot_check_count": len(checked),
        "top_model": top_model,
        "top_caller": top_caller,
        "model_count": len(model_counts),
        "caller_count": len(caller_counts),
        "active_callers": active_callers,
        "jobs_by_status": sum_jobs_by_status,
        "model_filter": model,
        "caller_filter": caller,
        "since": since,
    }

@router.get("/inference/stats/by-status")
async def inference_stats_by_status(
    since: float | None = None,
    model: str | None = None,
    caller: str | None = None,
) -> dict[str, Any]:
    """Aggregate count + avg/p95 latency grouped by spot-check status (passed/failed/unchecked).
    ?since=TS filters by timestamp. ?model=SUBSTR scopes to matching model names. ?caller=SUBSTR filters by caller_node_id."""
    jobs = list(srv._state.inference_history)
    if since is not None:
        jobs = [j for j in jobs if (j.get("timestamp") or j.get("completed_at") or 0.0) >= since]
    if model is not None:
        jobs = [j for j in jobs if model.lower() in (j.get("model_name") or j.get("model") or "").lower()]
    if caller is not None:
        caller_lower = caller.lower()
        jobs = [j for j in jobs if caller_lower in (j.get("caller_node_id") or "").lower()]
    buckets: dict[str, dict[str, Any]] = {
        "passed": {"count": 0, "latencies": [], "models": {}, "callers": {}},
        "failed": {"count": 0, "latencies": [], "models": {}, "callers": {}},
        "unchecked": {"count": 0, "latencies": [], "models": {}, "callers": {}},
    }
    for j in jobs:
        v = j.get("spot_check_passed")
        key = "passed" if v is True else "failed" if v is False else "unchecked"
        buckets[key]["count"] += 1
        if "latency_ms" in j:
            buckets[key]["latencies"].append(j["latency_ms"])
        mn = j.get("model_name") or j.get("model") or "unknown"
        buckets[key]["models"][mn] = buckets[key]["models"].get(mn, 0) + 1
        cid = j.get("caller_node_id") or "anonymous"
        buckets[key]["callers"][cid] = buckets[key]["callers"].get(cid, 0) + 1

    def _spct(lats: list[float], pct: float) -> float | None:
        s = sorted(lats)
        n = len(s)
        return round(s[min(int(n * pct), n - 1)], 1) if n else None

    total = sum(b["count"] for b in buckets.values())
    rows = []
    for status, b in buckets.items():
        lats = b["latencies"]
        cnt = b["count"]
        tm = max(b["models"], key=lambda m: b["models"][m]) if b["models"] else None
        tc = max(b["callers"], key=lambda c: b["callers"][c]) if b["callers"] else None
        rows.append({
            "status": status,
            "count": cnt,
            "count_pct": round(cnt / total * 100, 1) if total else None,
            "caller_count": len(b["callers"]),
            "model_count": len(b["models"]),
            "top_model": tm,
            "top_caller": tc,
            "avg_latency_ms": round(sum(lats) / len(lats), 1) if lats else None,
            "p50_latency_ms": _spct(lats, 0.50),
            "p95_latency_ms": _spct(lats, 0.95),
            "p99_latency_ms": _spct(lats, 0.99),
            "min_latency_ms": round(min(lats), 1) if lats else None,
            "max_latency_ms": round(max(lats), 1) if lats else None,
            "total_latency_ms": round(sum(lats), 1) if lats else None,
        })
    return {"total": total, "rows": rows, "total_in_buffer": len(srv._state.inference_history), "since": since, "model_filter": model, "caller_filter": caller}

@router.get("/inference/stats/by-caller")
async def inference_stats_by_caller(
    min_count: int | None = None,
    since: float | None = None,
    sort: str | None = None,
    model: str | None = None,
    caller: str | None = None,
) -> dict[str, Any]:
    """Aggregate inference stats per caller_node_id. Count + avg/p95/p99/min/max latency.
    ?min_count=N suppresses callers with fewer than N jobs. ?since=TS filters by timestamp.
    ?sort=count|latency (default count desc; latency sorts by avg_latency_ms desc). ?model=SUBSTR filters by model_name. ?caller=SUBSTR filters to caller_node_id substring."""
    if sort is not None and sort not in ("count", "latency"):
        raise HTTPException(status_code=422, detail="sort must be 'count' or 'latency'")
    jobs = list(srv._state.inference_history)
    if since is not None:
        jobs = [j for j in jobs if (j.get("timestamp") or j.get("completed_at") or 0.0) >= since]
    if model is not None:
        model_lower = model.lower()
        jobs = [j for j in jobs if model_lower in (j.get("model_name") or j.get("model") or "").lower()]
    if caller is not None:
        caller_lower = caller.lower()
        jobs = [j for j in jobs if caller_lower in (j.get("caller_node_id") or "").lower()]
    caller_map: dict[str, dict[str, Any]] = {}
    for j in jobs:
        cid = j.get("caller_node_id") or "anonymous"
        if cid not in caller_map:
            caller_map[cid] = {"caller_node_id": cid, "count": 0, "latencies": [], "models": {}, "sc_total": 0, "sc_passed": 0}
        caller_map[cid]["count"] += 1
        if "latency_ms" in j:
            caller_map[cid]["latencies"].append(j["latency_ms"])
        jmodel = j.get("model_name") or j.get("model") or "unknown"
        caller_map[cid]["models"][jmodel] = caller_map[cid]["models"].get(jmodel, 0) + 1
        sc = j.get("spot_check_passed")
        if sc is not None:
            caller_map[cid]["sc_total"] += 1
            if sc is True:
                caller_map[cid]["sc_passed"] += 1
    total_count = sum(e["count"] for e in caller_map.values())
    rows = []
    for entry in caller_map.values():
        if min_count is not None and entry["count"] < min_count:
            continue
        lats = sorted(entry["latencies"])
        _n = len(lats)
        tm = max(entry["models"], key=lambda m: entry["models"][m]) if entry["models"] else None
        sc_total = entry["sc_total"]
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
            "spot_check_count": sc_total,
            "spot_check_pass_rate": round(entry["sc_passed"] / sc_total, 4) if sc_total else None,
        })
    if sort == "latency":
        rows.sort(key=lambda r: (r["avg_latency_ms"] or 0.0), reverse=True)
    else:
        rows.sort(key=lambda r: r["count"], reverse=True)
    return {"callers": len(rows), "total_count": sum(r["count"] for r in rows), "rows": rows, "total_in_buffer": len(srv._state.inference_history), "since": since, "model_filter": model, "caller_filter": caller}

@router.get("/inference/stats/by-node")
async def inference_stats_by_node(
    min_count: int | None = None,
    since: float | None = None,
    sort: str | None = None,
    model: str | None = None,
    caller: str | None = None,
) -> dict[str, Any]:
    """Aggregate inference stats per pipeline node (from node_path). Count + avg/p95/p99/min/max latency.
    ?min_count=N suppresses nodes with fewer than N appearances. ?since=TS filters by timestamp.
    ?sort=count|latency (default count desc; latency sorts by avg_latency_ms desc). ?model=SUBSTR filters by model_name.
    ?caller=SUBSTR filters to caller_node_id substring (case-insensitive)."""
    if sort is not None and sort not in ("count", "latency"):
        raise HTTPException(status_code=422, detail="sort must be 'count' or 'latency'")
    jobs = list(srv._state.inference_history)
    if since is not None:
        jobs = [j for j in jobs if (j.get("timestamp") or j.get("completed_at") or 0.0) >= since]
    if model is not None:
        model_lower = model.lower()
        jobs = [j for j in jobs if model_lower in (j.get("model_name") or j.get("model") or "").lower()]
    if caller is not None:
        caller_lower = caller.lower()
        jobs = [j for j in jobs if caller_lower in (j.get("caller_node_id") or "").lower()]
    node_map: dict[str, dict[str, Any]] = {}
    for j in jobs:
        jmodel = j.get("model_name") or j.get("model") or "unknown"
        jcaller = j.get("caller_node_id") or "anonymous"
        jsc = j.get("spot_check_passed")
        for nid in (j.get("node_path") or []):
            key = nid or "unknown"
            if key not in node_map:
                node_map[key] = {"node_id": key, "count": 0, "latencies": [], "models": {}, "callers": {}, "sc_total": 0, "sc_passed": 0}
            node_map[key]["count"] += 1
            if "latency_ms" in j:
                node_map[key]["latencies"].append(j["latency_ms"])
            node_map[key]["models"][jmodel] = node_map[key]["models"].get(jmodel, 0) + 1
            node_map[key]["callers"][jcaller] = node_map[key]["callers"].get(jcaller, 0) + 1
            if jsc is not None:
                node_map[key]["sc_total"] += 1
                if jsc is True:
                    node_map[key]["sc_passed"] += 1
    total_count = sum(e["count"] for e in node_map.values())
    rows = []
    for entry in node_map.values():
        if min_count is not None and entry["count"] < min_count:
            continue
        lats = sorted(entry["latencies"])
        _n = len(lats)
        tm = max(entry["models"], key=lambda m: entry["models"][m]) if entry["models"] else None
        tc = max(entry["callers"], key=lambda c: entry["callers"][c]) if entry["callers"] else None
        sc_total = entry["sc_total"]
        rows.append({
            "node_id": entry["node_id"],
            "count": entry["count"],
            "count_pct": round(entry["count"] / total_count * 100, 1) if total_count else None,
            "caller_count": len(entry["callers"]),
            "model_count": len(entry["models"]),
            "top_model": tm,
            "top_caller": tc,
            "avg_latency_ms": round(sum(lats) / _n, 1) if _n else None,
            "p50_latency_ms": round(lats[min(int(_n * 0.50), _n - 1)], 1) if _n else None,
            "p95_latency_ms": round(lats[min(int(_n * 0.95), _n - 1)], 1) if _n else None,
            "p99_latency_ms": round(lats[min(int(_n * 0.99), _n - 1)], 1) if _n else None,
            "min_latency_ms": round(lats[0], 1) if _n else None,
            "max_latency_ms": round(lats[-1], 1) if _n else None,
            "total_latency_ms": round(sum(lats), 1) if lats else None,
            "spot_check_count": sc_total,
            "spot_check_pass_rate": round(entry["sc_passed"] / sc_total, 4) if sc_total else None,
        })
    if sort == "latency":
        rows.sort(key=lambda r: (r["avg_latency_ms"] or 0.0), reverse=True)
    else:
        rows.sort(key=lambda r: r["count"], reverse=True)
    return {"nodes": len(rows), "total_count": sum(r["count"] for r in rows), "rows": rows, "total_in_buffer": len(srv._state.inference_history), "since": since, "model_filter": model, "caller_filter": caller}

@router.get("/inference/stats/by-model")
async def inference_stats_by_model(
    min_count: int | None = None,
    since: float | None = None,
    model: str | None = None,
    sort: str | None = None,
    caller: str | None = None,
) -> dict[str, Any]:
    """Aggregate inference stats per model name. Count + avg/p95/p99/min/max latency + spot_check.
    ?min_count=N suppresses models with fewer than N jobs. ?since=TS filters by timestamp.
    ?model=SUBSTR scopes to matching model names. ?sort=count|latency (default count desc).
    ?caller=SUBSTR filters to caller_node_id substring (case-insensitive)."""
    if sort is not None and sort not in ("count", "latency"):
        raise HTTPException(status_code=422, detail="sort must be 'count' or 'latency'")
    jobs = list(srv._state.inference_history)
    if since is not None:
        jobs = [j for j in jobs if (j.get("timestamp") or j.get("completed_at") or 0.0) >= since]
    if model is not None:
        jobs = [j for j in jobs if model.lower() in (j.get("model_name") or j.get("model") or "").lower()]
    if caller is not None:
        caller_lower = caller.lower()
        jobs = [j for j in jobs if caller_lower in (j.get("caller_node_id") or "").lower()]
    model_map: dict[str, dict[str, Any]] = {}
    for j in jobs:
        mname = (j.get("model_name") or j.get("model") or "unknown")
        if mname not in model_map:
            model_map[mname] = {"model": mname, "count": 0, "latencies": [], "sc_passed": 0, "sc_total": 0, "callers": {}}
        model_map[mname]["count"] += 1
        if "latency_ms" in j:
            model_map[mname]["latencies"].append(j["latency_ms"])
        sc = j.get("spot_check_passed")
        if sc is not None:
            model_map[mname]["sc_total"] += 1
            if sc is True:
                model_map[mname]["sc_passed"] += 1
        cid = j.get("caller_node_id") or "anonymous"
        model_map[mname]["callers"][cid] = model_map[mname]["callers"].get(cid, 0) + 1
    total_count = sum(e["count"] for e in model_map.values())
    rows = []
    for entry in model_map.values():
        if min_count is not None and entry["count"] < min_count:
            continue
        lats = sorted(entry["latencies"])
        _n = len(lats)
        sc_total = entry["sc_total"]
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
            "spot_check_count": sc_total,
            "spot_check_pass_rate": round(entry["sc_passed"] / sc_total, 4) if sc_total else None,
        })
    if sort == "latency":
        rows.sort(key=lambda r: (r["avg_latency_ms"] or 0.0), reverse=True)
    else:
        rows.sort(key=lambda r: r["count"], reverse=True)
    return {"models": len(rows), "total_count": sum(r["count"] for r in rows), "rows": rows, "total_in_buffer": len(srv._state.inference_history), "since": since, "model_filter": model, "caller_filter": caller}

@router.get("/inference/stats/by-hour")
async def inference_stats_by_hour(
    hours: int | None = None,
    model: str | None = None,
    caller: str | None = None,
    since: float | None = None,
) -> dict[str, Any]:
    """Aggregate inference stats grouped by hour bucket (count + avg/p95 latency per hour).
    ?hours=N limits to the last N hours. ?model=SUBSTR scopes to a model subset. ?caller=SUBSTR filters by caller_node_id. ?since=TS absolute timestamp cutoff."""
    jobs = [j for j in srv._state.inference_history if j.get("completed_at") is not None]
    if since is not None:
        jobs = [j for j in jobs if j["completed_at"] >= since]
    if model is not None:
        jobs = [j for j in jobs if model.lower() in (j.get("model_name") or "").lower()]
    if caller is not None:
        caller_lower = caller.lower()
        jobs = [j for j in jobs if caller_lower in (j.get("caller_node_id") or "").lower()]
    if hours is not None and jobs:
        latest_ts = max(j["completed_at"] for j in jobs)
        cutoff = latest_ts - hours * 3600
        jobs = [j for j in jobs if j["completed_at"] >= cutoff]
    buckets: dict[int, dict[str, Any]] = {}
    for j in jobs:
        ts = j.get("completed_at")
        if ts is None:
            continue
        hour_ts = int(ts) - (int(ts) % 3600)
        if hour_ts not in buckets:
            buckets[hour_ts] = {"hour_ts": hour_ts, "count": 0, "latencies": [], "models": {}, "callers": {}, "sc_total": 0, "sc_passed": 0}
        buckets[hour_ts]["count"] += 1
        if "latency_ms" in j:
            buckets[hour_ts]["latencies"].append(j["latency_ms"])
        mn = j.get("model_name") or "unknown"
        buckets[hour_ts]["models"][mn] = buckets[hour_ts]["models"].get(mn, 0) + 1
        cid = j.get("caller_node_id") or "anonymous"
        buckets[hour_ts]["callers"][cid] = buckets[hour_ts]["callers"].get(cid, 0) + 1
        sc = j.get("spot_check_passed")
        if sc is not None:
            buckets[hour_ts]["sc_total"] += 1
            if sc is True:
                buckets[hour_ts]["sc_passed"] += 1
    total_count = sum(b["count"] for b in buckets.values())
    result = []
    for hour_ts in sorted(buckets):
        b = buckets[hour_ts]
        lats = sorted(b["latencies"])
        _n = len(lats)
        models_b = b["models"]
        tm = max(models_b, key=lambda m: models_b[m]) if models_b else None
        callers_b = b["callers"]
        tc = max(callers_b, key=lambda c: callers_b[c]) if callers_b else None
        sc_total = b["sc_total"]
        result.append({
            "hour_ts": hour_ts,
            "count": b["count"],
            "count_pct": round(b["count"] / total_count * 100, 1) if total_count else None,
            "caller_count": len(callers_b),
            "model_count": len(models_b),
            "top_model": tm,
            "top_caller": tc,
            "avg_latency_ms": round(sum(lats) / _n, 1) if _n else None,
            "p50_latency_ms": round(lats[min(int(_n * 0.50), _n - 1)], 1) if _n else None,
            "p95_latency_ms": round(lats[min(int(_n * 0.95), _n - 1)], 1) if _n else None,
            "p99_latency_ms": round(lats[min(int(_n * 0.99), _n - 1)], 1) if _n else None,
            "min_latency_ms": round(lats[0], 1) if _n else None,
            "max_latency_ms": round(lats[-1], 1) if _n else None,
            "total_latency_ms": round(sum(lats), 1) if lats else None,
            "spot_check_count": sc_total,
            "spot_check_pass_rate": round(b["sc_passed"] / sc_total, 4) if sc_total else None,
        })
    return {"buckets": len(result), "total_count": sum(b["count"] for b in result), "hours": result, "total_in_buffer": len(srv._state.inference_history), "model_filter": model, "caller_filter": caller, "since": since}

@router.get("/rate-limit/status")
async def rate_limit_status(
    caller: str | None = None, cfg: Settings = Depends(get_settings)
) -> dict[str, Any]:
    """Return current rate-limit slot usage. ?caller= shows one caller; omit for all active callers."""
    if srv._state.rate_limiter is None:
        return {"enabled": False, "limit": cfg.max_requests_per_minute, "window_seconds": 60}
    if caller is not None:
        return {"enabled": True, **srv._state.rate_limiter.caller_status(caller)}
    return {
        "enabled": True,
        "limit": srv._state.rate_limiter.max_requests,
        "window_seconds": srv._state.rate_limiter.window,
        "callers": srv._state.rate_limiter.all_callers(),
    }

@router.get("/inference/history")
async def inference_history(
    limit: int = 20,
    model: str | None = None,
    since: float | None = None,
    status: str | None = None,
    node_path: str | None = None,
    caller: str | None = None,
    min_latency: float | None = None,
    max_latency: float | None = None,
    sort: str = "newest",
) -> dict[str, Any]:
    """Return recent completed inference jobs. Default: newest first.
    Filters: ?model=SUBSTR, ?since=<unix_ts>, ?status=passed|failed|unchecked, ?node_path=SUBSTR,
    ?caller=SUBSTR, ?min_latency=MS, ?max_latency=MS. ?sort=newest|oldest|latency_asc|latency_desc."""
    if status is not None and status not in ("passed", "failed", "unchecked"):
        raise HTTPException(status_code=422, detail="status must be one of: passed, failed, unchecked")
    if sort not in ("newest", "oldest", "latency_asc", "latency_desc"):
        raise HTTPException(status_code=422, detail="sort must be one of: newest, oldest, latency_asc, latency_desc")
    jobs = list(srv._state.inference_history)
    if model is not None:
        jobs = [j for j in jobs if model.lower() in (j.get("model_name") or "").lower()]
    if since is not None:
        jobs = [j for j in jobs if (j.get("completed_at") or 0.0) >= since]
    if status == "passed":
        jobs = [j for j in jobs if j.get("spot_check_passed") is True]
    elif status == "failed":
        jobs = [j for j in jobs if j.get("spot_check_passed") is False]
    elif status == "unchecked":
        jobs = [j for j in jobs if j.get("spot_check_passed") is None]
    if node_path is not None:
        jobs = [j for j in jobs if any(node_path.lower() in (n or "").lower() for n in (j.get("node_path") or []))]
    if caller is not None:
        jobs = [j for j in jobs if caller.lower() in (j.get("caller_node_id") or "").lower()]
    if min_latency is not None:
        jobs = [j for j in jobs if (j.get("latency_ms") or 0.0) >= min_latency]
    if max_latency is not None:
        jobs = [j for j in jobs if j.get("latency_ms") is not None and j["latency_ms"] <= max_latency]
    cap = min(max(1, limit), 100)
    if sort == "newest":
        jobs = list(reversed(jobs))
    elif sort == "oldest":
        pass  # already oldest-first from deque iteration
    elif sort == "latency_asc":
        jobs = sorted(jobs, key=lambda j: j.get("latency_ms") or 0.0)
    elif sort == "latency_desc":
        jobs = sorted(jobs, key=lambda j: j.get("latency_ms") or 0.0, reverse=True)
    ih_model_counts: dict[str, int] = {}
    ih_caller_counts: dict[str, int] = {}
    for j in jobs:
        mn = j.get("model_name") or j.get("model") or "unknown"
        ih_model_counts[mn] = ih_model_counts.get(mn, 0) + 1
        cid = j.get("caller_node_id") or "anonymous"
        ih_caller_counts[cid] = ih_caller_counts.get(cid, 0) + 1
    ih_top_model = max(ih_model_counts, key=lambda m: ih_model_counts[m]) if ih_model_counts else None
    ih_top_caller = max(ih_caller_counts, key=lambda c: ih_caller_counts[c]) if ih_caller_counts else None
    rows = jobs[:cap]
    return {
        "count": len(rows),
        "total_in_buffer": len(srv._state.inference_history),
        "top_model": ih_top_model,
        "top_caller": ih_top_caller,
        "jobs": rows,
    }

@router.get("/inference/history/by-hour")
async def inference_history_by_hour(
    hours: int | None = None,
    model: str | None = None,
    caller: str | None = None,
    since: float | None = None,
) -> dict[str, Any]:
    """Group ring buffer jobs by hour bucket (unix ts floored to 3600s). Returns oldest-first list.
    ?hours=N limits to the last N hours (relative to most recent job timestamp).
    ?model=SUBSTR filters to matching model names before bucketing. ?caller=SUBSTR filters by caller_node_id. ?since=TS absolute timestamp cutoff."""
    all_jobs = [j for j in srv._state.inference_history if j.get("completed_at") is not None]
    if since is not None:
        all_jobs = [j for j in all_jobs if j["completed_at"] >= since]
    if model is not None:
        all_jobs = [j for j in all_jobs if model.lower() in (j.get("model") or j.get("model_name") or "").lower()]
    if caller is not None:
        caller_lower = caller.lower()
        all_jobs = [j for j in all_jobs if caller_lower in (j.get("caller_node_id") or "").lower()]
    if hours is not None and all_jobs:
        latest_ts = max(j["completed_at"] for j in all_jobs)
        cutoff = latest_ts - hours * 3600
        all_jobs = [j for j in all_jobs if j["completed_at"] >= cutoff]
    buckets: dict[int, dict[str, Any]] = {}
    for j in all_jobs:
        ts = j.get("completed_at")
        if ts is None:
            continue
        hour_ts = int(ts) - (int(ts) % 3600)
        if hour_ts not in buckets:
            buckets[hour_ts] = {"hour_ts": hour_ts, "count": 0, "latencies": [], "models": {}, "callers": {}, "sc_total": 0, "sc_passed": 0}
        buckets[hour_ts]["count"] += 1
        if "latency_ms" in j:
            buckets[hour_ts]["latencies"].append(j["latency_ms"])
        mn = j.get("model_name") or j.get("model") or "unknown"
        buckets[hour_ts]["models"][mn] = buckets[hour_ts]["models"].get(mn, 0) + 1
        cid = j.get("caller_node_id") or "anonymous"
        buckets[hour_ts]["callers"][cid] = buckets[hour_ts]["callers"].get(cid, 0) + 1
        sc = j.get("spot_check_passed")
        if sc is not None:
            buckets[hour_ts]["sc_total"] += 1
            if sc is True:
                buckets[hour_ts]["sc_passed"] += 1
    total_count = sum(b["count"] for b in buckets.values())
    result = []
    for hour_ts in sorted(buckets):
        b = buckets[hour_ts]
        lats = sorted(b["latencies"])
        _n = len(lats)
        models_b = b["models"]
        tm = max(models_b, key=lambda m: models_b[m]) if models_b else None
        callers_b = b["callers"]
        tc = max(callers_b, key=lambda c: callers_b[c]) if callers_b else None
        sc_total = b["sc_total"]
        result.append({
            "hour_ts": hour_ts,
            "count": b["count"],
            "count_pct": round(b["count"] / total_count * 100, 1) if total_count else None,
            "caller_count": len(callers_b),
            "model_count": len(models_b),
            "top_model": tm,
            "top_caller": tc,
            "avg_latency_ms": round(sum(lats) / _n, 1) if _n else None,
            "p50_latency_ms": round(lats[min(int(_n * 0.50), _n - 1)], 1) if _n else None,
            "p95_latency_ms": round(lats[min(int(_n * 0.95), _n - 1)], 1) if _n else None,
            "p99_latency_ms": round(lats[min(int(_n * 0.99), _n - 1)], 1) if _n else None,
            "min_latency_ms": round(lats[0], 1) if _n else None,
            "max_latency_ms": round(lats[-1], 1) if _n else None,
            "total_latency_ms": round(sum(lats), 1) if lats else None,
            "spot_check_count": sc_total,
            "spot_check_pass_rate": round(b["sc_passed"] / sc_total, 4) if sc_total else None,
        })
    return {"buckets": len(result), "total_count": sum(b["count"] for b in result), "hours": result, "total_in_buffer": len(srv._state.inference_history), "model_filter": model, "caller_filter": caller, "since": since}

@router.get("/inference/history/by-model")
async def inference_history_by_model(
    min_count: int | None = None,
    since: float | None = None,
    sort: str | None = None,
    caller: str | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """Group ring buffer jobs by model name (count + avg/p95/p99/min/max latency per model). Sorted by count desc.
    ?min_count=N suppresses models with fewer than N jobs. ?since=TS filters to jobs completed >= TS.
    ?sort=count|latency (default count desc; latency sorts by avg_latency_ms desc).
    ?caller=SUBSTR filters to caller_node_id substring (case-insensitive). ?model=SUBSTR filters by model_name."""
    if sort is not None and sort not in ("count", "latency"):
        raise HTTPException(status_code=422, detail="sort must be 'count' or 'latency'")
    jobs = list(srv._state.inference_history)
    if since is not None:
        jobs = [j for j in jobs if (j.get("timestamp") or j.get("completed_at") or 0.0) >= since]
    if caller is not None:
        caller_lower = caller.lower()
        jobs = [j for j in jobs if caller_lower in (j.get("caller_node_id") or "").lower()]
    if model is not None:
        model_lower = model.lower()
        jobs = [j for j in jobs if model_lower in (j.get("model_name") or j.get("model") or "").lower()]
    model_map: dict[str, dict[str, Any]] = {}
    for j in jobs:
        mname = j.get("model_name") or "unknown"
        if mname not in model_map:
            model_map[mname] = {"model": mname, "count": 0, "latencies": [], "spot_checked": 0, "spot_passed": 0, "callers": {}}
        model_map[mname]["count"] += 1
        if "latency_ms" in j:
            model_map[mname]["latencies"].append(j["latency_ms"])
        sc = j.get("spot_check_passed")
        if sc is not None:
            model_map[mname]["spot_checked"] += 1
            if sc is True:
                model_map[mname]["spot_passed"] += 1
        cid = j.get("caller_node_id") or "anonymous"
        model_map[mname]["callers"][cid] = model_map[mname]["callers"].get(cid, 0) + 1
    total_count = sum(e["count"] for e in model_map.values())
    rows = []
    for entry in model_map.values():
        if min_count is not None and entry["count"] < min_count:
            continue
        lats = sorted(entry["latencies"])
        _n = len(lats)
        sc_total = entry["spot_checked"]
        pass_rate = round(entry["spot_passed"] / sc_total, 4) if sc_total else None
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
            "spot_check_count": sc_total,
            "spot_check_pass_rate": pass_rate,
        })
    if sort == "latency":
        rows.sort(key=lambda r: (r["avg_latency_ms"] or 0.0), reverse=True)
    else:
        rows.sort(key=lambda r: r["count"], reverse=True)
    return {"models": len(rows), "total_count": sum(r["count"] for r in rows), "rows": rows, "total_in_buffer": len(srv._state.inference_history), "since": since, "caller_filter": caller, "model_filter": model}

@router.get("/inference/history/by-node")
async def inference_history_by_node(
    min_count: int | None = None,
    since: float | None = None,
    sort: str | None = None,
    model: str | None = None,
    caller: str | None = None,
) -> dict[str, Any]:
    """Group ring buffer jobs by pipeline node_id (from node_path list). Count + avg/p95/p99/min/max latency.
    ?min_count=N suppresses nodes with fewer than N jobs. ?since=TS filters by timestamp.
    ?sort=count|latency (default count desc; latency sorts by avg_latency_ms desc).
    ?model=SUBSTR filters to model_name substring (case-insensitive).
    ?caller=SUBSTR filters to caller_node_id substring (case-insensitive)."""
    if sort is not None and sort not in ("count", "latency"):
        raise HTTPException(status_code=422, detail="sort must be 'count' or 'latency'")
    jobs = list(srv._state.inference_history)
    if since is not None:
        jobs = [j for j in jobs if (j.get("timestamp") or j.get("completed_at") or 0.0) >= since]
    if model is not None:
        model_lower = model.lower()
        jobs = [j for j in jobs if model_lower in (j.get("model_name") or j.get("model") or "").lower()]
    if caller is not None:
        caller_lower = caller.lower()
        jobs = [j for j in jobs if caller_lower in (j.get("caller_node_id") or "").lower()]
    node_map: dict[str, dict[str, Any]] = {}
    for j in jobs:
        jmodel = j.get("model_name") or j.get("model") or "unknown"
        jcaller = j.get("caller_node_id") or "anonymous"
        jsc = j.get("spot_check_passed")
        for nid in (j.get("node_path") or []):
            nid = nid or "unknown"
            if nid not in node_map:
                node_map[nid] = {"node_id": nid, "count": 0, "latencies": [], "models": {}, "callers": {}, "sc_total": 0, "sc_passed": 0}
            node_map[nid]["count"] += 1
            if "latency_ms" in j:
                node_map[nid]["latencies"].append(j["latency_ms"])
            node_map[nid]["models"][jmodel] = node_map[nid]["models"].get(jmodel, 0) + 1
            node_map[nid]["callers"][jcaller] = node_map[nid]["callers"].get(jcaller, 0) + 1
            if jsc is not None:
                node_map[nid]["sc_total"] += 1
                if jsc is True:
                    node_map[nid]["sc_passed"] += 1
    total_count = sum(e["count"] for e in node_map.values())
    rows = []
    for entry in node_map.values():
        if min_count is not None and entry["count"] < min_count:
            continue
        lats = sorted(entry["latencies"])
        _n = len(lats)
        tm = max(entry["models"], key=lambda m: entry["models"][m]) if entry["models"] else None
        tc = max(entry["callers"], key=lambda c: entry["callers"][c]) if entry["callers"] else None
        sc_total = entry["sc_total"]
        rows.append({
            "node_id": entry["node_id"],
            "count": entry["count"],
            "count_pct": round(entry["count"] / total_count * 100, 1) if total_count else None,
            "caller_count": len(entry["callers"]),
            "model_count": len(entry["models"]),
            "top_model": tm,
            "top_caller": tc,
            "avg_latency_ms": round(sum(lats) / _n, 1) if _n else None,
            "p50_latency_ms": round(lats[min(int(_n * 0.50), _n - 1)], 1) if _n else None,
            "p95_latency_ms": round(lats[min(int(_n * 0.95), _n - 1)], 1) if _n else None,
            "p99_latency_ms": round(lats[min(int(_n * 0.99), _n - 1)], 1) if _n else None,
            "min_latency_ms": round(lats[0], 1) if _n else None,
            "max_latency_ms": round(lats[-1], 1) if _n else None,
            "total_latency_ms": round(sum(lats), 1) if lats else None,
            "spot_check_count": sc_total,
            "spot_check_pass_rate": round(entry["sc_passed"] / sc_total, 4) if sc_total else None,
        })
    if sort == "latency":
        rows.sort(key=lambda r: (r["avg_latency_ms"] or 0.0), reverse=True)
    else:
        rows.sort(key=lambda r: r["count"], reverse=True)
    return {"nodes": len(rows), "total_count": sum(r["count"] for r in rows), "rows": rows, "total_in_buffer": len(srv._state.inference_history), "since": since, "model_filter": model, "caller_filter": caller}

@router.get("/inference/history/by-caller")
async def inference_history_by_caller(
    min_count: int | None = None,
    since: float | None = None,
    sort: str | None = None,
    model: str | None = None,
    caller: str | None = None,
) -> dict[str, Any]:
    """Group ring buffer jobs by caller_node_id. Count + avg/p95/p99/min/max latency per caller.
    ?min_count=N suppresses callers with fewer than N jobs. ?since=TS filters by timestamp.
    ?sort=count|latency (default count desc; latency sorts by avg_latency_ms desc).
    ?model=SUBSTR filters to model_name substring (case-insensitive). ?caller=SUBSTR filters to caller_node_id substring."""
    if sort is not None and sort not in ("count", "latency"):
        raise HTTPException(status_code=422, detail="sort must be 'count' or 'latency'")
    jobs = list(srv._state.inference_history)
    if since is not None:
        jobs = [j for j in jobs if (j.get("timestamp") or j.get("completed_at") or 0.0) >= since]
    if model is not None:
        model_lower = model.lower()
        jobs = [j for j in jobs if model_lower in (j.get("model_name") or j.get("model") or "").lower()]
    if caller is not None:
        caller_lower = caller.lower()
        jobs = [j for j in jobs if caller_lower in (j.get("caller_node_id") or "").lower()]
    caller_map: dict[str, dict[str, Any]] = {}
    for j in jobs:
        cid = j.get("caller_node_id") or "anonymous"
        if cid not in caller_map:
            caller_map[cid] = {"caller_node_id": cid, "count": 0, "latencies": [], "models": {}, "sc_total": 0, "sc_passed": 0}
        caller_map[cid]["count"] += 1
        if "latency_ms" in j:
            caller_map[cid]["latencies"].append(j["latency_ms"])
        jmodel = j.get("model_name") or j.get("model") or "unknown"
        caller_map[cid]["models"][jmodel] = caller_map[cid]["models"].get(jmodel, 0) + 1
        sc = j.get("spot_check_passed")
        if sc is not None:
            caller_map[cid]["sc_total"] += 1
            if sc is True:
                caller_map[cid]["sc_passed"] += 1
    total_count = sum(e["count"] for e in caller_map.values())
    rows = []
    for entry in caller_map.values():
        if min_count is not None and entry["count"] < min_count:
            continue
        lats = sorted(entry["latencies"])
        _n = len(lats)
        tm = max(entry["models"], key=lambda m: entry["models"][m]) if entry["models"] else None
        sc_total = entry["sc_total"]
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
            "spot_check_count": sc_total,
            "spot_check_pass_rate": round(entry["sc_passed"] / sc_total, 4) if sc_total else None,
        })
    if sort == "latency":
        rows.sort(key=lambda r: (r["avg_latency_ms"] or 0.0), reverse=True)
    else:
        rows.sort(key=lambda r: r["count"], reverse=True)
    return {"callers": len(rows), "total_count": sum(r["count"] for r in rows), "rows": rows, "total_in_buffer": len(srv._state.inference_history), "since": since, "model_filter": model, "caller_filter": caller}

@router.get("/inference/history/by-status")
async def inference_history_by_status(
    since: float | None = None,
    model: str | None = None,
    caller: str | None = None,
) -> dict[str, Any]:
    """Count ring buffer jobs grouped by spot-check status (passed/failed/unchecked), with avg latency per bucket.
    ?since=TS filters to jobs completed >= TS. ?model=SUBSTR filters to matching model name. ?caller=SUBSTR filters by caller_node_id."""
    jobs = list(srv._state.inference_history)
    if since is not None:
        jobs = [j for j in jobs if (j.get("timestamp") or j.get("completed_at") or 0.0) >= since]
    if model is not None:
        jobs = [j for j in jobs if model.lower() in (j.get("model_name") or j.get("model") or "").lower()]
    if caller is not None:
        caller_lower = caller.lower()
        jobs = [j for j in jobs if caller_lower in (j.get("caller_node_id") or "").lower()]
    buckets: dict[str, dict[str, Any]] = {
        "passed": {"count": 0, "latencies": [], "models": {}, "callers": {}},
        "failed": {"count": 0, "latencies": [], "models": {}, "callers": {}},
        "unchecked": {"count": 0, "latencies": [], "models": {}, "callers": {}},
    }
    for j in jobs:
        v = j.get("spot_check_passed")
        key = "passed" if v is True else "failed" if v is False else "unchecked"
        buckets[key]["count"] += 1
        if "latency_ms" in j:
            buckets[key]["latencies"].append(j["latency_ms"])
        mn = j.get("model_name") or j.get("model") or "unknown"
        buckets[key]["models"][mn] = buckets[key]["models"].get(mn, 0) + 1
        cid = j.get("caller_node_id") or "anonymous"
        buckets[key]["callers"][cid] = buckets[key]["callers"].get(cid, 0) + 1

    def _bucket_avg(lats: list[float]) -> float | None:
        return round(sum(lats) / len(lats), 1) if lats else None

    def _bucket_pct(lats: list[float], pct: float) -> float | None:
        if not lats:
            return None
        sl = sorted(lats)
        _n = len(sl)
        return round(sl[min(int(_n * pct), _n - 1)], 1)

    def _bucket_min(lats: list[float]) -> float | None:
        return round(min(lats), 1) if lats else None

    def _bucket_max(lats: list[float]) -> float | None:
        return round(max(lats), 1) if lats else None

    def _bucket_total(lats: list[float]) -> float | None:
        return round(sum(lats), 1) if lats else None

    total = sum(b["count"] for b in buckets.values())
    return {
        "total": total,
        "passed": buckets["passed"]["count"],
        "failed": buckets["failed"]["count"],
        "unchecked": buckets["unchecked"]["count"],
        "count_pct_passed": round(buckets["passed"]["count"] / total * 100, 1) if total else None,
        "count_pct_failed": round(buckets["failed"]["count"] / total * 100, 1) if total else None,
        "count_pct_unchecked": round(buckets["unchecked"]["count"] / total * 100, 1) if total else None,
        "avg_latency_ms_passed": _bucket_avg(buckets["passed"]["latencies"]),
        "avg_latency_ms_failed": _bucket_avg(buckets["failed"]["latencies"]),
        "avg_latency_ms_unchecked": _bucket_avg(buckets["unchecked"]["latencies"]),
        "p50_latency_ms_passed": _bucket_pct(buckets["passed"]["latencies"], 0.50),
        "p50_latency_ms_failed": _bucket_pct(buckets["failed"]["latencies"], 0.50),
        "p50_latency_ms_unchecked": _bucket_pct(buckets["unchecked"]["latencies"], 0.50),
        "p95_latency_ms_passed": _bucket_pct(buckets["passed"]["latencies"], 0.95),
        "p95_latency_ms_failed": _bucket_pct(buckets["failed"]["latencies"], 0.95),
        "p95_latency_ms_unchecked": _bucket_pct(buckets["unchecked"]["latencies"], 0.95),
        "p99_latency_ms_passed": _bucket_pct(buckets["passed"]["latencies"], 0.99),
        "p99_latency_ms_failed": _bucket_pct(buckets["failed"]["latencies"], 0.99),
        "p99_latency_ms_unchecked": _bucket_pct(buckets["unchecked"]["latencies"], 0.99),
        "min_latency_ms_passed": _bucket_min(buckets["passed"]["latencies"]),
        "min_latency_ms_failed": _bucket_min(buckets["failed"]["latencies"]),
        "min_latency_ms_unchecked": _bucket_min(buckets["unchecked"]["latencies"]),
        "max_latency_ms_passed": _bucket_max(buckets["passed"]["latencies"]),
        "max_latency_ms_failed": _bucket_max(buckets["failed"]["latencies"]),
        "max_latency_ms_unchecked": _bucket_max(buckets["unchecked"]["latencies"]),
        "total_latency_ms_passed": _bucket_total(buckets["passed"]["latencies"]),
        "total_latency_ms_failed": _bucket_total(buckets["failed"]["latencies"]),
        "total_latency_ms_unchecked": _bucket_total(buckets["unchecked"]["latencies"]),
        "top_model_passed": max(buckets["passed"]["models"], key=lambda m: buckets["passed"]["models"][m]) if buckets["passed"]["models"] else None,
        "top_model_failed": max(buckets["failed"]["models"], key=lambda m: buckets["failed"]["models"][m]) if buckets["failed"]["models"] else None,
        "top_model_unchecked": max(buckets["unchecked"]["models"], key=lambda m: buckets["unchecked"]["models"][m]) if buckets["unchecked"]["models"] else None,
        "top_caller_passed": max(buckets["passed"]["callers"], key=lambda c: buckets["passed"]["callers"][c]) if buckets["passed"]["callers"] else None,
        "top_caller_failed": max(buckets["failed"]["callers"], key=lambda c: buckets["failed"]["callers"][c]) if buckets["failed"]["callers"] else None,
        "top_caller_unchecked": max(buckets["unchecked"]["callers"], key=lambda c: buckets["unchecked"]["callers"][c]) if buckets["unchecked"]["callers"] else None,
        "caller_count_passed": len(buckets["passed"]["callers"]),
        "caller_count_failed": len(buckets["failed"]["callers"]),
        "caller_count_unchecked": len(buckets["unchecked"]["callers"]),
        "model_count_passed": len(buckets["passed"]["models"]),
        "model_count_failed": len(buckets["failed"]["models"]),
        "model_count_unchecked": len(buckets["unchecked"]["models"]),
        "total_in_buffer": len(srv._state.inference_history),
        "since": since,
        "model_filter": model,
        "caller_filter": caller,
    }

@router.get("/inference/history/minimal")
async def inference_history_minimal(
    limit: int = 20,
    model: str | None = None,
    caller: str | None = None,
    since: float | None = None,
) -> dict[str, Any]:
    """Lightweight job list: job_id, model, status, latency_ms, timestamp only."""
    cap = min(max(1, limit), 100)
    jobs = list(srv._state.inference_history)
    if since is not None:
        jobs = [j for j in jobs if (j.get("timestamp") or j.get("completed_at") or 0.0) >= since]
    if model is not None:
        model_lower = model.lower()
        jobs = [j for j in jobs if model_lower in (j.get("model_name") or j.get("model") or "").lower()]
    if caller is not None:
        caller_lower = caller.lower()
        jobs = [j for j in jobs if caller_lower in (j.get("caller_node_id") or "").lower()]
    rows = []
    for j in reversed(jobs):
        rows.append({
            "job_id": j.get("job_id"),
            "model": j.get("model_name"),
            "status": srv._spot_check_status(j.get("spot_check_passed")),
            "latency_ms": j.get("latency_ms"),
            "timestamp": j.get("timestamp") or j.get("completed_at"),
        })
        if len(rows) >= cap:
            break
    return {"count": len(rows), "jobs": rows, "model_filter": model, "caller_filter": caller, "since": since}

@router.get("/inference/history/export")
async def inference_history_export(
    model: str | None = None,
    caller: str | None = None,
    since: float | None = None,
) -> StreamingResponse:
    """Export full ring buffer as NDJSON (oldest first). For log ingestion.
    ?model=SUBSTR, ?caller=SUBSTR, ?since=TS filter before export."""
    rows = list(srv._state.inference_history)
    if since is not None:
        rows = [j for j in rows if (j.get("timestamp") or j.get("completed_at") or 0.0) >= since]
    if model is not None:
        model_lower = model.lower()
        rows = [j for j in rows if model_lower in (j.get("model_name") or j.get("model") or "").lower()]
    if caller is not None:
        caller_lower = caller.lower()
        rows = [j for j in rows if caller_lower in (j.get("caller_node_id") or "").lower()]
    lines = (json.dumps(row) + "\n" for row in rows)
    return StreamingResponse(
        lines,
        media_type="application/x-ndjson",
        headers={"Content-Disposition": "inline; filename=inference_history.ndjson"},
    )

@router.get("/inference/history/{job_id}")
async def inference_history_by_id(job_id: str) -> dict[str, Any]:
    """Look up a single past inference job by job_id, or 404 if not in ring buffer."""
    job: dict[str, Any] | None = next(
        (j for j in srv._state.inference_history if j.get("job_id") == job_id), None
    )
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id!r} not in history (may have expired)")
    return job
