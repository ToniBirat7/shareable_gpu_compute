# DSCP API Surface

Moved out of CLAUDE.md on 2026-08-20.

**API surface (complete):**
- `GET /version` - machine-readable build info (version, python, platform, arch, git_commit, api_endpoints count, uptime_seconds, node_id)
- `GET /health` - node info + readiness + hardware + shard_count + inference_history_count + avg/p50/p99 inference latency + shard avg/p50/p99 latency + inference_timeout_s + tracker_node_count + min_peers + spot_check_pass_rate
- `GET /live` - liveness probe (always 200)
- `GET /ready` - readiness probe (200 when model loaded + peers met)
- `GET /metrics` - JSON metrics (GPU/CPU/RAM/credits/tasks/shard_count/inference_history_count/min_peers/inference_timeout_s/inference_p50_p99/shard_p50_p99/spot_check_pass_rate)
- `GET /metrics/prometheus` - 28+ gauges/counters; avg/shard_avg always-on; p50/p95/p99/min/max (inference + shard) conditionals; readiness + active_callers always-on; live config gauges (min_peers, max_concurrent_tasks, price_per_gpu_second, inference_timeout_s, rate_limit_enabled)
- `GET /peers` - DHT peer list with routing_score + tracker diagnostics; ?min_vram=N, ?max_latency=MS, ?max_failures=N, ?min_reliability=R filters; ?sort=routing_score|vram|latency (default routing_score desc)
- `GET /peers/summary` - compact swarm health: peer_count, avg_vram_free_gb, best/worst routing-score peer, degraded_count (?degraded_threshold=R default 0.8); registered before /{node_id}
- `GET /peers/{node_id}` - single peer info + routing_score (404 if unknown)
- `DELETE /peers/{node_id}` - evict peer from routing tracker
- `POST /peers/refresh` - force immediate DHT peer discovery; returns count + previous_count + peers_updated
- `GET /tracker/scores` - PeerTracker diagnostics; ?min_reliability=R, ?max_latency=MS, ?max_failures=N filters; ?sort=reliability|latency|failures (default reliability desc); best_node + worst_node + swarm_avg_latency_ms + swarm_avg_reliability; per-node: avg/p50/p99/min/max/total_latency_ms + sample_count
- `GET /models` - supported models + VRAM/layer info
- `GET /config` - sanitized node configuration; shows live _state values (min_peers, max_concurrent_tasks, inference_timeout_s, price_per_gpu_second)
- `GET /config/schema` - JSON array: patchable fields with type, minimum/enum, description, current live value (8 fields)
- `PATCH /config` - live-update max_requests_per_minute (ge=1), max_concurrent_tasks (ge=0), min_peers (ge=0), log_level, rate_limit_enabled, inference_timeout_s (gt=0), price_per_gpu_second (gt=0)
- `GET /credits` - ledger statement + by-caller breakdown
- `GET /rate-limit/status` - slot usage per caller or all active callers
- `GET /shard/stats` - total shards served + all-time avg + recent_avg/min/max/p50/p95/p99 latency + recent_window + caller_count + top_model + top_caller; ?model=SUBSTR, ?caller=SUBSTR, ?since=TS scope ring-buffer recent_ stats (all-time stats global)
- `GET /shard/history` - ring buffer of last 50 shard executions + top_model + top_caller on filtered result (?limit=N, ?since=<ts>, ?caller=SUBSTR, ?model=SUBSTR, ?layer_start=N, ?layer_end=N, ?min_latency=MS, ?max_latency=MS, ?sort=newest|oldest|latency_asc|latency_desc)
- `GET /shard/history/by-caller` - count + top_model + avg/p50/p95/p99/min/max/total latency grouped by caller_node_id (?min_count=N, ?since=TS, ?model=SUBSTR, ?caller=SUBSTR filters; ?sort=count|latency; sorted by count desc)
- `GET /shard/history/by-hour` - time-series: count + count_pct + caller_count + model_count + top_caller + top_model + avg/p95/p99/min/max/total_latency_ms per hour bucket (?hours=N window; ?caller=SUBSTR, ?model=SUBSTR, ?since=TS filters; total_in_buffer in response)
- `GET /shard/history/by-model` - count + top_caller + avg/p50/p95/p99/min/max/total latency grouped by model_name (?min_count=N, ?since=TS, ?sort=count|latency, ?model=SUBSTR, ?caller=SUBSTR; registered before /export)
- `GET /shard/history/minimal` - lightweight poll: shard_id/caller_node_id/latency_ms/timestamp only (?limit=N, ?model=SUBSTR, ?caller=SUBSTR, ?since=TS; registered before /export)
- `GET /shard/history/export` - full shard ring buffer as NDJSON (oldest first; ?model=SUBSTR, ?caller=SUBSTR, ?since=TS filters)
- `GET /diagnostics` - consolidated snapshot (version, uptime, readiness, tasks, peers, shards, inference avg/p50/p95/p99/min/max + shard avg/p50/p95/p99/min/max, min_peers, rate_limit_enabled, rate_limit_max, active_callers, inference_timeout_s, spot_check_pass_rate, active_tasks_pct, top_model, top_caller, jobs_by_status)
- `GET /diagnostics/minimal` - low-overhead snapshot (readiness, active_tasks, peer_count, min_peers, network_ready, node_id, shard_count, inference_history_count - no DB/ring-buffer scans)
- `GET /network/summary` - swarm-centric snapshot: peers sorted by routing_score, best_peer, network_ready, swarm_avg latency/reliability, min/max_reliability_peer, total_inference_jobs, total_shards_served, inference/shard p50/p95/p99/min/max, spot_check_pass_rate, top_model, top_caller, model_count, caller_count, jobs_by_status, total_vram_free_gb
- `GET /inference/history` - ring buffer of last 100 completed jobs + top_model + top_caller on filtered result (?limit=N, ?model=SUBSTR, ?since=<ts>, ?status=passed|failed|unchecked, ?node_path=SUBSTR, ?caller=SUBSTR, ?min_latency=MS, ?max_latency=MS, ?sort=newest|oldest|latency_asc|latency_desc)
- `GET /inference/history/by-hour` - time-series: count + count_pct + caller_count + model_count + top_model + top_caller + avg/p95/p99/min/max/total_latency_ms + spot_check_count + spot_check_pass_rate per hour bucket; ?hours=N, ?model=SUBSTR, ?caller=SUBSTR, ?since=TS filters; total_in_buffer in response
- `GET /inference/history/by-model` - count + top_caller + avg/p50/p95/p99/min/max/total latency + spot_check_count + spot_check_pass_rate per model (?min_count=N, ?since=TS, ?sort=count|latency, ?model=SUBSTR, ?caller=SUBSTR)
- `GET /inference/history/by-node` - count + top_model + top_caller + spot_check_count + spot_check_pass_rate + avg/p50/p95/p99/min/max/total latency per pipeline node_id (?min_count=N, ?since=TS, ?sort=count|latency, ?model=SUBSTR, ?caller=SUBSTR; total_in_buffer in response)
- `GET /inference/history/by-caller` - count + top_model + spot_check_count + spot_check_pass_rate + avg/p50/p95/p99/min/max/total latency per caller_node_id (?min_count=N, ?since=TS, ?sort=count|latency, ?model=SUBSTR, ?caller=SUBSTR; total_in_buffer in response)
- `GET /inference/history/by-status` - count + count_pct_* + caller_count_* + model_count_* + avg/p50/p95/p99/min/max/total latency per spot-check status; top_model_*/top_caller_* flat keys (?since=TS, ?model=SUBSTR, ?caller=SUBSTR filters; total_in_buffer in response)
- `GET /inference/history/minimal` - lightweight poll: job_id/model/status/latency_ms/timestamp only (?limit=N, ?model=SUBSTR, ?caller=SUBSTR, ?since=TS; registered before /{job_id})
- `GET /inference/history/export` - full ring buffer as NDJSON (oldest first; ?model=SUBSTR, ?caller=SUBSTR, ?since=TS filters)
- `GET /inference/history/{job_id}` - single job lookup from ring buffer (404 if expired)
- `GET /inference/stats` - aggregate analytics (count, avg/p50/p95/p99/min/max/total latency, spot_check_pass_rate, jobs_by_model, jobs_by_caller, jobs_by_status, top_model, top_caller); ?model=, ?caller=SUBSTR, ?since=TS scope to subset
- `GET /inference/stats/by-caller` - count + top_model + spot_check_count + spot_check_pass_rate + avg/p50/p95/p99/min/max/total latency per caller_node_id (?min_count=N, ?since=TS, ?sort=count|latency, ?model=SUBSTR, ?caller=SUBSTR; invalid → 422; total_in_buffer in response)
- `GET /inference/stats/by-node` - count + top_model + top_caller + spot_check_count + spot_check_pass_rate + avg/p50/p95/p99/min/max/total latency per pipeline node_id (?min_count=N, ?since=TS, ?sort=count|latency, ?model=SUBSTR, ?caller=SUBSTR; invalid → 422; total_in_buffer in response)
- `GET /inference/stats/by-hour` - time-series: count + count_pct + caller_count + model_count + top_model + top_caller + avg/p95/p99/min/max/total_latency_ms + spot_check_count + spot_check_pass_rate per bucket; ?hours=N, ?model=, ?caller=SUBSTR, ?since=TS filters; total_in_buffer in response
- `GET /inference/stats/by-model` - count + top_caller + avg/p95/p99/min/max/total latency + spot_check_count + spot_check_pass_rate per model (?min_count=N, ?since=TS, ?model=SUBSTR, ?caller=SUBSTR, ?sort=count|latency; invalid → 422; total_in_buffer in response)
- `GET /inference/stats/by-status` - count + count_pct + caller_count + model_count + avg/p50/p95/p99/min/max latency per spot-check status (?since=TS, ?model=SUBSTR, ?caller=SUBSTR filters; total_in_buffer in response)
- `GET /inference/stats/summary` - one-shot monitoring snapshot: count, avg/p50/p95/p99/min/max/total latency, spot-check pass rate, top_model, top_caller, active_callers, jobs_by_status; ?model=SUBSTR, ?caller=SUBSTR, ?since=TS filters
- `GET /shard/stats/by-caller` - count + top_model + avg/p95/p99/min/max latency per caller_node_id (?min_count=N, ?since=TS, ?sort=count|latency, ?model=SUBSTR, ?caller=SUBSTR; invalid → 422; total_in_buffer in response)
- `GET /shard/stats/by-hour` - time-series: count + count_pct + caller_count + model_count + top_caller + top_model + avg/p95/p99/min/max latency per bucket (?hours=N, ?caller=, ?model=SUBSTR, ?since=TS filters; total_in_buffer in response)
- `GET /shard/stats/by-model` - count + top_caller + avg/p50/p95/p99/min/max/total latency grouped by model_name (?min_count=N, ?since=TS, ?sort=count|latency, ?model=SUBSTR, ?caller=SUBSTR; invalid → 422; total_in_buffer in response)
- `GET /shard/stats/summary` - one-shot shard monitoring: count, avg/p95/p99/min/max latency, top_caller, top_model, total_shards_served; ?model=SUBSTR, ?caller=SUBSTR, ?since=TS filters
- `GET /network/peers` - raw peer list (no tracker enrichment; ?min_vram=, ?sort=vram, ?limit=N)
- `POST /inference` - single-turn inference (returns job_id); rate-limited, concurrent-capped
- `POST /inference/stream` - SSE token streaming (per-token idle timeout)
- `POST /shard` - raw layer execution (pipeline dispatch); records to shard_history
- `POST /node/stop` - graceful SIGTERM
- `WS /ws/metrics` - live GPU metrics (2s frames)

**Dashboard layout (3-row grid):**
- Row 1: NodeCard (SWR 2s → /metrics, SWR 10s → /health) | GpuSparkline (WS → /ws/metrics, Recharts) | PeerList (SWR 5s → /peers)
- Row 2: InferenceHistory (SWR 5s → /inference/history?limit=10, spot-check badges) | TrackerPanel (SWR 10s → /tracker/scores, reliability progress bars) | DiagnosticsPanel (SWR 30s → /diagnostics, uptime/role/tasks/peers/latency avgs/min_peers)
- Row 3: InferenceStats (SWR 10s → /inference/stats; avg/p50/p95 bars; spot-check pass rate bar; by-model breakdown)


## Cancelling a job

    DELETE /api/v1/jobs/{job_id}?reason=...

    {"job_id": "...", "state": "cancelled", "cancelled": true, "was": "running"}

Idempotent. `cancelled` is false when the job had already finished, which is not an error - a
dashboard cannot know whether an earlier press landed. Terminal states are left alone.

A cancelled job **settles**. D14 meters completed micro-batches, and twenty of twenty-four steps
is twenty steps of real work however the run ended. What separates it from a failure is that
nothing went wrong, so it is never recovered: the dispatcher skips terminal jobs, and
`resume_step` is deliberately left at -1 so a re-submit starts clean rather than inheriting a
half-finished run's checkpoint.

### How the stop reaches a stage that is training

Not by pushing anything at it. A supervisor running a trainer is blocked reading its stdout and
is polling for nothing, so there is nowhere to push to - and on this pool half the machines
cannot be dialled at all.

What it *is* doing is posting progress every couple of seconds, and that response already carries
the job state. The reporter thread watches for `cancelled`, sends the trainer SIGTERM, and gives
it 15 seconds before SIGKILL. Nothing new has to be reachable.

The trainer installs a SIGTERM handler that raises `SystemExit`. Python's default disposition
ends the process where it stands - no unwinding, no `finally`, and no chance for torch to release
the CUDA context, which is the one failure on this pool that needs root to clear. `SystemExit`
and not an `Exception`, so a cancel is not reported as an error: being asked to stop is not a
fault.

Measured end to end: a two-stage Qwen3-4B run cancelled at step 8 released 4454 MiB on one node
and 6971 MiB on the other within 25 seconds, both agents returned to polling, and credits settled
at 0.29952 and 0.16929.
