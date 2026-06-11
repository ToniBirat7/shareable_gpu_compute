---
type: synthesis
title: "DSCP Implementation Roadmap — Phase 1 Core"
tags: [roadmap, implementation, synthesis]
created: 2026-06-11
---

# DSCP Implementation Roadmap — Phase 1 Core

Research phase complete. This roadmap maps findings → GitHub issues → implementation order.

## Priority order (research-derived)

Ordered by: (1) blocking dependencies, (2) risk, (3) complexity.

---

## Sprint 1: Bug Fixes (pre-requisite for everything)

These bugs exist today and block correct behavior in Phase 1 Core.

### Fix 1: p2p-networking — `use_auto_relay=True` in registry.py

**File:** `daemon/node/registry.py`  
**Change:** Add `use_auto_relay=True, client_mode=(role == "peer")` to DHT init  
**Impact:** Enables ~30% of home users behind symmetric NAT  
**Risk if skipped:** 30% of peers permanently unreachable  
**Effort:** 5 minutes

```python
dht = hivemind.DHT(
    initial_peers=bootstrap_peers,
    use_auto_relay=True,
    client_mode=(role == "peer"),
    start=True,
)
```

### Fix 2: fault.py — cancel losing tasks in run_with_redundancy()

**File:** `daemon/scheduler/fault.py`  
**Change:** Add `task.cancel()` + `asyncio.gather(*pending, return_exceptions=True)` after winner  
**Impact:** Prevents coroutine leaks under load  
**Risk if skipped:** Memory/connection leak accumulates in production  
**Effort:** 15 minutes

### Fix 3: sandbox.py — Tier 1 hardening

**File:** `daemon/execution/sandbox.py`  
**Change:** Add `setrlimit` (CPU/AS/FSIZE) + non-root UID  
**Impact:** Prevents runaway resource consumption; required before public beta  
**Effort:** 30 minutes

---

## Sprint 2: Wire /inference endpoint (issues #7 and #8)

**Goal:** POST /inference → real TinyLlama output (no stub)  
**Source:** [[.wiki-branch-pipeline-parallelism]], [[.wiki-branch-tensor-transport]]

### Step 1: Load model on startup

File: `daemon/api/server.py` — `lifespan()`

```python
app_state.model, app_state.tokenizer = load_quantized_model(
    model_name=cfg.model_name,
    quantization=cfg.quantization,      # "4bit" → NF4+dq
    cache_dir=cfg.model_cache_dir,
)
```

### Step 2: Add Dispatcher.dispatch()

File: `daemon/scheduler/dispatcher.py`

```python
async def dispatch(self, job: InferenceJob, model, tokenizer, app_state) -> InferenceResult:
    # 1. Plan layer allocation
    allocs, pipeline = self.plan(model_info, app_state.peers)
    
    # 2. Encode input
    input_ids = tokenizer.encode(job.prompt, return_tensors="pt").to("cuda")
    hidden = encode_tensor(model.model.embed_tokens(input_ids))
    
    # 3. Run pipeline stages sequentially
    # Cache activation for fault recovery (ADR-004)
    activation_cache = {}
    for stage_idx, (node_id, (start, end)) in enumerate(pipeline):
        activation_cache[stage_idx] = hidden  # client-side cache
        result = await run_shard(TaskRequest(
            task_id=job.job_id,
            model_name=job.model_name,
            layer_start=start,
            layer_end=end,
            input_tensor_b64=hidden,
        ), model, node_id)
        hidden = result.output_tensor_b64
    
    # 4. Decode
    output_ids = decode_tensor(hidden)
    text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    
    return InferenceResult(job_id=job.job_id, text=text)
```

### Step 3: Update /inference endpoint

File: `daemon/api/server.py` — replace stub:

```python
@app.post("/inference", response_model=InferenceResponse)
async def inference(req: InferenceRequest) -> InferenceResponse:
    job = InferenceJob(job_id=str(uuid4()), prompt=req.prompt, model_name=req.model)
    app_state.active_tasks += 1
    try:
        result = await app_state.dispatcher.dispatch(job, app_state.model, app_state.tokenizer, app_state)
        await record_task(job_id=result.job_id, output_hash=sha256_hash(req.prompt, result.text))
        return InferenceResponse(text=result.text, job_id=result.job_id, ...)
    finally:
        app_state.active_tasks -= 1
```

---

## Sprint 3: Integration test — 2-node TinyLlama (issue #16)

**Goal:** Automated test spinning up 2 daemon processes, verifying end-to-end inference  
**Source:** [[.wiki-branch-hardware-benchmarks]], [[.wiki-branch-pipeline-parallelism]]

File: `tests/integration/test_two_node_sync.py`

```python
async def test_two_node_tinyllama():
    # 1. Start bootstrap node (port 8000)
    bootstrap = await start_node(role="bootstrap", port=8000)
    # 2. Start peer node (port 8001)
    peer = await start_node(role="peer", bootstrap=bootstrap.multiaddr, port=8001)
    # 3. POST /inference to bootstrap
    resp = await client.post("http://localhost:8000/inference", json={"prompt": "Hello", "model": "tinyllama"})
    assert resp.status_code == 200
    assert len(resp.json()["text"]) > 0
    # 4. Verify metrics
    metrics = await client.get("http://localhost:8000/metrics")
    assert metrics.json()["vram_used_gb"] > 0
```

---

## Sprint 4: Dashboard (issue #13)

**Goal:** Next.js 14 dashboard with 3 panels  
**Source:** [[.wiki-branch-dashboard-ux]]

### Components to implement

| Component | File | Library | Endpoint |
|-----------|------|---------|---------|
| NodeCard | dashboard/components/NodeCard.tsx | shadcn Card+Progress+Badge | GET /metrics |
| GpuSparkline | dashboard/components/GpuSparkline.tsx | Recharts AreaChart | WS /ws/metrics |
| PeerList | dashboard/components/PeerList.tsx | shadcn Table | GET /peers |
| Dashboard page | dashboard/app/page.tsx | useSWR + layout | — |

### Key pattern (GPU sparkline)
```typescript
// dashboard/components/GpuSparkline.tsx
'use client'
import useSWRSubscription from 'swr/subscription'

export function GpuSparkline({ daemonUrl }: { daemonUrl: string }) {
  const { data } = useSWRSubscription(
    `${daemonUrl.replace('http', 'ws')}/ws/metrics`,
    (key, { next }) => {
      const ws = new WebSocket(key)
      ws.onmessage = e => next(null, JSON.parse(e.data))
      ws.onerror = e => next(new Error('ws error'))
      return () => ws.close()
    }
  )
  // render AreaChart with data...
}
```

---

## Sprint 5: Incentive tracking (output hash + spot-check)

**Goal:** Extend ledger for proof-of-computation Phase 1 baseline  
**Source:** [[.wiki-branch-incentive-design]]

Files to modify:
- `daemon/accounting/ledger.py`: add `output_hash`, `spot_check_passed` to TaskRecord
- `daemon/scheduler/dispatcher.py`: 5% random spot-check re-execution

---

## Deferred to Phase 2

| Item | Reason | Source |
|------|--------|--------|
| gRPC binary transport | HTTP+b64 sufficient for Phase 1 (seq=1 activation) | tensor-transport |
| AWQ quantization | NF4 sufficient quality, simpler | quantization |
| seccomp-BPF sandbox | Tier 1 sufficient for trusted-peer network | security-model |
| TOPLOC activation verification | 0.26 ms/token — implement after Phase 1 stable | security-model |
| Signed DHT capability records | Not needed for trusted-peer Phase 1 | security-model |
| On-chain settlement | SQLite ledger sufficient for Phase 1 | incentive-design |
| Burn-and-mint token model | Helium pattern — Phase 2 tokenomics | incentive-design |

---

## Completion checklist

### Phase 1 Core done when:
- [ ] Fix 1: `use_auto_relay=True` in registry.py
- [ ] Fix 2: coroutine leak in fault.py
- [ ] Fix 3: Tier 1 sandbox in sandbox.py
- [ ] `/inference` returns real TinyLlama output (not stub)
- [ ] Integration test: 2-node subprocess test passes
- [ ] `/metrics` shows real VRAM + task count
- [ ] Dashboard: NodeCard + GpuSparkline + PeerList render real data
- [ ] `uv run pytest tests/ -v` all passing

### Research phase done ✅:
- [x] All 10 domain wikis populated
- [x] Feasibility verdict: GO with 3 conditions
- [x] 7 ADRs written
- [x] Implementation roadmap written
- [x] Pulse state updated
