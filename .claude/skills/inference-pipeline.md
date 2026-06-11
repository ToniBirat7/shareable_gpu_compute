---
name: inference-pipeline
description: >
  Wire the /inference endpoint stub to the real Dispatcher → run_shard() pipeline.
  Use when implementing issues #7/#8 — connecting FastAPI /inference to actual
  model execution via pipeline parallelism. This is Phase 1 Core work.
---

# inference-pipeline skill

Connect `daemon/api/server.py:/inference` stub to real model execution.

## Current state (stub at daemon/api/server.py:131)

```python
@app.post("/inference", response_model=InferenceResponse)
async def inference(req: InferenceRequest) -> InferenceResponse:
    # Phase 1 stub — full pipeline dispatch in issue #7/#8
    await asyncio.sleep(0.1)
    return InferenceResponse(text=f"[stub] prompt='{req.prompt[:40]}...'", ...)
```

## Target architecture

```
POST /inference
  → Dispatcher.plan(model_info, peers)       # allocate layers across nodes
  → for each stage: run_shard(TaskRequest)   # sequential forward pass
  → collect TaskResult chain                 # aggregate output tensor
  → tokenizer.decode(final_tensor)           # decode to text
  → InferenceResponse                        # return to caller
```

## Key files to modify

| File | Change |
|------|--------|
| `daemon/api/server.py` | Replace stub with real Dispatcher.dispatch() call |
| `daemon/scheduler/dispatcher.py` | Add dispatch() method that calls run_shard per stage |
| `daemon/execution/runner.py` | Already complete — run_shard() works |
| `daemon/models/loader.py` | Already complete — load_quantized_model() works |

## Implementation steps

1. **Load model on startup** in `lifespan()`:
   ```python
   app_state.model, app_state.tokenizer = load_quantized_model(
       model_name, cfg.quantization, cfg.model_cache_dir
   )
   ```

2. **Add Dispatcher.dispatch()** in `daemon/scheduler/dispatcher.py`:
   ```python
   async def dispatch(self, job: InferenceJob, model, tokenizer, app_state) -> InferenceResult:
       # 1. plan: allocate layers
       allocs, pipeline = self.plan(model_info, peers)
       # 2. encode input
       input_ids = tokenizer.encode(job.prompt, return_tensors="pt").to("cuda")
       # 3. run pipeline stages sequentially
       hidden = encode_tensor(model.model.embed_tokens(input_ids))
       for node_id, (start, end) in pipeline:
           result = await run_shard(TaskRequest(
               task_id=job.job_id, model_name=job.model_name,
               layer_start=start, layer_end=end, input_tensor_b64=hidden
           ), model, node_id)
           hidden = result.output_tensor_b64
       # 4. decode output
       output_ids = decode_tensor(hidden)
       text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
       return InferenceResult(job_id=job.job_id, text=text, ...)
   ```

3. **Update /inference endpoint** to call Dispatcher.dispatch().

4. **Wire active_tasks counter** in AppState for /metrics.

## Tests to write

- `tests/unit/test_dispatcher.py` — mock run_shard, verify pipeline ordering
- `tests/integration/test_two_node_sync.py` — 2-node TinyLlama subprocess test

## Prerequisites

Research phase must complete first — specifically:
- `research/pipeline-parallelism` (activation tensor sizes)
- `research/quantization` (VRAM math confirmation)
- `research/tensor-transport` (HTTP vs gRPC decision)
