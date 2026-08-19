---
type: concept
title: "run_with_redundancy() + Bug"
tags: [fault-tolerance]
domain: fault-tolerance
merged_from: research/fault-tolerance
---

# run_with_redundancy()

Race pattern: dispatch to N nodes, accept first result.

## Bug in daemon/scheduler/fault.py

Losing coroutines abandoned (fire-and-forget) → resource leak.

```python
# Fix
winner, *pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
for t in pending:
    t.cancel()
await asyncio.gather(*pending, return_exceptions=True)
```
