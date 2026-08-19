---
type: source
title: "SWR vs WebSocket for 2s Metrics"
tags: [dashboard-ux, swr, websocket]
created: 2026-06-11
domain: dashboard-ux
merged_from: research/dashboard-ux
---

# SWR vs WebSocket

- SWR at 2s: 0.9 MB/hr per client (negligible)
- WS: sub-second, ~0.2 KB/message
- Recommendation: SWR for cards, WS for sparklines
