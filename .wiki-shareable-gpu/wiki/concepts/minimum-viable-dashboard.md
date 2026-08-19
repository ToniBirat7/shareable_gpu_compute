---
type: concept
title: "Minimum Viable Dashboard (3 Panels)"
tags: [dashboard-ux]
domain: dashboard-ux
merged_from: research/dashboard-ux
---

# Minimum Viable Dashboard

1. **Node Status Cards** — Card+Progress+Badge, SWR /metrics 2s
2. **GPU Sparkline** — Recharts AreaChart + useSWRSubscription /ws/metrics
3. **Peer List** — Table, SWR /peers 5s

Stack: Next.js 14 + shadcn/ui + Recharts + SWR + TypeScript 5
