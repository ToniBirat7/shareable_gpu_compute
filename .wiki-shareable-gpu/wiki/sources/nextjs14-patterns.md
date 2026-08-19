---
type: source
title: "Next.js 14 Real-Time Dashboard Patterns"
tags: [dashboard-ux, nextjs, swr]
created: 2026-06-11
domain: dashboard-ux
merged_from: research/dashboard-ux
---

# Next.js 14 App Router

- Real-time: needs `'use client'` components
- Route Handlers cannot handle WS upgrades — connect to daemon directly
- SWR at 2s: status cards (VRAM, GPU%, credits)
- `useSWRSubscription`: GPU sparkline via WS
- shadcn/ui + Recharts: standard stack
