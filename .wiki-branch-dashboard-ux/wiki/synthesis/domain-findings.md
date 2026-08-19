---
type: synthesis
title: "Dashboard UX Findings"
domain: dashboard-ux
created: 2026-06-11
---

# Dashboard UX Domain Findings

## Key finding

Use SWR polling at 2s over raw WebSocket for Phase 1; WebSocket is reserved for GPU sparkline only via a custom hook, not a Next.js API route, because App Router cannot handle WS upgrades natively.

## Recommended transport

SWR polling (refreshInterval: 2000) against /metrics and /peers for all panels; raw browser WebSocket (new WebSocket('ws://…/ws/metrics')) in a custom useMetricsStream hook for the GPU sparkline only — bypasses the App Router WS limitation entirely by connecting directly to the FastAPI daemon, not through a Next.js route handler.

## Minimum viable panels

[
  "NodeStatus",
  "MetricsChart",
  "PeerList"
]

## Component spec

| Panel | File | Data source | shadcn/ui | Recharts component | Update cadence |
|---|---|---|---|---|---|
| NodeStatus | app/components/NodeStatus.tsx | GET /health (SWR) | Card, Badge | — | 5s poll |
| MetricsChart | app/components/MetricsChart.tsx | useMetricsStream() WS hook | ChartContainer, ChartTooltip | AreaChart + Area (gpu_utilization_pct, vram_used_gb) | 2s push |
| PeerList | app/components/PeerList.tsx | GET /peers (SWR) | Table, TableBody, TableRow, Badge | — | 2s poll |
| SwarmGraph | app/components/SwarmGraph.tsx | GET /peers (SWR) | Card | react-force-graph-2d (ForceGraph2D) |

## Synthesis

## DSCP Phase 1 Dashboard — UX Synthesis

### Transport Decision

The confirmed App Router WebSocket constraint (vercel/next.js #58698, still unresolved) makes it impossible to handle WS upgrade requests inside `app/api/` route handlers. The correct split for Phase 1 is:

- **SWR polling at `refreshInterval: 2000`** for all REST endpoints (`/health`, `/metrics`, `/peers`). Simplest to implement, survives reconnection automatically, and the 2 s cadence matches the daemon's own refresh rate on `/metrics`.
- **Raw browser WebSocket** (`new WebSocket('ws://localhost:8000/ws/metrics')`) inside a single `useMetricsStream` custom hook for the GPU sparkline. The hook connects directly to the FastAPI daemon — no Next.js route handler in the path — so the App Router limitation is irrelevant. Reconnect logic is 5 lines with `useEffect` cleanup.

SSE would be the production upgrade path (HTTP/2-native, zero firewall issues), but it requires a daemon-side `/metrics/stream` SSE endpoint that does not yet exist. Add it in Phase 2.

### Minimum Viable Panels

**NodeStatus** — pulls `/health`: node_id (truncated), uptime badge, role badge (bootstrap/peer), GPU model name, total VRAM. Uses `Card` + `Badge` from shadcn/ui. No chart needed.

**MetricsChart** — consumes the `useMetricsStream` WebSocket hook. Displays a 60-point rolling window of `gpu_utilization_pct` and `vram_used_gb` as a dual-series `AreaChart`. Wrap in `ChartContainer` with `aspect-video` class — mandatory, otherwise Recharts `ResponsiveContainer` measures zero on first render and produces a blank canvas.

**PeerList** — polls `/peers` at 2 s. Renders `count` as a headline badge, then a shadcn/ui `Table` with columns: peer_id (first 8 chars), capabilities (VRAM, GPU name), status dot. For Phase 1 (2–20 nodes) a table is clearer than a force graph and requires zero extra dependencies.

**SwarmGraph** (defer to Phase 1.5) — `react-force-graph-2d` (vasturiano) renders nodes as circles sized by VRAM, edges for active pipeline links. Canvas/WebGL, auto-pauses when simulation settles. Add only once peer count exceeds ~8 and pipeline links are real data.

### Component Spec

See `component_spec` field for the full table (panel, file path, data source, shadcn/ui primitives, Recharts component, cadence).

### Implementation Priority

1. Scaffold `dashboard/` with `npx create-next-app@14 --app --typescript --tailwind`.
2. Install: `npx shadcn@latest init`, `npx shadcn@latest add card badge table progress chart`.
3. Install Recharts: already bundled with shadcn chart — no separate install needed.
4. Write `lib/api.ts`: typed fetchers for `/health`, `/metrics`, `/peers` (base URL from `NEXT_PUBLIC_DAEMON_URL` env var, defaults to `http://localhost:8000`).
5. Write `hooks/useMetricsStream.ts`: raw WebSocket hook with 60-point ring buffer, returns `MetricPoint[]`.
6. Build `NodeStatus` → `PeerList` → `MetricsChart` in that order (each adds one new pattern).
7. Compose in `app/page.tsx` as a 2-column grid: left `NodeStatus` + `PeerList`, right `MetricsChart` spanning full height.
8. Add `CreditsMeter` (RadialBarChart) below NodeStatus once ledger wiring is confirmed in the daemon.

### Key Constraints to Encode

- `ChartContainer` must have explicit height class (`h-[300px]` or `aspect-video`).
- `NEXT_PUBLIC_DAEMON_URL` must be set in `.env.local` for the WS URL as well (`ws://…`).
- SWR `fetcher` should throw on non-2xx so `useSWR` error state is populated — daemon is not always running in dev.
- `react-force-graph-2d` requires `dynamic(() => import(…), { ssr: false })` — it calls `window` on load.

## Implementation

| Panel | Library | Endpoint | Interval |
|-------|---------|---------|----------|
| Node cards | shadcn Card+Progress | GET /metrics | 2s SWR |
| GPU sparkline | Recharts AreaChart | WS /ws/metrics | real-time |
| Peer list | shadcn Table | GET /peers | 5s SWR |

## Checklist

- [x] App Router WS limitation documented
- [x] SWR vs WS recommendation made
- [x] useSWRSubscription pattern documented
- [x] 3-panel minimum dashboard specified
- [x] shadcn/ui + Recharts component list documented
