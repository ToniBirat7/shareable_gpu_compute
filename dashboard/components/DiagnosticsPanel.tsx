"use client";

import useSWR from "swr";
import { Card, CardHeader, CardTitle, CardContent } from "@/components/ui/card";

interface DiagnosticsData {
  version: string;
  node_id: string;
  network_id: string;
  role: string;
  uptime_seconds: number;
  readiness: string;
  model_loaded: boolean;
  active_tasks: number;
  max_concurrent_tasks: number;
  min_peers: number;
  peer_count: number;
  tracker_node_count: number;
  shard_count: number;
  inference_history_count: number;
  inference_avg_latency_ms: number | null;
  shard_recent_avg_latency_ms: number | null;
  inference_timeout_s: number;
}

const fetcher = (url: string) => fetch(url).then((r) => r.json());

function formatUptime(seconds: number): string {
  if (seconds < 60) return `${seconds.toFixed(0)}s`;
  if (seconds < 3600) return `${Math.floor(seconds / 60)}m ${Math.floor(seconds % 60)}s`;
  const h = Math.floor(seconds / 3600);
  const m = Math.floor((seconds % 3600) / 60);
  return `${h}h ${m}m`;
}

function Row({ label, value }: { label: string; value: React.ReactNode }) {
  return (
    <div className="flex justify-between py-1 border-b border-border/40 last:border-0">
      <span className="text-xs text-muted-foreground">{label}</span>
      <span className="text-xs font-mono">{value}</span>
    </div>
  );
}

export function DiagnosticsPanel({ daemonUrl }: { daemonUrl: string }) {
  const { data, error } = useSWR<DiagnosticsData>(
    `${daemonUrl}/diagnostics`,
    fetcher,
    { refreshInterval: 30000 }
  );

  return (
    <Card>
      <CardHeader className="pb-2 flex flex-row items-center justify-between">
        <CardTitle className="text-base">Node Diagnostics</CardTitle>
        <span className="text-xs text-muted-foreground font-mono">
          {data ? `v${data.version}` : error ? "error" : "…"}
        </span>
      </CardHeader>
      <CardContent>
        {error ? (
          <p className="text-sm text-muted-foreground">Cannot reach daemon</p>
        ) : !data ? (
          <p className="text-sm text-muted-foreground">Loading…</p>
        ) : (
          <div>
            <Row label="node_id" value={data.node_id.slice(0, 16) + (data.node_id.length > 16 ? "…" : "")} />
            <Row label="network" value={data.network_id} />
            <Row label="role" value={data.role} />
            <Row label="uptime" value={formatUptime(data.uptime_seconds)} />
            <Row label="readiness" value={data.readiness} />
            <Row label="model" value={data.model_loaded ? "loaded" : "not loaded"} />
            <Row label="active tasks" value={`${data.active_tasks} / ${data.max_concurrent_tasks || "∞"}`} />
            <Row label="min peers" value={data.min_peers} />
            <Row label="peers" value={`${data.peer_count} DHT · ${data.tracker_node_count} tracked`} />
            <Row label="shards served" value={data.shard_count} />
            <Row label="shard avg lat" value={data.shard_recent_avg_latency_ms != null ? `${data.shard_recent_avg_latency_ms.toFixed(0)} ms` : "—"} />
            <Row label="infer jobs" value={data.inference_history_count} />
            <Row label="infer avg lat" value={data.inference_avg_latency_ms != null ? `${data.inference_avg_latency_ms.toFixed(0)} ms` : "—"} />
            <Row label="infer timeout" value={`${data.inference_timeout_s}s`} />
          </div>
        )}
      </CardContent>
    </Card>
  );
}
