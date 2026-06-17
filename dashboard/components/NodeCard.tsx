"use client";

import useSWR from "swr";
import { Card, CardHeader, CardTitle, CardContent } from "@/components/ui/card";
import { Progress } from "@/components/ui/progress";
import { Badge } from "@/components/ui/badge";

interface Metrics {
  gpu_utilization_pct: number;
  vram_used_gb: number;
  vram_free_gb: number;
  vram_total_gb: number;
  cpu_utilization_pct: number;
  cpu_cores: number;
  ram_used_gb: number;
  ram_total_gb: number;
  active_tasks: number;
  total_tasks: number;
  total_credits: number;
  readiness: string;
  shard_count: number;
  inference_history_count: number;
  min_peers: number;
  inference_timeout_s: number;
  inference_p50_latency_ms: number | null;
  inference_p99_latency_ms: number | null;
  shard_p50_latency_ms: number | null;
  shard_p99_latency_ms: number | null;
  spot_check_pass_rate: number | null;
}

interface Health {
  node_id: string;
  uptime_seconds: number;
  role: string;
  model_loaded: boolean;
  shard_count: number;
  inference_history_count: number;
  avg_inference_latency_ms: number | null;
  inference_p50_latency_ms: number | null;
  inference_p99_latency_ms: number | null;
  shard_avg_latency_ms: number | null;
  shard_p50_latency_ms: number | null;
  shard_p99_latency_ms: number | null;
  inference_timeout_s: number;
  tracker_node_count: number;
  min_peers: number;
  spot_check_pass_rate: number | null;
}

const fetcher = (url: string) => fetch(url).then((r) => r.json());

function fmt(n: number, decimals = 1) {
  return n.toFixed(decimals);
}

function uptimeStr(seconds: number) {
  const h = Math.floor(seconds / 3600);
  const m = Math.floor((seconds % 3600) / 60);
  return h > 0 ? `${h}h ${m}m` : `${m}m`;
}

export function NodeCard({ daemonUrl }: { daemonUrl: string }) {
  const { data, error } = useSWR<Metrics>(`${daemonUrl}/metrics`, fetcher, {
    refreshInterval: 2000,
  });
  const { data: health } = useSWR<Health>(`${daemonUrl}/health`, fetcher, {
    refreshInterval: 10000,
  });

  const online = !error && !!data;

  return (
    <Card>
      <CardHeader className="flex flex-row items-center justify-between pb-2">
        <CardTitle className="text-base">Node Status</CardTitle>
        <Badge variant={online ? "default" : "destructive"}>
          {online ? data?.readiness ?? "online" : "offline"}
        </Badge>
      </CardHeader>
      <CardContent className="space-y-4">
        {data ? (
          <>
            {health && (
              <div className="text-xs text-muted-foreground font-mono truncate">
                {health.node_id}
              </div>
            )}

            <div className="grid grid-cols-2 gap-4 text-sm">
              <div>
                <p className="text-muted-foreground text-xs mb-1">Uptime</p>
                <p className="font-medium">
                  {health ? uptimeStr(health.uptime_seconds) : "—"}
                </p>
              </div>
              <div>
                <p className="text-muted-foreground text-xs mb-1">Tasks</p>
                <p className="font-medium">
                  {data.active_tasks} active / {data.total_tasks} total
                </p>
              </div>
              <div>
                <p className="text-muted-foreground text-xs mb-1">Role</p>
                <p className="font-medium capitalize">{health?.role ?? "—"}</p>
              </div>
              <div>
                <p className="text-muted-foreground text-xs mb-1">Credits</p>
                <p className="font-medium font-mono">
                  {data.total_credits.toFixed(6)} DSCP
                </p>
              </div>
            </div>

            <div className="space-y-2">
              <div className="flex justify-between text-xs">
                <span className="text-muted-foreground">GPU</span>
                <span>{fmt(data.gpu_utilization_pct)}%</span>
              </div>
              <Progress value={data.gpu_utilization_pct} />
            </div>

            <div className="space-y-2">
              <div className="flex justify-between text-xs">
                <span className="text-muted-foreground">VRAM</span>
                <span>
                  {fmt(data.vram_used_gb)} / {fmt(data.vram_total_gb)} GB
                </span>
              </div>
              <Progress
                value={data.vram_total_gb > 0 ? (data.vram_used_gb / data.vram_total_gb) * 100 : 0}
              />
            </div>

            <div className="space-y-2">
              <div className="flex justify-between text-xs">
                <span className="text-muted-foreground">CPU</span>
                <span>{fmt(data.cpu_utilization_pct)}%</span>
              </div>
              <Progress value={data.cpu_utilization_pct} />
            </div>

            <div className="space-y-2">
              <div className="flex justify-between text-xs">
                <span className="text-muted-foreground">RAM</span>
                <span>
                  {fmt(data.ram_used_gb)} / {fmt(data.ram_total_gb)} GB
                </span>
              </div>
              <Progress
                value={data.ram_total_gb > 0 ? (data.ram_used_gb / data.ram_total_gb) * 100 : 0}
              />
            </div>
          </>
        ) : (
          <p className="text-sm text-muted-foreground">
            {error ? "Cannot reach daemon" : "Loading…"}
          </p>
        )}
      </CardContent>
    </Card>
  );
}
