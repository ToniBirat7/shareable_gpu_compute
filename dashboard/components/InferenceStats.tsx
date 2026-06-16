"use client";

import useSWR from "swr";
import { Card, CardHeader, CardTitle, CardContent } from "@/components/ui/card";
import { Progress } from "@/components/ui/progress";

interface InferenceStatsData {
  count: number;
  avg_latency_ms: number | null;
  p50_latency_ms: number | null;
  p95_latency_ms: number | null;
  jobs_by_model: Record<string, number>;
  spot_check_count: number;
  spot_check_pass_rate: number | null;
}

const fetcher = (url: string) => fetch(url).then((r) => r.json());

function LatencyRow({
  label,
  value,
  max,
}: {
  label: string;
  value: number | null;
  max: number;
}) {
  const pct = value != null && max > 0 ? Math.min((value / max) * 100, 100) : 0;
  return (
    <div className="flex items-center gap-2 py-0.5">
      <span className="text-xs text-muted-foreground w-8">{label}</span>
      <Progress value={pct} className="h-1.5 flex-1" />
      <span className="text-xs font-mono tabular-nums w-16 text-right">
        {value != null ? `${value.toFixed(0)} ms` : "—"}
      </span>
    </div>
  );
}

export function InferenceStats({ daemonUrl }: { daemonUrl: string }) {
  const { data, error } = useSWR<InferenceStatsData>(
    `${daemonUrl}/inference/stats`,
    fetcher,
    { refreshInterval: 10000 }
  );

  const maxLatency = data?.p95_latency_ms ?? data?.avg_latency_ms ?? 0;
  const byModel = data ? Object.entries(data.jobs_by_model) : [];

  return (
    <Card>
      <CardHeader className="pb-2 flex flex-row items-center justify-between">
        <CardTitle className="text-base">Inference Stats</CardTitle>
        <span className="text-xs text-muted-foreground font-mono">
          {data ? `${data.count} job${data.count !== 1 ? "s" : ""}` : error ? "error" : "…"}
        </span>
      </CardHeader>
      <CardContent>
        {error ? (
          <p className="text-sm text-muted-foreground">Cannot reach daemon</p>
        ) : !data ? (
          <p className="text-sm text-muted-foreground">Loading…</p>
        ) : data.count === 0 ? (
          <p className="text-sm text-muted-foreground">No inference jobs yet</p>
        ) : (
          <div className="space-y-3">
            <div>
              <LatencyRow label="avg" value={data.avg_latency_ms} max={maxLatency} />
              <LatencyRow label="p50" value={data.p50_latency_ms} max={maxLatency} />
              <LatencyRow label="p95" value={data.p95_latency_ms} max={maxLatency} />
            </div>
            {data.spot_check_count > 0 && (
              <div className="flex items-center gap-2 py-0.5">
                <span className="text-xs text-muted-foreground w-16">spot-check</span>
                <Progress
                  value={(data.spot_check_pass_rate ?? 0) * 100}
                  className="h-1.5 flex-1"
                />
                <span className="text-xs font-mono tabular-nums w-16 text-right">
                  {data.spot_check_pass_rate != null
                    ? `${(data.spot_check_pass_rate * 100).toFixed(0)}% (${data.spot_check_count})`
                    : "—"}
                </span>
              </div>
            )}
            {byModel.length > 0 && (
              <div>
                <p className="text-xs text-muted-foreground mb-1">by model</p>
                {byModel.map(([model, count]) => (
                  <div key={model} className="flex justify-between py-0.5">
                    <span className="text-xs font-mono truncate max-w-[160px]" title={model}>
                      {model.split("/").pop()}
                    </span>
                    <span className="text-xs tabular-nums text-muted-foreground">{count}</span>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}
      </CardContent>
    </Card>
  );
}
