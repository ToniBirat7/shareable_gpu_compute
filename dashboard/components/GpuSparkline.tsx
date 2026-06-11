"use client";

import useSWRSubscription, { type SWRSubscriptionOptions } from "swr/subscription";
import { AreaChart, Area, XAxis, YAxis, Tooltip, ResponsiveContainer } from "recharts";
import { Card, CardHeader, CardTitle, CardContent } from "@/components/ui/card";

interface WsMetric {
  gpu_utilization_pct: number;
  vram_used_gb: number;
  ts: number;
}

const MAX_POINTS = 60;
const RECONNECT_DELAY_MS = 3000;

export function GpuSparkline({ daemonUrl }: { daemonUrl: string }) {
  const wsUrl = daemonUrl.replace(/^http/, "ws") + "/ws/metrics";

  const { data: points = [] } = useSWRSubscription(
    wsUrl,
    (key: string, { next }: SWRSubscriptionOptions<WsMetric[], Error>) => {
      const buf: WsMetric[] = [];
      let ws: WebSocket;
      let closed = false;
      let retryHandle: ReturnType<typeof setTimeout> | null = null;

      function connect() {
        ws = new WebSocket(key);

        ws.onmessage = (ev) => {
          try {
            const msg = JSON.parse(ev.data as string) as Partial<WsMetric>;
            buf.push({
              gpu_utilization_pct: msg.gpu_utilization_pct ?? 0,
              vram_used_gb: msg.vram_used_gb ?? 0,
              ts: Date.now(),
            });
            if (buf.length > MAX_POINTS) buf.shift();
            next(null, [...buf]);
          } catch {
            // ignore malformed frames
          }
        };

        ws.onclose = () => {
          if (!closed) {
            retryHandle = setTimeout(connect, RECONNECT_DELAY_MS);
          }
        };

        ws.onerror = () => {
          ws.close();
        };
      }

      connect();

      return () => {
        closed = true;
        if (retryHandle !== null) clearTimeout(retryHandle);
        ws.close();
      };
    }
  );

  const formatted = points.map((p, i) => ({
    ...p,
    label: i === points.length - 1 ? "now" : "",
  }));

  return (
    <Card>
      <CardHeader className="pb-2">
        <CardTitle className="text-base">GPU Utilisation (live)</CardTitle>
      </CardHeader>
      <CardContent>
        {points.length === 0 ? (
          <p className="text-sm text-muted-foreground h-32 flex items-center justify-center">
            Waiting for WebSocket stream…
          </p>
        ) : (
          <ResponsiveContainer width="100%" height={128}>
            <AreaChart data={formatted} margin={{ top: 4, right: 4, left: -28, bottom: 0 }}>
              <defs>
                <linearGradient id="gpuGrad" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%" stopColor="hsl(var(--primary))" stopOpacity={0.4} />
                  <stop offset="95%" stopColor="hsl(var(--primary))" stopOpacity={0} />
                </linearGradient>
              </defs>
              <XAxis dataKey="label" tick={{ fontSize: 10 }} />
              <YAxis domain={[0, 100]} tick={{ fontSize: 10 }} unit="%" />
              <Tooltip
                formatter={(v: number) => [`${v.toFixed(1)}%`, "GPU util"]}
                contentStyle={{ fontSize: 12 }}
              />
              <Area
                type="monotone"
                dataKey="gpu_utilization_pct"
                stroke="hsl(var(--primary))"
                fill="url(#gpuGrad)"
                strokeWidth={1.5}
                dot={false}
                isAnimationActive={false}
              />
            </AreaChart>
          </ResponsiveContainer>
        )}
      </CardContent>
    </Card>
  );
}
