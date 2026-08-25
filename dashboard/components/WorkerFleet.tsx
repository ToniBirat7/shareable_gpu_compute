"use client";

// Who is online, what they have, and whether the solver may use them.
//
// Free VRAM rather than total, because that is what the planner sizes against
// and what D18's guard depends on being reported honestly. A lab GPU with
// someone logged in has less to offer than its spec sheet says.

import useSWR from "swr";
import { Card, CardHeader, CardTitle, CardContent } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Progress } from "@/components/ui/progress";
import { V1, fetcher, gb, healthVariant, type Fleet, type Worker } from "@/lib/orchestrator";

function WorkerRow({ w }: { w: Worker }) {
  // The bar fills with what is *free*, matching the number beside it. Filling
  // it with what is used would make a busy machine look like a full one, and
  // free is the only figure the planner actually sizes against.
  const freePct = w.vram_total_gb > 0 ? (w.vram_free_gb / w.vram_total_gb) * 100 : 0;

  return (
    <div className="rounded-md border border-border p-3 space-y-2">
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0">
          <p className="font-medium truncate">{w.node_id}</p>
          <p className="text-xs text-muted-foreground truncate">
            {w.gpu_name || "no GPU reported"}
            {w.compute_capability ? ` · ${w.compute_capability}` : ""}
          </p>
        </div>
        <Badge variant={healthVariant(w.health)}>{w.health}</Badge>
      </div>

      <div className="space-y-1">
        <div className="flex justify-between text-xs">
          {/* Free is the number the planner uses, so it is the number shown. */}
          <span className="text-muted-foreground">VRAM free</span>
          <span className="font-mono">
            {gb(w.vram_free_gb)} of {gb(w.vram_total_gb)}
          </span>
        </div>
        <Progress value={freePct} />
      </div>

      <div className="flex items-center justify-between text-xs text-muted-foreground">
        <span>
          {/* Declared, not detected: whether a machine is departmental
              infrastructure or somebody's laptop is an administrative fact. */}
          Tier {w.tier} {w.tier === 1 ? "(lab)" : "(volunteer)"}
        </span>
        <span className="font-mono">
          {w.host ? `${w.host}:${w.port}` : "no dial address"}
        </span>
      </div>

      <div className="flex items-center justify-between text-xs text-muted-foreground">
        {/* Suspicion is continuous (D13). The raw phi is shown because the
            band it falls in is what drives dispatch, drain and promotion. */}
        <span>phi {w.phi.toFixed(2)}</span>
        <span>last beat {w.seconds_since_heartbeat.toFixed(0)}s ago</span>
      </div>
    </div>
  );
}

export function WorkerFleet() {
  const { data, error } = useSWR<Fleet>(`${V1}/workers`, fetcher, {
    refreshInterval: 3000,
  });

  return (
    <Card className="lg:col-span-2">
      <CardHeader className="flex flex-row items-center justify-between pb-2">
        <CardTitle className="text-base">Worker fleet</CardTitle>
        {data && (
          <div className="flex gap-2">
            <Badge variant="secondary">{data.count} joined</Badge>
            <Badge variant={data.dispatchable > 0 ? "default" : "destructive"}>
              {data.dispatchable} dispatchable
            </Badge>
          </div>
        )}
      </CardHeader>
      <CardContent className="space-y-3">
        {error && <p className="text-sm text-muted-foreground">Cannot reach the orchestrator</p>}
        {!error && !data && <p className="text-sm text-muted-foreground">Loading</p>}
        {data && data.workers.length === 0 && (
          <p className="text-sm text-muted-foreground">
            No workers have joined. Start one with <code>dscp-worker agent</code>.
          </p>
        )}
        <div className="grid gap-3 sm:grid-cols-2">
          {data?.workers.map((w) => (
            <WorkerRow key={w.node_id} w={w} />
          ))}
        </div>
        {data && data.unmeasured_links > 0 && (
          // Spike 1 found a 2.7x directional difference between two laptops of
          // the same model in the same building. An unmeasured link is unknown,
          // not average, and a plan resting on one has an unknown boundary cost.
          <p className="text-xs text-muted-foreground border-t border-border pt-3">
            {data.unmeasured_links} link{data.unmeasured_links === 1 ? "" : "s"} never measured.
            Hardware does not predict link quality, so the boundary cost of a plan using
            them is unknown rather than zero.
          </p>
        )}
      </CardContent>
    </Card>
  );
}
