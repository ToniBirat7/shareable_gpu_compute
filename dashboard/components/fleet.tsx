"use client";

import useSWR from "swr";
import { Card, Chip, Empty, Gauge } from "@/components/ui";
import {
  V1, ago, fetcher, gb, healthTone, nodeColor, shortGpu, yieldText, type Fleet, type Worker,
} from "@/lib/orchestrator";

/** One machine. Free VRAM before anything else, because that is the figure the
 *  planner sizes against and the one D18's guard depends on being honest. */
export function WorkerCard({ w }: { w: Worker }) {
  return (
    <div className="rounded-[5px] border border-[var(--line)] bg-[var(--surface-2)] p-3">
      <div className="flex items-start justify-between gap-2">
        <div className="flex min-w-0 items-center gap-2">
          <span
            className="mt-[3px] h-2.5 w-2.5 shrink-0 rounded-[2px]"
            style={{ background: nodeColor(w.node_id) }}
          />
          <div className="min-w-0">
            <p className="truncate text-[13px] font-medium text-[var(--ink)]">{w.node_id}</p>
            <p className="truncate text-[11px] text-[var(--ink-muted)]">
              {shortGpu(w.gpu_name) || "no GPU reported"}
              {w.compute_capability ? ` · ${w.compute_capability}` : ""}
            </p>
          </div>
        </div>
        {/* A machine that stepped aside and one that died are both "not
            healthy", and an operator cannot act on the same word for both.
            The reason is what makes the difference legible: a room of
            unplugged laptops is a scheduling fact, a rack reading "thermal"
            is somebody's afternoon. */}
        <Chip tone={healthTone(w.health)}>
          {w.yield_reason ? `${w.health} · ${yieldText(w.yield_reason)}` : w.health}
        </Chip>
      </div>

      <div className="mt-3 space-y-1.5">
        <div className="flex items-baseline justify-between text-[11.5px]">
          <span className="text-[var(--ink-3)]">free</span>
          <span className="num text-[var(--ink)]">
            {gb(w.vram_free_gb)} <span className="text-[var(--ink-muted)]">of {gb(w.vram_total_gb)}</span>
          </span>
        </div>
        <Gauge free={w.vram_free_gb} total={w.vram_total_gb} />
      </div>

      <div className="mt-3 grid grid-cols-2 gap-x-3 gap-y-1 text-[11px]">
        <span className="text-[var(--ink-muted)]">
          {/* Declared, not detected. Whether a machine is departmental
              infrastructure or somebody's laptop is an administrative fact. */}
          tier {w.tier} {w.tier === 1 ? "lab" : "volunteer"}
        </span>
        <span className="num text-right text-[var(--ink-3)]">
          {w.host ? `${w.host}:${w.port}` : "no dial address"}
        </span>
        {/* Suspicion is continuous (D13). The raw phi is shown because the band
            it falls in is what drives dispatch, drain and promotion. */}
        <span className="num text-[var(--ink-muted)]">phi {w.phi.toFixed(2)}</span>
        <span className="num text-right text-[var(--ink-muted)]">
          {ago(w.seconds_since_heartbeat)}
        </span>
      </div>
    </div>
  );
}

export function FleetGrid({ compactView = false }: { compactView?: boolean }) {
  const { data, error } = useSWR<Fleet>(`${V1}/workers`, fetcher, { refreshInterval: 3000 });

  return (
    <Card
      title="Worker fleet"
      note={data ? `${data.dispatchable} of ${data.count} dispatchable` : undefined}
      right={
        data && data.unmeasured_links > 0 ? (
          <Chip tone="warn">{data.unmeasured_links} links unmeasured</Chip>
        ) : data ? (
          <Chip tone="good">all links measured</Chip>
        ) : null
      }
      bodyClass="p-4"
      footer={
        data && data.unmeasured_links > 0
          ? "Spike 1 measured a 2.7x difference between the two directions of one link between two laptops of the same model in the same building. Hardware does not predict link quality, so an unmeasured link is unknown rather than average, and the boundary cost of a plan using one is unknown rather than zero."
          : undefined
      }
    >
      {error && <Empty title="Cannot reach the orchestrator" body={`Nothing is answering at ${V1}.`} hint="uv run scripts/ops/orchestrator.py" />}
      {!error && !data && <p className="text-[12.5px] text-[var(--ink-muted)]">Loading</p>}
      {data?.workers.length === 0 && (
        <Empty
          title="No workers have joined"
          body="A machine joins by running the supervisor and pointing it at this orchestrator. It registers what it has, heartbeats, and polls for work."
          hint="DSCP_ORCHESTRATOR=http://host:8000 dscp-worker agent"
        />
      )}
      <div className={`grid gap-3 ${compactView ? "sm:grid-cols-2" : "sm:grid-cols-2 xl:grid-cols-3"}`}>
        {data?.workers.map((w) => (
          <WorkerCard key={w.node_id} w={w} />
        ))}
      </div>
    </Card>
  );
}
