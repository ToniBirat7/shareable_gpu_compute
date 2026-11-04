"use client";

import useSWR from "swr";
import { Card, Chip, Empty, Page, Row, RowPairs, Span, Stat } from "@/components/ui";
import { LossChart } from "@/components/charts";
import { FleetGrid, useNodeColor } from "@/components/fleet";
import { JobQueue, PlanBar, useSelectedJob } from "@/components/jobs";
import {
  V1, compact, fetcher, poolable,
  type DispatcherStatus, type Fleet, type Job,
} from "@/lib/orchestrator";
import { every } from "@/lib/live";
import { runState } from "@/lib/words";

export default function Desk() {
  const nodeColor = useNodeColor();
  const { data: fleet, error: unreachable } = useSWR<Fleet>(`${V1}/workers`, fetcher, {
    refreshInterval: every(3000),
  });
  const { data: jobs } = useSWR<{ count: number; jobs: Job[] }>(`${V1}/jobs`, fetcher, {
    refreshInterval: every(2000),
  });
  const { data: credits } = useSWR<{ nodes: number; net: number }>(`${V1}/credits`, fetcher, {
    refreshInterval: every(6000),
  });
  const { data: disp } = useSWR<DispatcherStatus>(`${V1}/dispatcher`, fetcher, {
    refreshInterval: every(6000),
  });
  const [job, selected, select] = useSelectedJob();

  const workers = fleet?.workers ?? [];
  // Dispatchable only. A total that counts draining machines promises
  // hardware the planner will refuse to use.
  const pooled = poolable(workers);
  const biggest = workers.reduce(
    (a, w) => (w.dispatchable ? Math.max(a, w.vram_free_gb) : a), 0);
  const running = (jobs?.jobs ?? []).filter((j) => j.state === "running").length;
  const stages = job?.plan?.assignments.flatMap((g) => g.stages) ?? [];

  return (
    <Page
      eyebrow="The array"
      title="One instrument, assembled from parts nobody owns alone"
      lede={
        <>
          No single card in this department can hold a model worth fine-tuning. The pool can. This
          is what it currently has, what it is training, and who is owed for it.
        </>
      }
    >
      <div className="mb-4 grid grid-cols-2 gap-3 lg:grid-cols-4">
        <Stat
          label="Pooled free VRAM"
          value={fleet ? pooled.toFixed(1) : "-"}
          unit={fleet ? "GB" : undefined}
          tone={fleet?.count === 0 ? "muted" : "signal"}
          // "No cards reporting" was said before the pool had been asked, and
          // of a pool that could not be reached (U12).
          sub={
            !fleet
              ? unreachable ? "the coordinator is not answering" : "reading the pool"
              : biggest > 0
                ? `largest single card, ${biggest.toFixed(1)} GB`
                : workers.length > 0
                  ? "no card is taking work"
                  : "nobody is attached right now"
          }
        />
        <Stat
          label="Dispatchable"
          value={fleet ? fleet.dispatchable : "-"}
          unit={fleet ? `of ${fleet.count}` : undefined}
          // Red for machines that are here and cannot work. Nobody here is the
          // pool between sessions, every evening, and is not a fault (D23, U31).
          tone={!fleet ? "ink" : fleet.count === 0 ? "muted" : fleet.dispatchable === 0 ? "crit" : "ink"}
          sub={fleet?.count === 0 ? "nobody is attached right now" : "only healthy nodes may be given work"}
        />
        <Stat
          label="Jobs running"
          value={jobs ? running : "-"}
          unit={jobs ? `of ${jobs.count}` : undefined}
          tone={running > 0 ? "signal" : "muted"}
          sub={!disp ? "" : disp.running ? `watched every ${disp.interval_s}s` : "nothing is watching"}
        />
        <Stat
          label="Ledger"
          value={credits ? credits.nodes : "-"}
          unit={credits ? "nodes" : undefined}
          tone={credits && credits.net !== 0 ? "crit" : "ink"}
          // Every job debits its submitter exactly what it credited the pool, so
          // a non-zero net means an entry lost its counterpart.
          sub={credits ? (credits.net === 0 ? "balanced" : `net ${credits.net}, not balanced`) : ""}
        />
      </div>

      {/* Three rows, so that no column ends a screen short of its neighbour
          whatever the pool's size: the curve beside the queue and the pool,
          the curve taking the height they need; the machines at full width;
          how the pool runs at full width. In two columns the machine cards
          sat under the curve and the side column ended 293 px early with four
          machines, and later still with eight. */}
      <div className="grid gap-4 lg:grid-cols-3">
        <Card
          className="flex flex-col lg:col-span-2" bodyClass="flex flex-1 flex-col p-4"
          title={job ? `${job.model_name} loss` : "Loss"}
          note={job?.job_id}
          right={job ? <Chip tone={runState(job).tone}>{runState(job).label}</Chip> : null}
        >
          {job && Object.keys(job.progress.losses).length > 0 ? (
            <>
              <LossChart losses={job.progress.losses} height={200} fill />
              {stages.length > 0 && (
                <div className="mt-4 border-t border-[var(--line)] pt-3.5">
                  <div className="overline mb-2">How the model is cut</div>
                  <PlanBar groups={job.plan?.assignments ?? []} layers={job.layers} />
                </div>
              )}
            </>
          ) : (
            <div className="flex flex-1 flex-col justify-center">
              <Empty
                title={jobs ? "Nothing training right now" : unreachable ? "The coordinator is not answering" : "Reading the pool"}
                body="Losses reach here the long way round: the trainer prints them, the supervisor forwards the lines it was already reading, and the orchestrator folds them into the job."
              />
            </div>
          )}
        </Card>

        <div className="space-y-4">
          <JobQueue selected={selected} onSelect={select} max={6} />

          {/* The bar is each machine's free memory. Its note promised a warm "held"
              part as well, which nothing here draws (F28). */}
          <Card title="The pool, by machine" note="free GPU memory on each machine">
            {workers.length === 0 ? (
              <p className="text-[13px] text-[var(--ink-muted)]">
                {fleet ? "Nobody is attached right now." : unreachable ? "The coordinator is not answering." : "Reading the pool."}
              </p>
            ) : (
              <>
                <Span
                  tall
                  parts={workers.map((w) => ({
                    key: w.node_id,
                    size: Math.max(w.vram_free_gb, 0.05),
                    color: nodeColor(w.node_id),
                    title: `${w.node_id}: ${w.vram_free_gb.toFixed(1)} GB free`,
                  }))}
                />
                <div className="mt-3">
                  {workers.map((w) => (
                    <Row
                      key={w.node_id}
                      label={
                        <span className="inline-flex items-center gap-1.5">
                          <span
                            className="h-2 w-2 rounded-[2px]"
                            style={{ background: nodeColor(w.node_id) }}
                          />
                          {w.node_id}
                        </span>
                      }
                      value={`${w.vram_free_gb.toFixed(1)} / ${w.vram_total_gb.toFixed(1)} GB`}
                    />
                  ))}
                </div>
              </>
            )}
          </Card>
        </div>
      </div>

      <div className="mt-4 space-y-4">
        <FleetGrid compactView />

        {(disp || fleet) && (
          <Card title="How the pool runs" note="the dispatcher's limits, and the links between machines">
            <RowPairs>
              {disp && (
                <>
                  <Row label="Ticks" value={disp.ticks} />
                  <Row label="Restarts allowed" value={disp.max_restarts} />
                  <Row label="Stall threshold" value={`${disp.stall_after_s}s`} />
                  <Row label="Must start within" value={`${disp.start_within_s}s`} />
                </>
              )}
              {fleet && (
                <>
                  <Row
                    label="Measured between machines"
                    value={
                      fleet.unmeasured_links === 0
                        ? "all"
                        : `${fleet.unmeasured_links} unmeasured`
                    }
                    tone={fleet.unmeasured_links === 0 ? "good" : "warn"}
                  />
                  {/* A plan of one stage a group has no boundary to send one over. */}
                  <Row label="Activation per boundary" value={
                    !job?.plan ? "-"
                      : job.plan.stages_per_group > 1 ? `${compact(job.plan.activation_bytes)}B`
                      : "none"
                  } />
                </>
              )}
            </RowPairs>
            {disp && (
              <>
                {disp.last.recovered.length > 0 && (
                  <p className="mt-2 text-[12px] leading-relaxed text-[var(--warn)]">
                    {disp.last.recovered[0].reason}
                  </p>
                )}
                {disp.last.failed.length > 0 && (
                  <p className="mt-2 text-[12px] leading-relaxed text-[var(--crit)]">
                    {disp.last.failed[0].reason}
                  </p>
                )}
              </>
            )}
          </Card>
        )}
      </div>
    </Page>
  );
}
