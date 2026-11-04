import { Card, Chip, Empty, Span, Stat } from "@dash/components/ui";
import type { Fleet, Job } from "@dash/lib/orchestrator";
import { healthTone, nodeColors, poolable, runRank, shortGpu, stepsDone } from "@dash/lib/orchestrator";
import { idleWhy, lossText, runState, workerWhy, workerWord } from "@dash/lib/words";

import { api, type LocalStatus } from "../api";
import { Frame, usePoll } from "../parts";

/** The pool, from the same endpoints the web dashboard reads - which is what
 *  keeps the two in agreement: neither holds state of its own. */
export function Pool({ status, hasPool = true, onSettings }: {
  status: LocalStatus | null | undefined; hasPool?: boolean; onSettings?: () => void;
}) {
  const { data: fleet, error } = usePoll<Fleet>(() => api<Fleet>("workers"), 5_000, "", (e) => e.kind === "cluster");
  const { data: jobs } = usePoll<{ jobs: Job[] }>(() => api<{ jobs: Job[] }>("jobs"), 8_000, "", (e) => e.kind !== "cluster");
  const me = status?.node_id;
  const workers = fleet?.workers ?? [];
  const nodeColor = nodeColors(workers.map((w) => w.node_id));
  // The web's order and the web's count (`runRank`): every job not over, a
  // resting one included, then the four that ended last.
  const all = jobs?.jobs ?? [];
  const running = all.filter((j) => j.state === "running").length;
  const active = all.filter((j) => runRank(j) < 3).sort((a, b) => runRank(a) - runRank(b));
  const recent = all.filter((j) => runRank(j) === 3).slice(-4).reverse();

  if (!hasPool) {
    return (
      <Frame eyebrow="Pool" title="No pool yet">
        <Card>
          <Empty title="This machine is in no pool"
                 body="Join one with the link or code you were given; its machines and runs appear here then."
                 action={<button className="btn btn-primary" onClick={onSettings}>Join a pool</button>} />
        </Card>
      </Frame>
    );
  }

  if (error && !fleet) {
    return (
      <Frame eyebrow="Pool" title="Can't reach the pool">
        <Card><Empty title="The coordinator did not answer" body={error} /></Card>
      </Frame>
    );
  }

  return (
    <Frame eyebrow="Pool" title="The pool" lede="Every machine lending a GPU, and what they are working on together.">
      <div className="grid grid-cols-3 gap-3">
        <Stat label="Machines" value={fleet ? String(fleet.count) : "-"} sub={fleet ? `${fleet.dispatchable} ready for work` : undefined} />
        <Stat label="Pooled GPU memory" value={fleet ? poolable(workers).toFixed(1) : "-"} unit={fleet ? "GB" : undefined} tone="signal"
              sub="free on machines that can take a stage" />
        <Stat label="Jobs running" value={jobs ? String(running) : "-"} tone="good"
              sub={jobs ? `${jobs.jobs.length} in total` : undefined} />
      </div>

      <div className="mt-4 grid grid-cols-5 gap-3">
        <Card className="col-span-2" title="Machines" bodyClass="p-0">
          {workers.length ? (
            <ul>
              {workers.map((w) => (
                <li key={w.node_id} className="flex items-center gap-3 border-b border-[var(--line)] px-4 py-2.5 last:border-0">
                  <span className="h-6 w-1 shrink-0 rounded-sm" style={{ background: nodeColor(w.node_id) }} />
                  <div className="min-w-0 flex-1">
                    <div className="truncate text-[13px] text-[var(--ink)]">
                      {w.node_id}{w.node_id === me && <span className="ml-1.5 text-[var(--ink-muted)]">(this one)</span>}
                    </div>
                    <div className="num truncate text-[11px] text-[var(--ink-3)]">
                      {shortGpu(w.gpu_name).replace(/ Laptop GPU$/, "")} - {w.vram_free_gb.toFixed(1)}/{w.vram_total_gb.toFixed(1)} GB
                    </div>
                    {workerWhy(w) && <div className="text-[11px] leading-snug text-[var(--warn)]">{workerWhy(w)}</div>}
                    {idleWhy(w.idle_reason) && <div className="text-[11px] leading-snug text-[var(--ink-3)]">{idleWhy(w.idle_reason)}</div>}
                  </div>
                  <Chip tone={healthTone(w.health)}>{workerWord(w)}</Chip>
                </li>
              ))}
            </ul>
          ) : fleet ? (
            <Empty title="No machines yet" body="Machines appear here as their workers register." />
          ) : (
            <Empty title="Asking the pool…" body="The coordinator's list of machines." />
          )}
        </Card>

        <Card className="col-span-3" title="Jobs" bodyClass="p-0">
          {active.length + recent.length ? (
            <ul>
              {[...active, ...recent].map((j) => <JobRow key={j.job_id} job={j} me={me} nodeColor={nodeColor} />)}
            </ul>
          ) : jobs ? (
            <Empty title="No jobs yet" body="Jobs are submitted from the web dashboard or the API." />
          ) : (
            <Empty title="Asking the pool…" body="The coordinator's list of jobs; over a relay it can take a few seconds." />
          )}
        </Card>
      </div>
    </Frame>
  );
}

function JobRow({ job, me, nodeColor }: { job: Job; me?: string; nodeColor: (nodeId: string) => string }) {
  const stages = job.plan?.assignments[0]?.stages ?? [];
  const curve = Object.values(job.progress.losses)[0]?.points ?? [];
  const last = curve[curve.length - 1];
  const { done, total } = stepsDone(job);
  const steps = job.mode !== "generate" && total > 0;
  // Any group's stage, not only the first group's: the pilot's node-a holds group 1.
  const mine = (job.plan?.assignments ?? []).some((g) => g.stages.some((s) => s.node_id === me));
  return (
    <li className="border-b border-[var(--line)] px-4 py-3 last:border-0">
      <div className="flex items-center justify-between gap-3">
        <div className="min-w-0">
          <span className="text-[13px] text-[var(--ink)]">{job.model_name}</span>
          <span className="ml-2 text-[11px] text-[var(--ink-3)]">{job.mode ?? "lora"}</span>
          {mine && <span className="ml-2 text-[11px] text-[var(--signal)]">this machine holds a stage</span>}
        </div>
        <Chip tone={runState(job).tone}>{runState(job).label}</Chip>
      </div>
      {steps && (
        <div className="mt-2">
          <Span total={total} parts={[{ key: "done", size: done, color: "var(--signal)", title: `${done} of ${total} steps` }]} />
        </div>
      )}
      {/* The layer split only where there is one: with one stage a group it is
          a single full bar, which beside a step count reads as finished. */}
      {stages.length > 1 && (
        <div className="mt-1.5">
          <Span total={job.layers} parts={stages.map((s) => ({
            key: s.node_id + s.layers[0], size: s.layers[1] - s.layers[0], color: nodeColor(s.node_id),
            title: `${s.node_id}: layers ${s.layers[0]}-${s.layers[1]}`,
          }))} />
        </div>
      )}
      <div className="num mt-1.5 flex justify-between text-[11px] text-[var(--ink-muted)]">
        <span>{job.job_id}{job.plan && ` - ${job.plan.groups} group${job.plan.groups === 1 ? "" : "s"} x ${job.plan.stages_per_group} stage${job.plan.stages_per_group === 1 ? "" : "s"}`}</span>
        <span>{steps && done ? `step ${done} of ${total}` : ""}{last ? ` - loss ${lossText(last.loss)}` : ""}</span>
      </div>
    </li>
  );
}
