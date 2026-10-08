import { Card, Chip, Empty, Span, Stat } from "@dash/components/ui";
import type { Fleet, Job } from "@dash/lib/orchestrator";
import { healthTone, jobTone, nodeColor, poolable, shortGpu, yieldText } from "@dash/lib/orchestrator";

import { api, type LocalStatus } from "../api";
import { Frame, usePoll } from "../parts";

/** The pool, from the same endpoints the web dashboard reads - which is what
 *  keeps the two in agreement: neither holds state of its own. */
export function Pool({ status }: { status: LocalStatus | null | undefined }) {
  const { data: fleet, error } = usePoll<Fleet>(() => api<Fleet>("workers"), 5_000, "", (e) => e.kind === "cluster");
  const { data: jobs } = usePoll<{ jobs: Job[] }>(() => api<{ jobs: Job[] }>("jobs"), 8_000, "", (e) => e.kind !== "cluster");
  const me = status?.node_id;
  const workers = fleet?.workers ?? [];
  const active = (jobs?.jobs ?? []).filter((j) => ["running", "planned", "admitted", "queued", "draining"].includes(j.state));
  const recent = (jobs?.jobs ?? []).filter((j) => !active.includes(j)).slice(-4).reverse();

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
        <Stat label="Machines" value={fleet ? String(fleet.count) : "-"} sub={fleet ? `${fleet.dispatchable} ready for work` : undefined} delay={0} />
        <Stat label="Pooled GPU memory" value={fleet ? poolable(workers).toFixed(1) : "-"} unit="GB" tone="signal"
              sub="free on machines that can take a stage" delay={60} />
        <Stat label="Jobs running" value={jobs ? String(active.length) : "-"} tone="good"
              sub={jobs ? `${jobs.jobs.length} in total` : undefined} delay={120} />
      </div>

      <div className="mt-4 grid grid-cols-5 gap-3">
        <Card className="col-span-2" delay={180} title="Machines" bodyClass="p-0">
          {workers.length ? (
            <ul>
              {workers.map((w) => (
                <li key={w.node_id} className="flex items-center gap-3 border-b border-[var(--line)] px-4 py-2.5 last:border-0">
                  <span className="h-6 w-1 shrink-0 rounded-sm" style={{ background: nodeColor(w.node_id) }} />
                  <div className="min-w-0 flex-1">
                    <div className="truncate text-[12.5px] text-[var(--ink)]">
                      {w.node_id}{w.node_id === me && <span className="ml-1.5 text-[var(--ink-muted)]">(this one)</span>}
                    </div>
                    <div className="num truncate text-[10.5px] text-[var(--ink-3)]">
                      {shortGpu(w.gpu_name).replace(/ Laptop GPU$/, "")} - {w.vram_free_gb.toFixed(1)}/{w.vram_total_gb.toFixed(1)} GB
                    </div>
                  </div>
                  <Chip tone={healthTone(w.health)}>{w.yield_reason ? yieldText(w.yield_reason) : w.health}</Chip>
                </li>
              ))}
            </ul>
          ) : (
            <Empty title="No machines yet" body="Machines appear here as their workers register." />
          )}
        </Card>

        <Card className="col-span-3" delay={240} title="Jobs" bodyClass="p-0">
          {active.length + recent.length ? (
            <ul>
              {[...active, ...recent].map((j) => <JobRow key={j.job_id} job={j} me={me} />)}
            </ul>
          ) : (
            <Empty title="No jobs yet" body="Jobs are submitted from the web dashboard or the API." />
          )}
        </Card>
      </div>
    </Frame>
  );
}

function JobRow({ job, me }: { job: Job; me?: string }) {
  const stages = job.plan?.assignments[0]?.stages ?? [];
  const curve = Object.values(job.progress.losses)[0]?.points ?? [];
  const last = curve[curve.length - 1];
  const step = Math.max(0, ...job.progress.stages.map((s) => s.step));
  const mine = stages.some((s) => s.node_id === me);
  return (
    <li className="border-b border-[var(--line)] px-4 py-3 last:border-0">
      <div className="flex items-center justify-between gap-3">
        <div className="min-w-0">
          <span className="text-[12.5px] text-[var(--ink)]">{job.model_name}</span>
          <span className="ml-2 text-[11px] text-[var(--ink-3)]">{job.mode ?? "lora"}</span>
          {mine && <span className="ml-2 text-[11px] text-[var(--signal)]">this machine holds a stage</span>}
        </div>
        <Chip tone={jobTone(job.state)}>{job.state}</Chip>
      </div>
      {stages.length > 0 && (
        <div className="mt-2">
          <Span total={job.layers} parts={stages.map((s) => ({
            key: s.node_id + s.layers[0], size: s.layers[1] - s.layers[0], color: nodeColor(s.node_id),
            title: `${s.node_id}: layers ${s.layers[0]}-${s.layers[1]}`,
          }))} />
        </div>
      )}
      <div className="num mt-1.5 flex justify-between text-[10.5px] text-[var(--ink-muted)]">
        <span>{job.job_id}{job.plan && ` - ${job.plan.groups} group${job.plan.groups === 1 ? "" : "s"} x ${job.plan.stages_per_group} stages`}</span>
        <span>{step ? `step ${step}${job.steps ? ` of ${job.steps}` : ""}` : ""}{last ? ` - loss ${last.loss.toFixed(3)}` : ""}</span>
      </div>
    </li>
  );
}
