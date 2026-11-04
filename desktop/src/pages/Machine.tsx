import { Pause, Play, Power } from "lucide-react";
import { useState } from "react";

import { Timeline } from "@dash/components/devices";
import { ProblemList } from "@dash/components/problems";
import { StorageCard } from "@dash/components/storage";
import { Card, Chip, Empty, Gauge, Row, Span, Stat } from "@dash/components/ui";
import type { Device, DeviceSessions, Fleet, Job } from "@dash/lib/orchestrator";
import { duration, nodeColors, shortGpu } from "@dash/lib/orchestrator";
import { idleWhy, runState } from "@dash/lib/words";

import { api, inApp, setPaused, startAgent, type LocalStatus } from "../api";
import { Dot, Frame, Sparkline, clock, describe, usePoll } from "../parts";

export function Machine({ status, onChange }: { status: LocalStatus | null | undefined; onChange: () => void }) {
  const st = describe(status);
  const live = !!status && status.fresh && !status.stopped;
  const deviceId = live ? status.device_id : "";
  const jobId = live ? status.job?.job_id ?? "" : "";

  const { data: device } = usePoll<Device | null>(
    () => (deviceId ? api<Device>(`devices/${deviceId}`) : Promise.resolve(null)), 15_000, deviceId,
    (e) => e.kind === "cluster",
  );
  const { data: history } = usePoll<DeviceSessions | null>(
    () => (deviceId ? api<DeviceSessions>(`devices/${deviceId}/sessions`) : Promise.resolve(null)),
    60_000, deviceId,
  );
  const { data: job } = usePoll<Job | null>(
    () => (jobId ? api<Job>(`jobs/${jobId}`) : Promise.resolve(null)), 4_000, jobId,
    (e) => e.kind !== "cluster" && e.data?.job_id === jobId,
  );

  // Why there is no work, from the coordinator (F20): asked only while the
  // machine is up, unpaused and holds nothing, which is when it is shown.
  const paused = status?.state === "paused";
  const waiting = live && !paused && !status.job;
  const { data: fleet } = usePoll<Fleet | null>(
    () => (waiting ? api<Fleet>("workers") : Promise.resolve(null)), 15_000, waiting ? status.node_id : "",
    (e) => e.kind === "cluster",
  );
  const idleSays = idleWhy(fleet?.workers.find((w) => w.node_id === status?.node_id)?.idle_reason);

  const [busy, setBusy] = useState(false);
  const act = async (fn: () => Promise<unknown>) => {
    setBusy(true);
    try {
      await fn();
    } finally {
      // The agent answers within a couple of seconds; the button waits for
      // the status to say so rather than claiming it early.
      setTimeout(() => {
        setBusy(false);
        onChange();
      }, 1500);
    }
  };

  const action = !live ? (
    inApp && (
      <button className="btn btn-primary inline-flex h-10 items-center gap-2 px-4" disabled={busy} onClick={() => act(startAgent)}>
        <Power size={15} strokeWidth={2.2} /> Start sharing
      </button>
    )
  ) : paused ? (
    <button className="btn btn-primary inline-flex h-10 items-center gap-2 px-4" disabled={busy} onClick={() => act(() => setPaused(false))}>
      <Play size={15} strokeWidth={2.2} /> Resume sharing
    </button>
  ) : (
    <button className="btn btn-ghost inline-flex h-10 items-center gap-2 px-4" disabled={busy} onClick={() => act(() => setPaused(true))}>
      <Pause size={15} strokeWidth={2.2} /> Pause sharing
    </button>
  );

  const now = Date.now() / 1000;
  const totals = device?.totals;

  return (
    <Frame eyebrow="This machine" title={device?.display_name ?? status?.node_id ?? "This machine"}>
      <section className="card rack relative overflow-hidden">
        <div className="grid grid-cols-[minmax(0,1fr)_auto] items-center gap-6 px-6 py-6">
          <div className="min-w-0">
            <div className="flex items-center gap-2.5">
              <Dot tone={st.tone} live={st.live} />
              <span className="overline">{live ? `Worker ${status.version}` : "Worker"}</span>
            </div>
            <div className="display mt-3 text-[46px] leading-none"
                 style={{ color: `var(--${st.tone === "neutral" ? "ink" : st.tone})` }}>
              {st.word}
            </div>
            <p className="mt-3 max-w-lg text-[13px] leading-relaxed text-[var(--ink-2)]">{st.says}</p>
            {live && status.runtime_build ? <Build build={status.runtime_build} /> : null}
            {live && status.aligned_from ? (
              <p className="mt-2 max-w-lg text-[13px] text-[var(--ink-3)]">
                Updated itself from {status.aligned_from} to {status.version}, the version the pool runs.
              </p>
            ) : null}
            {status?.problems ? (
              <ProblemList problems={status.problems} className="mt-3 max-w-lg" />
            ) : status?.problem ? (
              <p role="alert" className="mt-2 text-[13px] text-[var(--crit)]">{status.problem}</p>
            ) : null}
          </div>
          <div className="flex shrink-0 flex-col items-end gap-2">
            {action}
            {live && (
              <span className="text-[11px] text-[var(--ink-muted)]">
                {paused ? "Your GPU is yours until you resume." : "Stops within seconds. Your work always comes first."}
              </span>
            )}
          </div>
        </div>
        {live && (
          <div className="grid grid-cols-3 border-t border-[var(--line)] bg-[var(--surface-2)] text-[12px]">
            <Meta label="GPU" value={shortGpu(status.gpu_name) || "none found"} />
            <Meta label="Coordinator" value={status.orchestrator.replace(/^https?:\/\//, "")} />
            <Meta label="Last contact" value={status.connected ? clock(status.last_contact) : `lost, last ${clock(status.last_contact)}`} />
          </div>
        )}
      </section>

      <div className="mt-4 grid grid-cols-3 gap-3">
        <Stat label="GPU memory free at start"
              value={live ? status.vram_free_gb.toFixed(1) : "-"} unit={live ? `of ${status.vram_total_gb.toFixed(1)} GB` : undefined}
              sub={live ? <div className="mt-2"><Gauge free={status.vram_free_gb} total={status.vram_total_gb} /></div> : "No worker running."} />
        <Stat label="Time shared" tone="signal"
              value={totals ? duration(totals.attached_seconds) : "-"}
              sub={totals ? `${totals.sessions} session${totals.sessions === 1 ? "" : "s"}, ${totals.jobs} job${totals.jobs === 1 ? "" : "s"}` : "Appears once this machine has enrolled."} />
        <Stat label="Credits earned" tone="good"
              value={totals ? totals.credits.toFixed(3) : "-"}
              sub={totals ? `${totals.verified_credits.toFixed(3)} verified` : "Earned per useful step."} />
      </div>

      <div className="mt-4 grid grid-cols-5 gap-3">
        <Card className="col-span-3" title="Current work"
              note={status?.job ? `job ${status.job.job_id}` : undefined}
              right={job && <Chip tone={runState(job).tone}>{runState(job).label}</Chip>}>
          {status?.job && live ? <Work local={status} job={job ?? undefined} /> : (
            <Empty title={paused ? "Paused" : "Nothing running"}
                   body={paused ? "Resume sharing and the pool can hand this machine work again."
                                : idleSays || "When a job fits this GPU, the stage it holds and its loss appear here."} />
          )}
        </Card>
        <Card className="col-span-2" title="This week" note="When this machine was attached">
          {history ? <Timeline sessions={history.sessions} now={now} /> : (
            <Empty title="No history yet" body="Sessions appear after the first time this machine joins the pool." />
          )}
        </Card>
      </div>

      {live && <StorageCard className="mt-4" storage={status.storage} />}
    </Frame>
  );
}

/** The runtime build's steps, done ones bright and the current one half lit. */
function Build({ build }: { build: NonNullable<LocalStatus["runtime_build"]> }) {
  const parts = [
    { key: "done", size: build.step - 1, color: "var(--signal)" },
    { key: "now", size: 1, color: "color-mix(in srgb, var(--signal) 40%, transparent)", title: build.phase },
  ].filter((p) => p.size > 0);
  return (
    <div className="mt-4 max-w-lg">
      <Span total={build.steps} parts={parts} />
      <p className="mt-1.5 text-[11px] text-[var(--ink-muted)]">
        {duration(Math.max(0, Date.now() / 1000 - build.started_at))} so far. Most of it is downloading PyTorch, a few GB.
      </p>
    </div>
  );
}

function Meta({ label, value }: { label: string; value: string }) {
  return (
    <div className="min-w-0 border-r border-[var(--line)] px-6 py-2.5 last:border-0">
      <div className="overline">{label}</div>
      <div className="num mt-1 truncate text-[var(--ink-2)]" title={value}>{value}</div>
    </div>
  );
}

function Work({ local, job }: { local: LocalStatus; job?: Job }) {
  // The fleet only for its colours, which are chosen for the pool together and
  // so must be chosen from the list the Pool page draws.
  const { data: fleet } = usePoll<Fleet>(() => api<Fleet>("workers"), 15_000, "", (e) => e.kind === "cluster");
  const nodeColor = nodeColors((fleet?.workers ?? []).map((w) => w.node_id));
  const j = local.job!;
  const stages = job?.plan?.assignments.find((a) => a.group === j.group)?.stages ?? [];
  const total = job?.layers ?? j.layers[1];
  const curve = job?.progress.losses[String(j.group)]?.points ?? [];
  const mine = job?.progress.stages.find((s) => s.node_id === local.node_id);
  const last = curve[curve.length - 1];
  return (
    <div className="space-y-4">
      <div>
        <div className="mb-1.5 flex items-baseline justify-between text-[12px]">
          <span className="text-[var(--ink-2)]">
            <span className="text-[var(--ink)]">{j.model}</span> - {j.mode}
          </span>
          <span className="num text-[var(--ink-3)]">layers {j.layers[0]}-{j.layers[1]} of {total}</span>
        </div>
        <Span tall total={total} parts={
          stages.length
            ? stages.map((s) => ({
                key: s.node_id + s.layers[0], size: s.layers[1] - s.layers[0], title: `${s.node_id} ${s.layers[0]}-${s.layers[1]}`,
                color: s.node_id === local.node_id ? "var(--signal)" : `color-mix(in srgb, ${nodeColor(s.node_id)} 35%, transparent)`,
              }))
            : [{ key: "mine", size: j.layers[1] - j.layers[0], color: "var(--signal)" }]
        } />
        <p className="mt-1.5 text-[11px] text-[var(--ink-muted)]">
          The bright piece is the part of the model this GPU holds.
        </p>
      </div>
      <div>
        <div className="mb-1 flex items-baseline justify-between">
          <span className="overline">{j.mode === "generate" ? "tokens" : "loss"}</span>
          {last && <span className="num text-[13px] text-[var(--ink)]">{last.loss.toFixed(4)}</span>}
        </div>
        <Sparkline points={curve} />
      </div>
      <div>
        <Row label="Stage" value={`${j.stage + 1} of ${j.total_stages}`} />
        <Row label="Step" value={mine ? `${mine.step}${mine.steps ? ` of ${mine.steps}` : ""}` : "-"} />
        <Row label="Running for" value={duration(Math.max(0, Date.now() / 1000 - j.started_at))} />
      </div>
    </div>
  );
}
