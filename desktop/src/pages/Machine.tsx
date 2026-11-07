import { Link2, Pause, Play, Power } from "lucide-react";
import { useEffect, useState } from "react";

import { Timeline } from "@dash/components/devices";
import { ProblemList, type Problem } from "@dash/components/problems";
import { StorageCard, size } from "@dash/components/storage";
import { Card, Chip, Empty, Gauge, Row, Span, Stat } from "@dash/components/ui";
import type { CreditEntry, Device, DeviceSessions, Fleet, Job } from "@dash/lib/orchestrator";
import { ago, duration, nodeColors, shortGpu } from "@dash/lib/orchestrator";
import { idleWhy, lossText, runState, type Tone } from "@dash/lib/words";

import {
  api, freeSpace, getPool, getSettings, inApp, openUrl, restartAgent, setPaused, startAgent, type LastJob,
  type LocalStatus,
} from "../api";
import { Dot, Frame, Sparkline, clock, describe, untilWords, usePoll } from "../parts";

export function Machine({ status, hasPool = true, noLend = null, onChange, onSettings }: {
  status: LocalStatus | null | undefined; hasPool?: boolean; noLend?: Problem | null; onChange: () => void;
  onSettings?: () => void;
}) {
  const st = describe(status, hasPool, !noLend);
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

  // A machine with no NVIDIA card lends nothing (D40): it is told so, and
  // offered no control that would share a GPU it does not have.
  const problems = noLend && !status?.problems?.some((p) => p.code === noLend.code)
    ? [noLend, ...(status?.problems ?? [])] : status?.problems;

  const [busy, setBusy] = useState(false);
  const [choosing, setChoosing] = useState(false);
  // What the last press could not do, said where it was pressed (U16).
  const [failed, setFailed] = useState("");
  const act = async (what: string, fn: () => Promise<unknown>) => {
    setBusy(true);
    setFailed("");
    try {
      await fn();
    } catch (e) {
      setFailed(`${what}: ${e instanceof Error ? e.message : String(e)}`);
    } finally {
      // The agent answers within a couple of seconds; the button waits for
      // the status to say so rather than claiming it early.
      setTimeout(() => {
        setBusy(false);
        onChange();
      }, 1500);
    }
  };

  // In no pool, starting is not the next step: joining is (U33).
  const action = noLend ? null : !live && !hasPool ? (
    <button className="btn btn-primary inline-flex h-10 items-center gap-2 px-4" onClick={onSettings}>
      <Link2 size={15} strokeWidth={2.2} /> Join a pool
    </button>
  ) : !live ? (
    inApp && (
      <button className="btn btn-primary inline-flex h-10 items-center gap-2 px-4" disabled={busy} onClick={() => act("Could not start the worker", startAgent)}>
        <Power size={15} strokeWidth={2.2} /> Start sharing
      </button>
    )
  ) : paused ? (
    <button className="btn btn-primary inline-flex h-10 items-center gap-2 px-4" disabled={busy} onClick={() => act("Could not resume sharing", () => setPaused(false))}>
      <Play size={15} strokeWidth={2.2} /> Resume sharing
    </button>
  ) : choosing ? (
    // How long (F17): a pause that ends by itself, as the tray offers.
    <div role="group" aria-label="Pause sharing for how long" className="flex flex-wrap justify-end gap-2">
      {([["For an hour", "hour"], ["Until tomorrow morning", "tomorrow"], ["Until I resume", undefined]] as const).map(
        ([label, span]) => (
          <button key={label} className="btn btn-ghost h-10 px-3" disabled={busy}
                  onClick={() => { setChoosing(false); void act("Could not pause sharing", () => setPaused(true, span)); }}>
            {label}
          </button>
        ),
      )}
    </div>
  ) : (
    <button className="btn btn-ghost inline-flex h-10 items-center gap-2 px-4" disabled={busy} onClick={() => setChoosing(true)}>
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
            {live && status.fetching ? <Download fetching={status.fetching} /> : null}
            {live && status.aligned_from ? (
              <p className="mt-2 max-w-lg text-[13px] text-[var(--ink-3)]">
                Updated itself from {status.aligned_from} to {status.version}, the version the pool runs.
              </p>
            ) : null}
            {problems ? (
              <ProblemList problems={problems} className="mt-3 max-w-lg"
                           act={status ? (p) => <Remedy problem={p} local={status} onSettings={onSettings} /> : undefined} />
            ) : status?.problem ? (
              <p role="alert" className="mt-2 text-[13px] text-[var(--crit)]">{status.problem}</p>
            ) : null}
            {failed && <p role="alert" className="mt-2 max-w-lg text-[13px] text-[var(--crit)] [overflow-wrap:anywhere]">{failed}</p>}
          </div>
          <div className="flex shrink-0 flex-col items-end gap-2">
            {action}
            {live && !noLend && (
              <span className="text-[11px] text-[var(--ink-muted)]">
                {paused ? (status.paused_until ? `Your GPU is yours until ${untilWords(status.paused_until)}.` : "Your GPU is yours until you resume.")
                  : choosing ? (
                    <button className="underline-offset-2 hover:text-[var(--ink-2)] hover:underline" onClick={() => setChoosing(false)}>
                      Keep sharing
                    </button>
                  ) : status.problems?.some((p) => p.code === "fullscreen-blind")
                    // What stops it, and no more: it promised "your work always
                    // comes first" on a desktop it cannot see full screen on (U34).
                    ? "Stops within seconds on battery or when the card runs hot."
                    : "Stops within seconds for full screen, battery or heat."}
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
              value={live && !noLend ? status.vram_free_gb.toFixed(1) : "-"}
              unit={live && !noLend ? `of ${status.vram_total_gb.toFixed(1)} GB` : undefined}
              sub={noLend ? "No NVIDIA card on this machine." : live
                ? <div className="mt-2"><Gauge free={status.vram_free_gb} total={status.vram_total_gb} /></div>
                : "No worker running."} />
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

      {status && <RecentRuns local={status} />}

      {live && <StorageCard className="mt-4" storage={status.storage} action={<FreeSpace local={status} />} />}
    </Frame>
  );
}

/** How this machine's part in a run ended, in the agent's words (`status::how`). */
const ENDED: Record<LastJob["ended"], { label: string; tone: Tone }> = {
  finished: { label: "Finished", tone: "good" },
  cancelled: { label: "Cancelled", tone: "neutral" },
  failed: { label: "Failed", tone: "crit" },
  // The pool went on without this machine, after an outage say (W27).
  released: { label: "Let go", tone: "neutral" },
  "stepped-aside": { label: "Stepped aside", tone: "warn" },
  stopped: { label: "Stopped", tone: "neutral" },
};

type Entry = Pick<CreditEntry, "entry_id" | "job_id" | "kind" | "credits" | "microbatches" | "verified" | "at">;

/** A run this machine had a part in: as its agent remembers the last one, and
 *  as the pool credited each. */
interface Run {
  job_id: string;
  last?: LastJob;
  /** Credit settled to this device for it; null before the run is settled. */
  credits: number | null;
  verified: boolean;
  /** Paid nothing: a spot-check of its arithmetic failed (#33). */
  refused: boolean;
  at: number;
}

/** The runs this machine took part in, newest first (F19). A run ending while
 *  nobody watched left nothing in this window, and credit was one total no
 *  run could be found in. */
function RecentRuns({ local }: { local: LocalStatus }) {
  const deviceId = local.device_id;
  const { data: ledger } = usePoll<{ entries: Entry[] } | null>(
    () => (deviceId ? api<{ entries: Entry[] }>(`devices/${deviceId}/credits`) : Promise.resolve(null)),
    60_000, deviceId,
  );
  // The pool's own page for a run: where a joined pool answered, else the
  // address set by hand, as Settings links it.
  const [web, setWeb] = useState("");
  useEffect(() => {
    void Promise.all([getPool(), getSettings()])
      .then(([pool, settings]) => setWeb((pool?.bases[0] ?? settings.web_url ?? "").replace(/\/$/, "")))
      .catch(() => {});
  }, []);

  const runs = new Map<string, Run>();
  // The job in hand is not over: a run restarted after a rewind or a recovery
  // is the same job again.
  const last = local.last_job && local.last_job.job_id !== local.job?.job_id ? local.last_job : undefined;
  if (last) runs.set(last.job_id, { job_id: last.job_id, last, credits: null, verified: true, refused: false, at: last.ended_at });
  for (const e of ledger?.entries ?? []) {
    if (e.kind === "spent") continue;
    const r = runs.get(e.job_id) ?? { job_id: e.job_id, credits: null, verified: true, refused: false, at: e.at };
    r.credits = (r.credits ?? 0) + e.credits;
    r.verified &&= e.verified;
    r.refused ||= e.kind === "rejected";
    r.at = Math.max(r.at, e.at);
    runs.set(e.job_id, r);
  }
  const shown = [...runs.values()].sort((a, b) => b.at - a.at).slice(0, 5);
  // Named from the pool where the agent does not remember them.
  const unnamed = shown.filter((r) => !r.last).map((r) => r.job_id);
  const { data: jobs } = usePoll<Record<string, Job | null>>(
    async () => Object.fromEntries(
      await Promise.all(unnamed.map(async (id) => [id, await api<Job>(`jobs/${id}`).catch(() => null)] as const)),
    ),
    300_000, unnamed.join(","),
  );
  const now = Date.now() / 1000;

  return (
    <Card className="mt-4" title="Recent runs" bodyClass="p-0"
          note={deviceId ? "Credit is settled when a run ends." : "Credit is shown once this machine has enrolled."}>
      {shown.length === 0 ? (
        <Empty title="No runs yet" body="A run this machine takes part in is listed here once it ends, with what it earned." />
      ) : (
        <ul>
          {shown.map((r) => {
            const job = jobs?.[r.job_id];
            const chip = r.last ? ENDED[r.last.ended] ?? { label: r.last.ended, tone: "neutral" as Tone }
              : job ? { label: runState(job).label, tone: runState(job).tone } : null;
            const href = web ? `${web}/runs/view?job=${r.job_id}` : "";
            return (
              <li key={r.job_id} className="flex items-center gap-4 border-b border-[var(--line)] px-4 py-2.5 last:border-0">
                <div className="min-w-0 flex-1">
                  <div className="flex items-center gap-2">
                    <span className="truncate text-[13px] text-[var(--ink)]">{r.last?.model ?? job?.model_name ?? r.job_id}</span>
                    {chip && <Chip tone={chip.tone}>{chip.label}</Chip>}
                  </div>
                  <div className="num mt-0.5 truncate text-[11px] text-[var(--ink-3)]">
                    {r.last
                      ? `${r.last.steps.toLocaleString()} ${r.last.steps === 1 ? "step" : "steps"} on this machine - ended ${ago(Math.max(0, now - r.last.ended_at))}`
                      : `credited ${ago(Math.max(0, now - r.at))}`}
                  </div>
                </div>
                {deviceId && (
                  <div className="shrink-0 text-right">
                    <div className={`num text-[13px] ${r.credits === null ? "text-[var(--ink-muted)]" : "text-[var(--good)]"}`}>
                      {r.credits === null ? "-" : r.credits.toFixed(3)}
                    </div>
                    <div className="text-[11px] text-[var(--ink-muted)]">
                      {r.credits === null ? "not settled yet" : r.refused ? "a spot-check failed" : r.verified ? "verified" : "unverified"}
                    </div>
                  </div>
                )}
                {href && (
                  <a href={href} className="btn btn-ghost shrink-0"
                     onClick={(e) => { e.preventDefault(); void openUrl(href); }}>
                    View run
                  </a>
                )}
              </li>
            );
          })}
        </ul>
      )}
    </Card>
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

/** A download the job in hand waits on (F22). A model's size is not known
 *  until it has come, so it is said as how much has. */
function Download({ fetching: f }: { fetching: NonNullable<LocalStatus["fetching"]> }) {
  const what = f.kind === "model"
    ? `Downloading ${f.model || "the model"}`
    : `Downloading the data ${f.model || "this run"} trains on`;
  return (
    <div className="mt-4 max-w-lg">
      {f.total ? <Span total={f.total} parts={[{ key: "got", size: f.bytes, color: "var(--signal)" }]} /> : null}
      <p className="mt-1.5 text-[12px] text-[var(--ink-2)]">
        {what}: <span className="num">{f.total ? `${size(f.bytes)} of ${size(f.total)}` : `${size(f.bytes)} so far`}</span>
      </p>
    </div>
  );
}

/** What the app does for each action in the catalogue (`daemon/problems.json`,
 *  F16): the remedy a terminal prints, done by a button where the app can.
 *  Every action the catalogue names is here (`test_problems.py`). */
const REMEDIES: Record<string, { label: string; ask?: string; can: (s: LocalStatus) => boolean; done: string }> = {
  "free-space": {
    label: "Free the downloads", ask: "Delete the downloaded models and datasets? A run fetches them again.",
    can: (s) => !s.job, done: "Asked the worker to free them.",
  },
  "restart-worker": { label: "Restart the worker", can: (s) => !!s.managed, done: "Restarting." },
  "join": { label: "Join again", can: () => true, done: "" },
};

function Remedy({ problem, local, onSettings }: {
  problem: Problem; local: LocalStatus; onSettings?: () => void;
}) {
  const [asking, setAsking] = useState(false);
  const [said, setSaid] = useState("");
  const r = problem.action ? REMEDIES[problem.action] : undefined;
  if (!r || !r.can(local)) return null;
  const run = () => {
    setAsking(false);
    const doing = problem.action === "free-space" ? freeSpace()
      : problem.action === "restart-worker" ? restartAgent()
      : Promise.resolve(onSettings?.());
    doing.then(() => setSaid(r.done)).catch((e) => setSaid(String(e)));
  };
  return (
    <span className="mt-2 flex flex-wrap items-center gap-2">
      {asking ? (
        <>
          <span className="text-[12px] text-[var(--ink-2)]">{r.ask}</span>
          <button type="button" className="btn btn-primary" onClick={run}>Yes</button>
          <button type="button" className="btn btn-ghost" onClick={() => setAsking(false)}>No</button>
        </>
      ) : (
        <button type="button" className="btn btn-ghost" onClick={() => (r.ask ? setAsking(true) : run())}>
          {r.label}
        </button>
      )}
      <span role="status" className="text-[12px] text-[var(--ink-3)]">{said}</span>
    </span>
  );
}

/** "Free N GB" (F22): the agent empties its downloads, as `dscp storage
 *  clear` does and under the same rule, which refuses while a run uses them.
 *  The models and datasets, which a run fetches again; not the runtime, which
 *  an agent builds only when it starts. */
function FreeSpace({ local }: { local: LocalStatus }) {
  const bytes = (local.storage?.folders ?? []).filter((f) => f.kind === "cache").reduce((n, f) => n + f.bytes, 0);
  const [asking, setAsking] = useState(false);
  // When it was asked, by this window: until the agent answers after it.
  const [sent, setSent] = useState(0);
  const [failed, setFailed] = useState("");
  const now = Date.now() / 1000;
  const answered = local.cleared && local.cleared.at >= sent ? local.cleared : null;
  const said = answered && now - answered.at < 600 ? answered : null;
  const waiting = sent > 0 && !answered;
  const busy = !!local.job;
  if (bytes === 0 && !said && !waiting) return null;
  return (
    <div className="mt-4 flex flex-wrap items-center justify-between gap-x-4 gap-y-2 border-t border-[var(--line)] pt-3">
      <p role="status" className="min-w-0 flex-1 text-[12px] leading-snug text-[var(--ink-3)]">
        {asking ? "Delete the downloaded models and datasets? A run fetches them again when it needs them."
          : waiting ? "Asked the worker to free them."
          : failed ? <span className="text-[var(--crit)] [overflow-wrap:anywhere]">Not asked: {failed}</span>
          : said?.error ? <span className="whitespace-pre-line text-[var(--crit)]">Not freed: {said.error}</span>
          : said ? `Freed ${size(said.bytes)} ${ago(Math.max(0, now - said.at))}.`
          : busy ? "Downloads can be freed once the run using them ends."
          : "Models and datasets this machine downloaded, fetched again when a run needs them."}
      </p>
      {bytes > 0 && (
        <div className="flex shrink-0 gap-2">
          {asking ? (
            <>
              <button className="btn btn-primary" onClick={() => {
                setAsking(false);
                setFailed("");
                setSent(Math.floor(Date.now() / 1000));
                freeSpace().catch((e) => { setSent(0); setFailed(e instanceof Error ? e.message : String(e)); });
              }}>
                Yes, free {size(bytes)}
              </button>
              <button className="btn btn-ghost" onClick={() => setAsking(false)}>Keep them</button>
            </>
          ) : (
            <button className="btn btn-ghost" disabled={busy || waiting} onClick={() => setAsking(true)}>
              Free {size(bytes)}
            </button>
          )}
        </div>
      )}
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
          {last && <span className="num text-[13px] text-[var(--ink)]">{lossText(last.loss)}</span>}
        </div>
        <Sparkline points={curve} />
      </div>
      <div>
        <Row label="Stage" value={`${j.stage + 1} of ${j.total_stages}`} />
        {/* Counted from 1: a finished 20-step run read "19 of 20" (U22). */}
        <Row label="Step" value={mine ? (mine.step >= 0 ? `${mine.step + 1}${mine.steps ? ` of ${mine.steps}` : ""}` : "loading") : "-"} />
        <Row label="Running for" value={duration(Math.max(0, Date.now() / 1000 - j.started_at))} />
      </div>
    </div>
  );
}
