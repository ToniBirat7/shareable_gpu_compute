"use client";

import Link from "next/link";
import type { ReactNode } from "react";
import { Chip } from "@/components/ui";
import {
  ago, compact, nodeColors, runRank, yieldText, type Attendance, type Fleet, type Job, type Worker,
} from "@/lib/orchestrator";

/** What to assume when nothing has been measured yet.
 *
 *  Everything about how long a run takes in *calendar* time depends on how many
 *  hours a day the pool is actually attended. `GET /sessions` measures it now;
 *  this is the fallback for a pool that has not been watched long enough to
 *  say, and the copy on screen says which of the two a reader is looking at.
 *  A number presented as measured when it was assumed is worse than no number.
 */
export const ASSUMED_HOURS_PER_DAY = 5;

/** How long a pool must be watched before its attendance is a figure a day.
 *
 *  Attendance has a daily rhythm, lab hours and an empty night, and less than
 *  one turn of it says nothing about a day: a pool minutes old forecast a run's
 *  days from its minutes, "at 0.0 h/day measured, 188.4 days". */
export const MEASURED_AFTER_H = 24;

/** The pool's measured hours a day, or null while it is still the assumption. */
export function measuredHoursPerDay(a: Attendance | undefined): number | null {
  const perDay = a?.attended?.hours_per_day ?? 0;
  return perDay > 0 && (a?.observed_h ?? 0) >= MEASURED_AFTER_H ? perDay : null;
}

// ───────────────────────── what a run is doing, in English ─────────────────────────

type Tone = "good" | "warn" | "crit" | "signal" | "hot" | "neutral";

/** A state, said the way a participant would say it.
 *
 *  `RUNNING` and `HIBERNATING` are equally normal here, and that is the whole
 *  point: nineteen hours out of twenty-four the pool is empty, and a surface
 *  that renders that as a failure teaches everyone the wrong thing about it. */
export function runState(job: Job): { tone: Tone; label: string; says: string } {
  // A served model takes no steps: read as a run it was "stepping" at "0 / 24
  // steps" for as long as it answered (U38).
  if (job.serve && job.state === "running") {
    return { tone: "signal", label: "Serving", says: `Loaded and answering requests: ${served(job.serve)}.` };
  }
  if (job.serve && job.state === "planned") {
    return {
      tone: "neutral", label: "Loading",
      says: "Placed on machines that are loading it; it answers once every stage has.",
    };
  }
  switch (job.state) {
    case "running":
      return { tone: "signal", label: "Training", says: "Machines are attached and stepping." };
    case "hibernating":
      return { tone: "neutral", label: "Resting", says: asleep(job) };
    case "draining":
      return {
        tone: "warn", label: "Winding down",
        says: "Finishing the batches already in flight, then saving.",
      };
    case "done":
      return { tone: "good", label: "Finished", says: "Every step is done." };
    case "failed":
      return { tone: "crit", label: "Stopped", says: job.reason || "The run ended early." };
    case "rejected":
      // A run that trained and was then rejected is not one that never found
      // machines: the week's job read "There was nowhere to run it" at step
      // 4,460 (D24).
      if (job.resume_step >= 0) {
        return {
          tone: "crit", label: "Stopped",
          says: `${job.problem?.sentence || job.reason || "It was rejected."} It had reached step ${job.resume_step}.`,
        };
      }
      return { tone: "crit", label: "Not placed", says: job.problem?.sentence || job.reason || "There was nowhere to run it." };
    case "cancelled":
      return { tone: "warn", label: "Cancelled", says: "Somebody asked it to stop." };
    case "planned":
      return { tone: "neutral", label: "Waiting to start", says: "Placed on machines that have not reported yet." };
    default:
      return { tone: "neutral", label: "Queued", says: "Waiting to be placed." };
  }
}

/** A served model's size, said: "4 conversations at once, each up to 1,024 tokens". */
export function served(serve: { slots: number; context: number }): string {
  const n = serve.slots;
  return `${n} conversation${n === 1 ? "" : "s"} at once, each up to ${serve.context.toLocaleString("en")} tokens`;
}

/** A resting run, said as the facts the coordinator holds (4.8): since when,
 *  and the step it resumes from, rather than left to be read from a gap. */
export function asleep(job: Pick<Job, "asleep_since" | "resume_step">, now = new Date()): string {
  const since = job.asleep_since ? new Date(job.asleep_since * 1000) : null;
  // The date and the age past a day: a weekday alone read nine days asleep
  // as since Monday (U8).
  const days = since ? Math.floor((now.getTime() - since.getTime()) / 86_400_000) : 0;
  const when = !since ? ""
    : since.toDateString() === now.toDateString()
      ? ` since ${since.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}`
      : ` since ${since.toLocaleString([], {
        weekday: "short", day: "numeric", month: "short", hour: "2-digit", minute: "2-digit",
      })}${days >= 1 ? `, ${days} day${days === 1 ? "" : "s"} ago` : ""}`;
  const from = job.resume_step >= 0 ? `from step ${job.resume_step.toLocaleString()}` : "from the start";
  return `Asleep${when}: nobody is attached. It resumes ${from} when a machine joins.`;
}

// ───────────────────────── the arithmetic, in one place ─────────────────────────

export interface RunMetrics {
  /** The step every stage has reached. The slowest one is the run's position. */
  done: number;
  target: number;
  fraction: number;
  /** Milliseconds a step costs, averaged over the stages reporting one. */
  msPerStep: number;
  /** Hours of *pool time* left, which is not the same as hours of clock. */
  computeHoursLeft: number | null;
  /** The same figure as days, at whatever attendance the pool actually has. */
  calendarDaysLeft: number | null;
  /** The attendance used, in hours a day, and whether anything measured it. */
  hoursPerDay: number;
  measured: boolean;
  syncEvery: number | null;
  outerStep: number | null;
}

export function metrics(job: Job, hoursPerDay?: number | null): RunMetrics {
  const stages = job.progress.stages;
  // The job's own target first. `stages[].steps` is the same number reported
  // back by a trainer, and it is null until one has started - so relying on it
  // alone leaves a planned job with no denominator, and a rule with no
  // denominator draws itself full.
  const target = Math.max(job.steps ?? 0, 0, ...stages.map((s) => s.steps ?? 0));
  // The minimum, not the maximum. A group that has raced ahead has not moved
  // the run: the run is where its slowest participant is, and reporting the
  // leader would show a job as nearly finished while a third of it is not.
  // `step` is the index of the last step a stage finished, -1 before its first,
  // so the count is one more: a finished 20-step run read "19 / 20".
  const done = stages.length ? Math.max(0, Math.min(...stages.map((s) => s.step + 1))) : 0;
  // The slowest, not the average. Groups meet at a barrier, so the run advances
  // at the pace of whoever is behind - measured on this pool, node-a took 2.8 s
  // a step against node-c's 1.0, and averaging those would promise a finish
  // time nothing can meet.
  const timed = stages.filter((s) => s.ms > 0);
  const msPerStep = timed.length ? Math.max(...timed.map((s) => s.ms)) : 0;

  const left = Math.max(0, target - done);
  const computeHoursLeft = msPerStep > 0 && target > 0 ? (left * msPerStep) / 3_600_000 : null;

  // A measured attendance if there is one, and the assumption otherwise. Zero
  // is not usable either way: a pool that has been watched and never attended
  // divides by nothing and returns infinity.
  const perDay = hoursPerDay && hoursPerDay > 0 ? hoursPerDay : ASSUMED_HOURS_PER_DAY;

  return {
    done,
    target,
    fraction: target > 0 ? Math.min(1, done / target) : 0,
    msPerStep,
    computeHoursLeft,
    calendarDaysLeft: computeHoursLeft === null ? null : computeHoursLeft / perDay,
    hoursPerDay: perDay,
    measured: !!(hoursPerDay && hoursPerDay > 0),
    syncEvery: job.sync?.enabled ? (job.sync.every ?? null) : null,
    outerStep: job.sync?.outer_step ?? null,
  };
}

// ───────────────────────── the rule ─────────────────────────

/** The whole run, end to end.
 *
 *  Ticks are outer syncs, so the DiLoCo rhythm is on screen rather than in a
 *  number. The notch is where the run picked itself up after losing a machine.
 *  Both are drawn across the unfinished part as well: the rhythm belongs to the
 *  run, not to the part of it that has already happened. */
export function RunRule({ job, m }: { job: Job; m: RunMetrics }) {
  const pct = (n: number) => `${Math.max(0, Math.min(100, (n / (m.target || 1)) * 100))}%`;

  // A tick per outer sync, unless there would be so many that the rule reads as
  // a solid block - at which point they are noise and are better left out.
  const ticks: number[] = [];
  if (m.syncEvery && m.target > 0 && m.target / m.syncEvery <= 120) {
    for (let s = m.syncEvery; s < m.target; s += m.syncEvery) ticks.push(s);
  }

  const label =
    m.target > 0
      ? `${m.done} of ${m.target} steps` +
        (ticks.length ? `, syncing every ${m.syncEvery}` : "") +
        (job.restarts
          ? `, resumed at step ${job.resume_step} after ${job.restarts} ` +
            `interruption${job.restarts === 1 ? "" : "s"}`
          : "")
      : "not started";

  return (
    <div className="rule" role="img" aria-label={label}>
      <div className="rule-fill" style={{ width: pct(m.done) }} />
      {ticks.map((s) => (
        <span key={s} className="rule-tick" style={{ left: pct(s) }} />
      ))}
      {job.restarts > 0 && job.resume_step >= 0 && (
        <span
          className="rule-notch"
          style={{ left: pct(job.resume_step) }}
          title={`resumed here after ${job.restarts} interruption(s)`}
        />
      )}
      {m.done > 0 && m.done < m.target && (
        <span className="rule-head" style={{ left: pct(m.done) }} />
      )}
    </div>
  );
}

// ───────────────────────── who is in the room ─────────────────────────

/** Each group sitting out this outer step, said as the coordinator holds it
 *  (4.8): who stood aside and why, and that the group rejoins at the next
 *  sync, or is let go after so many missed in a row. */
export function standingAside(job: Job, fleet?: Fleet): string[] {
  const byId = new Map((fleet?.workers ?? []).map((w) => [w.node_id, w]));
  const most = job.max_missed_syncs ?? 2;
  return (job.excused_groups ?? []).map((g) => {
    const nodes = (job.plan?.assignments.find((a) => a.group === g)?.stages ?? []).map((s) => s.node_id);
    const why = nodes
      .map((id) => {
        const w = byId.get(id);
        if (w?.health === "yielded") return `${id} stepped aside (${w.yield_reason ? yieldText(w.yield_reason) : "in use"})`;
        if (!w || !w.dispatchable) return `${id} is away`;
        return "";
      })
      .filter(Boolean);
    const missed = job.group_missed_syncs?.[String(g)] ?? 0;
    const left = Math.max(most - missed, 0);
    const who = why.length ? `: ${why.join(", ")}` : "";
    const after = left > 0
      ? `It rejoins at the next sync, and is let go after ${left === 1 ? "one more" : `${left} more`} missed.`
      : "It is let go at the next sync it misses.";
    return `Group ${g} sits out this sync${who}. ${after}`;
  });
}

/** Finished-job evaluation, in the order the coordinator records its benchmarks. */
export function evaluationLines(job: Job): string[] {
  if (job.mode === "generate") return [];
  const lines: string[] = [];
  if (job.eval_perplexity != null) {
    const loss = job.eval_loss == null ? "" : ` (loss ${job.eval_loss.toFixed(2)})`;
    lines.push(`Held-out perplexity ${job.eval_perplexity.toFixed(1)}${loss}.`);
  }
  const byBenchmark = job.eval_benchmarks?.micro_eval?.by_benchmark;
  for (const [key, name] of [["arc_easy", "ARC-Easy"], ["hellaswag", "HellaSwag"]] as const) {
    const result = byBenchmark?.[key];
    if (result) {
      lines.push(`${name}: ${result.correct} of ${result.total} right (${(result.accuracy * 100).toFixed(0)}%). Chance is 25%.`);
    }
  }
  if (lines.length) return lines;
  if (job.eval_unavailable) return [job.eval_unavailable];
  return ["Not evaluated yet."];
}

export function Evaluation({ job }: { job: Job }) {
  if (job.state !== "done" || job.mode === "generate") return null;
  const lines = evaluationLines(job);
  if (!lines.length) return null;
  return (
    <div className="mt-3 space-y-1 text-[12.5px] leading-relaxed text-[var(--ink-2)]">
      {lines.map((line) => <p key={line}>{line}</p>)}
    </div>
  );
}

export function Presence({ job, fleet }: { job: Job; fleet?: Fleet }) {
  const byId = new Map((fleet?.workers ?? []).map((w) => [w.node_id, w]));
  const nodeColor = nodeColors(Array.from(byId.keys()));
  // Everyone the plan expects, plus anyone who has reported - a machine that
  // contributed and was then replaced still contributed, and dropping it from
  // the picture is how a run's history quietly becomes only its present.
  const ids = Array.from(
    new Set([
      ...(job.plan?.assignments ?? []).flatMap((g) => g.stages.map((s) => s.node_id)),
      ...job.progress.stages.map((s) => s.node_id),
    ]),
  ).sort();

  if (ids.length === 0) {
    return (
      <p className="text-[12.5px] text-[var(--ink-muted)]">
        Nobody has attached to this run yet.
      </p>
    );
  }

  return (
    <ul className="presence">
      {ids.map((id) => {
        const w: Worker | undefined = byId.get(id);
        const here = !!w && w.dispatchable;
        const stage = job.progress.stages.find((s) => s.node_id === id);
        return (
          <li
            key={id}
            className="presence-cell flex-1 basis-[148px]"
            data-here={here}
            style={{ ["--cell-color" as string]: nodeColor(id) }}
          >
            <div className="num truncate pl-2 text-[12px] text-[var(--ink)]">{id}</div>
            <div className="mt-0.5 pl-2 text-[10.5px] leading-tight text-[var(--ink-muted)]">
              {here
                ? stage
                  // -1 until the stage reports a step: a machine still loading
                  // its layers, not one at a step before the first.
                  ? stage.step >= 0 ? `step ${stage.step}` : "loading"
                  : "attached"
                : w && w.health === "yielded"
                  // Present, and standing aside: the machine is being used by
                  // its owner (D18). Saying "away" of a laptop sitting right
                  // there is the wrong word for the commonest reason a student
                  // machine stops, and it reads as a fault instead of as the
                  // guard doing its job.
                  ? w.yield_reason === "paused"
                    ? yieldText(w.yield_reason)
                    : `paused: ${w.yield_reason ? yieldText(w.yield_reason) : "in use"}`
                  : w
                    ? `away, seen ${ago(w.seconds_since_heartbeat)}`
                    : "away"}
            </div>
          </li>
        );
      })}
    </ul>
  );
}

// ───────────────────────── the board ─────────────────────────

function Figure({ value, unit, label }: { value: ReactNode; unit?: string; label: string }) {
  return (
    <div>
      <div className="overline">{label}</div>
      <div className="mt-1.5 flex items-baseline gap-1.5">
        <span className="headline text-[var(--ink)]">{value}</span>
        {unit && <span className="text-[12px] text-[var(--ink-muted)]">{unit}</span>}
      </div>
    </div>
  );
}

export function RunCard({
  job, fleet, hoursPerDay, delay = 0,
}: { job: Job; fleet?: Fleet; hoursPerDay?: number | null; delay?: number }) {
  const m = metrics(job, hoursPerDay);
  const s = runState(job);
  const here = (job.progress.stages ?? []).filter((st) =>
    (fleet?.workers ?? []).some((w) => w.node_id === st.node_id && w.dispatchable),
  ).length;

  return (
    <article className="card rack rise p-5" style={{ animationDelay: `${delay}ms` }}>
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div className="min-w-0">
          {/* A heading, because a board of runs is a list of sections and
              somebody navigating by heading should be able to move between
              them rather than find one h1 and nothing else. */}
          <h2>
            <Link
              href={`/runs/view?job=${job.job_id}`}
              className="focusable display block truncate text-[24px] text-[var(--ink)] hover:text-[var(--signal)]"
            >
              {job.model_name}
            </Link>
          </h2>
          <div className="num mt-1 text-[11px] text-[var(--ink-muted)]">{job.job_id}</div>
        </div>
        <div className="flex items-center gap-2">
          {job.mode === "pretrain" && <Chip>from scratch</Chip>}
          <Chip tone={s.tone}>{s.label}</Chip>
        </div>
      </div>

      <p className="mt-3 text-[12.5px] leading-relaxed text-[var(--ink-2)] [overflow-wrap:anywhere]">{s.says}</p>

      <div className="mt-4">
        {!job.serve && <RunRule job={job} m={m} />}
        <div className="num mt-2 flex flex-wrap justify-between gap-x-4 gap-y-1 text-[11px] text-[var(--ink-3)]">
          {job.serve ? (
            job.state === "running"
              ? <Link href="/chat" className="focusable hover:text-[var(--signal)]">ask it in Chat</Link>
              : <span>{served(job.serve)}</span>
          ) : (
            <span>
              {m.target > 0 ? `${m.done} / ${m.target} steps` : "not started"}
              {m.syncEvery ? ` · sync every ${m.syncEvery}` : ""}
            </span>
          )}
          <span>
            {here > 0
              ? `${here} machine${here === 1 ? "" : "s"} here now`
              : "nobody here now"}
          </span>
        </div>
      </div>
    </article>
  );
}

export function RunBoard({
  jobs, fleet, hoursPerDay,
}: { jobs: Job[]; fleet?: Fleet; hoursPerDay?: number | null }) {
  // Live first, then resting, then everything that has ended. Somebody opening
  // this wants to know what is happening, not what happened in July.
  const sorted = [...jobs].sort((a, b) => runRank(a) - runRank(b));

  return (
    <div className="grid gap-4 lg:grid-cols-2">
      {sorted.map((j, i) => (
        <RunCard
          key={j.job_id} job={j} fleet={fleet}
          hoursPerDay={hoursPerDay} delay={i * 40}
        />
      ))}
    </div>
  );
}

export { Figure };
