/** One word per fact, for the web and the desktop alike (F23).
 *
 *  The same machine was a "lab" machine on one page, "1 - lab machine" on
 *  another and "an anchor" in the app; a run's state was a sentence on the
 *  board and a raw `hibernating` in the app. Every surface that names one of
 *  these imports it from here, the desktop included (D31: it imports the
 *  dashboard, never copies it), so the words cannot drift apart again.
 */
import type { Job } from "@/lib/orchestrator";

// ───────────────────────── what kind of machine ─────────────────────────

/** A Tier 1 machine is an anchor and a Tier 2 machine a contributor: the
 *  pool's owner approves an anchor, and everyone else joins as a contributor
 *  (DECISIONS, D36's onboarding). */
export function tierWord(tier: number): "anchor" | "contributor" {
  return tier === 1 ? "anchor" : "contributor";
}

/** "an anchor", "a contributor". */
export function aTier(tier: number): string {
  return tier === 1 ? "an anchor" : "a contributor";
}

/** "2 anchors, 1 contributor". */
export function tierCount(anchors: number, contributors: number): string {
  const n = (k: number, word: string) => `${k} ${word}${k === 1 ? "" : "s"}`;
  return `${n(anchors, "anchor")}, ${n(contributors, "contributor")}`;
}

// ───────────────────────── what a run is doing, in English ─────────────────────────

export type Tone = "good" | "warn" | "crit" | "signal" | "hot" | "neutral";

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
      // Not "Stopped": beside "Cancelled" that read as somebody's choice (F23).
      return { tone: "crit", label: "Failed", says: job.reason || "The run ended early." };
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
