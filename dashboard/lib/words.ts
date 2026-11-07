/** One word per fact, for the web and the desktop alike (F23).
 *
 *  The same machine was a "lab" machine on one page, "1 - lab machine" on
 *  another and "an anchor" in the app; a run's state was a sentence on the
 *  board and a raw `hibernating` in the app. Every surface that names one of
 *  these imports it from here, the desktop included (D31: it imports the
 *  dashboard, never copies it), so the words cannot drift apart again.
 */
import type { Job } from "@/lib/orchestrator";
import aside from "./aside.json";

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

/** A loss, to the same places on every page and in the app: it was shown to
 *  6, 4, 3 and 2 (U22). Three is finer than one step's noise. */
export function lossText(loss: number): string {
  return loss.toFixed(3);
}

/** A stage's place in a run, counted as people count: its first step is
 *  step 1. A trainer reports the index from 0, and pages showed both (U22).
 *  -1 is a stage still loading its layers. */
export function stepWords(step: number): string {
  return step >= 0 ? `step ${step + 1}` : "loading";
}

/** "1 machine", "3 machines": never "3 machine(s)". */
export function counted(n: number, one: string, many = `${one}s`): string {
  return `${n} ${n === 1 ? one : many}`;
}

/** "2 anchors, 1 contributor". */
export function tierCount(anchors: number, contributors: number): string {
  return `${counted(anchors, "anchor")}, ${counted(contributors, "contributor")}`;
}

// ───────────────────────── a machine that is not working ─────────────────────────

/** The guard's codes (`worker/src/guard.rs`), said. Short, for a chip. */
// One file, because the desktop's tray says the same words and, being Rust,
// cannot import this one: it compiles `aside.json` in (F18).
const ASIDE: Record<string, string> = aside;

/** The same codes as a sentence to the machine's own person. */
export const ASIDE_SAYS: Record<string, string> = {
  battery: "This laptop is on battery, so the pool waits until it is plugged in.",
  thermal: "The GPU is running hot. Work resumes once it has cooled down.",
  fullscreen: "Something is running full screen. Your game or video comes first.",
  "gpu-busy": "Another program is using the GPU. Work resumes when it is done.",
  "gpu-fault": "The GPU cannot run CUDA and needs a reset. Reboot this machine, and work resumes after.",
};

/** Why a machine is standing aside: "on battery, running hot". A code this
 *  page has not heard of is shown as it came, rather than dropped. */
export function asideReasons(reason: string): string {
  return reason.split(",").filter(Boolean).map((r) => ASIDE[r] ?? r).join(", ");
}

/** Two facts that used to share a word. Paused is its owner's choice, and
 *  lasts until they resume; Stepped aside is a guard that fired, and ends by
 *  itself. A machine that is both is paused: that is the one a person undoes. */
export function asideWord(reason: string): "Paused" | "Stepped aside" {
  return reason.split(",").includes("paused") ? "Paused" : "Stepped aside";
}

type Yielding = { health: string; yield_reason?: string | null };

/** A worker's state for a chip: "Paused", "Stepped aside", or its health as
 *  the pool reports it. The word only: a reason in a chip ran out of it. */
export function workerWord(w: Yielding): string {
  return w.yield_reason ? asideWord(w.yield_reason) : w.health;
}

/** What made it step aside, for a line beside the chip; empty when the word
 *  says it all ("Paused"). */
export function workerWhy(w: Yielding): string {
  return asideReasons((w.yield_reason ?? "").split(",").filter((r) => r !== "paused").join(","));
}

/** The same, inside a sentence: "paused by its owner", "stepped aside: on
 *  battery". */
export function workerSentence(w: Yielding): string {
  const why = workerWhy(w);
  if (!w.yield_reason) return w.health;
  return asideWord(w.yield_reason) === "Paused"
    ? `paused by its owner${why ? `, and ${why}` : ""}`
    : `stepped aside: ${why || "in use"}`;
}

/** Why a machine has no work, from the coordinator's `idle_reason` (F20,
 *  `jobs.IDLE_REASONS`), as a line under its name. Null while it works. Paused
 *  and stepped aside are already the chip's word, so they add nothing here. A
 *  code this page does not know is shown as it came. */
export const IDLE_SAYS: Record<string, string> = {
  "no-job": "No work: nothing is running or waiting",
  "too-little-memory": "No work: too little free memory for any job's smallest piece",
  "standing-by": "Standing by: a run takes new machines at its next sync",
  excluded: "No work: the running jobs do not grow to it",
  unwell: "No work while it is unwell",
};

export function idleWhy(reason: string | null | undefined): string {
  if (!reason || reason === "paused" || reason === "stepped-aside") return "";
  return IDLE_SAYS[reason] ?? reason;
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

/** A moment, said: the time if it is today, else the day and the time. */
export function at(ts: number, now = new Date()): string {
  const d = new Date(ts * 1000);
  return d.toDateString() === now.toDateString()
    ? d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })
    : d.toLocaleString([], { weekday: "short", day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
}

/** When a job was submitted, and whose credits it spends (F10). Every
 *  submission is the operator's, so the account billed is the name to give. */
export function submitted(job: Pick<Job, "submitted_at" | "submitter">, now = new Date()): string {
  if (!job.submitted_at) return "";
  return `submitted ${at(job.submitted_at, now)}${job.submitter ? `, billed to ${job.submitter}` : ""}`;
}

/** One change in a job's life, from its timeline (F2): `kind` is the state it
 *  entered, `was` the one it left. Worded as the run's state is (runState),
 *  so a page does not call the same thing two names. */
export function eventWord(e: { kind: string; was: string }): string {
  if (e.was === "hibernating" && (e.kind === "planned" || e.kind === "running")) return "Woke";
  if ((e.was === "rejected" || e.was === "failed") && e.kind === "hibernating") return "Revived, resting";
  if (e.kind === "running" && e.was === "planned") return "Started";
  const words: Record<string, string> = {
    queued: "Submitted", admitted: "Admitted", planned: "Placed on machines", running: "Running",
    draining: "Winding down", hibernating: "Went to rest", done: "Finished", failed: "Failed",
    rejected: "Not placed", cancelled: "Cancelled",
  };
  return words[e.kind] ?? e.kind;
}

/** Who made a change: the operator, the dispatcher, or a machine by name. */
export function byWhom(by: string): string {
  return by === "operator" ? "the operator" : by === "dispatcher" ? "the dispatcher" : by;
}

/** A resting run, said as the facts the coordinator holds (4.8): since when,
 *  and the step it resumes from, rather than left to be read from a gap. */
export function asleep(job: Pick<Job, "asleep_since" | "resume_step">, now = new Date()): string {
  const since = job.asleep_since ? new Date(job.asleep_since * 1000) : null;
  // The date and the age past a day: a weekday alone read nine days asleep
  // as since Monday (U8).
  const days = since ? Math.floor((now.getTime() - since.getTime()) / 86_400_000) : 0;
  const when = !since ? ""
    : ` since ${at(job.asleep_since!, now)}${days >= 1 ? `, ${days} day${days === 1 ? "" : "s"} ago` : ""}`;
  const from = job.resume_step >= 0 ? `from step ${job.resume_step.toLocaleString()}` : "from the start";
  return `Asleep${when}: nobody is attached. It resumes ${from} when a machine joins.`;
}
