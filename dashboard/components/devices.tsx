"use client";

/** A machine, said the way its owner would ask about it.
 *
 *  The operator console answers "what is the fleet doing". This answers "is my
 *  laptop working, what has it done, and how do I stop" - which is a different
 *  question with different words, looked at for thirty seconds at a time, often
 *  on a phone.
 *
 *  **The span bar is reused, not reinvented.** It already means "who holds which
 *  piece of a whole"; a day is a whole and the hours attached are pieces of it,
 *  so the same motif draws a week of attendance with no new component and no
 *  second visual language.
 */

import type { Device, DeviceSession } from "@/lib/orchestrator";
import { duration, shortGpu } from "@/lib/orchestrator";
import { ASIDE_SAYS, asideReasons, asideWord } from "@/lib/words";
import { Chip, Span } from "@/components/ui";

const DAY = 86400;

/** What this machine is doing, in one chip.
 *
 *  **Never colour alone.** Every state carries a word, because a red dot and an
 *  amber dot are the same dot to about one man in twelve, and because "paused"
 *  and "disconnected" are different enough to be worth saying.
 */
export function deviceState(d: Device, now: number): {
  tone: "good" | "signal" | "warn" | "neutral";
  label: string;
  says: string;
} {
  // Before anything else: a refused machine is not one that went home, and
  // "Not connected, last seen 3h ago" had its person wait for a machine that
  // could never join (U37).
  if (d.refused) {
    return {
      tone: "warn",
      label: "Turned away",
      says: "The pool's owner has turned this machine away, so it cannot join until they admit it again.",
    };
  }
  if (d.session) {
    // Attached is not working: an open session is a machine that is here, and
    // it may be waiting for a run or paused by its owner.
    const since = `Attached for ${duration(Math.max(0, now - d.session.started_at))}.`;
    if (d.live?.health === "yielded") {
      // Paused only when its person paused it: a guard that fired was
      // "Paused" here too, which told them to press a button that is not
      // there to press (F23).
      const reason = d.live.yield_reason ?? "";
      const first = reason.split(",").find((r) => r !== "paused") ?? "";
      return {
        tone: "warn",
        label: asideWord(reason),
        says: `${asideWord(reason) === "Paused" ? "Paused by its owner." : ASIDE_SAYS[first] ?? `Stepped aside: ${asideReasons(reason) || "in use"}.`} ${since}`,
      };
    }
    if (d.live?.job_id) {
      return { tone: "good", label: "Working…", says: `On run ${d.live.job_id.slice(0, 8)}. ${since}` };
    }
    return { tone: "signal", label: "Idle", says: `Waiting for a run to join. ${since}` };
  }
  const quiet = Math.max(0, now - d.last_seen);
  if (quiet < 120) {
    return { tone: "signal", label: "Idle", says: "Connected, waiting for a run to join." };
  }
  // Said in the largest unit that is still a number somebody can picture.
  // "Last seen 0h ago" is what rounding to hours produces for the first
  // fifty-nine minutes, and it reads as a bug rather than as a machine that
  // stopped a moment ago.
  return {
    tone: "neutral",
    label: "Not connected",
    says: `Last seen ${duration(quiet)} ago.`,
  };
}

/** One number, large, because a participant came to see one number. */
export function Headline({
  value, unit, note,
}: { value: string; unit: string; note: string }) {
  return (
    <div>
      <div className="flex items-baseline gap-2">
        <span className="display text-[44px] leading-none text-[var(--ink)] lg:text-[54px]">
          {value}
        </span>
        <span className="text-[13px] font-semibold text-[var(--ink-3)]">{unit}</span>
      </div>
      <p className="mt-2 text-[12px] leading-relaxed text-[var(--ink-2)]">{note}</p>
    </div>
  );
}

/** One day, as a bar of the hours this machine was attached.
 *
 *  Midnight to midnight, so seven of them stack into a week somebody can read
 *  down: the same hours every afternoon look like a column, which is the shape
 *  the duty cycle is made of.
 */
function Day({ start, sessions, now }: { start: number; sessions: DeviceSession[]; now: number }) {
  const end = start + DAY;
  const parts: { key: string; size: number; color: string; title?: string }[] = [];
  let cursor = start;

  const touching = sessions
    .filter((s) => s.started_at < end && (s.ended_at ?? now) > start)
    .sort((a, b) => a.started_at - b.started_at);

  for (const s of touching) {
    const from = Math.max(s.started_at, start);
    const to = Math.min(s.ended_at ?? now, end);
    if (to <= from) continue;
    if (from > cursor) {
      parts.push({ key: `gap-${cursor}`, size: from - cursor, color: "transparent" });
    }
    parts.push({
      key: s.session_id + from,
      size: to - from,
      // Live sessions are the warm colour the rest of the system uses for
      // "held", and finished ones the cool one. The difference is visible
      // without being the only thing that says which.
      color: s.ended_at === null ? "var(--good)" : "var(--signal)",
      title: `${new Date(from * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}` +
        ` - ${new Date(to * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}` +
        ` (${duration(to - from)})`,
    });
    cursor = to;
  }
  if (cursor < end) {
    parts.push({ key: `tail-${cursor}`, size: end - cursor, color: "transparent" });
  }

  const attached = touching.reduce(
    (a, s) => a + Math.max(0, Math.min(s.ended_at ?? now, end) - Math.max(s.started_at, start)),
    0,
  );
  const label = new Date(start * 1000).toLocaleDateString([], { weekday: "short", day: "numeric" });

  return (
    <div className="flex items-center gap-3">
      <span className="w-[4.5rem] shrink-0 text-[11px] text-[var(--ink-3)]">{label}</span>
      <div className="min-w-0 flex-1">
        <Span parts={parts} total={DAY} />
      </div>
      <span className="w-[3.5rem] shrink-0 text-right text-[11px] tabular-nums text-[var(--ink-2)]">
        {attached > 0 ? duration(attached) : "-"}
      </span>
    </div>
  );
}

/** A week of attendance. The thing a participant is actually proud of. */
export function Timeline({
  sessions, days = 7, now,
}: { sessions: DeviceSession[]; days?: number; now: number }) {
  // Midnight local, counting back. Local rather than UTC because the claim is
  // about somebody's afternoon, and an afternoon is a local idea.
  const midnight = new Date(now * 1000);
  midnight.setHours(0, 0, 0, 0);
  const today = midnight.getTime() / 1000;

  const rows = Array.from({ length: days }, (_, i) => today - (days - 1 - i) * DAY);
  const total = sessions.reduce((a, s) => a + s.seconds, 0);

  return (
    <div>
      <div className="flex flex-col gap-1.5">
        {rows.map((start) => (
          <Day key={start} start={start} sessions={sessions} now={now} />
        ))}
      </div>
      <div className="mt-3 flex items-center justify-between border-t border-[var(--line)] pt-2.5">
        <span className="text-[11px] text-[var(--ink-3)]">midnight to midnight</span>
        <span className="text-[11.5px] text-[var(--ink-2)]">
          {duration(total)} attached, all time
        </span>
      </div>
    </div>
  );
}

/** One machine in a list of them. */
export function DeviceCard({ device, now }: { device: Device; now: number }) {
  const st = deviceState(device, now);
  return (
    <div className="flex items-start justify-between gap-4">
      <div className="min-w-0">
        <div className="flex flex-wrap items-center gap-2">
          <span className="truncate text-[13.5px] font-semibold text-[var(--ink)]">
            {device.display_name}
          </span>
          <Chip tone={st.tone}>{st.label}</Chip>
        </div>
        <p className="mt-1 text-[12px] leading-relaxed text-[var(--ink-2)]">{st.says}</p>
        <p className="mt-1 text-[11px] text-[var(--ink-3)]">
          {shortGpu(device.gpu_name) || "GPU unknown"}
          {device.vram_total_mb > 0 && ` - ${(device.vram_total_mb / 1000).toFixed(1)} GB`}
        </p>
      </div>
      {device.totals && (
        <div className="shrink-0 text-right">
          <div className="text-[18px] font-semibold tabular-nums text-[var(--ink)]">
            {device.totals.credits.toFixed(3)}
          </div>
          <div className="overline mt-0.5">credits</div>
        </div>
      )}
    </div>
  );
}
