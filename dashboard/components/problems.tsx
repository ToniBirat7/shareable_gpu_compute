import type { ReactNode } from "react";

/** What is wrong on a machine, as the one catalogue says it
 *  (`daemon/problems.json`): the same code, sentence and remedy the terminal
 *  prints under `dscp status`, so the three surfaces cannot disagree. */
export interface Problem {
  code: string;
  kind: "fixing-itself" | "one-action" | "cannot-run";
  sentence: string;
  /** The one thing to do, usually a command. Empty when there is nothing. */
  remedy: string;
  /** What the desktop app can do about it itself, as a button (F16). */
  action?: string;
}

// How loud each kind is. One that is fixing itself asks for nothing, so it is
// not drawn as an alarm.
const TONE: Record<Problem["kind"], string> = {
  "fixing-itself": "var(--ink-muted)",
  "one-action": "var(--warn)",
  "cannot-run": "var(--crit)",
};

/** A machine's problems, one per line with what to do. Draws nothing when
 *  there are none: a healthy machine has no empty box saying so. */
export function ProblemList({
  problems, className = "", act,
}: {
  problems: Problem[] | null | undefined;
  className?: string;
  /** A control for a problem the surface can fix itself; the app passes it. */
  act?: (p: Problem) => ReactNode;
}) {
  if (!problems || problems.length === 0) return null;
  return (
    <ul className={`flex select-text flex-col gap-2 ${className}`} aria-label="Problems">
      {problems.map((p) => (
        <li
          key={p.code}
          className="border-l-2 pl-2.5 text-[13px] leading-relaxed text-[var(--ink-2)]"
          style={{ borderColor: TONE[p.kind] ?? TONE["one-action"] }}
        >
          <span>{p.sentence}</span>
          {p.remedy && (
            <span className="num mt-0.5 block text-[12px] text-[var(--ink)] [overflow-wrap:anywhere]">
              {p.remedy}
            </span>
          )}
          {act?.(p)}
        </li>
      ))}
    </ul>
  );
}
