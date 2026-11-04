import { createElement, type ReactNode } from "react";

/** A page. One eyebrow, one large title, one line of lede, and the work.
 *
 *  `notes` is the reasoning behind the page, closed under "How this works":
 *  three pages opened on five lines of it on a phone, above anything about
 *  the pool (F24). Kept, not cut: it is why the numbers are the ones shown. */
export function Page({
  eyebrow, title, lede, notes, actions, children,
}: {
  eyebrow: ReactNode; title: ReactNode; lede?: ReactNode; notes?: ReactNode;
  actions?: ReactNode; children: ReactNode;
}) {
  return (
    <div className="mx-auto max-w-[1460px] px-6 py-8 lg:px-9">
      <header className="mb-7 flex flex-wrap items-end justify-between gap-5">
        <div className="min-w-0 max-w-3xl">
          <div className="overline">{eyebrow}</div>
          <h1 className="display mt-2.5 text-[30px] text-[var(--ink)] lg:text-[36px]">{title}</h1>
          {lede && (
            <p className="mt-3 max-w-[72ch] text-[13px] leading-relaxed text-[var(--ink-2)]">{lede}</p>
          )}
          {notes && (
            <details className="group mt-3 max-w-[72ch]">
              <summary className="focusable reach inline-flex min-h-6 cursor-pointer list-none items-center gap-1.5 rounded-[3px] text-[13px] text-[var(--ink-3)] hover:text-[var(--ink-2)] [&::-webkit-details-marker]:hidden">
                <span aria-hidden className="inline-block transition-transform group-open:rotate-90">&#9656;</span>
                How this works
              </summary>
              <p className="mt-2 text-[13px] leading-relaxed text-[var(--ink-2)]">{notes}</p>
            </details>
          )}
        </div>
        {actions && <div className="flex shrink-0 items-center gap-2">{actions}</div>}
      </header>
      {children}
    </div>
  );
}

export function Card({
  title, note, right, className = "", bodyClass = "p-4", rack = false,
  footer, children,
}: {
  title?: ReactNode; note?: ReactNode; right?: ReactNode; className?: string;
  bodyClass?: string; rack?: boolean; footer?: ReactNode; children: ReactNode;
}) {
  return (
    <section
      className={`card ${rack ? "rack" : ""} ${className}`}
    >
      {(title || right) && (
        // Wraps rather than squeezes: on a phone the chips on the right used to
        // truncate the title to two letters and sit on top of the note.
        <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2 border-b border-[var(--line)] px-4 py-2.5">
          <div className="min-w-0">
            {title && <h2 className="truncate text-[13.5px] font-semibold text-[var(--ink)]">{title}</h2>}
            {note && <p className="mt-0.5 text-[12px] leading-snug text-[var(--ink-muted)] [overflow-wrap:anywhere]">{note}</p>}
          </div>
          {/* Capped at the card's width, so a row of chips wraps inside it
              rather than pushing the page sideways (46 px at 320 px). */}
          {right && <div className="max-w-full shrink-0">{right}</div>}
        </div>
      )}
      <div className={bodyClass}>{children}</div>
      {footer && (
        // Rounded to the card inside its border: square, it painted over the
        // card's two bottom corners.
        <div className="rounded-b-[calc(var(--radius-card)-1px)] border-t border-[var(--line)] bg-[var(--surface-2)] px-4 py-2 text-[11px] leading-relaxed text-[var(--ink-3)]">
          {footer}
        </div>
      )}
    </section>
  );
}

const TONE = {
  ink: "text-[var(--ink)]",
  signal: "text-[var(--signal)]",
  hot: "text-[var(--hot)]",
  good: "text-[var(--good)]",
  warn: "text-[var(--warn)]",
  crit: "text-[var(--crit)]",
  muted: "text-[var(--ink-muted)]",
} as const;

/** When the answer is one number, it is a number set large with its unit
 *  beside it, not a chart of one bar. */
export function Stat({
  label, value, unit, sub, tone = "ink",
}: {
  label: string; value: ReactNode; unit?: string; sub?: ReactNode;
  tone?: keyof typeof TONE;
}) {
  return (
    <div className="card rack p-3.5">
      <div className="overline">{label}</div>
      <div className="mt-2 flex items-baseline gap-1.5">
        <span className={`num text-[27px] font-semibold leading-none ${TONE[tone]}`}>{value}</span>
        {unit && <span className="text-[12px] font-medium text-[var(--ink-muted)]">{unit}</span>}
      </div>
      {sub && <div className="mt-1.5 text-[12px] leading-snug text-[var(--ink-3)]">{sub}</div>}
    </div>
  );
}

const CHIP = {
  good: "bg-[var(--good-soft)] text-[var(--good)]",
  warn: "bg-[var(--warn-soft)] text-[var(--warn)]",
  crit: "bg-[var(--crit-soft)] text-[var(--crit)]",
  signal: "bg-[var(--signal-soft)] text-[var(--signal-ink)]",
  hot: "bg-[var(--hot-soft)] text-[var(--hot)]",
  neutral: "bg-[var(--surface-3)] text-[var(--ink-3)]",
} as const;

/** A word of state, in sentence case whatever it was given: a chip was
 *  capitals by CSS, so its words were written in lower case, some of them
 *  straight from the API ("healthy", an end reason). */
export function Chip({
  tone = "neutral", children,
}: { tone?: keyof typeof CHIP; children: ReactNode }) {
  const parts: ReactNode[] = Array.isArray(children) ? children : [children];
  const [first, ...rest] = parts;
  const lead = typeof first === "string" && first ? first[0].toUpperCase() + first.slice(1) : first;
  return createElement("span", { className: `chip ${CHIP[tone]}` }, lead, ...rest);
}

/** The span bar: a range cut into pieces, each piece coloured by who holds it.
 *
 *  This is the plan, drawn. A model is a range of layers and the whole system
 *  is about handing pieces of it out, so the same picture serves the job plan,
 *  a single worker's share, and anything else that divides a whole. */
export function Span({
  parts, total, tall = false,
}: {
  parts: { key: string; size: number; color: string; title?: string }[];
  total?: number; tall?: boolean;
}) {
  const sum = total ?? parts.reduce((a, p) => a + p.size, 0);
  return (
    <div className={`span ${tall ? "span-tall" : ""}`}>
      {parts.map((p) => (
        <div
          key={p.key}
          className="span-seg"
          title={p.title}
          style={{ flexGrow: p.size, flexBasis: 0, ["--seg-color" as string]: p.color }}
        />
      ))}
      {/* The remainder, if the parts do not fill the whole. An unassigned tail
          is a real state and drawing nothing there would hide it. */}
      {sum > 0 && parts.reduce((a, p) => a + p.size, 0) < sum && (
        <div style={{ flexGrow: sum - parts.reduce((a, p) => a + p.size, 0), flexBasis: 0 }} />
      )}
    </div>
  );
}

/** Free against held. Free is drawn first and cold, held second and warm, so
 *  "how much is left" reads before "how much is gone". */
export function Gauge({ free, total }: { free: number; total: number }) {
  const held = Math.max(0, total - free);
  return (
    <div className="gauge">
      <div className="gauge-free" style={{ flexGrow: Math.max(0, free), flexBasis: 0 }} />
      <div className="gauge-held" style={{ flexGrow: held, flexBasis: 0 }} />
    </div>
  );
}

/** Honest empty state. Much of this system describes work that has not happened
 *  yet, and saying so beats drawing a chart of zeroes. */
/** `hint` is something to type, set as code; `action` is something to press. */
export function Empty({
  title, body, hint, action,
}: { title: string; body: string; hint?: ReactNode; action?: ReactNode }) {
  return (
    <div className="flex flex-col items-center justify-center px-6 py-12 text-center">
      {/* A message, not a section: as an h3 it sat under an h1 with no h2
          between them on Chat and Mine, a skipped level to a screen reader. */}
      <p className="text-[14px] font-semibold text-[var(--ink-2)]">{title}</p>
      <p className="mt-1.5 max-w-md text-[13px] leading-relaxed text-[var(--ink-muted)]">{body}</p>
      {hint && (
        <div translate="no" className="num mt-3.5 rounded-[4px] border border-[var(--line)] bg-[var(--surface-2)] px-3 py-1.5 text-[12px] text-[var(--ink-3)]">
          {hint}
        </div>
      )}
      {action && <div className="mt-3.5">{action}</div>}
    </div>
  );
}

/** Over data a page kept when a refresh failed: the last answer, said to be
 *  the last one, rather than replaced by a verdict (U9). */
export function Stale({ error }: { error: unknown }) {
  if (!error) return null;
  return (
    <p role="status" className="mb-4 border-l-2 border-[var(--warn)] pl-2.5 text-[12px] leading-relaxed text-[var(--ink-3)]">
      The coordinator did not answer the last refresh. This is what it said before, and the
      page asks again by itself.
    </p>
  );
}

/** A label and a figure on one ruled line. The table for things that are not
 *  a table. */
/** Rows in two columns when the card has room for them (`.pairs`). */
export function RowPairs({ children, className = "" }: { children: ReactNode; className?: string }) {
  return (
    <div className={`pairs ${className}`}>
      <div>{children}</div>
    </div>
  );
}

export function Row({
  label, value, tone = "ink",
}: { label: ReactNode; value: ReactNode; tone?: keyof typeof TONE }) {
  return (
    // Wraps rather than truncating the label: a long value ("adapters over a
    // frozen base") cut "Workload" to "Wor..." at 320 px. The value keeps right.
    <div className="flex flex-wrap items-baseline justify-between gap-x-4 border-b border-[var(--line)] py-1.5 last:border-0">
      <span className="min-w-0 truncate text-[13px] text-[var(--ink-2)]">{label}</span>
      <span className={`num ml-auto shrink-0 text-[13px] ${TONE[tone]}`}>{value}</span>
    </div>
  );
}
