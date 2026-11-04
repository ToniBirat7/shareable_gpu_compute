"use client";

/** Charts.
 *
 * Rules this file obeys:
 *   - One series, one colour. Value is length or position, never hue.
 *   - Never a dual axis. Two measures of different scale are two charts.
 *   - Thin marks, recessive grid, axis text in text tokens.
 *   - A legend whenever there is more than one series.
 *   - Hover is not optional: an SVG chart is interactive, so it has a tooltip.
 */

import dynamic from "next/dynamic";
import { CAT, type LossCurve } from "@/lib/orchestrator";
import { lossText } from "@/lib/words";

/* The plot is recharts, 100 kB gzipped and a third of what the Desk loaded,
   parsed before any of the page answered. It arrives after the page, into a
   box already its height, so nothing below it moves when it does. */
const LossPlot = dynamic(() => import("@/components/plot"), { ssr: false });

function Legend({ items }: { items: { label: string; color: string }[] }) {
  return (
    <div className="mb-2.5 flex flex-wrap items-center gap-x-4 gap-y-1.5">
      {items.map((i) => (
        <span key={i.label} className="inline-flex items-center gap-1.5 text-[11px] text-[var(--ink-2)]">
          <span className="h-2.5 w-2.5 shrink-0 rounded-[2px]" style={{ background: i.color }} />
          {i.label}
        </span>
      ))}
    </div>
  );
}

/** The loss curve.
 *
 *  One line per data-parallel group. They train on different data and each
 *  computes its own loss, so a single merged series would draw a zigzag between
 *  two curves that are both perfectly fine. */
export function LossChart({
  losses, evalLosses, height = 216, fill = false,
}: {
  losses: Record<string, LossCurve>;
  evalLosses?: Record<string, LossCurve>;
  height?: number;
  /** Grow past `height` to the card's own: beside a taller column the card
   *  is stretched, and a fixed plot left a blank band under it (108 px on a
   *  run's page). The parent must be a flex column. */
  fill?: boolean;
}) {
  // As numbers: as text, group 10 came before group 2 (U25).
  const byNumber = (a: string, b: string) => a.localeCompare(b, undefined, { numeric: true });
  const groups = Object.keys(losses).sort(byNumber);
  if (groups.length === 0) return null;

  const evals = Object.keys(evalLosses ?? {}).sort(byNumber);

  // Steps counted from 1, as every page counts them: a trainer's index is
  // from 0, and the chart's "Step 0" was the run's step 1 (U22).
  const rows: Record<number, Record<string, number>> = {};
  for (const g of groups) {
    for (const p of losses[g].points) {
      (rows[p.step + 1] ??= { step: p.step + 1 } as Record<string, number>)[`g${g}`] = p.loss;
    }
  }
  // Drawn against the same x-axis on purpose. The two curves are only useful
  // next to each other: a training loss falling while the held-out one flattens
  // is memorisation, which is the difference between a fine-tune that worked
  // and one a student should not ship.
  for (const g of evals) {
    for (const p of evalLosses![g].points) {
      (rows[p.step + 1] ??= { step: p.step + 1 } as Record<string, number>)[`e${g}`] = p.loss;
    }
  }
  const data = Object.values(rows).sort((a, b) => a.step - b.step);
  const stride = losses[groups[0]].stride;

  // One name per line, for the legend, the tooltip and the words below: the
  // tooltip told its lines apart by colour alone (U21).
  const series = [
    ...groups.map((g, i) => ({
      key: `g${g}`, label: groups.length > 1 ? `group ${g} train` : "train",
      color: CAT[i % CAT.length], points: losses[g].points,
    })),
    ...evals.map((g, i) => ({
      key: `e${g}`, label: evals.length > 1 ? `group ${g} held out` : "held out",
      color: CAT[(groups.length + i) % CAT.length], points: evalLosses![g].points,
    })),
  ];
  // The curve in words, for whoever cannot see it (U21).
  const said = series
    .filter((s) => s.points.length > 0)
    .map(({ label, points }) => {
      const [a, b] = [points[0], points[points.length - 1]];
      return `${label} ${lossText(a.loss)} at step ${a.step + 1}, ${lossText(b.loss)} at step ${b.step + 1}`;
    })
    .join("; ");

  return (
    <div className={fill ? "flex flex-1 flex-col" : undefined}>
      {(groups.length > 1 || evals.length > 0) && <Legend items={series} />}
      <p className="sr-only">Loss by step: {said}.</p>
      <div className={fill ? "flex-1" : undefined} style={fill ? { minHeight: height } : { height }}>
        <LossPlot
          data={data} groups={groups} evals={evals} height={fill ? "100%" : height}
          names={Object.fromEntries(series.map((s) => [s.key, s.label]))}
        />
      </div>
      {stride > 1 && (
        // Said out loud rather than hidden. The curve is the whole run at
        // reduced resolution, not the most recent N steps.
        <p className="mt-2 text-[11px] text-[var(--ink-muted)]">
          Thinned to one step in {stride}. The whole run is shown, at lower resolution.
        </p>
      )}
    </div>
  );
}
