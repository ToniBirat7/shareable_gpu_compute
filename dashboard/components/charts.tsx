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

import type { ReactNode } from "react";
import {
  CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";
import { CAT, type LossCurve } from "@/lib/orchestrator";

const AXIS = {
  stroke: "var(--line-strong)",
  fontSize: 10,
  fontFamily: "var(--font-data)",
  fill: "var(--ink-muted)",
};

export function TipBox({ children }: { children: ReactNode }) {
  return <div className="card-flush px-2.5 py-2 shadow-[var(--shadow-lift)]">{children}</div>;
}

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
  losses, evalLosses, height = 216,
}: {
  losses: Record<string, LossCurve>;
  evalLosses?: Record<string, LossCurve>;
  height?: number;
}) {
  // As numbers: as text, group 10 came before group 2 (U25).
  const byNumber = (a: string, b: string) => a.localeCompare(b, undefined, { numeric: true });
  const groups = Object.keys(losses).sort(byNumber);
  if (groups.length === 0) return null;

  const evals = Object.keys(evalLosses ?? {}).sort(byNumber);

  const rows: Record<number, Record<string, number>> = {};
  for (const g of groups) {
    for (const p of losses[g].points) {
      (rows[p.step] ??= { step: p.step } as Record<string, number>)[`g${g}`] = p.loss;
    }
  }
  // Drawn against the same x-axis on purpose. The two curves are only useful
  // next to each other: a training loss falling while the held-out one flattens
  // is memorisation, which is the difference between a fine-tune that worked
  // and one a student should not ship.
  for (const g of evals) {
    for (const p of evalLosses![g].points) {
      (rows[p.step] ??= { step: p.step } as Record<string, number>)[`e${g}`] = p.loss;
    }
  }
  const data = Object.values(rows).sort((a, b) => a.step - b.step);
  const stride = losses[groups[0]].stride;

  return (
    <div>
      {(groups.length > 1 || evals.length > 0) && (
        <Legend
          items={[
            ...groups.map((g, i) => ({
              label: groups.length > 1 ? `group ${g} train` : "train",
              color: CAT[i % CAT.length],
            })),
            ...evals.map((g, i) => ({
              label: evals.length > 1 ? `group ${g} held out` : "held out",
              color: CAT[(groups.length + i) % CAT.length],
            })),
          ]}
        />
      )}
      <ResponsiveContainer width="100%" height={height}>
        <LineChart data={data} margin={{ top: 8, right: 10, bottom: 0, left: -14 }}>
          <CartesianGrid vertical={false} stroke="var(--line)" strokeDasharray="2 3" />
          {/* A long run has far more steps than the axis has room for labels. */}
          <XAxis
            dataKey="step" tick={AXIS} tickLine={false}
            axisLine={{ stroke: "var(--line-strong)" }} minTickGap={30}
          />
          <YAxis tick={AXIS} tickLine={false} axisLine={false} width={48} domain={["auto", "auto"]} />
          <Tooltip
            cursor={{ stroke: "var(--line-strong)", strokeDasharray: "3 3" }}
            content={({ active, payload, label }) =>
              active && payload?.length ? (
                <TipBox>
                  <div className="overline text-[9px]">step {label}</div>
                  {payload.map((p) => (
                    <div key={String(p.dataKey)} className="mt-1 flex items-center gap-2 text-[11.5px]">
                      <span className="h-2 w-2 rounded-[2px]" style={{ background: p.color }} />
                      <span className="num text-[var(--ink)]">{Number(p.value).toFixed(6)}</span>
                    </div>
                  ))}
                </TipBox>
              ) : null
            }
          />
          {groups.map((g, i) => (
            <Line
              key={g} type="monotone" dataKey={`g${g}`}
              stroke={CAT[i % CAT.length]} strokeWidth={1.6} dot={false}
              isAnimationActive={false} connectNulls
            />
          ))}
          {evals.map((g, i) => (
            // Dashed and dotted: held-out points are measured every N steps, so
            // a solid line between them would suggest a resolution they do not
            // have.
            <Line
              key={`e${g}`} type="monotone" dataKey={`e${g}`}
              stroke={CAT[(groups.length + i) % CAT.length]} strokeWidth={1.6}
              strokeDasharray="4 3" dot={{ r: 2 }}
              isAnimationActive={false} connectNulls
            />
          ))}
        </LineChart>
      </ResponsiveContainer>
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
