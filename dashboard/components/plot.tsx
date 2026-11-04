"use client";

/** The loss chart's plot: everything that needs recharts, apart from the rest
 *  of the chart so that pages load it after they paint (charts.tsx). */

import type { ReactNode } from "react";
import {
  CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";
import { CAT } from "@/lib/orchestrator";
import { lossText } from "@/lib/words";

/* Text, so no stroke: one here outlined every tick label in the grid line's
   colour, and the axis numbers read bold and smeared. The axis line sets its
   own. */
const AXIS = {
  fontSize: 11,
  fontFamily: "var(--font-data)",
  fill: "var(--ink-muted)",
};

function TipBox({ children }: { children: ReactNode }) {
  return <div className="card-flush px-2.5 py-2 shadow-[var(--shadow-lift)]">{children}</div>;
}

export default function LossPlot({
  data, groups, evals, height, names,
}: {
  data: Record<string, number>[];
  groups: string[];
  evals: string[];
  height: number | "100%";
  /** Each line's name, by its data key. */
  names: Record<string, string>;
}) {
  return (
    <ResponsiveContainer width="100%" height={height}>
      {/* The arrow keys move the tooltip along the steps: the hover had no
          keyboard way to it (U21). */}
      <LineChart
        data={data} margin={{ top: 8, right: 10, bottom: 0, left: -14 }} accessibilityLayer
        title="Loss by step"
      >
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
                <div className="overline">Step {label}</div>
                {payload.map((p) => (
                  <div key={String(p.dataKey)} className="mt-1 flex items-center gap-2 text-[12px]">
                    <span className="h-2 w-2 rounded-[2px]" style={{ background: p.color }} />
                    <span className="text-[var(--ink-3)]">{p.name}</span>
                    <span className="num text-[var(--ink)]">{lossText(Number(p.value))}</span>
                  </div>
                ))}
              </TipBox>
            ) : null
          }
        />
        {groups.map((g, i) => (
          <Line
            key={g} type="monotone" dataKey={`g${g}`} name={names[`g${g}`]}
            stroke={CAT[i % CAT.length]} strokeWidth={1.6} dot={false}
            isAnimationActive={false} connectNulls
          />
        ))}
        {evals.map((g, i) => (
          // Dashed and dotted: held-out points are measured every N steps, so
          // a solid line between them would suggest a resolution they do not
          // have.
          <Line
            key={`e${g}`} type="monotone" dataKey={`e${g}`} name={names[`e${g}`]}
            stroke={CAT[(groups.length + i) % CAT.length]} strokeWidth={1.6}
            strokeDasharray="4 3" dot={{ r: 2 }}
            isAnimationActive={false} connectNulls
          />
        ))}
      </LineChart>
    </ResponsiveContainer>
  );
}
