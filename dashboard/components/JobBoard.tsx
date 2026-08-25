"use client";

// Jobs: submit one, watch the queue, and follow a running one.
//
// The loss curve is the point. Losses reach here the long way round: the
// trainer prints them, `dscp-worker` forwards the lines it was reading anyway,
// and the orchestrator folds them into the job. Nothing polls a GPU.

import { useState } from "react";
import useSWR from "swr";
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  CartesianGrid,
} from "recharts";
import { Card, CardHeader, CardTitle, CardContent } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { JobSubmit } from "@/components/JobSubmit";
import { V1, fetcher, stateVariant, type Job } from "@/lib/orchestrator";

const LINES = ["hsl(var(--primary))", "#f59e0b", "#10b981", "#ef4444"];

function LossCurve({ job }: { job: Job }) {
  const groups = Object.keys(job.progress.losses);
  if (groups.length === 0) {
    return (
      <p className="text-sm text-muted-foreground h-40 flex items-center justify-center">
        No loss reported yet. Only the stage holding the head computes one.
      </p>
    );
  }

  // One row per step, one column per group. Data-parallel groups train on
  // different data and each computes its own loss; merging them would draw a
  // zigzag between two curves that are both fine.
  const bySt: Record<number, Record<string, number>> = {};
  for (const g of groups) {
    for (const p of job.progress.losses[g].points) {
      (bySt[p.step] ??= { step: p.step } as Record<string, number>)[`g${g}`] = p.loss;
    }
  }
  const rows = Object.values(bySt).sort((a, b) => a.step - b.step);
  const stride = job.progress.losses[groups[0]].stride;

  return (
    <div className="space-y-2">
      <ResponsiveContainer width="100%" height={200}>
        <LineChart data={rows} margin={{ top: 8, right: 8, left: -20, bottom: 0 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--border))" />
          {/* A long run has more steps than the axis has room for labels. */}
          <XAxis dataKey="step" tick={{ fontSize: 10 }} minTickGap={28} />
          <YAxis tick={{ fontSize: 10 }} domain={["auto", "auto"]} />
          <Tooltip
            formatter={(v: number, name: string) => [v.toFixed(6), `group ${name.slice(1)}`]}
            labelFormatter={(s) => `step ${s}`}
            contentStyle={{ fontSize: 12 }}
          />
          {groups.map((g, i) => (
            <Line
              key={g}
              type="monotone"
              dataKey={`g${g}`}
              stroke={LINES[i % LINES.length]}
              strokeWidth={1.5}
              dot={false}
              isAnimationActive={false}
              connectNulls
            />
          ))}
        </LineChart>
      </ResponsiveContainer>
      {stride > 1 && (
        // Said out loud rather than hidden: the curve is the whole run at
        // reduced resolution, not the last N steps.
        <p className="text-xs text-muted-foreground">
          Thinned to every {stride}th step. The whole run is shown, at lower resolution.
        </p>
      )}
    </div>
  );
}

function Stages({ job }: { job: Job }) {
  return (
    <Table>
      <TableHeader>
        <TableRow>
          <TableHead>Node</TableHead>
          <TableHead>Layers</TableHead>
          <TableHead>State</TableHead>
          <TableHead className="text-right">Step</TableHead>
          <TableHead className="text-right">ms</TableHead>
          <TableHead className="text-right">VRAM</TableHead>
        </TableRow>
      </TableHeader>
      <TableBody>
        {job.progress.stages.map((s) => {
          const planned = job.plan?.assignments
            .find((g) => g.group === s.group)
            ?.stages.find((x) => x.node_id === s.node_id);
          return (
            <TableRow key={`${s.group}-${s.node_id}`}>
              <TableCell className="font-mono text-xs">{s.node_id}</TableCell>
              <TableCell className="font-mono text-xs">
                {planned ? `${planned.layers[0]}-${planned.layers[1]}` : "-"}
              </TableCell>
              <TableCell>
                <span className={s.state === "error" ? "text-destructive" : ""}>
                  {s.state === "error" ? s.error : s.state}
                </span>
              </TableCell>
              <TableCell className="text-right font-mono text-xs">
                {s.step < 0 ? "-" : s.steps ? `${s.step + 1}/${s.steps}` : s.step + 1}
              </TableCell>
              <TableCell className="text-right font-mono text-xs">
                {s.ms ? s.ms.toFixed(0) : "-"}
              </TableCell>
              <TableCell className="text-right font-mono text-xs">
                {/* Peak once it exists: the per-machine peak is the number that
                    says whether the split bought anything. */}
                {s.peak_vram_mb || s.vram_mb
                  ? `${(s.peak_vram_mb || s.vram_mb).toFixed(0)} MB`
                  : "-"}
              </TableCell>
            </TableRow>
          );
        })}
      </TableBody>
    </Table>
  );
}

export function JobBoard() {
  const [selected, setSelected] = useState<string | null>(null);
  const { data, error } = useSWR<{ count: number; jobs: Job[] }>(`${V1}/jobs`, fetcher, {
    refreshInterval: 2000,
  });

  const jobs = [...(data?.jobs ?? [])].reverse();
  const job = jobs.find((j) => j.job_id === selected) ?? jobs[0];

  return (
    <>
      <JobSubmit onSubmitted={setSelected} />

      <Card>
        <CardHeader className="flex flex-row items-center justify-between pb-2">
          <CardTitle className="text-base">Queue</CardTitle>
          {data && <Badge variant="secondary">{data.count}</Badge>}
        </CardHeader>
        <CardContent className="space-y-2 max-h-80 overflow-y-auto">
          {error && <p className="text-sm text-muted-foreground">Cannot reach the orchestrator</p>}
          {data?.jobs.length === 0 && (
            <p className="text-sm text-muted-foreground">Nothing submitted yet.</p>
          )}
          {jobs.map((j) => (
            <button
              key={j.job_id}
              onClick={() => setSelected(j.job_id)}
              className={`w-full text-left rounded-md border p-2 transition-colors ${
                job?.job_id === j.job_id ? "border-primary" : "border-border hover:bg-muted"
              }`}
            >
              <div className="flex items-center justify-between gap-2">
                <span className="text-sm truncate">{j.model_name}</span>
                <Badge variant={stateVariant(j.state)}>{j.state}</Badge>
              </div>
              <p className="text-xs text-muted-foreground font-mono truncate">{j.job_id}</p>
            </button>
          ))}
        </CardContent>
      </Card>

      <Card className="lg:col-span-3">
        <CardHeader className="flex flex-row items-center justify-between pb-2">
          <CardTitle className="text-base">
            {job ? `${job.model_name} loss` : "Loss"}
          </CardTitle>
          {job && (
            <div className="flex items-center gap-2">
              <Badge variant="secondary">{job.layers} layers</Badge>
              {job.plan && (
                <Badge variant="secondary">
                  {job.plan.groups}G x {job.plan.stages_per_group}P
                </Badge>
              )}
              <Badge variant={stateVariant(job.state)}>{job.state}</Badge>
            </div>
          )}
        </CardHeader>
        <CardContent className="space-y-4">
          {!job && <p className="text-sm text-muted-foreground">Submit a job to see it here.</p>}
          {job && (
            <>
              {job.reason && <p className="text-sm text-muted-foreground">{job.reason}</p>}
              {job.warnings.map((w) => (
                <p key={w} className="text-xs text-muted-foreground border-l-2 border-border pl-2">
                  {w}
                </p>
              ))}
              <LossCurve job={job} />
              {job.progress.stages.length > 0 && <Stages job={job} />}
            </>
          )}
        </CardContent>
      </Card>
    </>
  );
}
