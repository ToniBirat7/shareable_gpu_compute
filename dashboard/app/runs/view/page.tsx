"use client";

import Link from "next/link";
import { Suspense } from "react";
import { useSearchParams } from "next/navigation";
import useSWR from "swr";
import { ArrowLeft } from "lucide-react";
import { LossChart } from "@/components/charts";
import { Card, Chip, Empty, Page, Row, Stale } from "@/components/ui";
import {
  ASSUMED_HOURS_PER_DAY, Evaluation, Figure, Presence, RunRule, measuredHoursPerDay, metrics,
  standingAside,
} from "@/components/runs";
import { runState, served } from "@/lib/words";
import { V1, fetcher, isGone, jobUrl, type Attendance, type Fleet, type Job } from "@/lib/orchestrator";
import { every } from "@/lib/live";

/** One run, for somebody who is contributing to it or thinking about it.
 *
 *  The operator console answers "is the plan sound and is the pool healthy".
 *  This answers three different questions: what is being trained, how far it
 *  has got, and who is carrying it right now. */
function Run() {
  const jobId = useSearchParams().get("job") ?? "";
  const { data: job, error } = useSWR<Job>(jobId ? jobUrl(jobId) : null, fetcher, {
    refreshInterval: every(3000),
  });
  const { data: fleet } = useSWR<Fleet>(`${V1}/workers`, fetcher, { refreshInterval: every(5000) });
  const { data: attendance } = useSWR<Attendance>(`${V1}/sessions?limit=1`, fetcher, {
    refreshInterval: every(120000),
  });

  if (error && (isGone(error) || !job)) {
    const gone = isGone(error);
    return (
      <Page eyebrow="Run" title={gone ? "Not found" : "Not answering"}>
        <Card>
          <Empty
            title={gone ? "No run with that id" : "The coordinator is not answering"}
            body={gone
              ? "It may have been removed."
              : "It may be off, or you may be off the campus network. This page asks again by itself."}
            action={<Link href="/runs" className="btn">Back to the board</Link>}
          />
        </Card>
      </Page>
    );
  }
  if (!job) {
    return (
      <Page eyebrow="Run" title="Reading">
        <Card><Empty title="One moment" body="Fetching this run." /></Card>
      </Page>
    );
  }

  const m = metrics(job, measuredHoursPerDay(attendance));
  const s = runState(job);
  const hours = m.computeHoursLeft;
  const days = m.calendarDaysLeft;

  return (
    <Page
      eyebrow={
        <Link
          href="/runs"
          className="focusable inline-flex min-h-6 items-center gap-1 hover:text-[var(--ink-2)]"
        >
          <ArrowLeft size={11} aria-hidden /> Board
        </Link>
      }
      title={job.model_name}
      lede={s.says}
      actions={
        <>
          {job.mode === "pretrain" && <Chip>from scratch</Chip>}
          <Chip tone={s.tone}>{s.label}</Chip>
          {/* The same job as its operator sees it (F10). */}
          <Link href={`/jobs/?job=${job.job_id}`} className="focusable inline-flex min-h-6 items-center text-[13px] text-[var(--ink-3)] underline-offset-2 hover:text-[var(--ink-2)] hover:underline">
            Job detail
          </Link>
        </>
      }
    >
      <Stale error={error} />
      {job.serve ? (
        // A served model takes no steps and has no end: what it holds, and
        // where to ask it, in place of a rule and a finish time (U38).
        <Card className="mb-4" bodyClass="p-5" rack>
          <div className="grid gap-6 sm:grid-cols-3">
            <Figure label="Conversations at once" value={`${job.serve.slots}`} />
            <Figure label="Longest conversation" value={job.serve.context.toLocaleString("en")} unit="tokens" />
            <div>
              <div className="overline mb-1.5">Ask it</div>
              {job.state === "running" ? (
                <Link href="/chat" className="btn">Open Chat</Link>
              ) : (
                <p className="text-[13px] text-[var(--ink-2)]">Once it has loaded.</p>
              )}
            </div>
          </div>
        </Card>
      ) : (
        <Card className="mb-4" bodyClass="p-5" rack>
          <div className="grid gap-6 sm:grid-cols-3">
            <Figure
              label="Steps done"
              value={m.target > 0 ? `${Math.round(m.fraction * 100)}` : "-"}
              unit={m.target > 0 ? `% of ${m.target}` : undefined}
            />
            <Figure
              label="Pool time left"
              value={hours === null ? "-" : hours < 1 ? `${Math.round(hours * 60)}` : hours.toFixed(1)}
              unit={hours === null ? undefined : hours < 1 ? "min" : "hours"}
            />
            <Figure
              label={
                m.measured
                  ? `Days, at ${m.hoursPerDay.toFixed(1)} h/day measured`
                  : `Days, at ${ASSUMED_HOURS_PER_DAY} h/day assumed`
              }
              value={days === null ? "-" : days < 1 ? "<1" : days.toFixed(1)}
              unit={days === null ? undefined : days < 1 ? "day" : "days"}
            />
          </div>

          <div className="mt-6">
            <RunRule job={job} m={m} />
            <div className="num mt-2 flex flex-wrap justify-between gap-x-5 gap-y-1 text-[11px] text-[var(--ink-3)]">
              <span>step {m.done} of {m.target || "?"}</span>
              {m.syncEvery && (
                <span>
                  every tick is one sync of {m.syncEvery} steps
                  {m.outerStep !== null ? `, ${m.outerStep} so far` : ""}
                </span>
              )}
              {job.restarts > 0 && (
                <span className="text-[var(--hot)]">
                  carried on after losing a machine{job.restarts > 1 ? `, ${job.restarts} times` : ""}
                </span>
              )}
            </div>
          </div>
        </Card>
      )}

      <div className="grid gap-4 lg:grid-cols-[minmax(0,1.4fr)_minmax(0,1fr)]">
        {job.serve ? (
          <Card title="What it is">
            <p className="text-[13px] leading-relaxed text-[var(--ink-2)]">
              {job.model_name}, cut by layers across the machines on the right and kept
              loaded: {served(job.serve)}. Its answers go to whoever asked, and none are
              kept here.
            </p>
          </Card>
        ) : (
          <Card
            title="Loss"
            note="Training against held out. The two only mean something next to each other."
            className="flex flex-col" bodyClass="flex flex-1 flex-col p-4"
          >
            {Object.keys(job.progress.losses ?? {}).length === 0 ? (
              <Empty title="No curve yet" body="It appears once a stage reports its first loss." />
            ) : (
              <LossChart losses={job.progress.losses} evalLosses={job.progress.eval_losses} fill />
            )}
          </Card>
        )}

        <div className="grid gap-4">
          <Card
            title="Who is carrying it"
            note="Lit means here now. The rest contributed and went home."
          >
            <Presence job={job} fleet={fleet} />
            {standingAside(job, fleet).map((said) => (
              <p key={said} className="mt-3 text-[13px] leading-relaxed text-[var(--ink-2)]">
                {said}
              </p>
            ))}
          </Card>
          <Evaluation job={job} />

          <Card title={job.serve ? "The model" : "The run"}>
            <Row label="Model" value={job.model_name} />
            <Row label="Layers" value={job.layers} />
            {job.plan && (
              <Row
                label="Groups x stages"
                value={`${job.plan.groups} x ${job.plan.stages_per_group}`}
              />
            )}
            {job.dtype && <Row label="Precision" value={job.dtype} />}
            {job.optimizer && <Row label="Optimiser" value={job.optimizer} />}
            {!job.serve && (
              <Row
                label="Sync"
                value={m.syncEvery ? `every ${m.syncEvery} steps` : "off"}
              />
            )}
            <Row label="Interruptions" value={job.restarts} tone={job.restarts ? "hot" : "ink"} />
          </Card>
        </div>
      </div>

      {!job.serve && (
        <p className="mt-6 max-w-2xl text-[12px] leading-relaxed text-[var(--ink-muted)]">
          Every tick on the rule is a moment when the machines stopped, averaged what
          they had each learned, and carried on. That is what lets people join and leave
          without the run starting over, and it is why a run measures itself in steps
          rather than in hours on a clock.
        </p>
      )}
    </Page>
  );
}

/** The run is named in the query string (`/runs/view?job=...`), not the path:
 *  the coordinator serves these pages as static files (D36), and a static
 *  export cannot know a job id when it is built. `useSearchParams` needs the
 *  boundary for the same reason. */
export default function RunPage() {
  return (
    <Suspense>
      <Run />
    </Suspense>
  );
}
