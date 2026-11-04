"use client";

import useSWR from "swr";
import { Page, Card, Empty, Stale } from "@/components/ui";
import { RunBoard, ASSUMED_HOURS_PER_DAY, measuredHoursPerDay } from "@/components/runs";
import {
  V1, fetcher, poolable, type Attendance, type Fleet, type Job,
} from "@/lib/orchestrator";
import { every } from "@/lib/live";
import { counted } from "@/lib/words";

/** The public board.
 *
 *  No identity, nothing to sign into, nothing that can be changed from here.
 *  It is the page that goes on a projector in a lab and the page somebody is
 *  sent before they decide whether to plug their laptop in, and both of those
 *  jobs are done by showing the work honestly rather than by selling it.
 */
export default function Runs() {
  // The list endpoint wraps its rows: `{ count, jobs }`, not a bare array.
  const { data, error } = useSWR<{ count: number; jobs: Job[] }>(`${V1}/jobs`, fetcher, {
    refreshInterval: every(4000),
  });
  const jobs = data?.jobs;
  const { data: fleet } = useSWR<Fleet>(`${V1}/workers`, fetcher, { refreshInterval: every(5000) });
  // Attendance changes on the scale of a timetable, not a tick.
  const { data: attendance } = useSWR<Attendance>(`${V1}/sessions?limit=1`, fetcher, {
    refreshInterval: every(120000),
  });
  const perDay = measuredHoursPerDay(attendance);
  const watchedDays = Math.floor((attendance?.observed_h ?? 0) / 24);

  const live = (jobs ?? []).filter((j) => j.state === "running").length;
  const resting = (jobs ?? []).filter((j) => j.state === "hibernating").length;
  const pooled = poolable(fleet?.workers ?? []);

  return (
    <Page
      eyebrow="Public board"
      title="What the department is training"
      lede={
        <>
          Models too big for any one machine here, trained on the machines that happen
          to be switched on. Anyone can add a laptop and anyone can take one away, so a
          run measures its progress in steps rather than in hours, and picks up where it
          left off.
        </>
      }
    >
      {/* Two to a row on a phone, the pool's memory across both: one to a row
          put the first run under three screens' worth of single figures. */}
      <div className="mb-5 grid grid-cols-2 gap-3 sm:grid-cols-3">
        <Card bodyClass="p-4" rack>
          <div className="overline">Training now</div>
          <div className="num mt-1.5 text-[30px] font-semibold leading-none text-[var(--signal)]">
            {/* Unknown until the board is read: a 0 there said nothing was
                training while nothing had been asked yet (U12). */}
            {jobs ? live : "-"}
          </div>
        </Card>
        <Card bodyClass="p-4" rack>
          <div className="overline">Resting</div>
          <div className="num mt-1.5 text-[30px] font-semibold leading-none text-[var(--ink-2)]">
            {jobs ? resting : "-"}
          </div>
          {jobs && (
            <div className="mt-1 text-[11px] text-[var(--ink-muted)]">
              waiting for somebody to attach
            </div>
          )}
        </Card>
        <Card bodyClass="p-4" rack className="col-span-2 sm:col-span-1">
          <div className="overline">Pooled memory</div>
          <div className="num mt-1.5 text-[30px] font-semibold leading-none text-[var(--ink)]">
            {fleet ? pooled.toFixed(1) : "-"}
            {fleet && <span className="ml-1 text-[13px] font-medium text-[var(--ink-muted)]">GB</span>}
          </div>
          <div className="mt-1 text-[11px] text-[var(--ink-muted)]">
            {fleet ? `across ${counted(fleet.dispatchable, "machine")}` : "-"}
          </div>
        </Card>
      </div>

      {error && !jobs ? (
        <Card>
          <Empty
            title="The coordinator is not answering"
            body="The board reads from one machine in the department. If it is off, or you are not on the campus network, there is nothing to show."
          />
        </Card>
      ) : !jobs ? (
        <Card>
          <Empty title="Reading the board" body="One moment." />
        </Card>
      ) : jobs.length === 0 ? (
        <Card>
          <Empty
            title="Nothing is running"
            body="No run has been submitted to this pool yet. When one is, it appears here and stays here until it finishes, however many days that takes."
          />
        </Card>
      ) : (
        <>
          <Stale error={error} />
          <RunBoard jobs={jobs} fleet={fleet} hoursPerDay={perDay} />
        </>
      )}

      <p className="mt-6 max-w-2xl text-[12px] leading-relaxed text-[var(--ink-muted)]">
        Time left is shown as hours of pool time, and as days at{" "}
        {perDay ? (
          <>
            the <strong className="font-medium text-[var(--ink-2)]">measured</strong>{" "}
            {perDay.toFixed(1)} hours a machine is attached per day, over the last{" "}
            {watchedDays >= 7 ? "week" : `${watchedDays} day${watchedDays === 1 ? "" : "s"}`}{" "}
            across {counted(attendance?.attended?.machines ?? 0, "machine")}
          </>
        ) : (
          <>
            an assumed {ASSUMED_HOURS_PER_DAY} hours of attendance a day, until the pool has a
            day of it to measure
          </>
        )}
        . Which of the two it is matters: a run attended for two hours a day takes more
        than twice as long as one attended for five, and a number presented as measured
        when it was assumed is worse than no number.
      </p>
    </Page>
  );
}
