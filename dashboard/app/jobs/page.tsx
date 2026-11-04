"use client";

import { Page } from "@/components/ui";
import { JobDetail, JobQueue, JobSubmit, useSelectedJob } from "@/components/jobs";

export default function JobsPage() {
  const [job, selected, select] = useSelectedJob(true);

  return (
    <Page
      eyebrow="jobs"
      title="Submit, plan, watch"
      notes={
        <>
          A job is planned from the model&apos;s config.json and nothing else, so no weights are
          fetched to decide whether it can run at all. Admission is against the anchors alone;
          contributors are acceleration, never the thing a job depends on.
        </>
      }
    >
      {/* One column on a phone reads queue, job, then the form: somebody who
          opens Jobs there is checking on a job far more often than submitting
          one, and the form came first, a screen and a half of it (F25). The
          left column dissolves into the grid until there is room for it. */}
      <div className="grid items-start gap-4 lg:grid-cols-3">
        <div className="contents lg:block lg:space-y-4">
          <div className="order-3 lg:order-none">
            <JobSubmit onSubmitted={select} />
          </div>
          <div className="order-1 lg:order-none">
            <JobQueue selected={selected} onSelect={select} />
          </div>
        </div>
        <div className="order-2 lg:order-none lg:col-span-2">
          <JobDetail job={job} />
        </div>
      </div>
    </Page>
  );
}
