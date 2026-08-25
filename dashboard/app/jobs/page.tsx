"use client";

import { Page } from "@/components/ui";
import { JobDetail, JobQueue, JobSubmit, useSelectedJob } from "@/components/jobs";

export default function JobsPage() {
  const [job, selected, select] = useSelectedJob();

  return (
    <Page
      eyebrow="jobs"
      title="Submit, plan, watch"
      lede={
        <>
          A job is planned from the model&apos;s config.json and nothing else, so no weights are
          fetched to decide whether it can run at all. Admission is against the lab machines alone;
          volunteers are acceleration, never the thing a job depends on.
        </>
      }
    >
      <div className="grid items-start gap-4 lg:grid-cols-3">
        <div className="space-y-4">
          <JobSubmit onSubmitted={select} />
          <JobQueue selected={selected} onSelect={select} />
        </div>
        <div className="lg:col-span-2">
          <JobDetail job={job} />
        </div>
      </div>
    </Page>
  );
}
