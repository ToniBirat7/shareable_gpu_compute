"use client";

import useSWR from "swr";
import { Page, Stat } from "@/components/ui";
import { FleetGrid, Refused } from "@/components/fleet";
import { InviteCard } from "@/components/invite";
import { V1, fetcher, poolable, type Fleet } from "@/lib/orchestrator";
import { every } from "@/lib/live";
import { tierCount } from "@/lib/words";

export default function FleetPage() {
  const { data, error } = useSWR<Fleet>(`${V1}/workers`, fetcher, { refreshInterval: every(3000) });
  const w = data?.workers ?? [];
  const lab = w.filter((x) => x.tier === 1).length;
  const pooled = poolable(w);
  const unhealthy = w.filter((x) => !x.dispatchable).length;
  // Until the pool answers there is no count to judge: an empty list drew
  // "all healthy" in green and 0.0 GB in red (U12).
  const unknown = error ? "the coordinator is not answering" : "reading the pool";

  return (
    <Page
      eyebrow="fleet"
      title="Who is online, and what they have"
      notes={
        <>
          Free VRAM rather than total, because that is the figure the planner sizes against. An
          anchor with someone logged in at it has less to offer than its spec sheet says, and the
          whole arrangement depends on that being reported honestly.
        </>
      }
    >
      <div className="mb-4 grid grid-cols-2 gap-3 lg:grid-cols-4">
        <Stat label="Machines" value={data?.count ?? "-"}
              sub={data ? tierCount(lab, w.length - lab) : unknown} />
        {/* Nobody attached is the pool between sessions, not a fault (U31). */}
        <Stat label="Dispatchable" value={data?.dispatchable ?? "-"}
              tone={!data ? "ink" : w.length === 0 ? "muted" : unhealthy ? "warn" : "good"}
              sub={!data ? unknown : w.length === 0 ? "nobody is attached right now"
                : unhealthy ? `${unhealthy} not taking work` : "all healthy"} delay={60} />
        <Stat label="Pooled free" value={data ? pooled.toFixed(1) : "-"} unit={data ? "GB" : undefined} delay={120}
              tone={!data ? "ink" : w.length === 0 ? "muted" : pooled > 0 ? "signal" : "crit"}
              sub={!data ? unknown : unhealthy ? "dispatchable machines only" : "what a job may be planned onto"} />
        <Stat label="Unmeasured links" value={data?.unmeasured_links ?? "-"} delay={180}
              tone={!data ? "ink" : data.unmeasured_links ? "warn" : "good"}
              sub="an unmeasured link is unknown, not average" />
      </div>
      {/* The machines first: who is here is what the page is for, and an
          invitation is made a few times a term (F24). */}
      <div className="mb-4">
        <FleetGrid />
      </div>
      <Refused />
      <InviteCard />
    </Page>
  );
}
