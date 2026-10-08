"use client";

import useSWR from "swr";
import { Page, Stat } from "@/components/ui";
import { FleetGrid, Refused } from "@/components/fleet";
import { InviteCard } from "@/components/invite";
import { V1, fetcher, poolable, type Fleet } from "@/lib/orchestrator";
import { every } from "@/lib/live";

export default function FleetPage() {
  const { data } = useSWR<Fleet>(`${V1}/workers`, fetcher, { refreshInterval: every(3000) });
  const w = data?.workers ?? [];
  const lab = w.filter((x) => x.tier === 1).length;
  const pooled = poolable(w);
  const unhealthy = w.filter((x) => !x.dispatchable).length;

  return (
    <Page
      eyebrow="fleet"
      title="Who is online, and what they have"
      lede={
        <>
          Free VRAM rather than total, because that is the figure the planner sizes against. A lab
          machine with someone logged in has less to offer than its spec sheet says, and the whole
          arrangement depends on that being reported honestly.
        </>
      }
    >
      <div className="mb-4 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <Stat label="Machines" value={data?.count ?? "-"} sub={`${lab} lab, ${w.length - lab} volunteer`} />
        <Stat label="Dispatchable" value={data?.dispatchable ?? "-"} tone={unhealthy ? "warn" : "good"}
              sub={unhealthy ? `${unhealthy} not taking work` : "all healthy"} delay={60} />
        <Stat label="Pooled free" value={pooled.toFixed(1)} unit="GB" delay={120}
              tone={pooled > 0 ? "signal" : "crit"}
              sub={unhealthy ? "dispatchable machines only" : "what a job may be planned onto"} />
        <Stat label="Unmeasured links" value={data?.unmeasured_links ?? "-"} delay={180}
              tone={data?.unmeasured_links ? "warn" : "good"}
              sub="an unmeasured link is unknown, not average" />
      </div>
      <Refused />
      <InviteCard />
      <FleetGrid />
    </Page>
  );
}
