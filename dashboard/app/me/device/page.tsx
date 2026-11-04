"use client";

/** One machine, in full: every session and every run it was part of.
 *
 *  Open, and keyed only by `device_id`. Everything here is what `GET /devices`
 *  already publishes - hardware, attendance, credit - and none of it is the
 *  fingerprint, which the orchestrator does not put in any reply because it is a
 *  stable cross-context identifier for somebody's personal machine.
 */

import Link from "next/link";
import { Suspense } from "react";
import { useSearchParams } from "next/navigation";
import useSWR from "swr";

import { Timeline, deviceState } from "@/components/devices";
import { ProblemList } from "@/components/problems";
import { StorageCard } from "@/components/storage";
import { tierWord } from "@/lib/words";
import { Card, Chip, Empty, Page, Row, Stale } from "@/components/ui";
import type { Device, DeviceSessions, Fleet } from "@/lib/orchestrator";
import { duration, fetcher, isGone, shortGpu, V1 } from "@/lib/orchestrator";
import { every } from "@/lib/live";

function DeviceDetail() {
  const id = useSearchParams().get("id");
  const { data: device, error } = useSWR<Device>(
    id ? `${V1}/devices/${id}` : null, fetcher, { refreshInterval: every(10_000) },
  );
  const { data: history } = useSWR<DeviceSessions>(
    id ? `${V1}/devices/${id}/sessions` : null, fetcher, { refreshInterval: every(30_000) },
  );
  // Its folders, from the fleet's view of the node: what the machine itself
  // measured and sent with a heartbeat. Absent while it is not attached.
  const { data: fleet } = useSWR<Fleet>(`${V1}/workers`, fetcher, { refreshInterval: every(30_000) });
  const now = Date.now() / 1000;

  // An address with no id asked for nothing and stayed blank for good (U18).
  if (!id) {
    return (
      <Page eyebrow="Machine" title="No machine named">
        <Card>
          <Empty
            title="This address names no machine"
            body="A machine's page opens from Fleet, or from your own machine's page."
            action={<Link className="btn" href="/fleet">Go to Fleet</Link>}
          />
        </Card>
      </Page>
    );
  }

  if (error && isGone(error)) {
    return (
      <Page eyebrow="Machine" title="Not on record">
        <Card>
          <Empty
            title="No device with that id"
            body="It may belong to a coordinator whose database has been rebuilt."
            action={<Link className="btn" href="/me">Back to your machine</Link>}
          />
        </Card>
      </Page>
    );
  }
  if (error && !device) {
    return (
      <Page eyebrow="Machine" title="Not answering">
        <Card>
          <Empty
            title="The coordinator is not answering"
            body="It may be off, or you may be off the campus network. This page asks again by itself."
          />
        </Card>
      </Page>
    );
  }
  if (!device) {
    return (
      <Page eyebrow="Machine" title="Reading">
        <Card><Empty title="One moment" body="Fetching this machine." /></Card>
      </Page>
    );
  }

  const st = deviceState(device, now);
  // Undefined when the machine is not attached: there is no card then, rather
  // than one saying nothing was measured about a machine nobody can ask.
  const worker = fleet?.workers.find((w) => w.node_id === device.node_id);
  const storage = worker?.storage;
  const sessions = history?.sessions ?? [];

  return (
    <Page
      eyebrow={<Link href="/me" className="hover:text-[var(--signal)]">Your machine</Link>}
      title={device.display_name}
      lede={st.says}
      actions={<Chip tone={st.tone}>{st.label}</Chip>}
    >
      <Stale error={error} />
      <ProblemList problems={worker?.problems} className="mb-5" />
      <div className="grid gap-5 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.4fr)]">
        <Card title="Hardware">
          <div className="flex flex-col gap-2.5">
            <Row label="GPU" value={shortGpu(device.gpu_name) || "unknown"} />
            <Row
              label="Memory"
              value={device.vram_total_mb > 0 ? `${(device.vram_total_mb / 1000).toFixed(1)} GB` : "unknown"}
            />
            <Row label="Tier" value={`${device.tier} - ${tierWord(device.tier)}`} />
            <Row label="Label" value={device.node_id || "-"} />
            <Row
              label="Device"
              value={<span className="font-mono text-[11px]">{device.device_id}</span>}
            />
          </div>
        </Card>

        <Card title="When it was working" note="Each bar is one day, midnight to midnight.">
          {sessions.length > 0 ? (
            <Timeline sessions={sessions} now={now} days={14} />
          ) : (
            <Empty title="Nothing recorded yet" body="A session opens when the worker attaches." />
          )}
        </Card>
      </div>

      {storage !== undefined && (
        <div className="mt-5">
          <StorageCard storage={storage} />
        </div>
      )}

      <div className="mt-5">
        <Card
          title="Sessions"
          note="Newest first. A run that spans two afternoons is two sessions."
          bodyClass="p-0"
        >
          {sessions.length === 0 ? (
            <div className="p-4">
              <Empty title="No sessions" body="Nothing has attached yet." />
            </div>
          ) : (
            <ul className="divide-y divide-[var(--line)]">
              {sessions.map((s) => (
                <li key={s.session_id} className="flex flex-wrap items-center gap-x-4 gap-y-1.5 px-4 py-3">
                  <span className="w-[9rem] shrink-0 text-[13px] text-[var(--ink)]">
                    {new Date(s.started_at * 1000).toLocaleString([], {
                      month: "short", day: "numeric", hour: "2-digit", minute: "2-digit",
                    })}
                  </span>
                  <span className="w-[4.5rem] shrink-0 text-[13px] tabular-nums text-[var(--ink-2)]">
                    {duration(s.seconds)}
                  </span>
                  <span className="shrink-0">
                    {s.ended_at === null
                      ? <Chip tone="good">Attached</Chip>
                      : <Chip tone="neutral">{s.end_reason || "ended"}</Chip>}
                  </span>
                  <span className="min-w-0 flex-1 text-[12px] text-[var(--ink-3)]">
                    {s.jobs.length === 0
                      ? "no run joined"
                      : s.jobs.map((j) => (
                          <Link
                            key={j.job_id + j.group_id}
                            href={`/runs/view?job=${j.job_id}`}
                            className="mr-2 font-mono hover:text-[var(--signal)]"
                          >
                            {j.job_id.slice(0, 8)}
                          </Link>
                        ))}
                  </span>
                </li>
              ))}
            </ul>
          )}
        </Card>
      </div>
    </Page>
  );
}

/** Named in the query string for the same reason a run is: see `runs/view`. */
export default function DeviceDetailPage() {
  return (
    <Suspense>
      <DeviceDetail />
    </Suspense>
  );
}
