"use client";

/** The participant's home: is my machine working, and what has it done.
 *
 *  Reached by pairing at `/join`, which writes a `device_id` into
 *  `localStorage`. That is the whole of the session: the pairing grants no
 *  authority, and everything read here is a fact `GET /devices` publishes
 *  anyway - so there is nothing worth a cookie or a credential.
 */

import Link from "next/link";
import { useEffect, useState } from "react";
import useSWR from "swr";

import { DeviceCard, Headline, Timeline, deviceState } from "@/components/devices";
import { Card, Chip, Empty, Page, Stale } from "@/components/ui";
import type { Device, DeviceSessions } from "@/lib/orchestrator";
import { duration, fetcher, forgetDevice, isGone, pairedDevice, V1 } from "@/lib/orchestrator";
import { every } from "@/lib/live";

export default function Me() {
  // Read after mount, never during render: `localStorage` does not exist on the
  // server, and a page that reads it while rendering is a page that hydrates
  // into a different shape than it was sent as.
  const [id, setId] = useState<string | null | undefined>(undefined);
  useEffect(() => setId(pairedDevice()), []);

  const { data: device, error } = useSWR<Device>(
    id ? `${V1}/devices/${id}` : null, fetcher, { refreshInterval: every(10_000) },
  );
  const { data: history } = useSWR<DeviceSessions>(
    id ? `${V1}/devices/${id}/sessions` : null, fetcher, { refreshInterval: every(30_000) },
  );
  const now = Date.now() / 1000;

  // Never a blank page (U18): still asking the browser, then the pool.
  if (id === undefined) {
    return (
      <Page eyebrow="Your machine" title="Reading">
        <Card><Empty title="One moment" body="Fetching your machine." /></Card>
      </Page>
    );
  }

  if (!id) {
    return (
      <Page eyebrow="Your machine" title="No machine connected here">
        <Card>
          <Empty
            title="This browser is not paired with a machine"
            body="Run the worker on the machine you want to lend, and it prints a code you type in once."
            action={<Link className="btn btn-primary" href="/join">Connect a machine</Link>}
          />
        </Card>
      </Page>
    );
  }

  // Only a 404 is a verdict. Anything else, a relay blip or a restart, kept
  // nothing and offered to forget the pairing (U9).
  if (error && isGone(error)) {
    return (
      <Page eyebrow="Your machine" title="That machine is not on record">
        <Card>
          <Empty
            title="The coordinator does not know this device"
            body="Its database may have been rebuilt, or this browser was paired with a different pool."
            action={
              <button className="btn" onClick={() => { forgetDevice(); setId(null); }}>
                Forget it and start again
              </button>
            }
          />
        </Card>
      </Page>
    );
  }

  if (error && !device) {
    return (
      <Page eyebrow="Your machine" title="Not answering">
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
      <Page eyebrow="Your machine" title="Reading">
        <Card><Empty title="One moment" body="Fetching your machine." /></Card>
      </Page>
    );
  }

  const st = deviceState(device, now);
  const totals = device.totals;

  return (
    <Page
      eyebrow="Your machine"
      title={device.display_name}
      lede={st.says}
      actions={<Chip tone={st.tone}>{st.label}</Chip>}
    >
      <Stale error={error} />
      <div className="grid gap-5 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.4fr)]">
        <Card title="What it has done">
          <Headline
            value={(totals?.credits ?? 0).toFixed(3)}
            unit="credits"
            note={
              totals && totals.verified_credits < totals.credits
                ? `${totals.verified_credits.toFixed(3)} of that matched the steps of the machines it ran beside.`
                : "Every credit here matched the steps of the machines it ran beside."
            }
          />
          <dl className="mt-5 grid grid-cols-2 gap-x-4 gap-y-3 border-t border-[var(--line)] pt-4">
            <div>
              <dt className="overline">Time attached</dt>
              <dd className="mt-1 text-[15px] tabular-nums text-[var(--ink)]">
                {duration(totals?.attached_seconds ?? 0)}
              </dd>
            </div>
            <div>
              <dt className="overline">Sessions</dt>
              <dd className="mt-1 text-[15px] tabular-nums text-[var(--ink)]">
                {totals?.sessions ?? 0}
              </dd>
            </div>
            <div>
              <dt className="overline">Runs joined</dt>
              <dd className="mt-1 text-[15px] tabular-nums text-[var(--ink)]">{totals?.jobs ?? 0}</dd>
            </div>
            <div>
              <dt className="overline">First seen</dt>
              <dd className="mt-1 text-[15px] text-[var(--ink)]">
                {new Date(device.first_seen * 1000).toLocaleDateString()}
              </dd>
            </div>
          </dl>
        </Card>

        <Card
          title="When it was working"
          note="Each bar is one day, midnight to midnight."
        >
          {history && history.sessions.length > 0 ? (
            <Timeline sessions={history.sessions} now={now} />
          ) : (
            <Empty
              title="Nothing recorded yet"
              body="A session opens the moment the worker attaches, and this fills in from there."
            />
          )}
        </Card>
      </div>

      <div className="mt-5">
        <Card
          title="This machine"
          footer={
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span>
                Stopping the worker disconnects it. Anything it had finished still counts.
              </span>
              <button
                className="btn btn-ghost"
                onClick={() => { forgetDevice(); setId(null); }}
              >
                Unpair this browser
              </button>
            </div>
          }
        >
          <Link href={`/me/device?id=${device.device_id}`} className="block">
            <DeviceCard device={device} now={now} />
          </Link>
        </Card>
      </div>
    </Page>
  );
}
