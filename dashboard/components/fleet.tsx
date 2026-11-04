"use client";

import { useMemo, useState } from "react";
import useSWR, { mutate } from "swr";
import { Card, Chip, Empty, Gauge } from "@/components/ui";
import { useOwner } from "@/components/operator";
import { ProblemList } from "@/components/problems";
import {
  OWNER_ONLY, OWNER_SHORT, V1, ago, authHeaders, fetcher, gb, healthTone, nodeColors, shortGpu, throughput,
  type DeviceList, type Fleet, type Job, type Worker,
} from "@/lib/orchestrator";
import { every } from "@/lib/live";
import { aTier, idleWhy, tierWord, workerWhy, workerWord } from "@/lib/words";

/** `nodeColors` for the fleet the rail keeps asking for on every page, so every
 *  view of a page colours a machine alike from one query. */
export function useNodeColor(): (nodeId: string) => string {
  const { data } = useSWR<Fleet>(`${V1}/workers`, fetcher);
  const ids = (data?.workers ?? []).map((w) => w.node_id).join("\n");
  return useMemo(() => nodeColors(ids ? ids.split("\n") : []), [ids]);
}

/** Make a machine an anchor, or stop it being one (D16, D36).
 *
 *  The pool's decision and never the machine's: a job is sized against anchors
 *  alone, so the sentence that says what that means sits between the button
 *  and the change. The machine registers again when its token is revoked, so
 *  the card shows the new tier at its next heartbeat, and says so meanwhile.
 */
function TierControl({ deviceId, tier }: { deviceId: string; tier: number }) {
  const owner = useOwner();
  const [asking, setAsking] = useState(false);
  const [busy, setBusy] = useState(false);
  const [note, setNote] = useState("");
  // From the pool's record, not from the last registration: the record is what
  // this changes, and the registration catches up a heartbeat later.
  const to = tier === 1 ? 2 : 1;

  const change = async () => {
    setBusy(true);
    try {
      const r = await fetch(`${V1}/devices/${deviceId}/tier`, {
        method: "POST",
        headers: { "content-type": "application/json", ...authHeaders() },
        body: JSON.stringify({ tier: to }),
      });
      if (r.ok) void mutate(`${V1}/devices`);
      setNote(
        r.ok
          ? `Done. It shows as ${aTier(to)} at its next heartbeat.`
          : r.status === 401 ? OWNER_ONLY : `The coordinator answered ${r.status}.`,
      );
    } catch {
      setNote("The coordinator did not answer.");
    } finally {
      setBusy(false);
      setAsking(false);
    }
  };

  return (
    <div className="mt-2.5 border-t border-[var(--line)] pt-2.5 text-[11px] leading-relaxed">
      {asking ? (
        <div>
          <p className="text-[var(--ink-2)]">
            {to === 1
              ? "An anchor is a machine the pool counts on staying on. Jobs are sized against anchors alone, so make one only of a machine that does."
              : "As a contributor it works when idle and may leave. Jobs stop being sized against it."}
          </p>
          <div className="mt-2 flex gap-2">
            <button type="button" className="btn btn-primary" disabled={busy} onClick={() => void change()}>
              {busy ? "Changing…" : to === 1 ? "Make it an anchor" : "Make it a contributor"}
            </button>
            <button type="button" className="btn btn-ghost" disabled={busy} onClick={() => setAsking(false)}>
              Cancel
            </button>
          </div>
        </div>
      ) : (
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span role="status" className="min-w-0 text-[var(--ink-muted)]">{note}</span>
          <button type="button" className="btn btn-ghost" disabled={owner === false}
                  title={owner === false ? OWNER_SHORT : undefined}
                  onClick={() => { setNote(""); setAsking(true); }}>
            {to === 1 ? "Make anchor" : "Make contributor"}
          </button>
        </div>
      )}
    </div>
  );
}

/** One machine. Free VRAM before anything else, because that is the figure the
 *  planner sizes against and the one D18's guard depends on being honest. */
export function WorkerCard({ w, device }: { w: Worker; device?: { device_id: string; tier: number } }) {
  const nodeColor = useNodeColor();
  return (
    <div className="rounded-[5px] border border-[var(--line)] bg-[var(--surface-2)] p-3">
      {/* Wraps the state under the name rather than cutting both: "yielded ·
          paused by owner" left "lab-ws..." and "RTX 306..." at 375 px. */}
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="flex min-w-0 flex-1 basis-40 items-center gap-2">
          <span
            className="mt-[3px] h-2.5 w-2.5 shrink-0 rounded-[2px]"
            style={{ background: nodeColor(w.node_id) }}
          />
          <div className="min-w-0">
            <p className="truncate text-[13px] font-medium text-[var(--ink)]">{w.node_id}</p>
            <p className="truncate text-[11px] text-[var(--ink-muted)]">
              {shortGpu(w.gpu_name) || "no GPU reported"}
              {w.compute_capability ? ` · ${w.compute_capability}` : ""}
            </p>
            {workerWhy(w) && <p className="text-[11px] leading-snug text-[var(--warn)]">{workerWhy(w)}</p>}
            {/* Why a healthy machine sits idle, which a card of green chips
                never said: no job, too little memory, or a run that takes it
                at its next sync (F20). */}
            {idleWhy(w.idle_reason) && <p className="text-[11px] leading-snug text-[var(--ink-3)]">{idleWhy(w.idle_reason)}</p>}
          </div>
        </div>
        {/* A machine that stepped aside and one that died are both "not
            healthy", and an operator cannot act on the same word for both.
            The reason is what makes the difference legible: a room of
            unplugged laptops is a scheduling fact, a rack reading "thermal"
            is somebody's afternoon. */}
        <Chip tone={healthTone(w.health)}>
          {workerWord(w)}
        </Chip>
      </div>

      <div className="mt-3 space-y-1.5">
        <div className="flex items-baseline justify-between text-[12px]">
          <span className="text-[var(--ink-3)]">free</span>
          <span className="num text-[var(--ink)]">
            {gb(w.vram_free_gb)} <span className="text-[var(--ink-muted)]">of {gb(w.vram_total_gb)}</span>
          </span>
        </div>
        <Gauge free={w.vram_free_gb} total={w.vram_total_gb} />
      </div>

      <div className="mt-3 grid grid-cols-2 gap-x-3 gap-y-1 text-[11px]">
        <span className="text-[var(--ink-muted)]">
          {/* Declared, not detected. Whether a machine is departmental
              infrastructure or somebody's laptop is an administrative fact. */}
          tier {w.tier} {tierWord(w.tier)}
        </span>
        <span className="num text-right text-[var(--ink-3)]">
          {w.host ? `${w.host}:${w.port}` : "no dial address"}
        </span>
        {/* Suspicion is continuous (D13), and the band it falls in is what
            drives dispatch, drain and promotion. Called phi it meant nothing to
            a reader (U25); the title says what moves it. */}
        <span
          className="num text-[var(--ink-muted)]"
          title="How overdue this machine's heartbeat is, against its own rhythm. Past one mark it is given no new work; past a higher one its group is drained (D13)."
        >
          suspicion {w.phi.toFixed(2)}
        </span>
        <span className="num text-right text-[var(--ink-muted)]">
          {ago(w.seconds_since_heartbeat)}
        </span>
        {/* The one link every outer step crosses, and the one no probe
            measures: timed from the machine's own sync uploads. */}
        <span className="text-[var(--ink-muted)]">to the coordinator</span>
        <span className="num text-right text-[var(--ink-3)]">
          {w.uplink_mb_s != null ? throughput(w.uplink_mb_s) : "not measured yet"}
        </span>
        {/* One version per pool: a machine on another fails as FrameTooLarge
            mid-run, so which one each runs is worth a glance (U30). */}
        <span className="text-[var(--ink-muted)]">version</span>
        <span className="num text-right text-[var(--ink-3)]">{w.version || "not said"}</span>
        <span className="text-[var(--ink-muted)]">disk</span>
        <span className="num text-right text-[var(--ink-3)]">
          {w.storage?.free_bytes != null ? `${gb(w.storage.free_bytes / 1e9)} free` : "not measured yet"}
        </span>
      </div>
      {/* What the machine says is wrong with it, from the one catalogue. Only
          its own /me page showed these, so a laptop that could fetch nothing
          looked as healthy as the rest here (U30). */}
      <ProblemList problems={w.problems} className="mt-3" />
      {device && w.tier === 2 && w.anchor_suggestion && (
        <p className="mt-2 text-[11px] leading-relaxed text-[var(--ink-2)]" role="status">
          Suggested anchor: this machine has no battery, a wired link and at least three days uptime.
          The pool owner can review it with Make anchor below.
        </p>
      )}
      {device && <TierControl deviceId={device.device_id} tier={device.tier} />}
    </div>
  );
}

/** Machines that asked to join and were turned away. They never registered, so
 *  they are on no other list, and only the pool's owner is sent them. */
export function Refused() {
  const { data } = useSWR<Fleet>(`${V1}/workers`, fetcher, { refreshInterval: every(3000) });
  const refused = data?.refused ?? [];
  if (refused.length === 0) return null;
  return (
    <Card
      title="Turned away"
      note={`${refused.length} in the last hour`}
      bodyClass="flex flex-col gap-3 p-4"
      className="mb-4"
    >
      {refused.map((r) => (
        <div key={`${r.name} ${r.address}`}>
          <ProblemList problems={[r]} />
          {r.tries > 1 && (
            <p className="mt-1 pl-3 text-[12px] text-[var(--ink-muted)]">
              It has asked {r.tries} times.
            </p>
          )}
        </div>
      ))}
    </Card>
  );
}

export function FleetGrid({ compactView = false }: { compactView?: boolean }) {
  const { data, error } = useSWR<Fleet>(`${V1}/workers`, fetcher, { refreshInterval: every(3000) });
  // Whether this pool has ever run anything: an empty one that has is between
  // sessions, not new.
  const { data: jobs } = useSWR<{ count: number; jobs: Job[] }>(`${V1}/jobs`, fetcher, { refreshInterval: every(5000) });
  // Runs, not served models: a model that sleeps has no place to resume from.
  const resting = (jobs?.jobs ?? []).filter((j) => j.state === "hibernating" && !j.serve).length;
  // Which device each machine is, for the owner's tier control. Only on the
  // full page: the desk's compact grid is for looking, not for deciding.
  const { data: devices } = useSWR<DeviceList>(compactView ? null : `${V1}/devices`, fetcher, { refreshInterval: every(15000) });
  const deviceOf = new Map((devices?.devices ?? []).map((d) => [d.node_id, d]));

  return (
    <Card
      title="Worker fleet"
      // A failed refresh over a relay is common and brief, and SWR keeps the
      // last answer: said in the note, not with a block reading "cannot reach"
      // above the very cards it reached a moment ago.
      note={data ? (error ? "not answering; its last answer" : `${data.dispatchable} of ${data.count} dispatchable`) : undefined}
      // Links between machines, which the probes measure. Not the link to the
      // coordinator each card shows, which only a sync upload times: "all links
      // measured" above cards reading "not measured yet" was both (U42). And
      // none at all with fewer than two machines, where there is no link.
      right={
        !data || data.workers.length < 2 ? null : data.unmeasured_links > 0 ? (
          <Chip tone="warn">{data.unmeasured_links} links between machines unmeasured</Chip>
        ) : (
          <Chip tone="good">links between machines measured</Chip>
        )
      }
      bodyClass="p-4"
      footer={
        data && data.unmeasured_links > 0
          ? "Spike 1 measured a 2.7x difference between the two directions of one link between two laptops of the same model in the same building. Hardware does not predict link quality, so an unmeasured link is unknown rather than average, and the boundary cost of a plan using one is unknown rather than zero."
          : undefined
      }
    >
      {error && !data && <Empty title="Cannot reach the coordinator" body={`Nothing is answering at ${V1}.`} hint="dscp coordinator" />}
      {!error && !data && <p className="text-[13px] text-[var(--ink-muted)]">Loading…</p>}
      {data?.workers.length === 0 && jobs?.count === 0 && (
        <Empty
          title="No workers have joined"
          body="The pool's owner makes an invitation on the Fleet page, or with `dscp coordinator invite`. The machine that is joining runs one command with it, and appears here."
          hint="dscp join <link>"
        />
      )}
      {/* A pool that has run things and is empty now is between sessions:
          every evening, when the machines go home. Told as an invitation to
          a first machine, it read as a pool that had lost them (U31). */}
      {data?.workers.length === 0 && jobs && jobs.count > 0 && (
        <Empty
          title="Nobody is attached right now"
          body={
            (resting > 0
              ? `${resting} run${resting === 1 ? " is" : "s are"} resting, and wake${resting === 1 ? "s" : ""} where ${resting === 1 ? "it" : "they"} stopped when machines attach again. `
              : "")
            + "Machines attach when their owners start them, and leave when they go home."
          }
        />
      )}
      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-3">
        {data?.workers.map((w) => (
          <WorkerCard key={w.node_id} w={w} device={deviceOf.get(w.node_id)} />
        ))}
      </div>
    </Card>
  );
}
