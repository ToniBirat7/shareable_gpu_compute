"use client";

/** Let a machine join: a link, a code, and nothing to type on the other side.
 *
 *  The pool's owner used to hand out the enrolment secret and the coordinator's
 *  address, and the joining machine then declared its own tier. An invitation
 *  replaces all three (D36): it expires, it carries every address this
 *  coordinator answers on, and the tier is chosen here, by the owner.
 *
 *  Two buttons and not a form, because the only decision is which kind of
 *  machine it is, and the plain statement of what an anchor means belongs
 *  beside the button that makes one.
 */

import { useId, useState } from "react";
import useSWR, { mutate } from "swr";

import { Copyable } from "@/components/copy";
import { Card } from "@/components/ui";
import { useOwner } from "@/components/operator";
import { OWNER_ONLY, V1, authHeaders, fetcher } from "@/lib/orchestrator";
import { every } from "@/lib/live";
import { aTier, at as when } from "@/lib/words";

interface Invitation {
  link: string;
  code: string;
  words: string;
  tier: number;
  expires_at: number;
  name: string;
  addresses: string[];
  port: number;
}

/** An invitation handed out, as `GET /invites` lists it: never its token nor
 *  its whole code, so the list lets nobody in. */
interface Given {
  id: string;
  tier: number;
  code_hint: string;
  created_at: number;
  expires_at: number;
  uses: number;
  revoked_at: number;
  state: "open" | "expired" | "revoked";
}

/** The port a joining machine assumes when a code is given a bare address. */
const DEFAULT_PORT = 47615;

/** How long an invitation lasts. A code read out to a room is wanted for the
 *  hour; one mailed to a lab for the week. A day is the coordinator's own
 *  default, and the longest it takes is a week. */
const LIFETIMES = [
  { s: 3600, label: "an hour" },
  { s: 24 * 3600, label: "a day" },
  { s: 7 * 24 * 3600, label: "a week" },
];
const A_DAY = 24 * 3600;

function left(expiresAt: number): string {
  const h = Math.max(1, Math.round((expiresAt - Date.now() / 1000) / 3600));
  if (h === 1) return "an hour";
  return h < 48 ? `${h} hours` : `${Math.round(h / 24)} days`;
}

/** The invitations handed out, and taking one back (F6). They lived only in
 *  the coordinator's store: a code put on a projector stayed good for the day
 *  whatever happened in the room. The owner's alone, so nothing is asked for
 *  anyone else. */
function Handed() {
  const { data, mutate } = useSWR<{ invites: Given[] }>(`${V1}/invites`, fetcher, {
    refreshInterval: every(30000),
  });
  const [taking, setTaking] = useState("");
  const [error, setError] = useState("");
  const all = data?.invites ?? [];
  if (all.length === 0) return null;
  // Open ones first: they are the ones that still let someone in.
  const shown = [...all.filter((i) => i.state === "open"), ...all.filter((i) => i.state !== "open")].slice(0, 10);

  const takeBack = async (id: string) => {
    setTaking(id);
    setError("");
    try {
      const r = await fetch(`${V1}/invites/${id}`, { method: "DELETE", headers: authHeaders() });
      if (r.status === 401) throw new Error(OWNER_ONLY);
      if (!r.ok) throw new Error(`The coordinator answered ${r.status}.`);
      await mutate();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setTaking("");
    }
  };

  return (
    <div className="mt-4 border-t border-[var(--line)] pt-4">
      <div className="overline">Handed out</div>
      <p className="mt-1 text-[12px] leading-relaxed text-[var(--ink-muted)]">
        Taking one back stops new machines joining by it. A machine already in stays in.
      </p>
      <ul className="mt-2">
        {shown.map((i) => (
          <li key={i.id} className="grid grid-cols-[1fr_auto] items-center gap-x-3 border-b border-[var(--line)] py-2 last:border-0">
            <div className="min-w-0">
              <div className="flex flex-wrap items-baseline gap-x-2.5">
                <span translate="no" className="num text-[13px] text-[var(--ink)]">{i.code_hint}-…</span>
                <span className={`text-[12px] ${i.state === "open" ? "text-[var(--ink-2)]" : "text-[var(--ink-muted)]"}`}>
                  {i.state === "open" ? `${left(i.expires_at)} left` : i.state === "expired" ? "Expired" : "Taken back"}
                </span>
              </div>
              <p className="mt-0.5 text-[12px] leading-relaxed text-[var(--ink-3)]">
                For {aTier(i.tier)}, made <span className="whitespace-nowrap">{when(i.created_at)}</span> ·{" "}
                {i.uses === 0 ? "nobody has joined by it" : i.uses === 1 ? "1 machine joined by it" : `${i.uses} machines joined by it`}
              </p>
            </div>
            {i.state === "open" && (
              <button type="button" className="btn btn-ghost" disabled={taking !== ""}
                      aria-label={`Take back the invitation ${i.code_hint}`}
                      onClick={() => void takeBack(i.id)}>
                {taking === i.id ? "Taking back…" : "Take back"}
              </button>
            )}
          </li>
        ))}
      </ul>
      {all.length > shown.length && (
        <p className="mt-2 text-[12px] text-[var(--ink-muted)]">and {all.length - shown.length} older</p>
      )}
      {error && <p role="alert" className="mt-2 text-[13px] leading-relaxed text-[var(--crit)]">{error}</p>}
    </div>
  );
}

export function InviteCard() {
  const owner = useOwner();
  const f = useId();
  const [ttl, setTtl] = useState(A_DAY);
  const [busy, setBusy] = useState(0);
  const [error, setError] = useState("");
  const [inv, setInv] = useState<Invitation | null>(null);

  const invite = async (tier: number) => {
    setBusy(tier);
    setError("");
    try {
      const r = await fetch(`${V1}/invites`, {
        method: "POST",
        headers: { "content-type": "application/json", ...authHeaders() },
        body: JSON.stringify({ tier, ttl_s: ttl }),
      });
      if (r.status === 401) {
        setError(OWNER_ONLY);
        return;
      }
      if (!r.ok) {
        const detail = ((await r.json().catch(() => null)) as { detail?: string } | null)?.detail;
        setError(detail ?? `The coordinator answered ${r.status}.`);
        return;
      }
      setInv((await r.json()) as Invitation);
      void mutate(`${V1}/invites`);
    } catch {
      setError("The coordinator did not answer. Is it running?");
    } finally {
      setBusy(0);
    }
  };

  const where = (a: string) =>
    inv === null || inv.port === DEFAULT_PORT ? a : `${a.includes(":") ? `[${a}]` : a}:${inv.port}`;
  const at = inv ? where(inv.addresses[0]) : "";
  // The first is the address this page was opened on, or the first network
  // card's; a joiner on another network needs one of the rest.
  const others = inv ? inv.addresses.slice(1).map((a) => `--at ${where(a)}`) : [];

  return (
    <Card
      title="Add a machine"
      note="An invitation, not a password: it expires, and the machine that uses it keeps nothing secret."
      className="mb-4"
    >
      <div className="flex flex-wrap items-center gap-2">
        <button type="button" className="btn btn-primary" disabled={busy !== 0 || owner === false} onClick={() => void invite(2)}>
          {busy === 2 ? "Making one…" : "Invite a contributor"}
        </button>
        <button type="button" className="btn btn-ghost" disabled={busy !== 0 || owner === false} onClick={() => void invite(1)}>
          {busy === 1 ? "Making one…" : "Invite an anchor"}
        </button>
        <span className="inline-flex items-center gap-2">
          <label htmlFor={`${f}-ttl`} className="text-[12px] text-[var(--ink-3)]">Good for</label>
          {/* `!`: the field's own width is 100%, and unlayered, it outranks a utility. */}
          <select id={`${f}-ttl`} className="field !w-auto" value={ttl} disabled={owner === false}
                  onChange={(e) => setTtl(Number(e.target.value))}>
            {LIFETIMES.map((l) => (
              <option key={l.s} value={l.s}>{l.label}</option>
            ))}
          </select>
        </span>
        <p className="min-w-0 flex-1 basis-64 text-[12px] leading-relaxed text-[var(--ink-muted)]">
          A contributor works when it is idle and may leave at any time. An anchor is a machine the
          pool counts on staying on: jobs are sized against anchors alone.
        </p>
      </div>

      {owner === false && !error && (
        <p className="mt-3 text-[13px] leading-relaxed text-[var(--ink-muted)]">{OWNER_ONLY}</p>
      )}
      {error && (
        <p role="alert" className="mt-3 text-[13px] leading-relaxed text-[var(--crit)]">
          {error}
        </p>
      )}

      {inv && (
        <div className="mt-4 flex flex-col gap-3.5 border-t border-[var(--line)] pt-4" aria-live="polite">
          <p className="text-[13px] leading-relaxed text-[var(--ink-2)]">
            Good for {left(inv.expires_at)}, for any number of machines, each joining{" "}
            <span className="font-semibold text-[var(--ink)]">
              {inv.name || "this pool"}
            </span>{" "}
            as {aTier(inv.tier)}. Send the link, or read out the code.
          </p>
          <Copyable label="On the machine that is joining" text={`dscp join ${inv.link}`} />
          <Copyable label="Or, with the code" text={`dscp join ${inv.code} --at ${at}`} />
          {others.length > 0 && (
            <p className="-mt-2 break-words text-[12px] leading-relaxed text-[var(--ink-muted)]">
              From another network: {others.join(" or ")}
            </p>
          )}
          <div className="-mt-2 text-[12px] leading-relaxed text-[var(--ink-muted)]">
            <p>Pool words: <span className="font-semibold text-[var(--ink-2)]">{inv.words}</span></p>
            <p>A machine that found this pool by itself shows the same four words before it joins.</p>
          </div>
          <Copyable label="The link by itself, for a machine that still needs the program" text={inv.link} />
        </div>
      )}

      {owner === true && <Handed />}
    </Card>
  );
}
