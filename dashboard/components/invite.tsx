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

import { useRef, useState } from "react";

import { CopyButton } from "@/components/copy";
import { Card } from "@/components/ui";
import { useOwner } from "@/components/operator";
import { OWNER_ONLY, V1, authHeaders } from "@/lib/orchestrator";
import { aTier } from "@/lib/words";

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

/** The port a joining machine assumes when a code is given a bare address. */
const DEFAULT_PORT = 47615;

function Copyable({ label, text }: { label: string; text: string }) {
  const code = useRef<HTMLElement>(null);
  return (
    <div>
      <div className="overline">{label}</div>
      <div className="mt-1.5 flex items-start gap-2">
        {/* Wrapped, not scrolled: a command with its middle off the edge of a
            box is one somebody copies half of. */}
        <code
          ref={code}
          className="min-w-0 flex-1 whitespace-pre-wrap break-all rounded-[var(--radius-tile)]
                     border border-[var(--line)] bg-[var(--surface-2)] px-2.5 py-2
                     text-[11.5px] leading-relaxed text-[var(--ink-2)]"
        >
          {text}
        </code>
        <CopyButton text={text} target={code} />
      </div>
    </div>
  );
}

function hours(expiresAt: number): string {
  const h = Math.max(1, Math.round((expiresAt - Date.now() / 1000) / 3600));
  return h === 1 ? "an hour" : `${h} hours`;
}

export function InviteCard() {
  const owner = useOwner();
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
        body: JSON.stringify({ tier }),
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
      delay={40}
    >
      <div className="flex flex-wrap items-center gap-2">
        <button type="button" className="btn btn-primary" disabled={busy !== 0 || owner === false} onClick={() => void invite(2)}>
          {busy === 2 ? "Making one..." : "Invite a contributor"}
        </button>
        <button type="button" className="btn btn-ghost" disabled={busy !== 0 || owner === false} onClick={() => void invite(1)}>
          {busy === 1 ? "Making one..." : "Invite an anchor"}
        </button>
        <p className="min-w-0 flex-1 basis-64 text-[11.5px] leading-relaxed text-[var(--ink-muted)]">
          A contributor works when it is idle and may leave at any time. An anchor is a machine the
          pool counts on staying on: jobs are sized against anchors alone.
        </p>
      </div>

      {owner === false && !error && (
        <p className="mt-3 text-[12px] leading-relaxed text-[var(--ink-muted)]">{OWNER_ONLY}</p>
      )}
      {error && (
        <p role="alert" className="mt-3 text-[12px] leading-relaxed text-[var(--crit)]">
          {error}
        </p>
      )}

      {inv && (
        <div className="mt-4 flex flex-col gap-3.5 border-t border-[var(--line)] pt-4" aria-live="polite">
          <p className="text-[12.5px] leading-relaxed text-[var(--ink-2)]">
            Good for {hours(inv.expires_at)}, for any number of machines, each joining{" "}
            <span className="font-semibold text-[var(--ink)]">
              {inv.name || "this pool"}
            </span>{" "}
            as {aTier(inv.tier)}. Send the link, or read out the code.
          </p>
          <Copyable label="On the machine that is joining" text={`dscp join ${inv.link}`} />
          <Copyable label="Or, with the code" text={`dscp join ${inv.code} --at ${at}`} />
          {others.length > 0 && (
            <p className="-mt-2 break-words text-[11.5px] leading-relaxed text-[var(--ink-muted)]">
              From another network: {others.join(" or ")}
            </p>
          )}
          <div className="-mt-2 text-[11.5px] leading-relaxed text-[var(--ink-muted)]">
            <p>Pool words: <span className="font-semibold text-[var(--ink-2)]">{inv.words}</span></p>
            <p>A machine that found this pool by itself shows the same four words before it joins.</p>
          </div>
          <Copyable label="The link by itself, for a machine that still needs the program" text={inv.link} />
        </div>
      )}
    </Card>
  );
}
