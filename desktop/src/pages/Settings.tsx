import { ExternalLink, Link2 } from "lucide-react";
import { useEffect, useLayoutEffect, useRef, useState } from "react";

import { Card } from "@dash/components/ui";
import { joinLink } from "@dash/lib/link";
import { aTier } from "@dash/lib/words";

import {
  agentLog, autostart, discoverPool, getPool, getSettings, inApp, joinPool, leavePool, openUrl, requestPairing,
  restartAgent, saveSettings, type Discovered, type JoinedPool, type LocalStatus, type Settings as S,
} from "../api";
import { Frame } from "../parts";

export function Settings({ status, onChange, offered = "", onOfferUsed }: {
  status: LocalStatus | null | undefined; onChange: () => void; offered?: string; onOfferUsed?: () => void;
}) {
  const [form, setForm] = useState<S | null>(null);
  const [saved, setSaved] = useState<S | null>(null);
  const [atLogin, setAtLogin] = useState(false);
  const [note, setNote] = useState("");
  const [asked, setAsked] = useState(false);
  const [pairFailed, setPairFailed] = useState("");
  const [pool, setPool] = useState<JoinedPool | null>(null);

  useEffect(() => {
    getSettings().then((s) => { setForm(s); setSaved(s); }).catch((e) => setNote(String(e)));
    getPool().then(setPool).catch(() => {});
    autostart().then(setAtLogin).catch(() => {});
  }, []);

  if (!form) return <Frame eyebrow="Settings" title="Settings">{note}</Frame>;

  const dirty = JSON.stringify(form) !== JSON.stringify(saved);
  const set = <K extends keyof S>(k: K, v: S[K]) => setForm({ ...form, [k]: v });
  const save = async () => {
    try {
      await saveSettings(form);
      setSaved(form);
      setNote(form.manage_agent ? "Saved. The worker restarts with the new settings." : "Saved.");
      onChange();
    } catch (e) {
      setNote(String(e));
    }
  };

  const pairing = status?.pairing && status.pairing.expires_at > Date.now() / 1000 ? status.pairing : null;
  // A pool joined by link serves its own page, on the address that answered.
  const web = (pool?.bases[0] ?? form.web_url ?? "").replace(/\/$/, "");

  return (
    <Frame eyebrow="Settings" title="Settings" lede="Everything this app changes is written to the worker's home folder. Nothing is sent anywhere except the pool you name here.">
      <div className="grid grid-cols-5 gap-3">
        <Pool pool={pool} offered={offered} onChange={(p) => { setPool(p); onChange(); if (p) onOfferUsed?.(); }} />

        <Card className="col-span-3" title={pool ? "This machine" : "Connection, set by hand"}
              note={pool ? undefined : "Only for a pool that gave you an address instead of a link."}
              footer={note || (pool
                ? "A change to the memory limit restarts the worker."
                : "Changes to the coordinator, the name or the memory limit restart the worker.")}>
          <form className="space-y-3.5" onSubmit={(e) => { e.preventDefault(); if (dirty) void save(); }}>
            {/* A pool joined by link told this machine where it is and what it
                is called; the fields that said so by hand would only disagree. */}
            {!pool && (
              <>
                <Field label="Coordinator" hint="The pool's orchestrator. Ask whoever runs the pool.">
                  <input className="field w-full" value={form.orchestrator} spellCheck={false}
                         onChange={(e) => set("orchestrator", e.target.value)} placeholder="http://pool.example.edu:47615" />
                </Field>
                <Field label="Web dashboard" hint="Where 'Open on the web' goes.">
                  <input className="field w-full" value={form.web_url} spellCheck={false}
                         onChange={(e) => set("web_url", e.target.value)} placeholder="http://pool.example.edu:47615" />
                </Field>
              </>
            )}
            <div className="grid grid-cols-2 gap-3">
              {!pool && (
                <Field label="Machine name" hint="Blank uses the hostname.">
                  <input className="field w-full" value={form.node_name} spellCheck={false}
                         onChange={(e) => set("node_name", e.target.value)} />
                </Field>
              )}
              <Field label="GPU memory to lend" hint="In GB. Blank lends what is free.">
                <input className="field w-full" inputMode="decimal" value={form.vram_limit_gb ?? ""}
                       onChange={(e) => set("vram_limit_gb", e.target.value === "" ? null : Number(e.target.value))} />
              </Field>
            </div>
            {!pool && (
              <Field label="Enrolment secret" hint="Only if the pool asks for one.">
                <input className="field w-full" type="password" value={form.enrolment_secret}
                       onChange={(e) => set("enrolment_secret", e.target.value)} />
              </Field>
            )}
            <div className="flex flex-col gap-2 pt-1">
              <Toggle on={form.manage_agent} set={(v) => set("manage_agent", v)}
                      label="Run the worker from this app" hint="Off if the worker is installed as a system service." />
              <Toggle on={atLogin} disabled={!inApp}
                      set={(v) => autostart(v).then(setAtLogin).catch((e) => setNote(String(e)))}
                      label="Start when I log in" hint="Opens to the tray, without a window." />
            </div>
            <div className="flex justify-end gap-2 pt-1">
              <button type="button" className="btn btn-ghost" disabled={!dirty} onClick={() => setForm(saved)}>Discard</button>
              <button type="submit" className="btn btn-primary" disabled={!dirty}>Save</button>
            </div>
          </form>
        </Card>

        <Worker status={status} />

        <Card className="col-span-2" title="Follow this machine on the web"
              note="Pair a browser once; it then shows this machine's hours and credits.">
          {pairing ? (
            <div>
              <div className="overline">Pairing code</div>
              <div className="display mt-2 select-all text-[40px] tracking-[0.06em] text-[var(--signal)]">{pairing.code}</div>
              <p className="mt-1.5 text-[12px] text-[var(--ink-3)]">
                Works once, for {Math.max(0, Math.round((pairing.expires_at - Date.now() / 1000) / 60))} more minutes.
              </p>
              <button className="btn btn-primary mt-4 inline-flex items-center gap-2" disabled={!web}
                      onClick={() => openUrl(`${web}/join?code=${pairing.code}`)}>
                <ExternalLink size={14} strokeWidth={2.2} /> Open on the web
              </button>
            </div>
          ) : (
            <div>
              <p className="text-[13px] leading-relaxed text-[var(--ink-2)]">
                The code proves you hold this machine. It grants the browser nothing but a view.
              </p>
              <button className="btn btn-primary mt-4 inline-flex items-center gap-2"
                      disabled={!status?.fresh || asked}
                      onClick={async () => {
                        setAsked(true);
                        setPairFailed("");
                        try {
                          await requestPairing();
                        } catch (e) {
                          // Not "Asking the pool…" for good (U16).
                          setAsked(false);
                          setPairFailed(`Could not ask: ${e instanceof Error ? e.message : String(e)}`);
                          return;
                        }
                        setTimeout(() => { setAsked(false); onChange(); }, 2500);
                      }}>
                <Link2 size={14} strokeWidth={2.2} /> {asked ? "Asking the pool…" : "Get a pairing code"}
              </button>
              {!status?.fresh && <p className="mt-2 text-[11px] text-[var(--ink-muted)]">Needs the worker running.</p>}
              {pairFailed && <p role="alert" className="mt-2 text-[12px] text-[var(--crit)] [overflow-wrap:anywhere]">{pairFailed}</p>}
            </div>
          )}
        </Card>
      </div>
    </Frame>
  );
}

/** The pool this machine is in, or the one field that puts it in one (D36).
 *
 *  A link carries everything: where the coordinator is, which pool it must
 *  prove to be, and an invitation. A code alone is taken to the pool this
 *  network leads to, once the person has seen its four words and said they
 *  are the ones beside their code (S4); the address field, which appears
 *  only for a code, is for a pool the network does not lead to.
 */
function Pool({ pool, offered, onChange }: {
  pool: JoinedPool | null; offered: string; onChange: (p: JoinedPool | null) => void;
}) {
  const [link, setLink] = useState("");
  // A `dscp://` link clicked elsewhere lands here to be read, never joined by itself.
  useEffect(() => { if (offered) { setLink(offered); setError(""); } }, [offered]);
  const from = link === offered && offered ? offeredAt(offered) : "";
  const [at, setAt] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [leaving, setLeaving] = useState(false);

  // The pool the network led to, shown for the person's yes; never joined by itself.
  const [found, setFound] = useState<Extract<Discovered, { found: true }> | null>(null);

  const typed = link.trim();
  const isCode = typed !== "" && !typed.includes("dscp1,");
  const looking = isCode && at.trim() === "";
  const ready = typed !== "";

  const join = async (pool = "") => {
    setBusy(true);
    setError("");
    try {
      onChange(await joinPool(typed, isCode ? at.trim() : "", pool));
      setLink("");
      setAt("");
      setFound(null);
    } catch (e) {
      setError(String(e instanceof Error ? e.message : e));
    } finally {
      setBusy(false);
    }
  };

  const look = async () => {
    setBusy(true);
    setError("");
    setFound(null);
    try {
      const said = await discoverPool();
      if (said.found) setFound(said);
      else setError(`No pool was found on this network. ${said.why}`);
    } catch (e) {
      setError(String(e instanceof Error ? e.message : e));
    } finally {
      setBusy(false);
    }
  };

  if (pool) {
    return (
      <Card className="col-span-5" title="Your pool">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="min-w-0">
            <div className="display truncate text-[26px] text-[var(--ink)]">{pool.name || "A pool with no name"}</div>
            <p className="mt-1 text-[13px] leading-relaxed text-[var(--ink-2)]">
              This machine is <span className="font-semibold text-[var(--ink)]">{pool.node_id}</span>,{" "}
              {aTier(pool.tier)}
              {pool.tier === 1
                ? ": the pool counts on it staying on."
                : ": it works when idle and stops when you need it."}{" "}
              <span className="text-[var(--ink-muted)]">Coordinator {pool.bases[0]?.replace(/^https?:\/\//, "")}.</span>
            </p>
          </div>
          {leaving ? (
            <div className="flex shrink-0 items-center gap-2">
              <span className="max-w-[240px] text-[11px] leading-snug text-[var(--ink-3)]">
                Coming back needs a new invitation. Hours and credits already earned stay.
              </span>
              <button type="button" className="btn btn-ghost" onClick={() => setLeaving(false)}>Stay</button>
              <button type="button" className="btn btn-ghost"
                      onClick={async () => {
                        setLeaving(false);
                        try {
                          await leavePool();
                        } catch (e) {
                          // Still in it: said, and not drawn as left (U16).
                          setError(`Could not leave: ${e instanceof Error ? e.message : String(e)}`);
                          return;
                        }
                        onChange(null);
                      }}>
                Leave
              </button>
            </div>
          ) : (
            <button type="button" className="btn btn-ghost shrink-0" onClick={() => setLeaving(true)}>Leave this pool</button>
          )}
        </div>
        {offered && (
          <p className="mt-2 text-[12px] leading-relaxed text-[var(--ink-3)]">
            You opened an invitation to a pool. A machine is in one pool at a time: leave this one first to use it.
          </p>
        )}
        {error && <p role="alert" className="mt-2 text-[12px] text-[var(--crit)]">{error}</p>}
      </Card>
    );
  }

  return (
    <Card className="col-span-5" title="Join a pool"
          note="Paste the link you were sent, or type the code. Nothing else needs setting.">
      <form className="flex flex-wrap items-end gap-3"
            onSubmit={(e) => { e.preventDefault(); if (ready && !busy) void (looking ? look() : join()); }}>
        <label className="block min-w-[280px] flex-1">
          <span className="overline block">Join link or code</span>
          <input className="field mt-1.5 w-full" value={link} spellCheck={false} autoComplete="off"
                 aria-invalid={!!error} aria-describedby={error ? "join-error" : undefined}
                 onChange={(e) => { setLink(e.target.value); setError(""); setFound(null); }}
                 placeholder="http://.../join#dscp1,...   or   GPU-7X2K-M4QP" />
        </label>
        {isCode && (
          <label className="block w-[220px]">
            <span className="overline block">Address, if not found</span>
            <input className="field mt-1.5 w-full" value={at} spellCheck={false} autoComplete="off"
                   onChange={(e) => { setAt(e.target.value); setError(""); setFound(null); }}
                   placeholder="192.168.10.5" />
          </label>
        )}
        <button type="submit" className="btn btn-primary" disabled={!ready || busy || (looking && !!found)}>
          {busy ? (looking && !found ? "Looking…" : "Joining…") : looking ? "Find the pool" : "Join"}
        </button>
      </form>
      {found && looking && (
        <div className="mt-3 rounded-[var(--radius-tile)] border border-[var(--line)] bg-[var(--surface-2)] p-3"
             role="group" aria-labelledby="found-pool">
          <p id="found-pool" className="text-[13px] leading-relaxed text-[var(--ink-2)]">
            {found.source.charAt(0).toUpperCase() + found.source.slice(1)} found the pool{" "}
            <span className="font-semibold text-[var(--ink)]">{found.name || "with no name"}</span>. Its four words:
          </p>
          <p className="display mt-1.5 text-[20px] text-[var(--ink)]">{found.words}</p>
          <p className="mt-1.5 text-[12px] leading-relaxed text-[var(--ink-3)]">
            Are they the words shown beside your code? Join only if they are the same.
          </p>
          <div className="mt-2.5 flex flex-wrap gap-2">
            <button type="button" className="btn btn-primary" disabled={busy} onClick={() => void join(found.pool_id)}>
              {busy ? "Joining…" : "Yes, join it"}
            </button>
            <button type="button" className="btn btn-ghost" disabled={busy}
                    onClick={() => { setFound(null); setError("Not joined. Ask for the link instead, or type the coordinator's address."); }}>
              No, they differ
            </button>
          </div>
        </div>
      )}
      {from && (
        <p className="mt-2.5 text-[12px] leading-relaxed text-[var(--ink-3)]">
          Opened from a link, for the coordinator at <span className="font-semibold text-[var(--ink)]">{from}</span>.
          Join if you expected an invitation from it.
        </p>
      )}
      {error && (
        <p id="join-error" role="alert" className="mt-2.5 whitespace-pre-line text-[12px] leading-relaxed text-[var(--crit)]">
          {error}
        </p>
      )}
    </Card>
  );
}

/** The first address a join link names, to say where it leads before joining. */
/** Who runs the worker, and what to do when it misbehaves (F21): restart it,
 *  or read what it said, without a terminal. Quitting this app stops the
 *  worker only when this app runs it, and the card says which it is. */
function Worker({ status }: { status: LocalStatus | null | undefined }) {
  const [log, setLog] = useState<string | null>(null);
  const [said, setSaid] = useState("");
  const [restarting, setRestarting] = useState(false);
  const showing = log !== null;
  // Kept at its end, where the newest lines are, unless the reader has
  // scrolled up to read something older.
  const box = useRef<HTMLPreElement>(null);
  const atEnd = useRef(true);
  useLayoutEffect(() => {
    const el = box.current;
    if (el && atEnd.current) el.scrollTop = el.scrollHeight;
  }, [log]);
  useEffect(() => {
    if (!showing) return;
    const read = () => { agentLog().then(setLog).catch((e) => setSaid(String(e))); };
    read();
    const every = window.setInterval(read, 3000);
    return () => window.clearInterval(every);
  }, [showing]);

  const managed = !!status?.managed;
  const who = managed
    ? "This app runs the worker. Quitting DSCP stops it, and sharing with it."
    : status?.fresh
      ? "The worker runs outside this app, as a service: quitting DSCP leaves it sharing."
      : "The worker is not running.";
  return (
    <Card className="col-span-5" title="The worker" note={who}>
      <div className="flex flex-wrap items-center gap-2">
        {managed && (
          <button type="button" className="btn btn-ghost" disabled={restarting} onClick={() => {
            setRestarting(true);
            setSaid("");
            restartAgent()
              .then(() => setSaid("Restarted."))
              .catch((e) => setSaid(String(e)))
              .finally(() => setRestarting(false));
          }}>
            {restarting ? "Restarting…" : "Restart the worker"}
          </button>
        )}
        <button type="button" className="btn btn-ghost" aria-expanded={showing}
                onClick={() => { setLog(showing ? null : ""); }}>
          {showing ? "Hide its log" : "Show its log"}
        </button>
        <p role="status" className="text-[12px] text-[var(--ink-3)]">{said}</p>
      </div>
      {showing && (
        <pre ref={box} tabIndex={0} aria-label="The worker's log"
             onScroll={(e) => {
               const el = e.currentTarget;
               atEnd.current = el.scrollHeight - el.scrollTop - el.clientHeight < 24;
             }}
             className="num mt-3 max-h-64 select-text overflow-auto whitespace-pre-wrap break-all rounded-[var(--radius-tile)]
                        border border-[var(--line)] bg-[var(--surface-2)] p-2.5 text-[11px] leading-relaxed text-[var(--ink-2)]">
          {log || "Nothing yet: the worker writes here from when it starts."}
        </pre>
      )}
    </Card>
  );
}

// The first address the worker will dial, read as it reads the link (U49).
function offeredAt(link: string): string {
  return joinLink(link)?.addrs[0] ?? "";
}

function Field({ label, hint, children }: { label: string; hint?: string; children: React.ReactNode }) {
  return (
    <label className="block">
      <span className="overline block">{label}</span>
      <span className="mt-1.5 block">{children}</span>
      {hint && <span className="mt-1 block text-[11px] text-[var(--ink-muted)]">{hint}</span>}
    </label>
  );
}

function Toggle({
  on, set, label, hint, disabled,
}: { on: boolean; set: (v: boolean) => void; label: string; hint: string; disabled?: boolean }) {
  return (
    <button type="button" role="switch" aria-checked={on} disabled={disabled} onClick={() => set(!on)}
            className="focusable flex items-center gap-3 rounded-[4px] text-left disabled:opacity-45">
      <span className="relative h-[18px] w-[32px] shrink-0 rounded-full transition-colors"
            style={{ background: on ? "var(--signal)" : "var(--surface-3)", boxShadow: "inset 0 0 0 1px var(--line)" }}>
        <span className="absolute top-[2px] h-[14px] w-[14px] rounded-full bg-[var(--ink)] transition-[left] duration-200"
              style={{ left: on ? 16 : 2, background: on ? "var(--on-signal)" : "var(--ink-3)" }} />
      </span>
      <span>
        <span className="block text-[13px] text-[var(--ink)]">{label}</span>
        <span className="block text-[11px] text-[var(--ink-muted)]">{hint}</span>
      </span>
    </button>
  );
}
