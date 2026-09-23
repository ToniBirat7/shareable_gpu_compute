import { ExternalLink, Link2 } from "lucide-react";
import { useEffect, useState } from "react";

import { Card } from "@dash/components/ui";

import {
  autostart, getSettings, inApp, openUrl, requestPairing, saveSettings,
  type LocalStatus, type Settings as S,
} from "../api";
import { Frame } from "../parts";

export function Settings({ status, onChange }: { status: LocalStatus | null | undefined; onChange: () => void }) {
  const [form, setForm] = useState<S | null>(null);
  const [saved, setSaved] = useState<S | null>(null);
  const [atLogin, setAtLogin] = useState(false);
  const [note, setNote] = useState("");
  const [asked, setAsked] = useState(false);

  useEffect(() => {
    getSettings().then((s) => { setForm(s); setSaved(s); }).catch((e) => setNote(String(e)));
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
  const web = (form.web_url || "").replace(/\/$/, "");

  return (
    <Frame eyebrow="Settings" title="Settings" lede="Everything this app changes is written to the worker's home folder. Nothing is sent anywhere except the pool you name here.">
      <div className="grid grid-cols-5 gap-3">
        <Card className="col-span-3" title="Connection" delay={0}
              footer={note || "Changes to the coordinator, the name or the memory limit restart the worker."}>
          <form className="space-y-3.5" onSubmit={(e) => { e.preventDefault(); if (dirty) void save(); }}>
            <Field label="Coordinator" hint="The pool's orchestrator. Ask whoever runs the pool.">
              <input className="field w-full" value={form.orchestrator} spellCheck={false}
                     onChange={(e) => set("orchestrator", e.target.value)} placeholder="http://pool.example.edu:8000" />
            </Field>
            <Field label="Web dashboard" hint="Where 'Open on the web' goes.">
              <input className="field w-full" value={form.web_url} spellCheck={false}
                     onChange={(e) => set("web_url", e.target.value)} placeholder="http://pool.example.edu:3000" />
            </Field>
            <div className="grid grid-cols-2 gap-3">
              <Field label="Machine name" hint="Blank uses the hostname.">
                <input className="field w-full" value={form.node_name} spellCheck={false}
                       onChange={(e) => set("node_name", e.target.value)} />
              </Field>
              <Field label="GPU memory to lend" hint="In GB. Blank lends what is free.">
                <input className="field w-full" inputMode="decimal" value={form.vram_limit_gb ?? ""}
                       onChange={(e) => set("vram_limit_gb", e.target.value === "" ? null : Number(e.target.value))} />
              </Field>
            </div>
            <Field label="Enrolment secret" hint="Only if the pool asks for one.">
              <input className="field w-full" type="password" value={form.enrolment_secret}
                     onChange={(e) => set("enrolment_secret", e.target.value)} />
            </Field>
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

        <Card className="col-span-2" title="Follow this machine on the web" delay={80}
              note="Pair a browser once; it then shows this machine's hours and credits.">
          {pairing ? (
            <div>
              <div className="overline text-[9px]">pairing code</div>
              <div className="display mt-2 select-all text-[40px] tracking-[0.06em] text-[var(--signal)]">{pairing.code}</div>
              <p className="mt-1.5 text-[11.5px] text-[var(--ink-3)]">
                Works once, for {Math.max(0, Math.round((pairing.expires_at - Date.now() / 1000) / 60))} more minutes.
              </p>
              <button className="btn btn-primary mt-4 inline-flex items-center gap-2" disabled={!web}
                      onClick={() => openUrl(`${web}/join?code=${pairing.code}`)}>
                <ExternalLink size={14} strokeWidth={2.2} /> Open on the web
              </button>
            </div>
          ) : (
            <div>
              <p className="text-[12px] leading-relaxed text-[var(--ink-2)]">
                The code proves you hold this machine. It grants the browser nothing but a view.
              </p>
              <button className="btn btn-primary mt-4 inline-flex items-center gap-2"
                      disabled={!status?.fresh || asked}
                      onClick={async () => { setAsked(true); await requestPairing(); setTimeout(() => { setAsked(false); onChange(); }, 2500); }}>
                <Link2 size={14} strokeWidth={2.2} /> {asked ? "Asking the pool..." : "Get a pairing code"}
              </button>
              {!status?.fresh && <p className="mt-2 text-[11px] text-[var(--ink-muted)]">Needs the worker running.</p>}
            </div>
          )}
        </Card>
      </div>
    </Frame>
  );
}

function Field({ label, hint, children }: { label: string; hint?: string; children: React.ReactNode }) {
  return (
    <label className="block">
      <span className="overline block text-[9px]">{label}</span>
      <span className="mt-1.5 block">{children}</span>
      {hint && <span className="mt-1 block text-[10.5px] text-[var(--ink-muted)]">{hint}</span>}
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
              style={{ left: on ? 16 : 2, background: on ? "#04121b" : "var(--ink-3)" }} />
      </span>
      <span>
        <span className="block text-[12.5px] text-[var(--ink)]">{label}</span>
        <span className="block text-[10.5px] text-[var(--ink-muted)]">{hint}</span>
      </span>
    </button>
  );
}
