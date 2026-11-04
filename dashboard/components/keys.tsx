"use client";

/** A key for each person who uses the served models (F12).
 *
 *  `dscp coordinator key add` was the only way to make one, so a pool's owner
 *  handed out the operator token instead, which opens everything. A key opens
 *  `/v1` and nothing else, and is shown once: the coordinator keeps only its
 *  digest. The owner's alone, like the routes behind it.
 */

import { useId, useState } from "react";
import useSWR from "swr";

import { Command } from "@/components/copy";
import { Card } from "@/components/ui";
import { OWNER_ONLY, V1, authHeaders, fetcher, openaiBase } from "@/lib/orchestrator";
import { every } from "@/lib/live";
import { at } from "@/lib/words";

type Use = { requests: number; prompt_tokens: number; completion_tokens: number };
type Key = {
  key_id: string;
  name: string;
  daily_tokens: number;
  created_at: number;
  revoked_at: number | null;
  today: Use;
  total: Use;
};
type Made = { key_id: string; name: string; key: string; daily_tokens: number };

const tokens = (u: Use) => u.prompt_tokens + u.completion_tokens;
const n = (x: number) => x.toLocaleString("en");

/** What a person pastes to use their key, with it in place. */
function snippet(key: string, model: string): string {
  return [
    "from openai import OpenAI",
    `client = OpenAI(base_url="${openaiBase()}", api_key="${key}")`,
    `answer = client.chat.completions.create(model="${model || "<a served model>"}",`,
    '    messages=[{"role": "user", "content": "Hello"}])',
    "print(answer.choices[0].message.content)",
  ].join("\n");
}

export function KeysCard({ model }: { model: string }) {
  const f = useId();
  const { data, mutate } = useSWR<{ keys: Key[] }>(`${V1}/keys`, fetcher, { refreshInterval: every(30000) });
  const [name, setName] = useState("");
  const [daily, setDaily] = useState(0);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [made, setMade] = useState<Made | null>(null);

  const call = async (what: string, run: () => Promise<Response>, then: (r: Response) => Promise<void>) => {
    setBusy(what);
    setError("");
    try {
      const r = await run();
      if (r.status === 401) throw new Error(OWNER_ONLY);
      if (!r.ok) {
        const detail = ((await r.json().catch(() => null)) as { detail?: unknown } | null)?.detail;
        throw new Error(typeof detail === "string" ? detail : `The coordinator answered ${r.status}.`);
      }
      await then(r);
      await mutate();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy("");
    }
  };

  const make = () => call(
    "make",
    () => fetch(`${V1}/keys`, {
      method: "POST",
      headers: { "content-type": "application/json", ...authHeaders() },
      body: JSON.stringify({ name: name.trim(), daily_tokens: daily }),
    }),
    async (r) => {
      setMade((await r.json()) as Made);
      setName("");
    },
  );
  const takeBack = (id: string) => call(
    id,
    () => fetch(`${V1}/keys/${encodeURIComponent(id)}`, { method: "DELETE", headers: authHeaders() }),
    async () => {
      if (made?.key_id === id) setMade(null);
    },
  );

  const keys = [...(data?.keys ?? [])].reverse();
  return (
    <Card title="Keys" note="One for each person: a key opens /v1 and nothing else, and is shown once.">
      <form
        className="flex flex-wrap items-end gap-2"
        onSubmit={(e) => {
          e.preventDefault();
          if (name.trim()) void make();
        }}
      >
        <div className="min-w-0 flex-1 basis-48 space-y-1">
          <label htmlFor={`${f}-name`} className="overline">Who it is for</label>
          <input
            id={`${f}-name`} className="field" value={name} maxLength={80} required
            autoComplete="off" spellCheck={false} placeholder="a name you will recognise"
            onChange={(e) => setName(e.target.value)}
          />
        </div>
        <div className="w-36 space-y-1">
          <label htmlFor={`${f}-daily`} className="overline">Tokens a day</label>
          <input
            id={`${f}-daily`} className="field num" type="number" min={0} step={1000} value={daily}
            aria-describedby={`${f}-daily-means`}
            onChange={(e) => setDaily(Math.max(0, Math.floor(Number(e.target.value) || 0)))}
          />
        </div>
        <button type="submit" className="btn btn-primary" disabled={busy !== "" || !name.trim()}>
          {busy === "make" ? "Making it…" : "Make a key"}
        </button>
      </form>
      <p id={`${f}-daily-means`} className="mt-1.5 text-[12px] leading-relaxed text-[var(--ink-muted)]">
        Prompt and answer tokens in a UTC day; 0 is no limit.
      </p>
      {error && <p role="alert" className="mt-3 text-[13px] leading-relaxed text-[var(--crit)]">{error}</p>}

      <div aria-live="polite">
        {made && (
          <div className="mt-4 space-y-3 border-t border-[var(--line)] pt-4">
            <p className="text-[13px] leading-relaxed text-[var(--ink-2)]">
              The key for <span className="text-[var(--ink)]">{made.name}</span>. Copy it now: the coordinator
              keeps only its digest, so it cannot be shown again.
            </p>
            <Command text={made.key} />
            <div>
              <div className="overline">Use it from code</div>
              <Command text={snippet(made.key, model)} className="mt-1.5" />
            </div>
          </div>
        )}
      </div>

      {keys.length > 0 && (
        <ul className="mt-4 border-t border-[var(--line)] pt-1">
          {keys.map((k) => (
            <li key={k.key_id} className="grid grid-cols-[1fr_auto] items-center gap-x-3 border-b border-[var(--line)] py-2 last:border-0">
              <div className="min-w-0">
                <div className="flex flex-wrap items-baseline gap-x-2.5">
                  <span className="text-[13px] text-[var(--ink)] [overflow-wrap:anywhere]">{k.name}</span>
                  {k.revoked_at ? <span className="text-[12px] text-[var(--ink-muted)]">Taken back</span> : null}
                </div>
                <p className="mt-0.5 text-[12px] leading-relaxed text-[var(--ink-3)]">
                  <span className="num">
                    {n(tokens(k.today))}
                    {k.daily_tokens ? ` of ${n(k.daily_tokens)}` : ""}
                  </span>{" "}
                  tokens today{k.daily_tokens ? "" : ", no daily limit"} ·{" "}
                  <span className="num">{n(k.total.requests)}</span> {k.total.requests === 1 ? "request" : "requests"} in all ·
                  made <span className="whitespace-nowrap">{at(k.created_at)}</span>
                </p>
              </div>
              {!k.revoked_at && (
                <button
                  type="button" className="btn btn-ghost" disabled={busy !== ""}
                  aria-label={`Take back the key for ${k.name}`}
                  onClick={() => void takeBack(k.key_id)}
                >
                  {busy === k.key_id ? "Taking back…" : "Take back"}
                </button>
              )}
            </li>
          ))}
        </ul>
      )}
    </Card>
  );
}
