"use client";

/** Talk to a model the pool is serving.
 *
 *  The same endpoint anybody's own tool uses (`/v1/chat/completions`), from the
 *  page the coordinator already serves, so the first thing somebody does with a
 *  key is see it work. The model list is what is being served right now, and an
 *  adapter the pool trained appears in it as `base:adapter`.
 *
 *  Nothing is kept. The conversation lives in this tab, the coordinator stores
 *  none of it, and reloading the page is how it is forgotten.
 *
 *  **Stop hangs up**, and that is all it does: the stage hears that nobody is
 *  reading on its next report and ends the answer there, so a pipeline is not
 *  left working for a closed tab.
 */

import { useCallback, useEffect, useRef, useState } from "react";
import useSWR from "swr";

import { KeysCard } from "@/components/keys";
import { useOwner } from "@/components/operator";
import { Card, Empty, Page } from "@/components/ui";
import { BASE, MODELS, operatorToken } from "@/lib/orchestrator";
import { every } from "@/lib/live";

type Turn = { role: "user" | "assistant"; content: string; note?: string; failed?: boolean };

/** What is sent as the conversation so far: every turn but a question whose
 *  answer failed or never came, and that answer (I19). Sent back, a
 *  `context_length_exceeded` made every later message fail the same way until
 *  New chat threw the whole conversation away. They stay on the page. */
function history(turns: Turn[]): Turn[] {
  const kept: Turn[] = [];
  for (const t of turns) {
    if (t.role === "assistant" && (t.failed || !t.content)) {
      if (kept.at(-1)?.role === "user") kept.pop();
      continue;
    }
    kept.push(t);
  }
  return kept;
}
type Models = { data: { id: string; status?: string }[] };

/** Said beside a model that cannot answer yet (I17): a request to it waits,
 *  and the person choosing is owed knowing that before they ask. */
const NOT_YET: Record<string, string> = {
  loading: "loading",
  asleep: "asleep until its machines return",
  waiting: "waiting for machines",
};

// A person's own key, kept in this browser only. The owner's token works too,
// so a pool's owner sees this page working without making themselves a key.
const KEY = "dscp.key";

function storedKey(): string {
  try {
    return window.localStorage.getItem(KEY) ?? "";
  } catch {
    return "";
  }
}

function bearer(key: string): Record<string, string> {
  const token = key || operatorToken();
  return token ? { authorization: `Bearer ${token}` } : {};
}

/** What to say for each way a request is refused. The server's own sentence is
 *  kept where it has one; these are for the cases a person can act on. */
function refusal(status: number, message: string, hasKey = false): string {
  if (status === 401) {
    return hasKey
      ? "This key is not known here, or was taken back. Ask whoever runs the pool for a new one."
      : "This pool asks for a key. Paste yours above; whoever runs the pool makes one with: dscp coordinator key add <name>";
  }
  if (status === 429) return message || "Too many requests are waiting. Try again in a moment.";
  if (status === 404) return message || "That model is not being served any more.";
  return message || `The coordinator answered ${status}.`;
}

export default function Chat() {
  const owner = useOwner();
  const [key, setKey] = useState("");
  const [model, setModel] = useState("");
  const [turns, setTurns] = useState<Turn[]>([]);
  const [draft, setDraft] = useState("");
  const [busy, setBusy] = useState(false);
  const abort = useRef<AbortController | null>(null);
  const end = useRef<HTMLDivElement | null>(null);

  useEffect(() => setKey(storedKey()), []);

  const { data: models, error: modelsError } = useSWR<Models, Error>(
    // A string, as every key the stream marks stale is: an array matched none,
    // so a model served while this page was open waited out the slow poll
    // (U17). The key follows `?as=` only to keep one person's list apart
    // from another's; it is sent as a header, never in the address.
    key ? `${MODELS}?as=${encodeURIComponent(key)}` : MODELS,
    () =>
      fetch(MODELS, { headers: bearer(key) }).then((r) => {
        if (!r.ok) throw new Error(String(r.status));
        return r.json();
      }),
    { refreshInterval: every(10000) },
  );
  const names = (models?.data ?? []).map((m) => m.id);
  const status = new Map((models?.data ?? []).map((m) => [m.id, NOT_YET[m.status ?? ""]]));
  // Before the pool has answered, nothing is known to be served or not (U36).
  const reading = !models && !modelsError;
  const needsKey = modelsError?.message === "401";
  // Down, or answering with an error: not the same as serving nothing (U17).
  const unreachable = !models && !!modelsError && !needsKey;
  const chosen = names.includes(model) ? model : (names[0] ?? "");

  useEffect(() => {
    end.current?.scrollIntoView({ block: "end" });
  }, [turns]);

  const saveKey = useCallback((value: string) => {
    setKey(value);
    try {
      if (value) window.localStorage.setItem(KEY, value);
      else window.localStorage.removeItem(KEY);
    } catch {
      /* a browser that keeps nothing still works for this tab */
    }
  }, []);

  const send = useCallback(async () => {
    const text = draft.trim();
    if (!text || busy || !chosen) return;
    const asked: Turn[] = [...turns, { role: "user", content: text }];
    setTurns([...asked, { role: "assistant", content: "" }]);
    setDraft("");
    setBusy(true);
    const stop = new AbortController();
    abort.current = stop;
    const started = performance.now();
    let answer = "";
    let note = "";
    let failed = false;
    // Said beside the count: the usage chunk comes after the finish one, and
    // wrote over the note, so a cut-short answer never said so (I19).
    let cut = false;
    const show = () =>
      setTurns([...asked, { role: "assistant", content: answer, note, failed }]);
    try {
      const r = await fetch(`${BASE}/v1/chat/completions`, {
        method: "POST",
        signal: stop.signal,
        headers: { "content-type": "application/json", ...bearer(key) },
        body: JSON.stringify({
          model: chosen,
          stream: true,
          stream_options: { include_usage: true },
          messages: history(asked).map(({ role, content }) => ({ role, content })),
        }),
      });
      if (!r.ok || !r.body) {
        const body = await r.json().catch(() => null);
        failed = true;
        note = refusal(r.status, body?.error?.message ?? "", !!key);
        show();
        return;
      }
      const reader = r.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const events = buffer.split("\n\n");
        buffer = events.pop() ?? "";
        for (const event of events) {
          if (!event.startsWith("data: ") || event === "data: [DONE]") continue;
          const chunk = JSON.parse(event.slice(6));
          if (chunk.error) {
            failed = true;
            note = chunk.error.message;
          } else if (chunk.usage) {
            const seconds = (performance.now() - started) / 1000;
            note = `${chunk.usage.completion_tokens} tokens in ${seconds.toFixed(1)} s`
              + (cut ? ", stopped at the length limit" : "");
          } else {
            answer += chunk.choices?.[0]?.delta?.content ?? "";
            if (chunk.choices?.[0]?.finish_reason === "length") {
              cut = true;
              note = "stopped at the length limit";
            }
          }
        }
        show();
      }
      show();
    } catch (e) {
      // Stop is not a failure: what arrived stays, marked as cut short.
      if (stop.signal.aborted) note = "stopped";
      else {
        failed = true;
        note = "The coordinator could not be reached.";
      }
      show();
    } finally {
      setBusy(false);
      abort.current = null;
    }
  }, [draft, busy, chosen, turns, key]);

  return (
    <Page
      eyebrow="SERVED MODELS"
      title="Chat"
      lede="A model held by several machines at once, answering here. The same address works from any OpenAI client: point its base URL at this coordinator's /v1."
      actions={
        <button
          type="button"
          className="btn btn-ghost"
          disabled={busy || turns.length === 0}
          onClick={() => setTurns([])}
        >
          New chat
        </button>
      }
    >
      <div className="mx-auto flex max-w-3xl flex-col gap-4">
        <Card bodyClass="p-3">
          <div className="grid gap-3 sm:grid-cols-2">
            <label className="block">
              <span className="overline">Model</span>
              <select
                className="field mt-1 w-full"
                value={chosen}
                disabled={names.length === 0 || busy}
                onChange={(e) => setModel(e.target.value)}
                aria-label="Model"
              >
                {names.length === 0 && (
                  <option value="">
                    {reading ? "asking the pool" : needsKey ? "a key is needed to see them"
                      : unreachable ? "the pool is not answering" : "nothing is being served"}
                  </option>
                )}
                {names.map((n) => (
                  <option key={n} value={n}>
                    {status.get(n) ? `${n} (${status.get(n)})` : n}
                  </option>
                ))}
              </select>
            </label>
            <label className="block">
              <span className="overline">Your key</span>
              <input
                className="field mt-1 w-full"
                type="password"
                autoComplete="off"
                spellCheck={false}
                placeholder="dscp-… (kept in this browser only)"
                value={key}
                onChange={(e) => saveKey(e.target.value.trim())}
                aria-label="Your key"
              />
            </label>
          </div>
          {needsKey && (
            <p className="mt-2.5 text-[13px] leading-relaxed text-[var(--warn)]">
              {refusal(401, "", !!key)}
            </p>
          )}
        </Card>

        <Card bodyClass="p-0">
          <div className="max-h-[56vh] min-h-[220px] overflow-y-auto p-4" aria-live="polite" aria-busy={busy}>
            {turns.length === 0 ? (
              reading ? (
                <Empty title="One moment" body="Asking the pool what it serves." />
              ) : unreachable ? (
                <Empty
                  title="The coordinator is not answering"
                  body="It may be off, or you may be off the campus network. This page asks again by itself."
                />
              ) : names.length === 0 && !needsKey ? (
                <Empty
                  title="Nothing is being served"
                  body="A model is served by a job that stays loaded. Submit one, and it appears here and at /v1/models."
                  hint={'{"mode": "generate", "serve": true, "batch": 8}'}
                />
              ) : (
                <Empty
                  title="Ask it something"
                  body="The answer arrives a piece at a time, from every machine that holds a part of the model."
                />
              )
            ) : (
              <ol className="flex flex-col gap-3">
                {turns.map((t, i) => (
                  <li key={i} className={t.role === "user" ? "flex justify-end" : "flex justify-start"}>
                    <div
                      className={`max-w-[88%] rounded-[var(--radius-tile)] border px-3 py-2 text-[13px] leading-relaxed [overflow-wrap:anywhere] ${
                        t.role === "user"
                          ? "border-[var(--line-strong)] bg-[var(--surface-3)] text-[var(--ink)]"
                          : "border-[var(--line)] bg-[var(--surface-2)] text-[var(--ink-2)]"
                      }`}
                    >
                      <div className="whitespace-pre-wrap">
                        {t.content}
                        {busy && i === turns.length - 1 && !t.note && (
                          <span className="live ml-0.5 inline-block h-3 w-[2px] translate-y-[2px] bg-[var(--signal)]" aria-hidden />
                        )}
                      </div>
                      {t.note && (
                        <div
                          className={`num mt-1.5 text-[11px] ${
                            t.failed ? "text-[var(--crit)]" : "text-[var(--ink-muted)]"
                          }`}
                        >
                          {t.note}
                        </div>
                      )}
                    </div>
                  </li>
                ))}
              </ol>
            )}
            <div ref={end} />
          </div>
          <form
            className="flex items-end gap-2 border-t border-[var(--line)] p-3"
            onSubmit={(e) => {
              e.preventDefault();
              void send();
            }}
          >
            <textarea
              className="field min-h-[42px] flex-1 resize-y"
              rows={2}
              placeholder={chosen ? `Message ${chosen}` : needsKey ? "A key is needed first" : "No model to talk to yet"}
              value={draft}
              disabled={!chosen}
              onChange={(e) => setDraft(e.target.value)}
              onKeyDown={(e) => {
                // Enter sends, Shift+Enter is a new line, as everywhere with a
                // keyboard. Not while an input method is composing (Enter
                // there picks the word, in Nepali as in Japanese), and not on
                // a touch keyboard, which has no Shift+Enter: there Enter is a
                // new line and Send sends.
                if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing
                    && !window.matchMedia("(pointer: coarse)").matches) {
                  e.preventDefault();
                  void send();
                }
              }}
              aria-label="Message"
            />
            {busy ? (
              <button type="button" className="btn btn-ghost" onClick={() => abort.current?.abort()}>
                Stop
              </button>
            ) : (
              <button type="submit" className="btn btn-primary" disabled={!chosen || !draft.trim()}>
                Send
              </button>
            )}
          </form>
        </Card>

        {owner === true && <KeysCard model={chosen} />}
      </div>
    </Page>
  );
}
