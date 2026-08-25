"use client";

// Submit a fine-tuning job.
//
// A job is planned from the model's `config.json` and nothing else. No weights
// are downloaded to decide whether it can run at all, which is why this form
// asks for a few kilobytes of JSON rather than a model to fetch.

import { useState } from "react";
import { Card, CardHeader, CardTitle, CardContent } from "@/components/ui/card";
import { V1 } from "@/lib/orchestrator";

const DTYPES = ["nf4", "int8", "bfloat16", "float16", "float32"];

const field =
  "w-full rounded-md border border-border bg-background px-3 py-2 text-sm " +
  "focus:outline-none focus:ring-1 focus:ring-ring";

export function JobSubmit({ onSubmitted }: { onSubmitted: (jobId: string) => void }) {
  const [modelName, setModelName] = useState("");
  const [configText, setConfigText] = useState("");
  const [dtype, setDtype] = useState("nf4");
  const [pinK, setPinK] = useState(0);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState<{ kind: "ok" | "bad"; text: string } | null>(null);

  // Hugging Face serves config.json over plain HTTPS, so the browser can fetch
  // it directly. Pasting still works when it cannot: a private repo, no network,
  // or a config that is not on the Hub at all.
  async function loadFromHub() {
    const repo = modelName.trim();
    if (!repo.includes("/")) {
      setMessage({ kind: "bad", text: "Enter a Hub id like HuggingFaceTB/SmolLM2-1.7B" });
      return;
    }
    setBusy(true);
    setMessage(null);
    try {
      const r = await fetch(`https://huggingface.co/${repo}/resolve/main/config.json`);
      if (!r.ok) throw new Error(`Hugging Face returned ${r.status}`);
      setConfigText(JSON.stringify(await r.json(), null, 2));
      setMessage({ kind: "ok", text: "Loaded. Paste over it if you want a different config." });
    } catch (e) {
      setMessage({ kind: "bad", text: `${e instanceof Error ? e.message : e}. Paste the config instead.` });
    } finally {
      setBusy(false);
    }
  }

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    setBusy(true);
    setMessage(null);
    try {
      const config = JSON.parse(configText);
      const r = await fetch(`${V1}/jobs`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({
          model_name: modelName.trim() || "unnamed",
          config,
          dtype,
          pinned_first_k: pinK,
        }),
      });
      const body = await r.json();
      if (!r.ok) {
        // 409 is not a malformed request. The pool cannot honour it right now,
        // and the solver's own reason is the useful part.
        const job = body?.detail?.job;
        throw new Error(job?.reason ?? body?.detail ?? `rejected with ${r.status}`);
      }
      onSubmitted(body.job_id);
      setMessage({ kind: "ok", text: `Planned as ${body.job_id}` });
    } catch (e) {
      setMessage({ kind: "bad", text: e instanceof Error ? e.message : String(e) });
    } finally {
      setBusy(false);
    }
  }

  return (
    <Card>
      <CardHeader className="pb-2">
        <CardTitle className="text-base">Submit a job</CardTitle>
      </CardHeader>
      <CardContent>
        <form onSubmit={submit} className="space-y-3">
          <div className="space-y-1">
            <label className="text-xs text-muted-foreground">Model</label>
            <div className="flex gap-2">
              <input
                className={field}
                value={modelName}
                onChange={(e) => setModelName(e.target.value)}
                placeholder="HuggingFaceTB/SmolLM2-1.7B"
              />
              <button
                type="button"
                onClick={loadFromHub}
                disabled={busy}
                className="shrink-0 rounded-md border border-border px-3 py-2 text-sm disabled:opacity-50"
              >
                Load config
              </button>
            </div>
          </div>

          <div className="space-y-1">
            <label className="text-xs text-muted-foreground">config.json</label>
            <textarea
              className={`${field} font-mono text-xs h-28`}
              value={configText}
              onChange={(e) => setConfigText(e.target.value)}
              placeholder='{"model_type": "llama", "num_hidden_layers": 30, ...}'
              required
            />
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div className="space-y-1">
              <label className="text-xs text-muted-foreground">Precision</label>
              <select className={field} value={dtype} onChange={(e) => setDtype(e.target.value)}>
                {DTYPES.map((d) => (
                  <option key={d} value={d}>
                    {d}
                  </option>
                ))}
              </select>
            </div>
            <div className="space-y-1">
              {/* D12: the submitter's own node holds layers 0..k, so activations
                  close to the raw data never leave the machine that owns it. */}
              <label className="text-xs text-muted-foreground">Layers kept local (k)</label>
              <input
                className={field}
                type="number"
                min={0}
                value={pinK}
                onChange={(e) => setPinK(Number(e.target.value))}
              />
            </div>
          </div>

          <button
            type="submit"
            disabled={busy}
            className="w-full rounded-md bg-primary px-3 py-2 text-sm font-medium text-primary-foreground disabled:opacity-50"
          >
            {busy ? "Working" : "Plan this job"}
          </button>

          {message && (
            <p
              className={`text-xs ${
                message.kind === "bad" ? "text-destructive" : "text-muted-foreground"
              }`}
            >
              {message.text}
            </p>
          )}
        </form>
      </CardContent>
    </Card>
  );
}
