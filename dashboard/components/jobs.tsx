"use client";

import Link from "next/link";
import { useCallback, useEffect, useId, useRef, useState } from "react";
import useSWR, { mutate } from "swr";
import { Card, Chip, Empty, Row, RowPairs, Span } from "@/components/ui";
import { LossChart } from "@/components/charts";
import { Evaluation } from "@/components/runs";
import { ProblemList, type Problem } from "@/components/problems";
import { Copyable } from "@/components/copy";
import { useNodeColor } from "@/components/fleet";
import { useOwner } from "@/components/operator";
import { at, byWhom, eventWord, runState, served, submitted } from "@/lib/words";
import {
  OWNER_ONLY, OWNER_SHORT, V1, VERIFIED_MEANS, ago, authHeaders, compact, download, fetcher, gb, isGone, jobUrl,
  openaiBase, stepsDone,
  type GeneratedOutput, type Job, type PlanStage,
} from "@/lib/orchestrator";
import { every } from "@/lib/live";

const DTYPES = ["nf4", "int8", "bfloat16", "float16", "float32"];

/** Models worth offering a student, smallest first.
 *
 *  Hub ids rather than bundled config files. A copy of someone else's
 *  `config.json` in this repo is a copy that goes stale the day they change it,
 *  and the form can already fetch the real one. `dtype` is the precision that
 *  actually fits the department's 6 GB cards, which is the number a student has
 *  no way to guess. */
const PRESETS = [
  { id: "HuggingFaceTB/SmolLM2-135M", label: "SmolLM2 135M", dtype: "bfloat16", note: "smoke test" },
  { id: "HuggingFaceTB/SmolLM2-1.7B", label: "SmolLM2 1.7B", dtype: "bfloat16", note: "2 machines" },
  { id: "meta-llama/Llama-3.2-3B", label: "Llama 3.2 3B", dtype: "nf4", note: "gated on the Hub" },
  { id: "google/gemma-3-4b-pt", label: "Gemma 3 4B", dtype: "nf4", note: "gated on the Hub" },
  { id: "Qwen/Qwen2.5-7B", label: "Qwen2.5 7B", dtype: "nf4", note: "4 machines" },
  { id: "Qwen/Qwen3-8B", label: "Qwen3 8B", dtype: "nf4", note: "4 machines" },
];

/** The plan, drawn: the model's layers cut into the pieces each machine holds.
 *
 *  This is the one picture worth having. A table of layer ranges tells you the
 *  same numbers and none of the shape, and the shape is what shows an uneven
 *  split at a glance.
 *
 *  One bar a group, because each group holds the whole model and groups cut it
 *  in different places whenever their machines differ. Drawn as one bar, the
 *  pilot's two one-stage groups read as one model split in half. */
export function PlanBar({ groups, layers }: { groups: { group: number; stages: PlanStage[] }[]; layers: number }) {
  return (
    <div className="space-y-3">
      {groups.map((g) => (
        <div key={g.group}>
          {groups.length > 1 && <div className="overline mb-1">Group {g.group}</div>}
          <GroupBar stages={g.stages} layers={layers} />
        </div>
      ))}
    </div>
  );
}

function GroupBar({ stages, layers }: { stages: PlanStage[]; layers: number }) {
  const nodeColor = useNodeColor();
  return (
    <div className="space-y-1.5">
      <Span
        tall
        total={layers}
        parts={stages.map((s) => ({
          key: s.node_id,
          size: s.layers[1] - s.layers[0],
          color: nodeColor(s.node_id),
          title: `${s.node_id}: layers ${s.layers[0]} to ${s.layers[1]}`,
        }))}
      />
      <div className="flex flex-wrap gap-x-3.5 gap-y-1">
        {stages.map((s) => (
          <span key={s.node_id} className="inline-flex items-center gap-1.5 text-[11px]">
            <span className="h-2 w-2 rounded-[2px]" style={{ background: nodeColor(s.node_id) }} />
            <span className="text-[var(--ink-2)]">{s.node_id}</span>
            <span className="num text-[var(--ink-muted)]">
              {s.layers[0]}-{s.layers[1]}
            </span>
            {/* The ends of a pipeline are not interchangeable: one embeds the
                tokens and the other scores them, and both carry a big tied
                matrix the middle stages do not. */}
            {s.holds_embedding && <span className="overline">Embed</span>}
            {s.holds_head && <span className="overline">Head</span>}
          </span>
        ))}
      </div>
    </div>
  );
}

/** What `POST /jobs/plan` answers: what submitting would do now, none of it done (F8). */
type Preview = {
  fits: boolean;
  /** It fits only on machines another job holds: `plan` is what it gets once they are free. */
  waits: boolean;
  reason: string;
  problem: Problem | null;
  credits: number | null;
  warnings: string[];
  plan: NonNullable<Job["plan"]> | null;
};

function count(n: number, noun: string): string {
  return `${n} ${n === 1 ? noun : `${noun}s`}`;
}

/** The preview in one sentence, for the status line a screen reader hears. */
function previewSays(told: Preview): string {
  if (!told.fits || !told.plan) return "It would not be planned now";
  const cost = told.credits === null ? "" : `, for about ${Number(told.credits.toPrecision(2))} credits`;
  const shape = `${count(told.plan.groups, "group")} of ${count(told.plan.stages_per_group, "machine")}${cost}`;
  return told.waits ? `It waits for machines another job holds, then runs as ${shape}` : `It fits now: ${shape}`;
}

/** The split a job would get, what each machine would hold, and what the
 *  planner warned of; or why it would be refused. A refusal used to be learnt
 *  by submitting, and left a rejected job on the list for everyone to read. */
function PlanPreview({ told }: { told: Preview }) {
  if (!told.fits || !told.plan) {
    return told.problem ? (
      <ProblemList problems={[told.problem]} />
    ) : (
      <p className="text-[13px] leading-relaxed text-[var(--ink-2)] [overflow-wrap:anywhere]">{told.reason}</p>
    );
  }
  const plan = told.plan;
  const stages = plan.assignments.flatMap((g) => g.stages);
  const layers = Math.max(...stages.map((s) => s.layers[1]));
  return (
    <div className="space-y-3">
      {told.waits && told.problem && <ProblemList problems={[told.problem]} />}
      <PlanBar groups={plan.assignments} layers={layers} />
      <div>
        <div className="overline">Memory each machine needs</div>
        {stages.map((s) => (
          <Row key={s.node_id} label={s.node_id} value={gb(s.bytes_required / 1e9)} />
        ))}
      </div>
      {told.warnings.length > 0 && (
        <ul className="space-y-1">
          {told.warnings.map((w) => (
            <li key={w} className="text-[12px] leading-relaxed text-[var(--warn)] [overflow-wrap:anywhere]">{w}</li>
          ))}
        </ul>
      )}
      <p className="text-[12px] leading-relaxed text-[var(--ink-muted)]">
        Nothing was made. The pool can change before you submit, and the submission&apos;s answer is the one that counts.
      </p>
    </div>
  );
}

/** What the form said, and what about: the model, the config, or the job. */
type Said = { bad: boolean; text: string; at: "model" | "config" | "job" };

/** The form's answer under the thing it is about, in a region present before
 *  its words, so a screen reader is listening when they arrive. Every answer
 *  was under the submit button: "Enter a Hub id" sat a screen below the Hub
 *  id field on a phone. */
function SaidUnder({ id, said, at }: { id: string; said: Said | null; at: Said["at"] }) {
  const mine = said?.at === at ? said : null;
  return (
    <p id={id} role="status"
       className={`text-[12px] leading-relaxed empty:!mt-0 ${mine?.bad ? "text-[var(--crit)]" : "text-[var(--ink-3)]"}`}>
      {mine?.text}
    </p>
  );
}

export function JobSubmit({ onSubmitted }: { onSubmitted?: (id: string) => void }) {
  const owner = useOwner();
  const f = useId();
  const [model, setModel] = useState("");
  const [cfg, setCfg] = useState("");
  const [dtype, setDtype] = useState("nf4");
  const [pinK, setPinK] = useState(0);
  const [submitter, setSubmitter] = useState("");
  // Train an adapter over the model, or keep it loaded and answer people
  // (`/v1/chat/completions`, the Chat page). One form, because everything
  // above the last row is the same question either way: which model, at what
  // precision, on whose machines.
  const [task, setTask] = useState<"tune" | "serve">("tune");
  const [slots, setSlots] = useState(8);
  const [context, setContext] = useState(2048);
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState<Said | null>(null);
  const [preview, setPreview] = useState<{ sent: string; told: Preview } | null>(null);
  const modelField = useRef<HTMLInputElement>(null);
  const configField = useRef<HTMLTextAreaElement>(null);

  // Hugging Face serves config.json over plain HTTPS, so the browser can fetch
  // it directly. Pasting still works when it cannot: a private repo, no network,
  // or a config that was never on the Hub.
  async function load(override?: string) {
    const repo = (override ?? model).trim();
    if (!repo.includes("/")) {
      setMsg({ bad: true, at: "model", text: "Enter a Hub id, like HuggingFaceTB/SmolLM2-1.7B" });
      modelField.current?.focus();
      return;
    }
    setBusy(true);
    setMsg(null);
    try {
      const r = await fetch(`https://huggingface.co/${repo}/resolve/main/config.json`);
      // 401 on a gated repo is not a broken link. Saying which it is saves
      // someone assuming the model is unavailable when it needs an access grant.
      if (r.status === 401 || r.status === 403) {
        throw new Error(`${repo} is gated; accept its licence on Hugging Face first`);
      }
      if (!r.ok) throw new Error(`Hugging Face returned ${r.status}`);
      setCfg(JSON.stringify(await r.json(), null, 2));
      setMsg({ bad: false, at: "config", text: "Loaded. Paste over it for a different config." });
    } catch (e) {
      setMsg({ bad: true, at: "model", text: `${e instanceof Error ? e.message : e}. Paste the config instead.` });
    } finally {
      setBusy(false);
    }
  }

  /** The body the preview and the submission both send, or the parser's
   *  complaint. */
  function payload(): { sent: string } | { bad: string } {
    if (!cfg.trim()) return { bad: "Load the config from the Hub, or paste it here." };
    let config: unknown;
    try {
      config = JSON.parse(cfg);
    } catch (err) {
      // The parser's own words ("Unexpected token } in JSON at position
      // 812") were the whole message, under the button.
      return {
        bad: `This is not JSON (${err instanceof Error ? err.message : err}). Load it from the Hub, or paste the file as it is.`,
      };
    }
    return {
      sent: JSON.stringify({
        model_name: model.trim() || "unnamed",
        config,
        dtype,
        pinned_first_k: pinK,
        submitter_id: submitter.trim() || null,
        ...(task === "serve"
          ? { mode: "generate", serve: true, batch: slots, seq_len: context }
          : {}),
      }),
    };
  }

  /** Read before anything is sent, and say so under the config. */
  function ready(): string | null {
    const built = payload();
    if ("sent" in built) return built.sent;
    setMsg({ bad: true, at: "config", text: built.bad });
    configField.current?.focus();
    return null;
  }

  async function look() {
    const sent = ready();
    if (sent === null) return;
    setBusy(true);
    setMsg(null);
    try {
      const r = await fetch(`${V1}/jobs/plan`, {
        method: "POST",
        headers: { "content-type": "application/json", ...authHeaders() },
        body: sent,
      });
      const told = await r.json();
      if (r.status === 401) throw new Error(OWNER_ONLY);
      if (!r.ok) throw new Error(typeof told?.detail === "string" ? told.detail : `refused with ${r.status}`);
      setPreview({ sent, told });
    } catch (e) {
      setMsg({ bad: true, at: "job", text: e instanceof Error ? e.message : String(e) });
    } finally {
      setBusy(false);
    }
  }

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    const sent = ready();
    if (sent === null) return;
    setBusy(true);
    setMsg(null);
    try {
      const r = await fetch(`${V1}/jobs`, {
        method: "POST",
        headers: { "content-type": "application/json", ...authHeaders() },
        body: sent,
      });
      const body = await r.json();
      if (r.status === 401) throw new Error(OWNER_ONLY);
      if (!r.ok) {
        // 409 is not a malformed request. The pool cannot honour it right now,
        // and the solver's own reason is the useful part of the answer.
        throw new Error(body?.detail?.job?.reason ?? body?.detail ?? `rejected with ${r.status}`);
      }
      onSubmitted?.(body.job_id);
      setPreview(null);
      // At once, not at the next poll: the detail beside this form shows the
      // job just picked, and until the list holds it there is nothing to show
      // (U7).
      void mutate(`${V1}/jobs`);
      setMsg({
        bad: false, at: "job",
        text: task === "serve"
          ? `Planned as ${body.job_id}. Once its machines have loaded it, it answers on the Chat page.`
          : `Planned as ${body.job_id}`,
      });
    } catch (e) {
      setMsg({ bad: true, at: "job", text: e instanceof Error ? e.message : String(e) });
    } finally {
      setBusy(false);
    }
  }

  // A preview of other settings is not a preview of these: it is shown only
  // while the form still says what was previewed.
  const current = preview ? payload() : null;
  const fresh = preview && current && "sent" in current && current.sent === preview.sent ? preview.told : null;

  return (
    <Card
      title="Submit a job"
      note="Planned from config.json alone. No weights are fetched to decide whether it can run."
    >
      <form onSubmit={submit} className="space-y-3">
        {/* Every label names its control: they sat beside their fields, tied
            to nothing, so a screen reader read the select and the number
            fields with no name at all. */}
        <div className="space-y-1.5">
          <div id={`${f}-from`} className="overline">Start from</div>
          <div className="flex flex-wrap gap-1.5" role="group" aria-labelledby={`${f}-from`}>
            {PRESETS.map((preset) => (
              <button
                key={preset.id}
                type="button"
                aria-pressed={model === preset.id}
                title={`${preset.id} · ${preset.note}`}
                onClick={() => {
                  setModel(preset.id);
                  setDtype(preset.dtype);
                  void load(preset.id);
                }}
                className={`focusable press rounded-[3px] border px-2 py-1 text-[11px] transition-colors ${
                  model === preset.id
                    ? "border-[var(--signal)] text-[var(--signal)]"
                    : "border-[var(--line)] text-[var(--ink-3)] hover:border-[var(--line-strong)] hover:text-[var(--ink-2)]"
                }`}
              >
                {preset.label}
              </button>
            ))}
          </div>
        </div>

        <div className="space-y-1">
          <label htmlFor={`${f}-model`} className="overline">Model</label>
          <div className="flex gap-2">
            <input
              id={`${f}-model`} ref={modelField} className="field" value={model} onChange={(e) => setModel(e.target.value)}
              autoComplete="off" spellCheck={false} autoCapitalize="none"
              aria-describedby={`${f}-model-said`} aria-invalid={msg?.at === "model" && msg.bad}
              placeholder="HuggingFaceTB/SmolLM2-1.7B"
            />
            <button type="button" onClick={() => void load()} disabled={busy} className="btn btn-ghost shrink-0">
              Load config
            </button>
          </div>
          <SaidUnder id={`${f}-model-said`} said={msg} at="model" />
        </div>

        <div className="space-y-1">
          <label htmlFor={`${f}-config`} className="overline">config.json</label>
          <textarea
            id={`${f}-config`} ref={configField} className="field num h-24 text-[11px]" value={cfg} required
            autoComplete="off" spellCheck={false} autoCapitalize="none"
            aria-describedby={`${f}-config-said`} aria-invalid={msg?.at === "config" && msg.bad}
            onChange={(e) => setCfg(e.target.value)}
            placeholder='{"model_type": "llama", "num_hidden_layers": 30, …}'
          />
          <SaidUnder id={`${f}-config-said`} said={msg} at="config" />
        </div>

        <div className="grid grid-cols-3 gap-2.5">
          <div className="space-y-1">
            <label htmlFor={`${f}-dtype`} className="overline">Precision</label>
            <select id={`${f}-dtype`} className="field" value={dtype} onChange={(e) => setDtype(e.target.value)}>
              {DTYPES.map((d) => (
                <option key={d} value={d}>{d}</option>
              ))}
            </select>
          </div>
          <div className="space-y-1">
            {/* D12: the submitter's own node holds layers 0..k, so activations
                close to the raw data never leave the machine that owns it. */}
            <label htmlFor={`${f}-pin`} className="overline" title="D12: layers kept on the submitter">
              Keep local
            </label>
            <input
              id={`${f}-pin`} className="field num" type="number" min={0} value={pinK}
              onChange={(e) => setPinK(Number(e.target.value))}
            />
          </div>
          <div className="space-y-1">
            <label htmlFor={`${f}-submitter`} className="overline">Submitter</label>
            <input
              id={`${f}-submitter`} className="field" value={submitter} onChange={(e) => setSubmitter(e.target.value)}
              autoComplete="off" spellCheck={false} autoCapitalize="none"
              placeholder="node id"
            />
          </div>
        </div>

        <div className="space-y-1">
          <div id={`${f}-task`} className="overline">What for</div>
          <div className="grid grid-cols-2 gap-2" role="radiogroup" aria-labelledby={`${f}-task`}>
            {([["tune", "Fine-tune it"], ["serve", "Serve it"]] as const).map(([value, label]) => (
              <button
                key={value} type="button" role="radio" aria-checked={task === value}
                onClick={() => setTask(value)}
                className={`btn ${task === value ? "btn-primary" : "btn-ghost"}`}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        {task === "serve" && (
          <div className="grid grid-cols-2 gap-2.5">
            <div className="space-y-1">
              <label htmlFor={`${f}-slots`} className="overline" title="Conversations answered in one pass; a request past this waits for a row">
                At once
              </label>
              <input
                id={`${f}-slots`} className="field num" type="number" min={1} max={64} value={slots}
                onChange={(e) => setSlots(Number(e.target.value))}
              />
            </div>
            <div className="space-y-1">
              <label htmlFor={`${f}-context`} className="overline" title="Tokens a conversation may reach, prompt and answer together; every machine keeps a cache this long for each conversation">
                Context
              </label>
              <input
                id={`${f}-context`} className="field num" type="number" min={128} step={128} value={context}
                onChange={(e) => setContext(Number(e.target.value))}
              />
            </div>
          </div>
        )}

        <div className="grid grid-cols-[auto_1fr] gap-2">
          <button type="button" onClick={() => void look()} disabled={busy || owner === false} className="btn btn-ghost">
            Preview
          </button>
          <button type="submit" disabled={busy || owner === false} className="btn btn-primary">
            {busy ? "Working…" : task === "serve" ? "Serve this model" : "Submit this job"}
          </button>
        </div>
        {owner === false && (
          <p className="text-[12px] leading-relaxed text-[var(--ink-muted)]">{OWNER_ONLY}</p>
        )}

        <p role="status" className={`text-[13px] leading-relaxed empty:!mt-0 ${
          fresh && !fresh.fits ? "text-[var(--crit)]" : "text-[var(--ink)]"}`}>
          {fresh ? previewSays(fresh) : ""}
        </p>
        {fresh && <PlanPreview told={fresh} />}

        <SaidUnder id={`${f}-job-said`} said={msg} at="job" />
      </form>
    </Card>
  );
}

/** DiLoCo's outer sync, when the plan gave the job more than one group.
 *
 * Worth showing rather than inferring from the loss curves: the barrier is the
 * longest a healthy stage is ever deliberately idle, so a job sitting at one
 * looks stalled and is not. `waiting_for` names who has not arrived, which is
 * the difference between a slow group and a dead one.
 *
 * `drift` is the RMS of the last pseudo-gradient - how far the groups had moved
 * apart before they were averaged. It falling over a run is the sync working.
 */
function OuterSync({ job }: { job: Job }) {
  const sync = job.sync;
  if (!sync?.enabled) return null;
  const waiting = Object.entries(sync.waiting_for ?? {}).filter(
    ([, nodes]) => nodes.length > 0,
  );
  const settled = sync.groups ?? [];
  return (
    <div className="mt-3">
      <div className="mb-1.5 flex items-baseline justify-between gap-3">
        <span className="text-[13px] text-[var(--ink-2)]">Outer sync</span>
        <span className="num text-[13px] text-[var(--ink-3)]">
          every {sync.every} steps
        </span>
      </div>
      <RowPairs>
        <Row label="Outer steps applied" value={sync.outer_step ?? 0} />
        <Row
          // The outer step's size: the root mean square, per weight, of how far
          // the groups' average moved the shared weights (diloco.py). "Drift"
          // and six decimals said nothing to a reader (U25).
          label="Moved at the last sync"
          // Null until a step closes. A number there would imply the groups
          // have been compared, and before the first sync they have not.
          value={
            sync.drift === null || sync.drift === undefined
              ? "not yet measured"
              : `${sync.drift.toPrecision(2)} per weight (RMS)`
          }
          tone={sync.drift === null || sync.drift === undefined ? "warn" : "ink"}
        />
      </RowPairs>
      {settled.length > 0 && (
        <p className="mt-2 text-[12px] leading-relaxed text-[var(--ink-3)]">
          Last step averaged group{settled.length > 1 ? "s" : ""}{" "}
          {settled.join(", ")}. Every group holds the same weights at each
          boundary, so any one of them is the artefact.
        </p>
      )}
      {/* Only a job that is training waits at a barrier: one asleep or not
          started has nobody there, and said "waiting for group 0 (lab0)"
          about machines that had left the pool. */}
      {waiting.length > 0 && (job.state === "running" || job.state === "draining") && (
        <p className="mt-2 border-l-2 border-[var(--warn)] pl-2.5 text-[12px] leading-relaxed text-[var(--ink-3)]">
          Waiting at the barrier for{" "}
          {waiting.map(([g, nodes]) => `group ${g} (${nodes.join(", ")})`).join("; ")}.
          A stage at a barrier reports nothing while it waits, which is not the
          same as a stage that has stopped.
        </p>
      )}
    </div>
  );
}

/** A job's ledger entries, summed per machine and kind, in first-paid order. */
function settled(entries: { node_id: string; kind: string; credits: number; verified: boolean }[]) {
  const by = new Map<string, { node_id: string; kind: string; credits: number; verified: boolean; count: number }>();
  for (const e of entries) {
    const k = `${e.node_id}-${e.kind}`;
    const row = by.get(k) ?? { node_id: e.node_id, kind: e.kind, credits: 0, verified: true, count: 0 };
    row.credits += e.credits;
    row.verified &&= e.verified;
    row.count += 1;
    by.set(k, row);
  }
  return [...by.values()];
}

export function JobRow({
  job, selected, onSelect,
}: { job: Job; selected: boolean; onSelect: () => void }) {
  // Progress, not the layer split: with one stage a group the split is a full
  // bar on every job, finished or not. The split is on the job's own page.
  const { done, total } = stepsDone(job);
  return (
    <button
      onClick={onSelect}
      // The one the panel beside it shows, said as well as outlined (U21).
      aria-current={selected ? "true" : undefined}
      className={`focusable w-full rounded-[5px] border p-2.5 text-left transition-colors ${
        selected
          ? "border-[var(--signal)] bg-[var(--surface-2)]"
          : "border-[var(--line)] hover:bg-[var(--surface-2)]"
      }`}
    >
      <div className="flex items-center justify-between gap-2">
        <span className="truncate text-[13px] text-[var(--ink)]">{job.model_name}</span>
        <Chip tone={runState(job).tone}>{runState(job).label}</Chip>
      </div>
      <div className="num mt-0.5 text-[11px] text-[var(--ink-muted)]">{job.job_id}</div>
      {job.mode !== "generate" && total > 0 && (
        <div className="mt-2">
          <Span total={total} parts={[{
            key: "done", size: done, color: "var(--signal)", title: `${done} of ${total} steps`,
          }]} />
        </div>
      )}
    </button>
  );
}

/** Whether a stage's links crossed a cable, from the boundaries it sits on.
 *  Per boundary rather than per stage because only the dialling end knows the
 *  candidate it used; the orchestrator has already merged both ends. */
function stageLink(job: Job, nodeId: string): { cable: boolean; sealed: boolean; title: string } | null {
  const mine = (job.progress.boundaries ?? []).filter(
    (b) => b.nodes.upstream === nodeId || b.nodes.downstream === nodeId,
  );
  if (mine.length === 0) return null;
  return {
    cable: mine.every((b) => b.cable),
    sealed: mine.every((b) => b.sealed),
    title: mine
      .map((b) => `boundary ${b.boundary}: ${b.via || (b.cable ? "cable" : "routed")}, ${b.sealed ? "encrypted" : "not encrypted"}`)
      .join("\n"),
  };
}

export function StageTable({ job }: { job: Job }) {
  const nodeColor = useNodeColor();
  const planned = new Map(
    (job.plan?.assignments ?? []).flatMap((g) => g.stages).map((s) => [s.node_id, s]),
  );
  // Focusable, so a keyboard can scroll what does not fit; named, so a screen
  // reader says what it has landed in.
  return (
    <div className="scroll-x -mx-4 px-4" tabIndex={0} role="region" aria-label="Stages">
      <table className="w-full whitespace-nowrap text-[12px] [&_td:not(:first-child)]:pl-4 [&_th:not(:first-child)]:pl-4">
        <thead>
          <tr className="border-b border-[var(--line)] text-left">
            {["Node", "Layers", "State", "Link", "Step", "Rate", "ms", "Waited", "Peak VRAM", "Moved"].map((h, i) => (
              <th
                key={h}
                className={`overline pb-1.5 font-medium ${i > 3 ? "text-right" : ""}`}
              >
                {h}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {job.progress.stages.map((s) => {
            const p = planned.get(s.node_id);
            const moved = s.bytes_sent + s.bytes_received;
            const link = stageLink(job, s.node_id);
            return (
              <tr key={`${s.group}-${s.node_id}`} className="border-b border-[var(--line)] last:border-0">
                <td className="py-1.5">
                  <span className="inline-flex items-center gap-1.5">
                    <span className="h-2 w-2 rounded-[2px]" style={{ background: nodeColor(s.node_id) }} />
                    <span className="num text-[var(--ink-2)]">{s.node_id}</span>
                  </span>
                </td>
                <td className="num py-1.5 text-[var(--ink-3)]">
                  {p ? `${p.layers[0]}-${p.layers[1]}` : "-"}
                </td>
                {/* An error is a paragraph, not a cell: it wraps, where every other
                    cell stays on its line and the table scrolls. */}
                <td className={`py-1.5 ${s.state === "error" ? "min-w-[16rem] whitespace-normal" : ""}`}>
                  <span className={s.state === "error" ? "text-[var(--crit)]" : "text-[var(--ink-2)]"}>
                    {s.state === "error" ? s.error : s.state}
                  </span>
                </td>
                <td className="py-1.5" title={link?.title}>
                  {link ? (
                    <>
                      <span className={link.cable ? "text-[var(--good)]" : "text-[var(--ink-3)]"}>
                        {link.cable ? "cable" : "Wi-Fi / LAN"}
                      </span>
                      {/* Said only when it is not: sealed is what a link is. */}
                      {!link.sealed && <span className="ml-1.5 text-[var(--warn)]">not encrypted</span>}
                    </>
                  ) : (
                    <span className="text-[var(--ink-3)]">-</span>
                  )}
                </td>
                <td className="num py-1.5 text-right text-[var(--ink-2)]">
                  {/* An inference job reports tokens, not steps. */}
                  {s.step < 0 || job.mode === "generate"
                    ? "-"
                    : s.steps ? `${s.step + 1}/${s.steps}` : s.step + 1}
                </td>
                <td className="num py-1.5 text-right text-[var(--ink-3)]">
                  {/* D35: updates per step, the same for every stage of a group. */}
                  {job.sync?.every ? `${(job.sync.rates?.[String(s.group)] ?? 1).toFixed(2)}x` : "-"}
                </td>
                <td className="num py-1.5 text-right text-[var(--ink-3)]">
                  {s.ms ? s.ms.toFixed(0) : "-"}
                </td>
                <td
                  className={`num py-1.5 text-right ${s.sync_failures ? "text-[var(--crit)]" : "text-[var(--ink-3)]"}`}
                  title={s.sync_failures ? `${s.sync_failures} outer sync(s) abandoned: ${s.sync_error}` : undefined}
                >
                  {/* Time at outer-sync barriers, as a share of the run once it
                      has a wall clock: what D35's rates exist to shrink. */}
                  {s.sync_wait_s
                    ? `${s.sync_wait_s.toFixed(1)} s${s.wall_s ? ` (${((100 * s.sync_wait_s) / s.wall_s).toFixed(0)}%)` : ""}`
                    : "-"}
                  {s.sync_failures ? ` · ${s.sync_failures} failed` : ""}
                </td>
                <td className="num py-1.5 text-right text-[var(--ink-3)]">
                  {/* Peak once it exists. The per-machine peak is the number
                      that says whether splitting the model bought anything. */}
                  {s.peak_vram_mb || s.vram_mb ? `${(s.peak_vram_mb || s.vram_mb).toFixed(0)} MB` : "-"}
                </td>
                <td className="num py-1.5 text-right text-[var(--ink-3)]">
                  {moved ? `${compact(moved)}B` : "-"}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

/** A served model: what it holds and where to ask it. It keeps no answers, so
 *  the batch job's "No answers yet" stood here for as long as it served (U38). */
function Serving({ job, serve }: { job: Job; serve: NonNullable<Job["serve"]> }) {
  return (
    <Card title="Serving" note="kept loaded to answer requests">
      <p className="text-[13px] leading-relaxed text-[var(--ink-2)]">
        {served(serve)}. Answers go to whoever asked, through Chat or{" "}
        <span className="num">/v1/chat/completions</span>, and none are kept on the job.
      </p>
      {/* What another program needs: the address and the name. The card named
          the endpoint and neither of these (F11). Through /v1 it takes a key,
          which the owner makes with `dscp coordinator key add`. */}
      <div className="mt-3 grid gap-3 sm:grid-cols-2">
        <Copyable label="Base URL" text={openaiBase()} />
        <Copyable label="Ask for it as" text={job.model_name} />
      </div>
      {job.state === "running" ? (
        <>
          {serve.answering !== undefined && (
            // Without it a full model and an idle one read the same (F11).
            <p className="mt-3 text-[13px] leading-relaxed text-[var(--ink-2)]">
              <span className="num">{serve.answering}</span> of <span className="num">{serve.slots}</span>{" "}
              {serve.slots === 1 ? "conversation" : "conversations"} being answered
              {serve.waiting ? <>, <span className="num">{serve.waiting}</span> waiting for a row</> : ", nobody waiting"}.
            </p>
          )}
          <Link href="/chat" className="btn mt-3">Open Chat</Link>
        </>
      ) : (
        <p className="mt-3 text-[13px] text-[var(--ink-muted)]">It answers once every stage has loaded.</p>
      )}
    </Card>
  );
}

/** What an inference job produced: its answers, with how fast each came.
 *
 *  Asked for apart from the job, and only when their count changes: in the
 *  job's own record they came again at every event (D12b). The key is not a
 *  string, so no event makes it stale (`staleBy`). */
function Answers({ job }: { job: Job }) {
  const count = job.progress.output_count ?? job.progress.outputs?.length ?? 0;
  const { data } = useSWR<{ outputs: GeneratedOutput[] }>(
    count > 0 && !job.progress.outputs ? ["answers", job.job_id, count] : null,
    ([, id]: [string, string, number]) => fetcher(`${V1}/jobs/${encodeURIComponent(id)}/outputs`),
    { keepPreviousData: true, revalidateOnFocus: false },
  );
  const outputs = job.progress.outputs ?? data?.outputs ?? [];
  return (
    <Card title="Answers" note="one per prompt, generated across the stages">
      {outputs.length === 0 ? (
        <Empty
          title="No answers yet"
          body="Each answer arrives when its prompt has finished generating, with its time to first token and tokens per second."
        />
      ) : (
        <ol className="space-y-3">
          {outputs.map((o) => (
            <li key={o.index} className="border-b border-[var(--line)] pb-3 last:border-0 last:pb-0">
              <p className="text-[12px] text-[var(--ink-3)]">{o.prompt}</p>
              <p className="mt-1 whitespace-pre-wrap text-[13px] leading-relaxed text-[var(--ink)]">
                {o.text.trimStart()}
              </p>
              <p className="num mt-1.5 text-[11px] text-[var(--ink-muted)]">
                {o.tokens} tokens · {o.tok_s.toFixed(1)} tok/s · first token {o.ttft_ms.toFixed(0)} ms
              </p>
            </li>
          ))}
        </ol>
      )}
    </Card>
  );
}

/** The artefact. Everything else on this page is telemetry about producing it.
 *
 *  Two files, because that is the pair PEFT loads: the weights and the config
 *  that says what they are. A partial set is not offered at all rather than
 *  offered with a caveat, because an adapter with a hole in it loads perfectly
 *  and behaves as the untouched base for the missing layers. */
function AdapterCard({ job }: { job: Job }) {
  const nodeColor = useNodeColor();
  const a = job.adapter;
  if (!a || a.expected.length === 0) return null;

  const redundant = a.redundant_groups ?? [];
  const averaged = job.sync?.enabled === true;
  const groups = a.groups ?? {};
  // Named rather than counted: an operator wants to know which machines spent
  // their evening on work nothing kept.
  const wasted = redundant.flatMap((g) => groups[String(g)] ?? []);
  // A pre-training job's artefact is the whole model, merged from every
  // stage's layers, not an adapter: PEFT cannot load it, and what describes it
  // is the model's own config.json, which the same endpoint serves for it.
  const full = job.mode === "pretrain";
  const file = full ? "model.safetensors" : "adapter_model.safetensors";
  const config = full ? "config.json" : "adapter_config.json";

  return (
    <Card
      title={full ? "Weights" : "Adapter"}
      note={`${job.model_name} · ${full ? "every weight, trained by this job" : "LoRA weights"}`}
      right={
        a.complete ? (
          <Chip tone="good">ready</Chip>
        ) : a.uploaded.length > 0 ? (
          <Chip tone="warn">
            {a.uploaded.length} of {a.expected.length} stages
          </Chip>
        ) : (
          <Chip>not saved yet</Chip>
        )
      }
      footer={
        !a.complete
          ? undefined
          : full
            ? "Every layer's weights under the model's own tensor names. Put both files in one directory: AutoModelForCausalLM.from_pretrained(\"./model\"), with the tokenizer of the model it was configured from."
            : "Load with PEFT: PeftModel.from_pretrained(base, \"./adapter\"). Put both files in one directory."
      }
    >
      {redundant.length > 0 && averaged && (
        // Groups that average hold the same weights at each outer step, so one
        // copy is the artefact and nothing was wasted: that is what the other
        // groups were for. Warned about here, a healthy run read as waste (U29).
        <p className="mb-3 text-[12px] leading-relaxed text-[var(--ink-2)]">
          Ran across {redundant.length + 1} data-parallel groups, averaged every{" "}
          <span className="num">{job.sync?.every}</span> steps, so each holds what all of them
          learned. Group <span className="num">{a.assembled_from}</span>&rsquo;s copy is the
          artefact.
        </p>
      )}
      {redundant.length > 0 && !averaged && (
        // Stated on the job, not only in the audit log. A pool that burned two
        // groups to produce one adapter should say so where the adapter is.
        <div className="mb-3 rounded-[3px] border border-[var(--warn)] bg-[var(--warn-soft)] px-3 py-2">
          <p className="text-[12px] text-[var(--ink)]">
            Ran across {redundant.length + 1} data-parallel groups. Group{" "}
            <span className="num">{a.assembled_from}</span> was assembled into the
            adapter; group{redundant.length > 1 ? "s" : ""}{" "}
            <span className="num">{redundant.join(", ")}</span> ran the same data
            redundantly.
          </p>
          <p className="mt-1 text-[11px] text-[var(--ink-muted)]">
            This job has no outer sync, so the groups never averaged: their weights
            diverged and only one can be the artefact.
            {wasted.length > 0 && <> Redundant: <span className="num">{wasted.join(", ")}</span>.</>}
          </p>
        </div>
      )}
      {a.complete ? (
        <div className="space-y-3">
          <div className="flex flex-wrap gap-2">
            <SaveButton primary url={`${V1}/jobs/${job.job_id}/adapter`} name={file} />
            <SaveButton url={`${V1}/jobs/${job.job_id}/adapter/config`} name={config} />
          </div>
          <Row label="Uploaded" value={`${compact(a.bytes)}B from ${a.uploaded.length} stages`} />
          {/* A trained adapter is served on top of its base, by name, wherever
              a model called that is loaded; nothing on the card said so (F28). */}
          {!full && (
            <div>
              <Copyable label="Ask for it as" text={`${job.model_name}:${job.job_id}`} />
              <p className="mt-1.5 text-[11px] leading-relaxed text-[var(--ink-muted)]">
                In Chat or through /v1, whenever a model named{" "}
                <span className="num">{job.model_name}</span> is being served.
              </p>
            </div>
          )}
        </div>
      ) : (
        <>
          <Span
            parts={a.expected.map((n) => ({
              key: n,
              size: 1,
              color: a.uploaded.includes(n) ? nodeColor(n) : "var(--surface-3)",
            }))}
          />
          <p className="mt-2.5 text-[12px] leading-relaxed text-[var(--ink-muted)]">
            {a.uploaded.length === 0
              ? "Each stage writes the weights for the layers it held when its run ends."
              : `Waiting on ${a.missing.join(", ")}. A partial adapter is not offered: it loads as the untouched base for the missing layers, which is a different model.`}
          </p>
        </>
      )}
    </Card>
  );
}

/** Stop a job that is still going. Everything terminal is left alone. */
function CancelJob({ job }: { job: Job }) {
  const owner = useOwner();
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  // Every state that is not over: `JobQueue.cancel` takes them all, and an
  // abandoned job asleep for days is the one D23 says an operator must be
  // able to end (U8).
  const stoppable = ["queued", "admitted", "planned", "running", "hibernating", "draining"]
    .includes(job.state);
  if (!stoppable) return null;

  async function cancel() {
    // A running job holds several GB of VRAM on somebody else's machine, and
    // before this existed the only way to stop one was killing processes by
    // hand on each node - which is how a card ended up needing a reset.
    // Why, kept in the job's record: the pilot's interventions were written
    // into a log by hand because the reason here was fixed in code (F1).
    const why = window.prompt(
      `Stop ${job.model_name}? Credits already earned are kept.\n\nWhy? It is kept in the job's record.`,
      "cancelled from the dashboard",
    );
    if (why === null) return;
    setBusy(true);
    setErr(null);
    try {
      const reason = encodeURIComponent(why.trim() || "cancelled from the dashboard");
      const r = await fetch(`${V1}/jobs/${job.job_id}?reason=${reason}`, {
        method: "DELETE",
        headers: authHeaders(),
      });
      if (r.status === 401) throw new Error(OWNER_ONLY);
      if (!r.ok) throw new Error(String(r.status));
      await mutate(`${V1}/jobs`);
      await mutate(jobUrl(job.job_id));
    } catch (e) {
      setErr(e instanceof Error ? e.message : "failed");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="flex items-center gap-2">
      {err && <span role="alert" className="text-[11px] text-[var(--crit)]">cancel failed: {err}</span>}
      <button type="button" onClick={() => void cancel()} disabled={busy || owner === false}
              title={owner === false ? OWNER_SHORT : undefined} className="btn btn-ghost">
        {busy ? "Stopping…" : "Cancel job"}
      </button>
    </div>
  );
}

/** Put a job rejected for an empty pool back to sleep at its frozen resume
 *  point, to wake when the pool can hold it (D24's way back). Offered only when
 *  the coordinator says it would act; the pilot week did it with `op.py` (F1). */
function ReviveJob({ job }: { job: Job }) {
  const owner = useOwner();
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  if (!job.revivable) return null;

  async function revive() {
    const why = window.prompt(
      `Revive ${job.model_name}? It sleeps at step ${job.resume_step} and wakes when the pool can hold it.\n\nWhy? It is kept in the job's record.`,
      "revived from the dashboard",
    );
    if (why === null) return;
    setBusy(true);
    setErr(null);
    try {
      const reason = encodeURIComponent(why.trim() || "revived from the dashboard");
      const r = await fetch(`${V1}/jobs/${job.job_id}/revive?reason=${reason}`, {
        method: "POST",
        headers: authHeaders(),
      });
      if (r.status === 401) throw new Error(OWNER_ONLY);
      if (!r.ok) {
        const body = await r.json().catch(() => null);
        throw new Error(typeof body?.detail === "string" ? body.detail : String(r.status));
      }
      await mutate(`${V1}/jobs`);
      await mutate(jobUrl(job.job_id));
    } catch (e) {
      setErr(e instanceof Error ? e.message : "failed");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="flex items-center gap-2">
      {err && <span role="alert" className="text-[11px] text-[var(--crit)]">revive failed: {err}</span>}
      <button type="button" onClick={() => void revive()} disabled={busy || owner === false}
              title={owner === false ? OWNER_SHORT : undefined} className="btn btn-ghost">
        {busy ? "Reviving…" : `Revive at step ${job.resume_step}`}
      </button>
    </div>
  );
}

/** One file of a job's artefact. A button rather than a link: the artefact is
 *  the owner's, and a link cannot carry their token. */
function SaveButton({ url, name, primary }: { url: string; name: string; primary?: boolean }) {
  const owner = useOwner();
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  return (
    <span className="flex flex-col gap-1">
      <button
        type="button"
        disabled={busy || owner === false}
        title={owner === false ? OWNER_SHORT : undefined}
        className={`btn ${primary ? "btn-primary" : "btn-ghost"} focusable`}
        onClick={() => {
          setBusy(true);
          setErr(null);
          download(url, name)
            .catch((e) => setErr(e instanceof Error ? e.message : "failed"))
            .finally(() => setBusy(false));
        }}
      >
        {busy ? "Saving…" : name}
      </button>
      {err && <span role="alert" className="max-w-[40ch] text-[11px] text-[var(--crit)]">{err}</span>}
    </span>
  );
}

export function JobDetail({ job }: { job: Job | undefined }) {
  const nodeColor = useNodeColor();
  const { data: credits } = useSWR<{ settled: boolean; entries: { node_id: string; credits: number; verified: boolean; kind: string }[] }>(
    job ? `${V1}/jobs/${job.job_id}/credits` : null,
    fetcher,
    { refreshInterval: every(5000) },
  );

  if (!job) {
    return (
      <Card title="Job">
        <Empty title="Nothing selected" body="Submit a job, or pick one from the queue." />
      </Card>
    );
  }

  const stages = job.plan?.assignments.flatMap((g) => g.stages) ?? [];
  const hasCurve = Object.keys(job.progress.losses).length > 0;

  return (
    <div className="space-y-4">
      <Card
        title={job.model_name}
        note={
          <>
            {job.job_id} ·{" "}
            {submitted(job) && <>{submitted(job)} ·{" "}</>}
            <Link href={`/runs/view/?job=${job.job_id}`} className="focusable underline-offset-2 hover:text-[var(--ink-2)] hover:underline">
              its public page
            </Link>
          </>
        }
        right={
          <div className="flex flex-wrap items-center gap-1.5">
            <CancelJob job={job} />
            <ReviveJob job={job} />
            <Chip>{job.layers} layers</Chip>
            {job.plan && <Chip>{job.plan.groups}G x {job.plan.stages_per_group}P</Chip>}
            {/* Which of D21's two workloads this is. Absent on a job planned
                before the field existed, which is a LoRA run over a frozen
                base - the same thing the default says. */}
            {job.mode === "generate" && <Chip>inference</Chip>}
            {job.mode === "pretrain" && (
              <Chip tone="warn">
                {job.init === "random" ? "from scratch" : "pretrain"}
              </Chip>
            )}
            {/* A recovered job is not a fresh one, and the curve above it spans
                both attempts. Saying so is the only way to read it correctly. */}
            {job.restarts > 0 && (
              <Chip tone="warn">
                recovered {job.restarts}x
              </Chip>
            )}
            <Chip tone={runState(job).tone}>{runState(job).label}</Chip>
          </div>
        }
      >
        {job.problem ? (
          <ProblemList problems={[job.problem]} className="mb-3" />
        ) : (
          // The latest thing said about the job, with its age: a rollback's
          // note stayed on a running job for hours and read as current.
          job.reason && (
            <p className="mb-3 text-[13px] text-[var(--ink-2)]">
              {job.reason}
              {!!job.reason_at && (
                <span className="num ml-1.5 text-[var(--ink-muted)]">{ago(Date.now() / 1000 - job.reason_at)}</span>
              )}
            </p>
          )
        )}
        {job.warnings.map((w) => (
          <p
            key={w}
            className="mb-2 border-l-2 border-[var(--warn)] pl-2.5 text-[12px] leading-relaxed text-[var(--ink-3)]"
          >
            {w}
          </p>
        ))}
        {job.restarts > 0 && job.resume_step >= 0 && (
          <p className="mb-3 border-l-2 border-[var(--warn)] pl-2.5 text-[12px] leading-relaxed text-[var(--ink-3)]">
            A machine went away and the job was re-planned onto what was left,
            resuming from step {job.resume_step}. Everything before that point was
            trained by a different set of stages, and the curve spans both.
          </p>
        )}
        {/* What the run actually is, in the terms the planner sized it in. A
            job that asked to pre-train from scratch and shows `lora` here is
            the bug this exists to make visible: `mode` once reached the Job and
            the trainer and nothing in between, so no submitted job could
            pre-train while every report about it looked ordinary. */}
        <RowPairs className="mt-1 mb-3">
          {job.mode && (
            <Row
              label="Workload"
              value={
                job.mode === "pretrain"
                  ? `full weights, ${job.init === "random" ? "from scratch" : "continued"}`
                  : job.mode === "generate"
                    ? "inference, served across the stages"
                    : "adapters over a frozen base"
              }
            />
          )}
          {job.dtype && <Row label="Precision" value={job.dtype} />}
          {job.mode === "pretrain" && job.optimizer && (
            <Row
              label="Optimiser"
              // 8-bit moments are 2 bytes a parameter against 8, which is the
              // difference between a run fitting the pool and not. Refused
              // rather than downgraded when bitsandbytes is missing.
              value={job.optimizer === "adamw8bit" ? "AdamW, 8-bit moments" : "AdamW"}
            />
          )}
          {job.boundary_codec === "int8" && job.mode !== "generate" && (job.plan?.stages_per_group ?? 0) > 1 && (
            // Said, because it is part of how the run was trained: every
            // activation and gradient between stages was rounded to 8 bits.
            <Row label="Between stages" value="int8, a scale per token" />
          )}
        </RowPairs>
        {stages.length > 0 && job.plan && <PlanBar groups={job.plan.assignments} layers={job.layers} />}
        {job.mode !== "generate" && job.plan && (
          <div className="mt-2 flex flex-wrap gap-x-5 gap-y-1 text-[11px] text-[var(--ink-3)]">
            {job.plan.assignments.map((group) => {
              const rate = job.progress.groups?.[String(group.group)]?.throughput;
              return (
                <span key={group.group} className="num">
                  Group {group.group}: {rate
                    ? `${rate.steps_s.toFixed(2)} step/s · ${rate.samples_s.toFixed(1)} samples/s · ${compact(rate.tokens_s)} tok/s`
                    : "waiting for steps"}
                </span>
              );
            })}
          </div>
        )}
        <OuterSync job={job} />
        {/* One stage a group has no boundary to describe. */}
        {job.plan && job.plan.stages_per_group > 1 && (
          <RowPairs className="mt-3">
            <Row label="Activation per boundary" value={`${compact(job.plan.activation_bytes)}B`} />
            <Row
              label="Slowest boundary"
              // Null rather than a number when links are unmeasured. Printing a
              // figure would imply the communication cost is known.
              value={
                job.plan.slowest_boundary_seconds === null
                  ? "unmeasured"
                  : `${job.plan.slowest_boundary_seconds.toFixed(3)} s`
              }
              tone={job.plan.slowest_boundary_seconds === null ? "warn" : "ink"}
            />
          </RowPairs>
        )}
      </Card>

      {job.serve ? (
        <Serving job={job} serve={job.serve} />
      ) : job.mode === "generate" ? (
        <Answers job={job} />
      ) : (
        <>
          <Card title="Loss" note={hasCurve ? undefined : "only the stage holding the head computes one"}>
            {hasCurve ? (
              <LossChart
                losses={job.progress.losses}
                evalLosses={job.progress.eval_losses}
              />
            ) : (
              <Empty
                title="No loss reported yet"
                body="Losses reach here the long way round: the trainer prints them, the supervisor forwards the lines it was already reading, and the orchestrator folds them into the job. Nothing polls a GPU."
              />
            )}
          </Card>

          <AdapterCard job={job} />
        </>
      )}

      {job.progress.stages.length > 0 && (
        <Card title="Stages" bodyClass="px-4 pb-3 pt-1">
          <StageTable job={job} />
        </Card>
      )}

      {credits?.entries?.length ? (
        <Card
          title="Settlement"
          note="D14: credit meters finished work, never time attached"
          right={
            credits.entries.some((e) => e.kind === "rejected") ? (
              <Chip tone="crit">spot-check failed</Chip>
            ) : credits.entries.every((e) => e.verified) ? (
              <Chip tone="good">corroborated</Chip>
            ) : (
              <Chip tone="warn">partly uncorroborated</Chip>
            )
          }
          footer={VERIFIED_MEANS}
        >
          {/* One row per machine and kind. A machine is paid at every
              settlement (each re-plan, wake and rollback), and the pilot's job
              listed one machine eleven times under one React key. */}
          {settled(credits.entries).map((e) => (
            <Row
              key={`${e.node_id}-${e.kind}`}
              label={
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2 w-2 rounded-[2px]" style={{ background: nodeColor(e.node_id) }} />
                  {e.node_id}
                  {e.kind === "rejected" ? (
                    <span className="overline text-[var(--crit)]">spot-check failed</span>
                  ) : (
                    <span className="overline">{e.kind}</span>
                  )}
                  {e.count > 1 && <span className="num text-[11px] text-[var(--ink-muted)]">{e.count} settlements</span>}
                  {!e.verified && e.kind !== "rejected" && (
                    <span className="overline text-[var(--warn)]">unverified</span>
                  )}
                </span>
              }
              value={e.kind === "rejected" ? "not paid" : e.credits.toFixed(6)}
              tone={e.kind === "rejected" ? "crit" : e.credits < 0 ? "hot" : "good"}
            />
          ))}
        </Card>
      ) : null}

      <Evaluation job={job} />
      <OnIt job={job} />
      <JobTimeline jobId={job.job_id} />
    </div>
  );
}

/** A machine's time on a job, as `GET /jobs/{id}/participants` keeps it. */
type Participant = {
  device_id: string | null;
  display_name: string;
  node_id: string;
  group_id: number;
  joined_at: number;
  left_at: number | null;
  here: boolean;
};

/** Which machines are on a job now and which were, and how fast the ones
 *  still on it go (F5). A job here is mostly made of machines that have left,
 *  and the coordinator kept who and when without any page reading it. A
 *  pipeline group steps together, so a machine's rate is its group's. */
function OnIt({ job }: { job: Job }) {
  const nodeColor = useNodeColor();
  const { data } = useSWR<{ participants: Participant[] }>(
    `${V1}/jobs/${job.job_id}/participants`, fetcher, { refreshInterval: every(15000) },
  );
  const all = data?.participants ?? [];
  if (all.length === 0) return null;
  // Here first, then the most recent to leave.
  const shown = [...all.filter((p) => p.here), ...all.filter((p) => !p.here).reverse()].slice(0, 20);
  return (
    <Card title="Machines on it" note="now and before, from each machine's sessions">
      <ul>
        {shown.map((p) => {
          const rate = p.here && job.mode !== "generate" ? job.progress.groups?.[String(p.group_id)]?.throughput : null;
          return (
            <li key={`${p.node_id}-${p.joined_at}`}
                className="grid grid-cols-[1fr_auto] items-baseline gap-x-3 border-b border-[var(--line)] py-2 last:border-0">
              <div className="min-w-0">
                <div className="flex flex-wrap items-center gap-x-2">
                  {/* A machine gone from the pool has no colour of its own:
                      it would borrow one a machine still here is drawn in. */}
                  <span className={`h-2 w-2 shrink-0 rounded-[2px] ${p.here ? "" : "border border-[var(--line-strong)]"}`}
                        style={p.here ? { background: nodeColor(p.node_id) } : undefined} />
                  <span className="text-[13px] text-[var(--ink)]">{p.display_name}</span>
                  {p.display_name !== p.node_id && <span className="text-[12px] text-[var(--ink-muted)]">{p.node_id}</span>}
                </div>
                <p className="mt-0.5 text-[12px] leading-relaxed text-[var(--ink-3)]">
                  Group {p.group_id} · {p.here ? (
                    <>here since <span className="whitespace-nowrap">{at(p.joined_at)}</span></>
                  ) : (
                    <>
                      <span className="whitespace-nowrap">{at(p.joined_at)}</span> to{" "}
                      <span className="whitespace-nowrap">{p.left_at ? at(p.left_at) : "the end of its session"}</span>
                    </>
                  )}
                </p>
              </div>
              <span className={`num text-[12px] ${p.here ? "text-[var(--ink-2)]" : "text-[var(--ink-muted)]"}`}>
                {rate ? `${Math.round(rate.steps_s * 3600).toLocaleString("en")} steps/h` : p.here ? "" : "Left"}
              </span>
            </li>
          );
        })}
      </ul>
      {all.length > shown.length && (
        <p className="mt-2 text-[12px] text-[var(--ink-muted)]">and {all.length - shown.length} earlier</p>
      )}
    </Card>
  );
}

type JobEvent = { at: number; was: string; kind: string; by: string; why: string };

/** What happened to a job and who did it, newest first (F2). The pilot week
 *  answered "why is it asleep" and "who revived it" from the audit log on the
 *  coordinator's disk. A run that rests every night has two events a day, so
 *  the card keeps the latest twenty and says how many came before. Jobs from
 *  before the timeline existed have none, and show no card. */
function JobTimeline({ jobId }: { jobId: string }) {
  const { data } = useSWR<{ job_id: string; events: JobEvent[] }>(
    `${V1}/jobs/${jobId}/timeline`, fetcher, { refreshInterval: every(15000) },
  );
  const events = data?.events ?? [];
  if (events.length === 0) return null;
  const shown = events.slice(-20).reverse();
  return (
    <Card title="What happened" note="from the coordinator's record, newest first">
      <ol className="space-y-2.5">
        {shown.map((e, i) => (
          <li key={`${e.at}-${i}`} className="grid grid-cols-[auto_1fr] gap-x-3 text-[13px]">
            <span className="num pt-px text-[12px] text-[var(--ink-muted)]">{at(e.at)}</span>
            <span className="min-w-0">
              <span className="text-[var(--ink)]">{eventWord(e)}</span>
              <span className="text-[var(--ink-3)]">, by {byWhom(e.by)}</span>
              {/* A job keeps its reason until something changes it, so the
                  same sentence came under three events in a row: it is said
                  where it was first given. */}
              {e.why && e.why !== (shown[i + 1] ?? events[events.length - shown.length - 1])?.why && (
                <span className="block text-[12px] leading-relaxed text-[var(--ink-3)] [overflow-wrap:anywhere]">{e.why}</span>
              )}
            </span>
          </li>
        ))}
      </ol>
      {events.length > shown.length && (
        <p className="mt-3 text-[12px] text-[var(--ink-muted)]">and {events.length - shown.length} earlier</p>
      )}
    </Card>
  );
}

const ENDED_EARLY = new Set(["failed", "rejected", "cancelled"]);

/** Which jobs the queue shows (F10). A pool's list is mostly runs that ended,
 *  and the one being watched was somewhere among them. */
const SHOWS = [
  { key: "all", label: "All", has: () => true, none: "" },
  { key: "live", label: "Live", has: (j: Job) => j.state !== "done" && !ENDED_EARLY.has(j.state), none: "Nothing is live." },
  { key: "done", label: "Finished", has: (j: Job) => j.state === "done", none: "Nothing has finished yet." },
  { key: "early", label: "Not finished", has: (j: Job) => ENDED_EARLY.has(j.state), none: "No job has failed, been refused or been cancelled." },
] as const;

export function JobQueue({
  selected, onSelect, max,
}: { selected: string | null; onSelect: (id: string) => void; max?: number }) {
  const { data, error } = useSWR<{ count: number; jobs: Job[] }>(`${V1}/jobs`, fetcher, {
    refreshInterval: every(2000),
  });
  const [show, setShow] = useState<(typeof SHOWS)[number]["key"]>("all");
  const all = [...(data?.jobs ?? [])].reverse();
  // The Desk's short queue is the newest few, whatever their state.
  const shows = max === undefined ? SHOWS.find((x) => x.key === show)! : SHOWS[0];
  const jobs = all.filter(shows.has).slice(0, max);

  return (
    <Card title="Queue" right={data ? <Chip>{data.count}</Chip> : null} bodyClass="space-y-2 p-3">
      {error && <p className="text-[13px] text-[var(--ink-muted)]">Cannot reach the coordinator</p>}
      {data?.jobs.length === 0 && (
        <Empty title="Nothing submitted" body="A job is planned from a few kilobytes of config.json." />
      )}
      {max === undefined && all.length > 0 && (
        <div role="group" aria-label="Show" className="flex flex-wrap gap-1 pb-1">
          {SHOWS.map((x) => (
            <button
              key={x.key} type="button" aria-pressed={show === x.key} onClick={() => setShow(x.key)}
              className={`focusable press rounded-[3px] border px-1.5 py-1 text-[11px] transition-colors ${
                show === x.key
                  ? "border-[var(--signal)] text-[var(--signal)]"
                  : "border-[var(--line)] text-[var(--ink-3)] hover:border-[var(--line-strong)] hover:text-[var(--ink-2)]"
              }`}
            >
              {x.label} <span className="num">{all.filter(x.has).length}</span>
            </button>
          ))}
        </div>
      )}
      {all.length > 0 && jobs.length === 0 && (
        <p className="px-1 text-[13px] text-[var(--ink-muted)]">{shows.none}</p>
      )}
      {jobs.map((j) => (
        <JobRow key={j.job_id} job={j} selected={selected === j.job_id} onSelect={() => onSelect(j.job_id)} />
      ))}
    </Card>
  );
}

/** Shared selection: the queue picks, the detail shows. Defaults to the newest
 *  job so the page is never empty when there is something to look at. A job
 *  picked that the list does not hold yet (just submitted) is shown as
 *  nothing rather than as another job, which the form beside it contradicted
 *  (U7).
 *
 *  The list carries a sketch of each curve and none of the answers (D12), so
 *  the job shown is its own record, which progress refreshes at once; the
 *  listed one stands in until that arrives. */
export function useSelectedJob(address = false): [Job | undefined, string | null, (id: string) => void] {
  const [picked, setPicked] = useState<string | null>(null);
  // With `address`, the job is in the page's address: it can be linked to and
  // survives a reload. Jobs always opened on the job it chose itself (F10).
  useEffect(() => {
    if (!address) return;
    const asked = new URLSearchParams(window.location.search).get("job");
    if (asked) setPicked(asked);
  }, [address]);
  const select = useCallback((id: string) => {
    setPicked(id);
    if (address) window.history.replaceState(null, "", `?job=${encodeURIComponent(id)}`);
  }, [address]);
  const { data } = useSWR<{ jobs: Job[] }>(`${V1}/jobs`, fetcher, { refreshInterval: every(2000) });
  const jobs = [...(data?.jobs ?? [])].reverse();
  // The newest job that is training, then the newest run in any state, then
  // the newest job: a model queued or served after a run hid that run's curve
  // under "Nothing training right now", training or resting for the night (U26).
  const id = picked ?? (
    jobs.find((j) => j.state === "running") ?? jobs.find((j) => j.mode !== "generate") ?? jobs[0]
  )?.job_id ?? null;
  const { data: whole, error } = useSWR<Job>(id ? jobUrl(id) : null, fetcher, {
    refreshInterval: every(2000),
  });
  const job = isGone(error) ? undefined
    : whole?.job_id === id ? whole : jobs.find((j) => j.job_id === id);
  return [job, id, select];
}
