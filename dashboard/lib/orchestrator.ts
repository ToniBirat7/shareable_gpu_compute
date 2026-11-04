// The `/api/v1` surface: workers, jobs, credits, and the loop that watches them.
//
// Separate from the inference-era endpoints the daemon also serves. They are a
// different surface on the same process and the two do not overlap at all.

// Same origin by default, proxied on to the orchestrator by the rewrite in
// `next.config.mjs`. That rewrite reads DAEMON_URL when the server starts;
// anything reached through NEXT_PUBLIC_* is inlined into the bundle when it is
// *built*, so an absolute default bakes one orchestrator's address into the
// build and a dashboard someone downloads can never be pointed at their own.
// It also meant every page called an origin the browser had to be given CORS
// for, and would have broken outright on https.
//
// The override stays for anyone who would rather talk to the orchestrator
// directly, and is the only case that needs CORS.
//
// The static export the coordinator serves from its own port (D36) is the
// third case: the API is the same origin, so the base is empty. A flag rather
// than an empty NEXT_PUBLIC_DAEMON_URL, because Next does not inline an empty
// value and the page then fell back to a proxy path nothing answers.
export const BASE =
  process.env.NEXT_PUBLIC_DAEMON_URL ??
  (process.env.NEXT_PUBLIC_DSCP_SAME_ORIGIN === "1" ? "" : "/api/daemon");
export const V1 = `${BASE}/api/v1`;
/** The served models, as an OpenAI client lists them. */
export const MODELS = `${BASE}/v1/models`;

/** The address an OpenAI client points its base URL at: this coordinator's
 *  /v1, whole, since that is what a person pastes into another program. */
export function openaiBase(): string {
  const root = BASE.startsWith("http") || typeof window === "undefined" ? BASE : window.location.origin + BASE;
  return `${root}/v1`;
}

// ── the pool owner's token ───────────────────────────────────────────────────
//
// Submitting, cancelling, the ledger and a job's artefact need the operator
// token once the orchestrator has one (`reference/API.md`, *Authentication*).
// The owner gets it into this browser with a link the coordinator prints
// (`coordinator link`): the token rides in the fragment, which a browser never
// sends to a server, so it reaches no access log and no proxy. It is kept in
// this browser only and sent as a header this page sets itself, never a cookie.
const OPERATOR_KEY = "dscp.operator";

export function operatorToken(): string | null {
  try {
    return window.localStorage.getItem(OPERATOR_KEY);
  } catch {
    return null;
  }
}

/** Take `#operator=<token>` off the address bar and keep it. Returns whether
 *  there was one. */
export function adoptOperatorLink(): boolean {
  const m = /^#operator=([0-9A-Za-z_-]{16,})$/.exec(window.location.hash);
  if (!m) return false;
  try {
    window.localStorage.setItem(OPERATOR_KEY, m[1]);
  } catch {
    return false;
  }
  window.history.replaceState(null, "", window.location.pathname + window.location.search);
  window.dispatchEvent(new Event(OPERATOR_EVENT));
  return true;
}

/** Said on `window` when this browser gains or drops the owner's token. */
export const OPERATOR_EVENT = "dscp-operator";

/** Sign out: forget the owner's token in this browser. */
export function forgetOperator(): void {
  try {
    window.localStorage.removeItem(OPERATOR_KEY);
  } catch {
    // Nothing kept, nothing to forget.
  }
  window.dispatchEvent(new Event(OPERATOR_EVENT));
}

export function authHeaders(): Record<string, string> {
  const token = typeof window === "undefined" ? null : operatorToken();
  return token ? { authorization: `Bearer ${token}` } : {};
}

/** What to say when the orchestrator answers 401 to something only the pool's
 *  owner may do. */
export const OWNER_SHORT = "Only the pool's owner can do this.";
export const OWNER_ONLY =
  "Only the pool's owner can do this. On the coordinating machine run `dscp coordinator link` and open the link it prints in this browser.";

/** Where a job stands, as one order every surface sorts and counts by: 0 is
 *  training, 1 resting or draining, 2 waiting to start, 3 over. The desktop
 *  counted queued, planned and draining jobs as running, and lost a resting
 *  one among the four most recent (U11). */
export function runRank(job: Pick<Job, "state">): number {
  switch (job.state) {
    case "running":
      return 0;
    case "hibernating":
    case "draining":
      return 1;
    case "planned":
    case "queued":
    case "admitted":
      return 2;
    default:
      return 3;
  }
}

/** Whether a fetcher's error says the thing is not there (404), rather than
 *  that the coordinator did not answer. Only the first is a verdict: a relay
 *  blip read as "no run with that id" and offered to forget a pairing (U9). */
export const isGone = (e: unknown): boolean => e instanceof Error && e.message === "404";

/** A job's own record without its answers, which a page watching it asked
 *  for again at every event: up to 256 of 32,000 characters (D12b). The
 *  answers are at `${jobUrl}/outputs`, asked for when their count changes. */
export const jobUrl = (id: string) => `${V1}/jobs/${encodeURIComponent(id)}?outputs=false`;

export const fetcher = (url: string) =>
  fetch(url, { headers: authHeaders() }).then((r) => {
    if (!r.ok) throw new Error(String(r.status));
    return r.json();
  });

/** `/health` as it answers: 503 carries the same body as 200, saying which
 *  check failed, so it is read rather than thrown as the fetcher would. */
export interface PoolHealth {
  status: "ok" | "degraded";
  checks: Record<string, { ok: boolean; detail?: string }>;
}
export const healthFetcher = (url: string): Promise<PoolHealth> =>
  fetch(url).then((r) => {
    if (r.status !== 200 && r.status !== 503) throw new Error(String(r.status));
    return r.json();
  });

/** What a degraded pool says is wrong, in the words of its first failing check. */
export function healthProblem(h: PoolHealth | undefined): string | null {
  if (!h || h.status === "ok") return null;
  const [name, check] = Object.entries(h.checks).find(([, c]) => !c.ok) ?? ["", undefined];
  return name ? `${name}: ${check?.detail || "not working"}` : "degraded";
}

/** Save an operator-only file through a plain link, which the browser streams
 *  to disk. A link cannot carry the token, so the file used to be fetched
 *  with it and read whole into the tab first, gigabytes for a pre-trained
 *  model (U39); now the token buys a ticket for this one path, good for a few
 *  minutes, and the link carries that. */
export async function download(url: string, name: string): Promise<void> {
  const link = new URL(url, location.href);
  const r = await fetch(`${V1}/tickets`, {
    method: "POST",
    headers: { ...authHeaders(), "content-type": "application/json" },
    body: JSON.stringify({ path: link.pathname }),
  });
  if (r.status === 401) throw new Error(OWNER_ONLY);
  if (!r.ok) throw new Error(`the download answered ${r.status}`);
  link.searchParams.set("ticket", (await r.json()).ticket);
  const a = document.createElement("a");
  a.href = link.href;
  a.download = name;
  a.click();
}

/** D13's continuous suspicion, not a boolean. Only `healthy` is dispatchable. */
export type Health = "healthy" | "suspect" | "draining" | "yielded" | "migrating" | "unknown";

export interface Worker {
  node_id: string;
  tier: number;
  /** Eligible hardware may be suggested to the owner, but never promotes itself. */
  anchor_suggestion: boolean;
  vram_free_gb: number;
  vram_total_gb: number;
  /** Its disk as `dscp storage` shows it there; null until it has measured. */
  storage?: import("@/components/storage").StorageReport | null;
  /** What that machine says is wrong with it now; empty when nothing is. */
  problems?: import("@/components/problems").Problem[];
  /** The release it runs. A pool runs one. */
  version?: string;
  /** Its link to the coordinator in MB/s, from its own sync uploads; null
   *  until it has sent one big enough to time. */
  uplink_mb_s?: number | null;
  gpu_name: string;
  compute_capability: string;
  host: string;
  port: number;
  health: Health;
  /** Which of D18's guards fired (#35). Empty unless `health` is `yielded`. */
  yield_reason: string;
  dispatchable: boolean;
  phi: number;
  seconds_since_heartbeat: number;
  /** Why it has no work, one of `jobs.IDLE_REASONS`; null while it holds a
   *  stage (F20). Words for it: `idleWhy` in lib/words.ts. */
  idle_reason?: string | null;
}

export interface Fleet {
  count: number;
  dispatchable: number;
  unmeasured_links: number;
  workers: Worker[];
  /** Machines turned away at the door in the last hour. Empty for anyone but
   *  the pool's owner. */
  refused?: (import("@/components/problems").Problem & {
    name: string; address: string; at: number; tries: number;
  })[];
}

export interface StageProgress {
  node_id: string;
  group: number;
  stage: number;
  state: string;
  step: number;
  steps: number | null;
  ms: number;
  vram_mb: number;
  peak_vram_mb: number;
  wall_s: number;
  bytes_sent: number;
  bytes_received: number;
  error: string;
  microbatches: number;
  tokens_per_step: number;
  /** Which path each of this stage's links took, by side. Absent from an
   *  orchestrator older than this field. */
  links?: Record<string, StageLink>;
  /** D35: optimizer updates beyond one a step, and seconds spent waiting at
   *  outer-sync barriers. Absent from an older orchestrator. */
  updates_extra?: number;
  sync_wait_s?: number;
  /** Outer syncs this stage gave up on and trained past alone, and why. */
  sync_failures?: number;
  sync_error?: string;
}

export interface StageLink {
  role?: string;
  peer?: string;
  via?: string;
  link_local: boolean;
}

export interface GeneratedOutput {
  index: number;
  node_id: string;
  prompt: string;
  text: string;
  tokens: number;
  ttft_ms: number;
  tok_s: number;
}

/** One pipeline boundary, both ends' view merged by the orchestrator. */
export interface Boundary {
  group: number;
  boundary: number;
  nodes: { upstream?: string; downstream?: string };
  via: string;
  cable: boolean;
  /** Both ends encrypt what crosses it. False from a machine whose runtime has no cipher. */
  sealed: boolean;
}

export interface LossCurve {
  stride: number;
  last_step: number;
  points: { step: number; loss: number }[];
}

export interface GroupThroughput {
  steps_s: number;
  samples_s: number;
  tokens_s: number;
}

export interface PlanStage {
  node_id: string;
  layers: [number, number];
  holds_embedding: boolean;
  holds_head: boolean;
  bytes_required: number;
}

export interface AdapterStatus {
  expected: string[];
  uploaded: string[];
  missing: string[];
  bytes: number;
  complete: boolean;
  // Which data-parallel group became the artefact, and which ones did the same
  // work for nothing. Nothing all-reduces yet, so a second group trains the
  // same data and its adapter diverges - only one can be the artefact, and the
  // waste should be visible rather than inferred from a stage count.
  groups?: Record<string, string[]>;
  assembled_from?: number | null;
  redundant_groups?: number[];
}

export interface SyncStatus {
  enabled: boolean;
  // Present only when enabled. An orchestrator with no store reports the job's
  // sync as off, because there is nowhere to keep global weights.
  every?: number;
  outer_step?: number;
  groups?: number[];
  // RMS of the last pseudo-gradient: how far the groups had drifted apart.
  // Null before the first outer step closes.
  drift?: number | null;
  // By group id, the stages that have not uploaded for the current step.
  waiting_for?: Record<string, string[]>;
  // D35: optimizer updates per step, by group id, set at each close. Absent
  // until the first close has measured the groups, which means 1.
  rates?: Record<string, number>;
}

export interface Job {
  job_id: string;
  /** Why it cannot be placed, as the catalogue says it; null when it can. */
  problem?: import("@/components/problems").Problem | null;
  model_name: string;
  // D21's two workloads. `lora` adapts a frozen base; `pretrain` trains the
  // stage's own blocks, and `init: random` is what makes it from scratch.
  // Absent on a job planned before these existed, which is `lora`/`pretrained`.
  mode?: "lora" | "pretrain" | "generate";
  /** A served model (`mode: generate`, kept loaded to answer requests): how
   *  many conversations it holds at once, each up to `context` tokens. Null
   *  for every other job; absent from a coordinator older than U38. */
  /** A served model's shape, and its load now (F11). */
  serve?: { slots: number; context: number; answering?: number; waiting?: number } | null;
  /** Rejected with its resume point frozen: the operator can put it back to
   *  sleep there (D24's way back, `POST /jobs/{id}/revive`). */
  revivable?: boolean;
  /** When it was submitted (unix s), and the credit account it bills; null
   *  for an anonymous job (F10). */
  submitted_at?: number;
  submitter?: string | null;
  init?: "pretrained" | "random";
  optimizer?: "adamw" | "adamw8bit";
  // D32. What a training boundary sends; absent on a job planned before it.
  boundary_codec?: "none" | "int8";
  dtype?: string;
  // `draining` and `hibernating` are D23: an empty pool is a state, not a
  // failure. They are in this union because the decision is locked and the
  // contract is settled, so the surface renders them correctly the day the
  // orchestrator starts sending them rather than falling through to "queued".
  state:
    | "queued" | "admitted" | "planned" | "rejected"
    | "running" | "draining" | "hibernating"
    | "done" | "failed" | "cancelled";
  reason: string;
  /** When `reason` was said, in seconds since the epoch; 0 when not known. */
  reason_at?: number;
  warnings: string[];
  layers: number;
  /** How long the run is meant to be. Absent from an orchestrator older than
   *  this field, which is why every reader treats 0 as "not known yet". */
  steps?: number;
  restarts: number;
  resume_step: number;
  /** Finished-job held-out evaluation, absent on older orchestrators. */
  eval_loss?: number | null;
  eval_perplexity?: number | null;
  eval_accuracy?: number | null;
  eval_benchmarks?: {
    micro_eval?: {
      accuracy: number;
      correct: number;
      total: number;
      by_benchmark: Record<string, { accuracy: number; correct: number; total: number }>;
    };
  };
  eval_unavailable?: string | null;
  /** When it went to sleep, seconds since the epoch; 0 unless it is hibernating. */
  asleep_since?: number;
  /** Groups sitting out the open outer step (D33), the outer steps each has
   *  missed in a row, and how many it may before it is let go. */
  excused_groups?: number[];
  group_missed_syncs?: Record<string, number>;
  max_missed_syncs?: number;
  /** True in `GET /jobs`: each curve is a sketch, and there are no answers. */
  listed?: boolean;
  progress: {
    stages: StageProgress[];
    groups?: Record<string, { throughput: GroupThroughput | null }>;
    losses: Record<string, LossCurve>;
    // Held out, and kept separate from the training curve. They are measured on
    // different data at different frequencies, and the only reason to have both
    // is to compare them.
    eval_losses?: Record<string, LossCurve>;
    boundaries?: Boundary[];
    /** A `generate` job's answers, one per prompt, in prompt order; absent
     *  from `jobUrl`'s answer, which leaves them out (D12b). */
    outputs?: GeneratedOutput[];
    /** How many answers there are, with or without them. */
    output_count?: number;
  };
  adapter: AdapterStatus;
  sync?: SyncStatus;
  plan?: {
    groups: number;
    stages_per_group: number;
    activation_bytes: number;
    slowest_boundary_seconds: number | null;
    assignments: { group: number; stages: PlanStage[] }[];
  };
}

export interface Balance {
  node_id: string;
  balance: number;
  verified_credits: number;
  flops: number;
  microbatches: number;
  entries: number;
  /** Settlements this node was paid nothing for, its spot-check failed (#33).
   *  Absent from a coordinator older than U32. */
  refused?: number;
}

/** What "verified" means on a credit, said one way on every page. It was said
 *  three: "nothing recomputes anything yet" on two, while spot-checks did, and
 *  "spot-checked and confirmed" on /me, of a step count (U32). */
export const VERIFIED_MEANS =
  "Verified means the stage's step count matched the group that ran beside it in lockstep, " +
  "and each stage is paid its group's median. Where the pool spot-checks the arithmetic, a " +
  "sampled step is recomputed on another machine, and a stage whose step does not match is " +
  "paid nothing for that job.";

export interface CreditEntry {
  entry_id: string;
  job_id: string;
  node_id: string;
  // `rejected`: a stage whose arithmetic spot-check failed, paid nothing for
  // the job (#33). Not in this union, it was drawn as an ordinary green 0.
  kind: "earned" | "spent" | "rejected";
  flops: number;
  microbatches: number;
  credits: number;
  verified: boolean;
  at: number;
}

/** When machines were attached, and what that works out to per day.
 *
 *  `attended` is null when nothing has been recorded yet, which is not the same
 *  as zero: a pool with no sessions has an unknown duty cycle, and a caller
 *  that cannot tell those apart draws a chart of a pool that never turns up. */
export interface Attendance {
  sessions: {
    session_id: string;
    node_id: string;
    tier: number;
    gpu_name: string;
    started_at: number;
    ended_at: number | null;
    end_reason: string;
  }[];
  window_h: number;
  /** How long the pool has been watched inside the window: the span the
   *  attendance is a share of. */
  observed_h: number;
  attended: { hours_per_day: number; machines: number; by_node: Record<string, number> } | null;
}

export interface DispatcherStatus {
  running: boolean;
  interval_s: number;
  stall_after_s: number;
  start_within_s: number;
  ticks: number;
  max_restarts: number;
  last: {
    planned: string[];
    replanned: string[];
    recovered: { job_id: string; reason: string }[];
    failed: { job_id: string; reason: string }[];
    // D23. Neither a recovery nor a failure: a room emptying, and filling.
    hibernated?: { job_id: string; reason: string }[];
    woke?: { job_id: string; reason: string }[];
    draining?: { job_id: string; reason: string }[];
  };
  evacuation_window_s?: number;
  gateway?: string | null;
}

// ───────────────────────── presentation ─────────────────────────

export const CAT = [
  "var(--cat-1)", "var(--cat-2)", "var(--cat-3)", "var(--cat-4)",
  "var(--cat-5)", "var(--cat-6)", "var(--cat-7)", "var(--cat-8)",
];

/** Steps a job has done, out of its total: a stage's `step` is the last it
 *  finished, from 0. A finished job has done its total, and a running one is
 *  never shown past it (a stage's record can read beyond it; the job page is
 *  where that is diagnosed, not a summary row). Zero total means not known. */
export function stepsDone(job: Job): { done: number; total: number } {
  const total = job.steps ?? 0;
  // The slowest stage, as a run's own page counts (`metrics`): the run is
  // where its slowest participant is. The fastest, here, put the Jobs page
  // ahead of the run page for the same job (U22).
  const stages = job.progress.stages;
  const ran = stages.length ? Math.max(0, Math.min(...stages.map((s) => s.step + 1))) : 0;
  if (!total) return { done: ran, total };
  return { done: job.state === "done" ? total : Math.min(ran, total), total };
}

function slotOf(nodeId: string): number {
  let h = 0;
  for (let i = 0; i < nodeId.length; i++) h = (h * 31 + nodeId.charCodeAt(i)) >>> 0;
  return h % CAT.length;
}

/** One colour per node, stable across every view, given the pool's machines.
 *
 *  Stable because the same machine appears on the fleet page, in a plan bar and
 *  in the ledger, and a colour that means `lab-b` in one place and `lab-d` in
 *  another is worse than no colour at all. Derived from the id rather than from
 *  position for the same reason: position changes when someone joins.
 *
 *  Chosen for the pool together, not for each id alone: hashing eight colours
 *  gives two machines the same one time in eight, and the pilot's two did, so
 *  its ledger drew both shares as one bar. Each takes the slot its id hashes
 *  to, or the next free one, in the order of the ids; up to eight machines
 *  never share a colour, and one joining moves another only when both want the
 *  same slot. An id outside the pool (a departed machine in the ledger) keeps
 *  its own slot. Every view passes the same list: the fleet. */
export function nodeColors(pool: string[]): (nodeId: string) => string {
  const slots = new Map<string, number>();
  const taken = new Set<number>();
  for (const id of Array.from(new Set(pool)).sort()) {
    let s = slotOf(id);
    for (let i = 0; i < CAT.length && taken.has(s); i++) s = (s + 1) % CAT.length;
    slots.set(id, s);
    taken.add(s);
  }
  return (nodeId) => CAT[slots.get(nodeId) ?? slotOf(nodeId)];
}

type Tone = "good" | "warn" | "crit" | "signal" | "hot" | "neutral";

export function healthTone(h: Health): Tone {
  if (h === "healthy") return "good";
  // Yielding and roaming are not failures (D13), so they must not look like one.
  if (h === "yielded" || h === "migrating") return "warn";
  if (h === "draining" || h === "unknown") return "crit";
  return "hot";
}

export const gb = (n: number, d = 1) => `${n.toFixed(d)} GB`;

/** What a job may actually be planned onto.
 *
 *  Only dispatchable machines. Summing every card that ever registered reads as
 *  capacity and is not: a node the detector has moved to draining is not going
 *  to be given a stage, and a headline number that counts it promises hardware
 *  the planner will refuse to use. */
export const poolable = (workers: Worker[]) =>
  workers.reduce((a, w) => a + (w.dispatchable ? w.vram_free_gb : 0), 0);

/** "NVIDIA GeForce RTX 3060 Laptop GPU" is mostly vendor. The model is the
 *  identifying part, and the prefix costs the compute capability its space. */
export const shortGpu = (name: string) =>
  name.replace(/^NVIDIA\s+/i, "").replace(/\s*GeForce\s*/i, "").trim();

export function compact(n: number): string {
  const a = Math.abs(n);
  if (a >= 1e15) return `${(n / 1e15).toFixed(2)}P`;
  if (a >= 1e12) return `${(n / 1e12).toFixed(2)}T`;
  if (a >= 1e9) return `${(n / 1e9).toFixed(2)}G`;
  if (a >= 1e6) return `${(n / 1e6).toFixed(1)}M`;
  if (a >= 1e3) return `${(n / 1e3).toFixed(1)}k`;
  return String(Math.round(n * 100) / 100);
}

/** A link's throughput, with a decimal where whole megabytes would say 0: a
 *  relay measures 0.2 MB/s, and "0 MB/s" reads as no link at all. */
export function throughput(mb: number): string {
  if (mb >= 1000) return `${(mb / 1000).toFixed(1)} GB/s`;
  if (mb < 0.1) return `${(mb * 1000).toFixed(0)} KB/s`;
  return `${mb >= 10 ? mb.toFixed(0) : mb.toFixed(1)} MB/s`;
}

export function ago(seconds: number): string {
  if (seconds < 90) return `${Math.round(seconds)}s ago`;
  if (seconds < 5400) return `${Math.round(seconds / 60)}m ago`;
  return `${Math.round(seconds / 3600)}h ago`;
}

// ───────────────────────── a device, and what it did (D24) ─────────────────────────
//
// `node_id` is a label somebody typed into an environment file. `device_id` is
// `blake2b(public_key)` and is the thing a session, a credit and an hour
// attached actually hang off - so every participant surface is keyed by it.
//
// The **fingerprint is deliberately not here**. It is a stable cross-context
// identifier for somebody's personal machine, and the orchestrator does not put
// it in any of these replies.

export interface DeviceSession {
  session_id: string;
  node_id: string;
  started_at: number;
  /** null while the machine is still attached. */
  ended_at: number | null;
  end_reason: string;
  tier: number;
  gpu_name: string;
  seconds: number;
  jobs: { job_id: string; group_id: number; joined_at: number; left_at: number | null }[];
}

export interface DeviceTotals {
  sessions: number;
  attached_seconds: number;
  credits: number;
  verified_credits: number;
  jobs: number;
}

export interface Device {
  device_id: string;
  node_id: string;
  /** What its holder called it, falling back to the node label. */
  display_name: string;
  tier: number;
  gpu_name: string;
  vram_total_mb: number;
  first_seen: number;
  last_seen: number;
  /** Turned away by the pool's owner: it cannot join until they admit it. */
  refused?: boolean;
  /** The live session, or null when the machine is not attached. Null is an
   *  answer, which is why the orchestrator sends the key either way. */
  session?: DeviceSession | null;
  totals?: DeviceTotals;
  /** What it is doing now: the fleet's view of its node. Null when the
   *  orchestrator has not heard from it since it started. */
  live?: DeviceLive | null;
}

export interface DeviceLive {
  health: Health;
  yield_reason: string;
  /** The run it holds a stage of, or null when it is waiting for one. */
  job_id: string | null;
}

export interface DeviceList {
  count: number;
  devices: Device[];
}

export interface DeviceSessions {
  device_id: string;
  count: number;
  sessions: DeviceSession[];
}

/** Where a paired browser remembers which device it is looking at.
 *
 *  `localStorage` and not a cookie: the pairing grants no authority - claiming a
 *  code associates a browser with a device that has already enrolled and lets it
 *  read facts that `GET /devices` publishes anyway - so there is nothing here
 *  worth sending to the server on every request.
 */
export const PAIRED_KEY = "dscp.device";

export function pairedDevice(): string | null {
  if (typeof window === "undefined") return null;
  try {
    return window.localStorage.getItem(PAIRED_KEY);
  } catch {
    // Private browsing, or storage turned off. Not being able to remember is a
    // reason to ask again, not to fail.
    return null;
  }
}

export function rememberDevice(id: string): void {
  try {
    window.localStorage.setItem(PAIRED_KEY, id);
  } catch {
    /* the page still works, it just forgets */
  }
}

export function forgetDevice(): void {
  try {
    window.localStorage.removeItem(PAIRED_KEY);
  } catch {
    /* nothing to do */
  }
}

/** How long a session ran, in words a person uses about their own afternoon. */
export function duration(seconds: number): string {
  if (seconds < 60) return `${Math.round(seconds)}s`;
  if (seconds < 3600) return `${Math.round(seconds / 60)}m`;
  const h = Math.floor(seconds / 3600);
  const m = Math.round((seconds % 3600) / 60);
  return m ? `${h}h ${m}m` : `${h}h`;
}
