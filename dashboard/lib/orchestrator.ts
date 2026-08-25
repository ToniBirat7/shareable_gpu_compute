// The `/api/v1` surface: workers, jobs, and what a running job reports.
//
// Separate from the inference-era endpoints the other components use. Those are
// a different surface on the same daemon, and the two do not overlap at all.

export const BASE = process.env.NEXT_PUBLIC_DAEMON_URL ?? "http://localhost:8000";
export const V1 = `${BASE}/api/v1`;

export const fetcher = (url: string) =>
  fetch(url).then((r) => {
    if (!r.ok) throw new Error(`${r.status}`);
    return r.json();
  });

/** D13's continuous suspicion, not a boolean. Only `healthy` is dispatchable. */
export type Health =
  | "healthy"
  | "suspect"
  | "draining"
  | "yielded"
  | "migrating"
  | "unknown";

export interface Worker {
  node_id: string;
  tier: number;
  vram_free_gb: number;
  vram_total_gb: number;
  gpu_name: string;
  compute_capability: string;
  host: string;
  port: number;
  health: Health;
  dispatchable: boolean;
  phi: number;
  seconds_since_heartbeat: number;
}

export interface Fleet {
  count: number;
  dispatchable: number;
  unmeasured_links: number;
  workers: Worker[];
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
}

export interface LossCurve {
  stride: number;
  last_step: number;
  points: { step: number; loss: number }[];
}

export interface Job {
  job_id: string;
  model_name: string;
  state: "queued" | "admitted" | "planned" | "rejected" | "running" | "done" | "failed";
  reason: string;
  warnings: string[];
  layers: number;
  progress: { stages: StageProgress[]; losses: Record<string, LossCurve> };
  plan?: {
    groups: number;
    stages_per_group: number;
    activation_bytes: number;
    slowest_boundary_seconds: number | null;
    assignments: {
      group: number;
      stages: {
        node_id: string;
        layers: [number, number];
        holds_embedding: boolean;
        holds_head: boolean;
        bytes_required: number;
      }[];
    }[];
  };
}

/** Colour by what the state means for the job, not by whether it sounds bad. */
export function stateVariant(
  state: Job["state"]
): "default" | "secondary" | "destructive" | "outline" {
  if (state === "failed" || state === "rejected") return "destructive";
  if (state === "running") return "default";
  if (state === "done") return "outline";
  return "secondary";
}

export function healthVariant(h: Health): "default" | "secondary" | "destructive" | "outline" {
  if (h === "healthy") return "default";
  // Yielding and roaming are not failures (D13), so they must not look like one.
  if (h === "yielded" || h === "migrating") return "secondary";
  if (h === "draining" || h === "unknown") return "destructive";
  return "outline";
}

export function gb(n: number, decimals = 1) {
  return `${n.toFixed(decimals)} GB`;
}
