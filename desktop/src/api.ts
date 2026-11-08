// Everything the page asks for, in one place (D31).
//
// Inside the app every call is a Tauri command: the Rust side reads the agent's
// `status.json`, touches its request files, and makes the orchestrator's GETs
// itself - so the page needs no CORS, holds no credential, and cannot be pointed
// at anything but `/api/v1`. In a browser (`npm run dev`, for building and
// checking the UI) the same calls go to the Vite dev bridge, which reads the
// same files. There is no third path.

import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";

export const inApp = typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;

/** What `worker/src/status.rs` publishes, plus two things only the app knows. */
export interface LocalStatus {
  schema: number;
  version: string;
  /** The version this agent ran before it aligned itself to the pool's, at this start. */
  aligned_from?: string;
  pid: number;
  started_at: number;
  updated_at: number;
  node_id: string;
  device_id: string;
  orchestrator: string;
  tier: number;
  state: "starting" | "idle" | "training" | "paused" | "yielded" | "offline" | "stopped";
  connected: boolean;
  last_contact: number;
  yielded: boolean;
  yield_reason: string;
  stopped: boolean;
  job: {
    job_id: string; model: string; mode: string; group: number;
    stage: number; total_stages: number; layers: [number, number]; started_at: number;
  } | null;
  /** The job before, once one has ended (F19). Absent from an older worker. */
  last_job?: LastJob | null;
  gpu_name: string;
  vram_total_gb: number;
  vram_free_gb: number;
  interfaces: { addr: string; kind: string; iface: string; mbps: number }[];
  pairing: { code: string; expires_at: number } | null;
  /** What is wrong, from the one catalogue. Absent from a worker before the list. */
  problems?: import("@dash/components/problems").Problem[];
  /** The same as one string, which is all an older worker writes. */
  problem: string;
  /** What `dscp storage` prints, measured every few minutes; null before the first. */
  storage?: import("@dash/components/storage").StorageReport | null;
  /** A download the job in hand waits on (F22); `total` is null while the size
   *  is not known. Absent or null otherwise. */
  fetching?: { kind: "model" | "dataset"; model: string; bytes: number; total: number | null } | null;
  /** The agent's answer to the last "Free N GB": what it gave back, or why not. */
  cleared?: { bytes: number; error: string; at: number } | null;
  /** The runtime this agent builds before it joins, by step; absent or null otherwise. */
  runtime_build?: { phase: string; step: number; steps: number; started_at: number } | null;
  /** When the owner's pause ends by itself (F17), from the app's own pause
   *  file; absent for a pause until resumed. */
  paused_until?: number;
  /** Written recently by a live agent. A stale file is a dead agent's last word. */
  fresh: boolean;
  /** This app started the agent, so quitting it stops sharing. */
  managed: boolean;
}

/** The job this machine held last, and how its part in it ended. */
export interface LastJob {
  job_id: string;
  model: string;
  mode: string;
  /** Steps this machine ran of it. */
  steps: number;
  ended: "finished" | "cancelled" | "failed" | "released" | "stepped-aside" | "stopped";
  started_at: number;
  ended_at: number;
}

export interface Settings {
  orchestrator: string;
  web_url: string;
  node_name: string;
  enrolment_secret: string;
  vram_limit_gb: number | null;
  manage_agent: boolean;
}

async function dev<T>(path: string): Promise<T> {
  const r = await fetch(`/__dev/${path}`, { headers: { "x-dscp-dev": "1" } });
  const body = await r.json();
  if (!r.ok) throw new Error(body.error ?? String(r.status));
  return body as T;
}

/** Why this machine lends no GPU (`no-nvidia-here`, D40), or null when it can. */
export const cannotLend = (): Promise<import("@dash/components/problems").Problem | null> =>
  inApp ? invoke<import("@dash/components/problems").Problem | null>("cannot_lend") : dev("lend");

export const localStatus = (): Promise<LocalStatus | null> =>
  inApp ? invoke<LocalStatus | null>("local_status") : dev<LocalStatus>("status").catch(() => null);

/** Pause for an hour, until tomorrow morning, or until resumed; or resume.
 *  When it ends is worked out on the Rust side, on this machine's clock. */
export type PauseSpan = "hour" | "tomorrow";

export const setPaused = (paused: boolean, span?: PauseSpan): Promise<unknown> =>
  inApp ? invoke("set_paused", { paused, span: span ?? null })
        : dev(`pause?on=${paused ? 1 : 0}${span ? `&span=${span}` : ""}`);

export const requestPairing = (): Promise<unknown> =>
  inApp ? invoke("request_pairing") : dev("pair");

/** Ask the agent to empty its downloads, as `dscp storage clear` does (F22). */
export const freeSpace = (): Promise<unknown> =>
  inApp ? invoke("free_space") : dev("free");

/** A GET under the orchestrator's `/api/v1`, e.g. `api("workers")`. */
export const api = <T>(path: string): Promise<T> =>
  inApp ? invoke<T>("api_get", { path }) : dev<T>(`api/${path}`);

export const getSettings = (): Promise<Settings> =>
  inApp ? invoke<Settings>("get_settings") : dev<Settings>("settings");

export const saveSettings = (settings: Settings): Promise<unknown> =>
  inApp ? invoke("save_settings", { settings }) : Promise.resolve();

/** What `dscp join` recorded (D36). Nothing in it is secret. */
export interface JoinedPool {
  pool_id: string;
  name: string;
  bases: string[];
  node_id: string;
  tier: number;
}

export const getPool = (): Promise<JoinedPool | null> =>
  inApp ? invoke<JoinedPool | null>("get_pool") : dev<JoinedPool | null>("pool");

/** Whether there is a pool to work for, joined or set by hand (S10). */
export const hasPool = (): Promise<boolean> =>
  inApp ? invoke<boolean>("has_pool") : dev<boolean>("has-pool");

/** Join from a pasted link, or a code and the coordinator's address, or a
 *  code and the pool the person said yes to (`pool`, from `discoverPool`). */
export const joinPool = (link: string, at: string, pool = ""): Promise<JoinedPool> =>
  inApp
    ? invoke<JoinedPool>("join_pool", { link, at, pool })
    : dev<JoinedPool>(`join?link=${encodeURIComponent(link)}&at=${encodeURIComponent(at)}&pool=${encodeURIComponent(pool)}`);

/** What this network leads to (`dscp discover`, S4): a pool proven by its key,
 *  shown by its name and four words, or why nothing was found. */
export type Discovered =
  | { found: true; source: string; pool_id: string; name: string; words: string }
  | { found: false; why: string };

export const discoverPool = (): Promise<Discovered> =>
  inApp ? invoke<Discovered>("discover_pool") : dev<Discovered>("discover");

/** A `dscp://` join link the app was opened with, once; null when there is none. */
export const takeOffered = (): Promise<string | null> =>
  inApp
    ? invoke<string | null>("take_offered")
    // In a browser, `?offer=<link>` stands in for a link the app was opened with.
    : Promise.resolve(new URLSearchParams(window.location.search).get("offer"));

/** Called with each join link opened while the window is up. Returns the unsubscribe. */
export async function onOffered(then: (link: string) => void): Promise<() => void> {
  if (!inApp) return () => {};
  // Static, as `parts.tsx` has it: a dynamic import of a module also imported
  // statically moves nothing into another chunk, and Vite says so each build.
  return listen<string>("join-offered", (e) => then(e.payload));
}

export const leavePool = (): Promise<unknown> =>
  inApp ? invoke("leave_pool") : dev("leave");

export const startAgent = (): Promise<unknown> =>
  inApp ? invoke("start_agent") : Promise.resolve();

/** Restart the agent this app runs (F21); refused for one it does not. */
export const restartAgent = (): Promise<unknown> =>
  inApp ? invoke("restart_agent") : dev("restart");

/** The last lines of the agent's own output since it last started (F21). */
export const agentLog = (): Promise<string> =>
  inApp ? invoke<string>("agent_log") : dev<{ log: string }>("log").then((r) => r.log);

export async function openUrl(url: string): Promise<void> {
  if (inApp) {
    const { openUrl: open } = await import("@tauri-apps/plugin-opener");
    await open(url);
  } else {
    window.open(url, "_blank", "noopener");
  }
}

export async function autostart(want?: boolean): Promise<boolean> {
  if (!inApp) return false;
  const a = await import("@tauri-apps/plugin-autostart");
  if (want !== undefined) await (want ? a.enable() : a.disable());
  return a.isEnabled();
}
