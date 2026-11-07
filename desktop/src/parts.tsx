import { Component, useCallback, useEffect, useRef, useState, type ReactNode } from "react";
import { listen } from "@tauri-apps/api/event";

import { SLOW_MS, THROTTLE_MS } from "@dash/lib/refresh";
import { ASIDE_SAYS, asideReasons, lossText } from "@dash/lib/words";
import { inApp, type LocalStatus } from "./api";
import { oneAtATime } from "./poll";
import table from "./states.json";

/** What the pool said changed (`src-tauri/src/live.rs`). */
export interface PoolEvent {
  kind: "cluster" | "job_state" | "job_progress";
  data: { job_id?: string } | null;
}


let streamOpen = false;
// `null` is the stream opening or closing.
const listeners = new Set<(e: PoolEvent | null) => void>();
if (inApp) {
  void listen<boolean>("pool-live", (e) => {
    if (streamOpen === e.payload) return;
    streamOpen = e.payload;
    listeners.forEach((f) => f(null));
  });
  void listen<PoolEvent>("pool-event", (e) => {
    // An event is a stream that is open, whether or not this page heard it open.
    if (!streamOpen) {
      streamOpen = true;
      listeners.forEach((f) => f(null));
    }
    listeners.forEach((f) => f(e.payload));
  });
}

/** Poll `fn` every `ms` while the window is visible, and not at all while it
 *  is hidden: a window nobody is looking at costs nothing (D31).
 *
 *  A query that says which events make it stale (`stale`) is asked when one
 *  arrives, and only every `SLOW_MS` otherwise while the pool's stream is
 *  open; when it closes, at `ms` again. */
export function usePoll<T>(
  fn: () => Promise<T>, ms: number, key = "", stale?: (e: PoolEvent) => boolean,
) {
  const [data, setData] = useState<T | undefined>(undefined);
  const [error, setError] = useState<string | undefined>(undefined);
  const [nonce, setNonce] = useState(0);
  const fnRef = useRef(fn);
  fnRef.current = fn;
  const lastRef = useRef<string>("");
  const staleRef = useRef(stale);
  staleRef.current = stale;

  useEffect(() => {
    let alive = true;
    let timer: number | undefined;
    // One fetch at a time: an event or a wake during one asks for one more
    // after it, rather than starting a second loop beside the first (U13).
    const run = oneAtATime(async () => {
      if (document.visibilityState !== "hidden") {
        try {
          const v = await fnRef.current();
          // Unchanged answers are dropped here, so an idle window does not
          // re-render every page every two seconds to draw the same thing.
          const seen = JSON.stringify(v);
          if (alive && seen !== lastRef.current) {
            lastRef.current = seen;
            setData(v);
          }
          if (alive) setError(undefined);
        } catch (e) {
          if (alive) setError(e instanceof Error ? e.message : String(e));
        }
      }
    }, () => {
      if (alive) {
        const every = streamOpen && staleRef.current ? Math.max(ms, SLOW_MS) : ms;
        window.clearTimeout(timer);
        timer = window.setTimeout(run, every);
      }
    });
    let answered = 0;
    let later: number | undefined;
    const heard = (e: PoolEvent | null) => {
      if (!staleRef.current) return;
      if (e !== null && !staleRef.current(e)) return;
      const now = Date.now();
      if (e !== null && now - answered < THROTTLE_MS) {
        // Asked again when the second ends, not dropped: the last event of a
        // burst (a job's `done` just after its progress) is the one that
        // matters, and it used to wait for the slow poll (U5).
        later ??= window.setTimeout(() => {
          later = undefined;
          answered = Date.now();
          window.clearTimeout(timer);
          void run();
        }, answered + THROTTLE_MS - now);
        return;
      }
      answered = now;
      window.clearTimeout(later);
      later = undefined;
      window.clearTimeout(timer);
      void run();
    };
    listeners.add(heard);
    const wake = () => {
      if (document.visibilityState === "visible") {
        window.clearTimeout(timer);
        void run();
      }
    };
    void run();
    document.addEventListener("visibilitychange", wake);
    return () => {
      alive = false;
      window.clearTimeout(timer);
      window.clearTimeout(later);
      document.removeEventListener("visibilitychange", wake);
      listeners.delete(heard);
    };
  }, [ms, key, nonce]);

  const refresh = useCallback(() => setNonce((n) => n + 1), []);
  return { data, error, refresh };
}

export type Tone = "good" | "signal" | "warn" | "crit" | "neutral" | "hot";

/** Which row of the one table of states (`./states.json`, F18) a status is.
 *  The tray picks its line from the same table by the same rule
 *  (`state_key` in `src-tauri/src/main.rs`), so the two cannot disagree. */
export function stateKey(s: LocalStatus | null, hasPool = true, lends = true): string {
  // No NVIDIA card (D40): known before any agent runs on a Mac (`lends`),
  // and from what a running agent found anywhere else.
  if (!lends || (s?.fresh && !s.stopped && s.problems?.some((p) => p.code === "no-nvidia-here"))) return "no-gpu";
  if (s === null || s.stopped) return hasPool ? "not-running" : "no-pool";
  if (!s.fresh) return "not-responding";
  if (s.runtime_build) return "setting-up";
  switch (s.state) {
    case "training":
    case "idle":
    case "yielded":
    case "offline":
      return s.state;
    case "paused":
      return s.paused_until ? "paused-until" : "paused";
    default:
      return "starting";
  }
}

const STATES = table.states as Record<string, { word: string; tone: Tone; tray: string }>;

/** One sentence and one word for what the machine is doing. Never colour
 *  alone: every state carries a word. The word and its colour are the
 *  table's; the sentence, which names this machine's particulars, is here. */
export function describe(s: LocalStatus | null | undefined, hasPool = true, lends = true): {
  word: string; tone: Tone; says: string; live: boolean;
} {
  if (s === undefined) return { word: "Looking", tone: "neutral", says: "Reading the worker's status.", live: false };
  const key = stateKey(s, hasPool, lends);
  const { word, tone } = STATES[key] ?? STATES.starting;
  const said = (says: string, live = false) => ({ word, tone, says, live });
  switch (key) {
    case "no-pool":
      return said("This machine is in no pool, so nothing runs on it and nothing is downloaded. Join one with the link or code you were given.");
    case "not-running":
      return said("The worker is not running on this machine, so nothing is shared.");
    case "not-responding":
      return said("The worker has not written its status for over a minute. It may have crashed.");
    case "no-gpu":
      return said("Nothing runs on this machine for the pool.");
  }
  // Every other row is a live agent's.
  const a = s as LocalStatus;
  switch (key) {
    case "setting-up": {
      const b = a.runtime_build!;
      return said(`Step ${b.step} of ${b.steps}: ${b.phase}.`, true);
    }
    case "training":
      return said(a.job
        ? `Running stage ${a.job.stage + 1} of ${a.job.total_stages} of ${a.job.model} for the pool.`
        : "Running work for the pool.", true);
    case "idle":
      return said("Connected and waiting. The pool hands this machine work when a job fits it.", true);
    case "paused-until":
      return said(`You paused sharing until ${untilWords(a.paused_until!)}. It resumes by itself then, or when you resume it.`);
    case "paused":
      return said("You paused sharing. Nothing runs on your GPU until you resume.");
    case "yielded": {
      const first = a.yield_reason.split(",").find((r) => r !== "paused") ?? "";
      return said(ASIDE_SAYS[first] ?? `Stepped aside: ${asideReasons(a.yield_reason)}. Work resumes on its own.`);
    }
    case "offline":
      return said(`Last heard from the coordinator at ${clock(a.last_contact)}. The worker keeps trying.`);
    default:
      return said("Registering with the pool.");
  }
}

/** When a pause ends, as the tray says it (`agent::until_words`): the time
 *  today, "tomorrow" and the time, else the day and the time. */
export function untilWords(unix: number): string {
  const at = new Date(unix * 1000);
  const now = new Date();
  const time = at.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", hour12: false });
  const tomorrow = new Date(now);
  tomorrow.setDate(now.getDate() + 1);
  if (at.toDateString() === now.toDateString()) return time;
  if (at.toDateString() === tomorrow.toDateString()) return `tomorrow ${time}`;
  return `${at.toLocaleDateString([], { weekday: "short" })} ${time}`;
}

/** A moment as a clock time. For figures shown in a view that is not redrawn
 *  on a timer, where "4s ago" would stay "4s ago". */
export function clock(unix: number): string {
  if (!unix) return "never";
  return new Date(unix * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

export function since(unix: number): string {
  if (!unix) return "never";
  const s = Math.max(0, Date.now() / 1000 - unix);
  if (s < 90) return `${Math.round(s)}s ago`;
  if (s < 5400) return `${Math.round(s / 60)}m ago`;
  if (s < 172800) return `${Math.round(s / 3600)}h ago`;
  return `${Math.round(s / 86400)}d ago`;
}

export function Dot({ tone, live }: { tone: Tone; live?: boolean }) {
  return (
    <span
      aria-hidden
      className={`inline-block h-2 w-2 shrink-0 rounded-full ${live ? "live" : ""}`}
      style={{ background: `var(--${tone === "neutral" ? "ink-muted" : tone})` }}
    />
  );
}

/** A loss curve at the size of a sentence. The dashboard's chart is recharts,
 *  which is most of a megabyte; this is the line and nothing else. */
export function Sparkline({
  points, height = 64, color = "var(--signal)",
}: { points: { step: number; loss: number }[]; height?: number; color?: string }) {
  if (points.length < 2) {
    return (
      <div className="grid place-items-center text-[12px] text-[var(--ink-muted)]" style={{ height }}>
        The curve appears after the second step.
      </div>
    );
  }
  const w = 600;
  const xs = points.map((p) => p.step);
  const ys = points.map((p) => p.loss);
  const [x0, x1] = [Math.min(...xs), Math.max(...xs)];
  const [y0, y1] = [Math.min(...ys), Math.max(...ys)];
  const px = (x: number) => ((x - x0) / Math.max(1e-9, x1 - x0)) * w;
  const py = (y: number) => 4 + (1 - (y - y0) / Math.max(1e-9, y1 - y0)) * (height - 8);
  const d = points.map((p, i) => `${i ? "L" : "M"}${px(p.step).toFixed(1)},${py(p.loss).toFixed(1)}`).join("");
  return (
    <svg viewBox={`0 0 ${w} ${height}`} preserveAspectRatio="none" className="block w-full" style={{ height }}
         role="img" aria-label={`Loss from ${lossText(ys[0])} to ${lossText(ys[ys.length - 1])}`}>
      <path d={`${d}L${w},${height}L0,${height}Z`} fill={color} opacity=".09" />
      <path d={d} fill="none" stroke={color} strokeWidth="1.6" vectorEffect="non-scaling-stroke" />
    </svg>
  );
}

/** A kind of network interface, as a chip. */
export function KindChip({ kind }: { kind: string }) {
  const tone: Record<string, string> = {
    wired: "bg-[var(--good-soft)] text-[var(--good)]",
    wireless: "bg-[var(--signal-soft)] text-[var(--signal-ink)]",
    tunnel: "bg-[var(--surface-3)] text-[var(--ink-3)]",
  };
  const word: Record<string, string> = { wired: "cable", wireless: "wi-fi", tunnel: "tunnel" };
  return <span className={`chip ${tone[kind] ?? tone.tunnel}`}>{word[kind] ?? kind}</span>;
}

/** The desktop's page frame: the dashboard's, sized for a window rather than a
 *  lab monitor. */
export function Frame({
  eyebrow, title, lede, actions, children,
}: { eyebrow: string; title: ReactNode; lede?: ReactNode; actions?: ReactNode; children: ReactNode }) {
  return (
    <div className="px-7 pb-8 pt-6">
      <header className="mb-5 flex flex-wrap items-end justify-between gap-4">
        <div className="min-w-0">
          <div className="overline">{eyebrow}</div>
          <h1 className="display mt-2 text-[30px] text-[var(--ink)]">{title}</h1>
          {lede && <p className="mt-2 max-w-xl text-[13px] leading-relaxed text-[var(--ink-2)]">{lede}</p>}
        </div>
        {actions && <div className="flex shrink-0 items-center gap-2">{actions}</div>}
      </header>
      {children}
    </div>
  );
}

/** One page's render error stays that page's. Without it an exception in any
 *  page unmounted the whole window, the nav with it, and left it blank. Keyed
 *  by page where it is used, so moving to another page starts it clean. */
export class PageGuard extends Component<{ children: ReactNode }, { error: string | null }> {
  state: { error: string | null } = { error: null };

  static getDerivedStateFromError(e: unknown) {
    return { error: e instanceof Error ? e.message : String(e) };
  }

  render() {
    if (this.state.error === null) return this.props.children;
    return (
      <div className="p-6">
        <section className="card p-4">
          <p className="text-[13px] text-[var(--ink)]">This page stopped on an error: {this.state.error}</p>
          <p className="mt-1 text-[13px] text-[var(--ink-3)]">The agent is not affected. The other pages still work.</p>
          <button className="btn btn-primary mt-3 inline-flex h-9 items-center px-4" onClick={() => this.setState({ error: null })}>
            Try again
          </button>
        </section>
      </div>
    );
  }
}
