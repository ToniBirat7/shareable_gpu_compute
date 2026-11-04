// Live state over `/api/v1/events`, so the pages stop asking for it.
//
// Every page polled on its own clock, two to eight seconds each, and twenty
// people watching is on the order of a hundred requests a second against one
// coordinator, which is busiest exactly when the pool is (`daemon/api/events.py`).
// The stream says when something changed; the page then asks once.
//
// Polling stays as the fallback. While the stream is open each query is asked
// at most every `SLOW_MS`, for anything no event covers; when it closes, every
// query goes back to its own interval until the browser reconnects it.

import { mutate } from "swr";
import { MODELS, V1 } from "@/lib/orchestrator";

/** How often a query is asked while the stream says what changed. */
export const SLOW_MS = 30_000;

let open = false;

/** Whether the stream is open now. */
export function live(): boolean {
  return open;
}

/** Say the stream opened or closed. Either way every query is asked once at
 *  once: what changed while nobody was listening is caught up on, and each is
 *  then scheduled again at the interval that now applies, rather than waiting
 *  out a `SLOW_MS` timer set while the stream was still there. */
export function setLive(now: boolean): void {
  if (open === now) return;
  open = now;
  due.clear();
  for (const t of later.values()) clearTimeout(t);
  later.clear();
  void mutate((key) => typeof key === "string" && (key.startsWith(V1) || key.startsWith(MODELS)));
}

/** A query's interval: `ms` without the stream, and at most every `SLOW_MS`
 *  with it. A function, so SWR asks it at each refresh and a stream that
 *  opens or closes changes the next one without re-rendering anything. */
export function every(ms: number): () => number {
  return () => (open ? Math.max(ms, SLOW_MS) : ms);
}

const LIST_MS = 10_000;
let listAt = 0;

/** The queries an event makes stale, as tests on an SWR key. */
export function staleBy(kind: string, data: { job_id?: string }): ((key: string) => boolean)[] {
  const under = (prefix: string) => (key: string) => key === prefix || key.startsWith(`${prefix}/`) || key.startsWith(`${prefix}?`);
  switch (kind) {
    case "cluster":
      return [under(`${V1}/workers`), under(`${V1}/devices`), under(`${V1}/dispatcher`), under(`${V1}/credits`)];
    case "job_state":
      // `/devices` too: a job settling pays the devices that took part (U4).
      // And the served models: a job that serves is one of them (U17).
      return [under(`${V1}/jobs`), under(`${V1}/credits`), under(`${V1}/dispatcher`), under(`${V1}/devices`),
        under(MODELS)];
    case "job_progress": {
      // The list is every job, and progress arrives from every stage of every
      // group: it is asked again at most every `LIST_MS`, and the job's own
      // record at once (D12).
      const now = Date.now();
      const list = now - listAt >= LIST_MS;
      if (list) listAt = now;
      return [
        ...(list ? [(key: string) => key === `${V1}/jobs`] : []),
        ...(data.job_id ? [under(`${V1}/jobs/${data.job_id}`)] : []),
      ];
    }
    default:
      return [];
  }
}

// One revalidation per key a second at most: a re-plan publishes an event per
// stage, and progress arrives from every stage of every group.
const THROTTLE_MS = 1_000;
const due = new Map<string, number>();
// A key an event made stale inside its second, asked once more when the second
// ends. Dropping it lost the last event of a burst, which is the one that
// matters: a job's `done` 200 ms after its progress waited out the 30 s poll (U5).
const later = new Map<string, ReturnType<typeof setTimeout>>();

export function revalidate(tests: ((key: string) => boolean)[], now = Date.now()): void {
  if (tests.length === 0) return;
  void mutate((key) => {
    if (typeof key !== "string" || !tests.some((t) => t(key))) return false;
    const at = due.get(key) ?? 0;
    if (at > now) {
      if (!later.has(key)) {
        later.set(key, setTimeout(() => {
          later.delete(key);
          due.set(key, Date.now() + THROTTLE_MS);
          void mutate(key);
        }, at - now));
      }
      return false;
    }
    due.set(key, now + THROTTLE_MS);
    return true;
  });
}
