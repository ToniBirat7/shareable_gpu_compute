"use client";

import { useEffect } from "react";
import { V1 } from "@/lib/orchestrator";
import { revalidate, setLive, staleBy } from "@/lib/live";

const KINDS = ["cluster", "job_state", "job_progress"];

// The coordinator sends `ping` every 15 s (`daemon/api/events.py`). Nothing
// for this long is a stream that died where the browser cannot see it, behind
// a proxy that kept its own side open.
const SILENT_MS = 40_000;
const RETRY_MS = 5_000;

/** Renders nothing. Holds the one stream every page's queries listen to, and
 *  says when it is open so they ask less often (`lib/live.ts`). */
export function Live() {
  useEffect(() => {
    if (typeof EventSource === "undefined") return;
    let source: EventSource | undefined;
    let quiet: number | undefined;
    let retry: number | undefined;
    let stopped = false;

    const heard = () => {
      window.clearTimeout(quiet);
      quiet = window.setTimeout(lost, SILENT_MS);
    };
    // The browser reconnects a stream that dropped by itself. One that went
    // silent, or that was answered with an error (a proxy's 500 while the
    // coordinator is down, after which `EventSource` never tries again), is
    // closed here and opened again.
    function lost() {
      window.clearTimeout(quiet);
      window.clearTimeout(retry);
      source?.close();
      source = undefined;
      setLive(false);
      if (!stopped) retry = window.setTimeout(connect, RETRY_MS);
    }
    function connect() {
      if (document.visibilityState === "hidden") return;
      source = new EventSource(`${V1}/events`);
      source.onopen = () => {
        setLive(true);
        heard();
      };
      source.onerror = () => {
        if (source?.readyState === EventSource.CLOSED) lost();
        else setLive(false);
      };
      source.addEventListener("ping", heard);
      for (const kind of KINDS) {
        source.addEventListener(kind, (e) => {
          heard();
          let data: { job_id?: string } = {};
          try {
            data = JSON.parse((e as MessageEvent<string>).data);
          } catch {
            // An event that does not parse still says something changed.
          }
          revalidate(staleBy(kind, data));
        });
      }
    }
    // A stream holds one of the six connections a browser gives a host over
    // HTTP/1.1, across every tab, and the coordinator speaks nothing newer:
    // six open tabs left no connection for any page's requests and froze them
    // all (U6). A hidden tab lets its stream go, and asks everything once when
    // it is shown again and the stream reopens.
    const shown = () => {
      if (document.visibilityState === "hidden") {
        window.clearTimeout(quiet);
        window.clearTimeout(retry);
        source?.close();
        source = undefined;
        setLive(false);
      } else if (source === undefined && !stopped) {
        connect();
      }
    };
    document.addEventListener("visibilitychange", shown);
    connect();
    return () => {
      stopped = true;
      document.removeEventListener("visibilitychange", shown);
      window.clearTimeout(quiet);
      window.clearTimeout(retry);
      source?.close();
      setLive(false);
    };
  }, []);
  return null;
}
