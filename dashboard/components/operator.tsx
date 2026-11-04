"use client";

import { useEffect, useState } from "react";
import useSWR, { mutate } from "swr";
import { Chip } from "@/components/ui";
import {
  OPERATOR_EVENT, V1, adoptOperatorLink, fetcher, forgetOperator, operatorToken,
} from "@/lib/orchestrator";
import { every } from "@/lib/live";

/** Renders nothing. On arrival by the owner's link it keeps the token the
 *  link carried and asks every query again, since some of them were refused a
 *  moment ago for the lack of it. */
export function OperatorLink() {
  useEffect(() => {
    if (adoptOperatorLink()) void mutate(() => true);
  }, []);
  return null;
}

/** The owner's token in this browser: undefined until read after mount (no
 *  storage on the server), null when there is none. */
function useOperatorToken(): string | null | undefined {
  const [token, setToken] = useState<string | null | undefined>(undefined);
  useEffect(() => {
    const read = () => setToken(operatorToken());
    read();
    window.addEventListener(OPERATOR_EVENT, read);
    return () => window.removeEventListener(OPERATOR_EVENT, read);
  }, []);
  return token;
}

/** Whether this browser may do what only the pool's owner may: true on an open
 *  pool or with the owner's token, false without one on a secured pool,
 *  undefined until both are known. Nothing said so, so every visitor was
 *  offered Submit, Cancel and Invite and learned only after acting (F3). */
export function useOwner(): boolean | undefined {
  const { data: pool } = useSWR<{ secured: boolean }>(`${V1}/pool`, fetcher, {
    refreshInterval: every(60000),
  });
  const token = useOperatorToken();
  if (!pool || token === undefined) return undefined;
  return !pool.secured || token !== null;
}

/** "owner", with a way out, in the header of a browser that holds the token
 *  of a secured pool. Nothing on an open pool, where everyone is. */
export function OwnerChip() {
  const { data: pool } = useSWR<{ secured: boolean }>(`${V1}/pool`, fetcher, {
    refreshInterval: every(60000),
  });
  const token = useOperatorToken();
  if (!pool?.secured || !token) return null;
  return (
    <span className="flex items-center gap-1.5">
      <Chip tone="signal">owner</Chip>
      <button
        type="button"
        className="focusable overline text-[9px] text-[var(--ink-muted)] hover:text-[var(--ink-2)]"
        onClick={() => {
          forgetOperator();
          void mutate(() => true);
        }}
      >
        sign out
      </button>
    </span>
  );
}
