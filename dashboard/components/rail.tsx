"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import useSWR from "swr";
import { Coins, Cpu, LaptopMinimal, LayoutGrid, Layers, MessageSquare, Radio } from "lucide-react";
import {
  fetcher, healthFetcher, healthProblem, poolable, V1, type DispatcherStatus, type Fleet, type PoolHealth,
} from "@/lib/orchestrator";
import { every } from "@/lib/live";

const NAV = [
  { href: "/", label: "Desk", icon: LayoutGrid, hint: "the whole array" },
  { href: "/fleet", label: "Fleet", icon: Cpu, hint: "who is online" },
  { href: "/jobs", label: "Jobs", icon: Layers, hint: "submit, plan, watch" },
  { href: "/ledger", label: "Ledger", icon: Coins, hint: "who is owed what" },
  // The public half. Everything above it is an operator's view of the pool;
  // this is what a contributor sees, and it needs nothing to sign into.
  { href: "/runs", label: "Runs", icon: Radio, hint: "the public board" },
  { href: "/me", label: "Mine", icon: LaptopMinimal, hint: "your machine" },
  { href: "/chat", label: "Chat", icon: MessageSquare, hint: "ask a served model" },
];
const PUBLIC = NAV.findIndex((n) => n.href === "/runs");

/** The same destinations, as a strip, for a screen too narrow for the column.
 *
 *  The console assumed a lab monitor and was unusable below about 700px, where
 *  the rail took half the viewport. The public board is explicitly a thing
 *  somebody opens on a phone in a corridor, so the shell has to work there. */
export function RailStrip() {
  const path = usePathname();
  return (
    <nav
      aria-label="Sections"
      className="flex flex-wrap gap-x-3 gap-y-1 border-b border-[var(--line)] bg-[var(--surface)] px-3 py-2 md:hidden"
    >
      {/* Wrapped, not scrolled: a strip that scrolled sideways put Mine and
          Chat, the half a contributor opens on a phone, past the edge with
          nothing to say they were there (F25). It breaks where the rail's two
          halves meet, so a phone shows the operator's row and the public one. */}
      {[NAV.slice(0, PUBLIC), NAV.slice(PUBLIC)].map((half) => (
        <div key={half[0].href} className="flex flex-wrap gap-1">
          {half.map(({ href, label, icon: Icon }) => {
            const active = href === "/" ? path === "/" : path.startsWith(href);
            return (
              <Link
                key={href}
                href={href}
                aria-current={active ? "page" : undefined}
                className={`focusable press flex shrink-0 items-center gap-1.5 rounded-[4px] px-2 py-1.5 text-[13px] sm:px-2.5 transition-colors ${
                  active
                    ? "bg-[var(--surface-3)] text-[var(--ink)]"
                    : "text-[var(--ink-3)] hover:text-[var(--ink-2)]"
                }`}
              >
                <Icon size={14} strokeWidth={active ? 2.2 : 1.8} aria-hidden
                      className={active ? "text-[var(--signal)]" : ""} />
                {label}
              </Link>
            );
          })}
        </div>
      ))}
    </nav>
  );
}

export function Rail() {
  const path = usePathname();
  const { data: fleet, error } = useSWR<Fleet>(`${V1}/workers`, fetcher, { refreshInterval: every(4000) });
  const { data: disp } = useSWR<DispatcherStatus>(`${V1}/dispatcher`, fetcher, {
    refreshInterval: every(8000),
  });

  const { data: health } = useSWR<PoolHealth>(`${V1}/health`, healthFetcher, { refreshInterval: every(10000) });

  const pooled = poolable(fleet?.workers ?? []);
  const online = !error && !!fleet;
  // "Watching" was said of a wedged dispatcher too: /health's checks are what
  // say whether it is doing its job, and nothing read them (F3).
  const problem = healthProblem(health);

  return (
    <nav className="sticky top-0 z-40 hidden h-screen w-[196px] shrink-0 flex-col border-r border-[var(--line)] bg-[var(--surface)] md:flex">
      <Link href="/" className="focusable flex items-center gap-2.5 border-b border-[var(--line)] px-3.5 py-3">
        {/* The mark is the motif: a whole cut into pieces held by different
            machines, which is the one idea the entire system is about. */}
        <span className="flex h-7 w-7 flex-col justify-center gap-[2px] rounded-[4px] bg-[var(--bg-2)] p-[5px]">
          <span className="h-[3px] w-full rounded-[1px] bg-[var(--cat-1)]" />
          <span className="h-[3px] w-2/3 rounded-[1px] bg-[var(--cat-2)]" />
          <span className="h-[3px] w-5/6 rounded-[1px] bg-[var(--cat-4)]" />
        </span>
        <span className="leading-none">
          <span className="display block text-[17px] text-[var(--ink)]">DSCP</span>
          <span className="overline mt-1 block">Shared compute</span>
        </span>
      </Link>

      <div className="flex flex-1 flex-col gap-0.5 overflow-y-auto p-2">
        {NAV.map(({ href, label, icon: Icon, hint }) => {
          const active = href === "/" ? path === "/" : path.startsWith(href);
          return (
            <Link
              key={href}
              href={href}
              aria-current={active ? "page" : undefined}
              className={`focusable relative flex items-center gap-2.5 rounded-[4px] px-2.5 py-2 transition-colors ${
                active
                  ? "bg-[var(--surface-3)] text-[var(--ink)]"
                  : "text-[var(--ink-3)] hover:bg-[var(--surface-2)] hover:text-[var(--ink-2)]"
              }`}
            >
              {active && (
                <span className="absolute left-0 top-1/2 h-4 w-[2px] -translate-y-1/2 rounded-r bg-[var(--signal)]" />
              )}
              <Icon size={15} strokeWidth={active ? 2.2 : 1.8} className={active ? "text-[var(--signal)]" : ""} />
              <span className="min-w-0 flex-1">
                <span className="block text-[13px] font-medium leading-tight">{label}</span>
                <span className="block truncate text-[11px] leading-tight text-[var(--ink-muted)]">
                  {hint}
                </span>
              </span>
            </Link>
          );
        })}
      </div>

      <div className="space-y-2.5 border-t border-[var(--line)] px-3.5 py-3">
        <div>
          <div className="mb-1.5 flex items-baseline justify-between">
            <span className="overline">Pooled VRAM</span>
            <span className="num text-[11px] text-[var(--ink-2)]">{fleet ? `${pooled.toFixed(1)} GB` : "-"}</span>
          </div>
          {/* The argument for the whole project, in one line: no single card
              here can hold the model, and the sum of them can. */}
          <div className="span">
            {(fleet?.workers ?? []).map((w) => (
              <div
                key={w.node_id}
                className="span-seg"
                style={{
                  flexGrow: Math.max(w.vram_free_gb, 0.01),
                  flexBasis: 0,
                  ["--seg-color" as string]: w.dispatchable ? "var(--signal)" : "var(--line-strong)",
                }}
              />
            ))}
          </div>
          <div className="num mt-1.5 text-[11px] text-[var(--ink-muted)]">
            {fleet ? `${fleet.dispatchable} of ${fleet.count} dispatchable` : "-"}
          </div>
        </div>

        {/* A status line, not a label: in plain case, as on the desktop's rail,
            because "WATCHING · EVERY 10S" in capitals no longer fit on one line
            at the 11 px floor. A problem may still wrap, so the dot keeps to
            the first line. */}
        <div className="flex items-start gap-1.5">
          <span
            className={`mt-[6px] h-1 w-1 shrink-0 rounded-full ${
              !online ? "bg-[var(--ink-muted)]" : problem ? "bg-[var(--crit)]" : "live bg-[var(--good)]"
            }`}
          />
          <span className={`text-[11px] leading-[16px] ${problem ? "text-[var(--crit)]" : "text-[var(--ink-3)]"}`} title={problem ?? undefined}>
            {!online
              ? "coordinator offline"
              : problem
                ? problem
                : disp?.running
                ? `watching · every ${disp.interval_s}s`
                : "not watching"}
          </span>
        </div>
      </div>
    </nav>
  );
}

/** Which pool this page is, in the header. No page named it, and the owner
 *  runs two (F3). Until the pool answers, what the header always said. */
export function PoolName() {
  const { data: pool } = useSWR<{ name: string }>(`${V1}/pool`, fetcher, { refreshInterval: every(60000) });
  if (!pool?.name) {
    return (
      <span className="overline truncate">
        <span className="md:hidden">DSCP &middot; shared compute</span>
        <span className="hidden md:inline">
          Decentralized Shareable Compute Protocol &middot; training and inference across lab
          machines and student laptops
        </span>
      </span>
    );
  }
  return (
    <span className="flex min-w-0 items-baseline gap-2">
      <span className="overline hidden shrink-0 sm:inline">Pool</span>
      <span className="truncate text-[13px] font-medium text-[var(--ink)]">{pool.name}</span>
    </span>
  );
}
