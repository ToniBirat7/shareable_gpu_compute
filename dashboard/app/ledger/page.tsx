"use client";

import useSWR from "swr";
import { Card, Chip, Empty, Page, Row, Span, Stat } from "@/components/ui";
import { useNodeColor } from "@/components/fleet";
import { V1, VERIFIED_MEANS, compact, fetcher, type Balance } from "@/lib/orchestrator";
import { every } from "@/lib/live";

interface Credits {
  nodes: number;
  net: number;
  /** Earned on jobs nobody submitted, which bill no one: not part of `net`. */
  unbilled?: number;
  balances: Balance[];
}

export default function LedgerPage() {
  const nodeColor = useNodeColor();
  const { data, error } = useSWR<Credits>(`${V1}/credits`, fetcher, { refreshInterval: every(5000) });
  const rows = data?.balances ?? [];
  const earners = rows.filter((r) => r.balance > 0);
  const totalFlops = rows.reduce((a, r) => a + Math.max(r.flops, 0), 0);
  const microbatches = rows.reduce((a, r) => a + r.microbatches, 0);
  const uncorroborated = rows.filter((r) => r.balance !== r.verified_credits).length;
  // Paid nothing, so no sum shows them: a refused machine read 0 of 0, "all"
  // verified, under "all corroborated" (U32).
  const refused = rows.filter((r) => (r.refused ?? 0) > 0).length;
  // Until the ledger answers there is nothing to count: it read "Nothing has
  // settled yet" and 0 FLOP while it loaded, U12's class on this page (U36).
  const unknown = error ? "the coordinator is not answering" : "reading the ledger";

  return (
    <Page
      eyebrow="ledger"
      title="Credit meters finished work, not time attached"
      notes={
        <>
          A node that joins a pipeline group and leaves mid-step has negative value: it stalled
          every other node in the group and forced a recovery. Per-second accrual pays exactly that
          behaviour, so accrual here is per unit of work that finished, metered in FLOPs rather
          than GPU-seconds, because a 4090-second and a 3060-second are not the same good.
        </>
      }
    >
      <div className="mb-4 grid grid-cols-2 gap-3 lg:grid-cols-4">
        <Stat label="Nodes with a balance" value={data?.nodes ?? "-"}
              sub={data ? `${earners.length} in credit` : unknown} />
        <Stat label="Work metered" value={data ? compact(totalFlops) : "-"} unit={data ? "FLOP" : undefined}
              tone={data ? "signal" : "ink"} delay={60}
              sub="6ND over the parameters each stage held" />
        <Stat label="Micro-batches" value={data ? microbatches.toLocaleString() : "-"} delay={120}
              sub="the unit D14 actually pays for" />
        <Stat
          label="Ledger"
          value={data ? (data.net === 0 ? "Balanced" : "Out of balance") : "-"}
          tone={!data ? "ink" : data.net !== 0 ? "crit" : "good"}
          delay={180}
          // Every job debits its submitter exactly what it credited the pool.
          // One nobody submitted bills no one, and is said apart.
          sub={
            !data
              ? unknown
              : data.net !== 0
              ? `net ${data.net}, an entry lost its counterpart`
              : data?.unbilled
                ? `every debit has its credit; ${data.unbilled.toFixed(2)} earned on jobs nobody submitted bills no one`
                : "every debit has its credit"
          }
        />
      </div>

      <div className="grid items-start gap-4 lg:grid-cols-3">
        <Card
          className="lg:col-span-2"
          title="Balances"
          note={error && data ? "not answering; its last answer" : undefined}
          right={
            refused > 0 ? (
              <Chip tone="crit">{refused} failed a spot-check</Chip>
            ) : uncorroborated > 0 ? (
              <Chip tone="warn">{uncorroborated} partly uncorroborated</Chip>
            ) : rows.length ? (
              <Chip tone="good">all corroborated</Chip>
            ) : null
          }
          footer={
            VERIFIED_MEANS +
            " Recomputed arithmetic is compared within a tolerance, not by hash: honest machines on" +
            " different CPUs differ in the last bits (D14, Spike 2b)."
          }
        >
          {error && !data && <Empty title="Cannot reach the coordinator" body={`Nothing is answering at ${V1}.`} />}
          {!data && !error && <p className="text-[12.5px] text-[var(--ink-muted)]">Reading the ledger</p>}
          {data && rows.length === 0 && (
            <Empty
              title="Nothing has settled yet"
              body="A job settles when it finishes, one way or the other. A failed run is still paid for the steps it completed: twenty of twenty-four is twenty steps of real work."
            />
          )}
          {rows.length > 0 && (
            <div className="scroll-x -mx-4 px-4" tabIndex={0} role="region" aria-label="Balances by machine">
              <table className="w-full whitespace-nowrap text-[11.5px] [&_td:not(:first-child)]:pl-4 [&_th:not(:first-child)]:pl-4">
                <thead>
                  <tr className="border-b border-[var(--line)] text-left">
                    {["Node", "Balance (credits)", "Verified (credits)", "FLOPs", "Micro-batches", "Entries"].map((h, i) => (
                      <th key={h} className={`overline pb-1.5 text-[9px] font-medium ${i > 0 ? "text-right" : ""}`}>
                        {h}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {rows.map((r) => (
                    <tr key={r.node_id} className="border-b border-[var(--line)] last:border-0">
                      <td className="py-1.5">
                        <span className="inline-flex items-center gap-1.5">
                          <span className="h-2 w-2 rounded-[2px]" style={{ background: nodeColor(r.node_id) }} />
                          <span className="num text-[var(--ink-2)]">{r.node_id}</span>
                        </span>
                      </td>
                      <td className={`num py-1.5 text-right ${r.balance < 0 ? "text-[var(--hot)]" : r.balance > 0 ? "text-[var(--good)]" : "text-[var(--ink-3)]"}`}>
                        {r.balance.toFixed(6)}
                      </td>
                      <td className="num py-1.5 text-right text-[var(--ink-3)]">
                        {(r.refused ?? 0) > 0 ? (
                          <span className="text-[var(--crit)]">
                            {r.refused} refused
                          </span>
                        ) : r.verified_credits === r.balance ? "all" : r.verified_credits.toFixed(6)}
                      </td>
                      <td className="num py-1.5 text-right text-[var(--ink-3)]">{compact(r.flops)}</td>
                      <td className="num py-1.5 text-right text-[var(--ink-3)]">{r.microbatches}</td>
                      <td className="num py-1.5 text-right text-[var(--ink-muted)]">{r.entries}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Card>

        <div className="space-y-4">
          <Card title="Share of the work" note="who actually did it">
            {earners.length === 0 ? (
              <p className="text-[12px] text-[var(--ink-muted)]">{data ? "Nothing earned yet." : "Reading the ledger."}</p>
            ) : (
              <>
                <Span
                  tall
                  parts={earners.map((r) => ({
                    key: r.node_id,
                    size: r.balance,
                    color: nodeColor(r.node_id),
                    title: `${r.node_id}: ${r.balance.toFixed(6)} credits`,
                  }))}
                />
                <div className="mt-3">
                  {earners.map((r) => (
                    <Row
                      key={r.node_id}
                      label={
                        <span className="inline-flex items-center gap-1.5">
                          <span className="h-2 w-2 rounded-[2px]" style={{ background: nodeColor(r.node_id) }} />
                          {r.node_id}
                        </span>
                      }
                      value={r.balance.toFixed(4)}
                      tone="good"
                    />
                  ))}
                </div>
              </>
            )}
          </Card>

          <Card title="The unit" bodyClass="p-4 text-[12px] leading-relaxed text-[var(--ink-2)]">
            <p>
              One credit is one PFLOP of finished work. A stage holding{" "}
              <span className="num text-[var(--ink)]">L</span> layers over{" "}
              <span className="num text-[var(--ink)]">T</span> tokens earns{" "}
              <span className="num text-[var(--signal)]">6 x params(L) x T</span> per step, the
              usual forward plus backward.
            </p>
            <p className="mt-2.5 text-[var(--ink-3)]">
              Parameters come from the plan that sized them. Tokens come from the trainer, which is
              the only thing that knows its own batch size and microbatch count. Nothing is inferred
              from wall clock.
            </p>
          </Card>
        </div>
      </div>
    </Page>
  );
}
