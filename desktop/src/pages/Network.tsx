import { Cable, Wifi } from "lucide-react";

import { Card, Empty, Row } from "@dash/components/ui";
import { throughput as rate, type Fleet } from "@dash/lib/orchestrator";

import { api, type LocalStatus } from "../api";
import { Frame, KindChip, since, usePoll } from "../parts";

interface Links {
  links: { src: string; dst: string; mb_s: number; via_addr: string; kind: string; age_s: number }[];
  islands: string[][];
}

/** D28, as its owner sees it: is there a cable, and is the pool using it. */
export function Network({ status }: { status: LocalStatus | null | undefined }) {
  const { data: links } = usePoll<Links>(() => api<Links>("workers/links"), 10_000, "", (e) => e.kind === "cluster");
  const { data: fleet } = usePoll<Fleet>(() => api<Fleet>("workers"), 15_000, "", (e) => e.kind === "cluster");
  const me = status?.node_id ?? "";
  // Timed from this machine's own sync uploads: the link every outer step
  // crosses, which no probe measures.
  const uplink = fleet?.workers.find((w) => w.node_id === me)?.uplink_mb_s ?? null;
  const ifaces = status?.interfaces ?? [];
  const cable = ifaces.find((i) => i.kind === "wired");
  const air = ifaces.find((i) => i.kind === "wireless");
  const mine = (links?.links ?? []).filter((l) => l.src === me);
  const island = (links?.islands ?? []).find((g) => g.includes(me));
  const best = mine.filter((l) => l.kind === "wired").sort((a, b) => b.mb_s - a.mb_s)[0];

  return (
    <Frame
      eyebrow="Network"
      title={cable ? "Cable connected" : "No cable"}
      lede={cable
        ? "Heavy traffic - activations between stages, outer-sync shards, checkpoints - goes over the cable. Everything else stays on Wi-Fi."
        : "Everything goes over the network this machine reaches the pool by. Plug a cable into another pool machine and it is found on its own; nothing to configure."}
    >
      <div className="grid grid-cols-2 gap-3">
        <Path icon={<Cable size={18} strokeWidth={1.9} />} title="Cable" tone={cable ? "good" : "neutral"}
              state={cable ? `${cable.iface}${cable.mbps ? `, ${cable.mbps >= 1000 ? `${cable.mbps / 1000} Gb/s` : `${cable.mbps} Mb/s`}` : ""}` : "not plugged in"}
              carries="training activations, sync shards, checkpoints, inference hops"
              measured={best ? `${rate(best.mb_s)} to ${best.dst}` : cable ? "not measured yet" : undefined} />
        <Path icon={<Wifi size={18} strokeWidth={1.9} />} title="Wi-Fi" tone={air ? "signal" : "neutral"}
              state={air ? air.iface : "not connected"}
              carries={cable ? "heartbeats, job assignments, progress" : "everything, until a cable appears"}
              measured={mine.find((l) => l.kind === "wireless") ? rate(mine.find((l) => l.kind === "wireless")!.mb_s) : undefined} />
      </div>

      <div className="mt-4 grid grid-cols-5 gap-3">
        <Card className="col-span-3" delay={120} title="Interfaces" note="What this machine tells the pool it can be reached on">
          {ifaces.length ? (
            <table className="w-full text-[12px]">
              <thead>
                <tr className="text-left">
                  {["kind", "interface", "address", "speed"].map((h) => (
                    <th key={h} className="overline pb-2 text-[9px] font-medium">{h}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {ifaces.map((i) => (
                  <tr key={i.iface + i.addr} className="border-t border-[var(--line)]">
                    <td className="py-2"><KindChip kind={i.kind} /></td>
                    <td className="num py-2 text-[var(--ink)]">{i.iface}</td>
                    <td className="num max-w-[220px] truncate py-2 text-[var(--ink-2)]" title={i.addr}>
                      {i.addr}
                      {i.addr.startsWith("fe80:") && <span className="ml-1.5 text-[var(--ink-muted)]">(link-local)</span>}
                    </td>
                    <td className="num py-2 text-[var(--ink-3)]">{i.mbps ? `${i.mbps} Mb/s` : "-"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            <Empty title="No interfaces reported" body="The worker reports its interfaces when it starts." />
          )}
        </Card>
        <Card className="col-span-2" delay={180} title="Measured links"
              note="Idle machines time each other; the planner keeps a pipeline on one cable">
          {mine.length || uplink != null ? (
            <div>
              {uplink != null && (
                <Row label={<span>the coordinator <span className="text-[var(--ink-muted)]">from its syncs</span></span>}
                     value={rate(uplink)} />
              )}
              {mine.map((l) => (
                <Row key={l.dst + l.via_addr}
                     label={<span className="flex items-center gap-2"><KindChip kind={l.kind} /> {l.dst}</span>}
                     value={rate(l.mb_s)} />
              ))}
              {island && island.length > 1 && (
                <p className="mt-3 text-[11.5px] leading-relaxed text-[var(--ink-2)]">
                  On one cable with <span className="text-[var(--ink)]">{island.filter((n) => n !== me).join(", ")}</span>.
                  Jobs are planned to keep their stages on it.
                </p>
              )}
              {mine.length > 0 && (
                <p className="mt-2 text-[10.5px] text-[var(--ink-muted)]">
                  oldest measurement {since(Date.now() / 1000 - Math.max(...mine.map((l) => l.age_s)))}
                </p>
              )}
            </div>
          ) : (
            <Empty title="Nothing measured yet"
                   body="Links are measured while machines are idle, about once a minute per pair." />
          )}
        </Card>
      </div>
    </Frame>
  );
}

function Path({
  icon, title, tone, state, carries, measured,
}: {
  icon: React.ReactNode; title: string; tone: "good" | "signal" | "neutral";
  state: string; carries: string; measured?: string;
}) {
  const on = tone !== "neutral";
  return (
    <section className="card rack rise p-4">
      <div className="flex items-center gap-3">
        <span className="grid h-9 w-9 place-items-center rounded-[5px]"
              style={{ background: on ? `var(--${tone}-soft)` : "var(--surface-3)",
                       color: on ? `var(--${tone === "signal" ? "signal-ink" : tone})` : "var(--ink-muted)" }}>
          {icon}
        </span>
        <div className="min-w-0">
          <div className="text-[14px] font-semibold text-[var(--ink)]">{title}</div>
          <div className="num truncate text-[11.5px] text-[var(--ink-3)]">{state}</div>
        </div>
      </div>
      <div className="mt-3.5 border-t border-[var(--line)] pt-2.5 text-[11.5px] leading-relaxed">
        <span className="overline mr-2 text-[9px]">carries</span>
        <span className={on ? "text-[var(--ink-2)]" : "text-[var(--ink-muted)]"}>{on ? carries : "nothing"}</span>
        {measured && (
          <div className="mt-1">
            <span className="overline mr-2 text-[9px]">measured</span>
            <span className="num text-[var(--ink-2)]">{measured}</span>
          </div>
        )}
      </div>
    </section>
  );
}
