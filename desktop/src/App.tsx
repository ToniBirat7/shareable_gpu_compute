import { Cpu, LaptopMinimal, Network as NetIcon, SlidersHorizontal } from "lucide-react";
import { useEffect, useState } from "react";

import { ThemeToggle } from "@dash/components/theme";

import { hasPool as askHasPool, cannotLend, localStatus, onOffered, takeOffered } from "./api";
import { Machine } from "./pages/Machine";
import { Network } from "./pages/Network";
import { Pool } from "./pages/Pool";
import { Settings } from "./pages/Settings";
import { Dot, PageGuard, describe, usePoll } from "./parts";

const NAV = [
  { id: "machine", label: "This machine", hint: "sharing, what it did", icon: LaptopMinimal },
  { id: "network", label: "Network", hint: "cable and Wi-Fi", icon: NetIcon },
  { id: "pool", label: "Pool", hint: "everyone, together", icon: Cpu },
  { id: "settings", label: "Settings", hint: "pool, limits, web", icon: SlidersHorizontal },
] as const;
type Page = (typeof NAV)[number]["id"];

export function App() {
  const [page, setPage] = useState<Page>("machine");
  // The one poll every page shares. A local file read, so two seconds is cheap,
  // and it stops while the window is hidden.
  const { data: status, refresh } = usePoll(localStatus, 2_000);
  // Asked again on each page change: joining and leaving are on Settings.
  const { data: hasPool = true } = usePoll(askHasPool, 5_000, page);
  // Why this machine lends no GPU, if it cannot (D40).
  const { data: noLend = null } = usePoll(cannotLend, 5_000);
  const st = describe(status, hasPool, !noLend);
  // A join link clicked outside the app: shown on the Join card, not joined.
  const [offered, setOffered] = useState("");
  useEffect(() => {
    const take = (link: string | null) => { if (link) { setOffered(link); setPage("settings"); } };
    // Listening first, then taking what is held: a link that lands between
    // the two is either heard or still held, never neither.
    const off = onOffered((link) => { take(link); void takeOffered(); });
    void off.then(() => takeOffered()).then(take);
    return () => { void off.then((f) => f()); };
  }, []);

  return (
    <div className="flex h-screen overflow-hidden">
      <nav className="flex w-[196px] shrink-0 flex-col border-r border-[var(--line)] bg-[var(--surface)]">
        <div className="flex items-center gap-2.5 border-b border-[var(--line)] px-3.5 py-3">
          <span className="flex h-7 w-7 flex-col justify-center gap-[2px] rounded-[4px] bg-[var(--bg-2)] p-[5px]">
            <span className="h-[3px] w-full rounded-[1px] bg-[var(--cat-1)]" />
            <span className="h-[3px] w-2/3 rounded-[1px] bg-[var(--cat-2)]" />
            <span className="h-[3px] w-5/6 rounded-[1px] bg-[var(--cat-4)]" />
          </span>
          <span className="leading-none">
            <span className="display block text-[17px] text-[var(--ink)]">DSCP</span>
            <span className="overline mt-1 block">Shared compute</span>
          </span>
        </div>
        <div className="flex flex-1 flex-col gap-0.5 p-2">
          {NAV.map(({ id, label, hint, icon: Icon }) => {
            const active = id === page;
            return (
              <button key={id} onClick={() => setPage(id)} aria-current={active ? "page" : undefined}
                      className={`focusable relative flex items-center gap-2.5 rounded-[4px] px-2.5 py-2 text-left transition-colors ${
                        active ? "bg-[var(--surface-3)] text-[var(--ink)]"
                               : "text-[var(--ink-3)] hover:bg-[var(--surface-2)] hover:text-[var(--ink-2)]"}`}>
                {active && <span className="absolute left-0 top-1/2 h-4 w-[2px] -translate-y-1/2 rounded-r bg-[var(--signal)]" />}
                <Icon size={15} strokeWidth={active ? 2.2 : 1.8} className={active ? "text-[var(--signal)]" : ""} />
                <span className="min-w-0 flex-1">
                  <span className="block text-[13px] font-medium leading-tight">{label}</span>
                  <span className="block truncate text-[11px] leading-tight text-[var(--ink-muted)]">{hint}</span>
                </span>
              </button>
            );
          })}
        </div>
        <div className="flex items-center justify-between gap-2 border-t border-[var(--line)] px-3.5 py-3">
          <span className="flex min-w-0 items-center gap-2">
            <Dot tone={st.tone} live={st.live} />
            <span role="status" className="truncate text-[12px] text-[var(--ink-2)]">{st.word}</span>
          </span>
          <ThemeToggle />
        </div>
      </nav>
      <main id="main" className="min-w-0 flex-1 overflow-y-auto">
        <PageGuard key={page}>
          {page === "machine" && <Machine status={status} hasPool={hasPool} noLend={noLend} onChange={refresh} onSettings={() => setPage("settings")} />}
          {page === "network" && <Network status={status} />}
          {page === "pool" && <Pool status={status} hasPool={hasPool} onSettings={() => setPage("settings")} />}
          {page === "settings" && <Settings status={status} onChange={refresh} offered={offered} onOfferUsed={() => setOffered("")} />}
        </PageGuard>
      </main>
    </div>
  );
}
