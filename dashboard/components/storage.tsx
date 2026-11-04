import type { ReactNode } from "react";

import { Card, Chip, Empty } from "@/components/ui";

/** What `dscp storage` prints, as the worker publishes it: to its own status
 *  file with the root, and to the coordinator without it (a path can carry a
 *  person's name, and a page is read by more people than a machine's owner). */
export interface StorageReport {
  root?: string;
  free_bytes: number | null;
  removable: boolean | null;
  total_bytes: number;
  folders: {
    name: string;
    what: string;
    kind: "kept" | "cache" | "rebuilt" | "scratch" | null;
    bytes: number;
  }[];
}

// The same four words the command uses, and what each means for somebody
// deciding what they can delete.
const KIND: Record<string, { label: string; says: string }> = {
  kept: { label: "kept", says: "Losing it loses something: this machine's key, a pool's state, or work." },
  cache: { label: "cache", says: "Fetched again when next needed, at the cost of the download." },
  rebuilt: { label: "rebuilt", says: "Made again by the program itself." },
  scratch: { label: "scratch", says: "Nothing reads it back." },
};

/** Bytes as the command prints them (`human` in `worker/src/storage.rs`), to
 *  the digit: two surfaces that round differently are two numbers to somebody
 *  comparing them. */
export function size(bytes: number): string {
  if (bytes >= 1e9) return `${(bytes / 1e9).toFixed(1)} GB`;
  if (bytes >= 1e6) return `${(bytes / 1e6).toFixed(0)} MB`;
  if (bytes >= 1e3) return `${(bytes / 1e3).toFixed(0)} KB`;
  return `${bytes} B`;
}

/** One machine's folders: what each is, what it costs, and what may go.
 *
 *  The card changes nothing itself. Clearing and moving are `dscp storage
 *  clear` and `dscp storage move`, which refuse while a job runs. The app's
 *  "Free N GB" goes in `action` (F22): it only asks the machine's own agent,
 *  which clears under that same rule, so the rule is still in one place.
 */
export function StorageCard({
  storage, className = "", action,
}: { storage: StorageReport | null | undefined; className?: string; action?: ReactNode }) {
  if (!storage) {
    return (
      <Card title="Storage" className={className}>
        <Empty
          title="Not measured yet"
          body="A running worker measures its folders every few minutes. The same numbers are printed by the command."
          hint="dscp storage"
        />
      </Card>
    );
  }
  const used = storage.folders.filter((f) => f.bytes > 0);
  const empty = storage.folders.length - used.length;
  const largest = Math.max(1, ...used.map((f) => f.bytes));
  const tight = storage.free_bytes !== null && storage.free_bytes < 5e9;
  return (
    <Card
      title="Storage"
      note={storage.root ?? "What this machine keeps for the pool"}
      className={className}
      right={
        storage.free_bytes !== null && (
          <Chip tone={tight ? "warn" : "neutral"}>{size(storage.free_bytes)} free</Chip>
        )
      }
      footer={
        <>
          {size(storage.total_bytes)} in all
          {empty > 0 && `, ${empty} folder${empty === 1 ? "" : "s"} empty`}. Clear what can be made
          again with <span className="num">dscp storage clear</span>; move everything with{" "}
          <span className="num">dscp storage move</span>.
        </>
      }
    >
      {storage.removable && (
        <p className="mb-3 text-[13px] leading-relaxed text-[var(--warn)]">
          This is a disk that can be unplugged. One that disconnects takes a running job with it;{" "}
          <span className="num">dscp storage move</span> puts everything on an internal one.
        </p>
      )}
      <ul className="flex flex-col gap-2.5">
        {used.map((f) => (
          <li key={f.name}>
            <div className="flex items-baseline justify-between gap-3">
              <span className="min-w-0">
                <span className="num text-[13px] text-[var(--ink)]">{f.name}</span>
                {f.kind && KIND[f.kind] && (
                  <span
                    className="overline ml-2 text-[var(--ink-muted)]"
                    title={KIND[f.kind].says}
                  >
                    {KIND[f.kind].label}
                  </span>
                )}
              </span>
              <span className="num shrink-0 text-[13px] text-[var(--ink-2)]">{size(f.bytes)}</span>
            </div>
            <div className="mt-1 h-[3px] rounded-full bg-[var(--surface-3)]">
              <div
                className="h-full rounded-full bg-[var(--signal)]"
                style={{ width: `${Math.max(1.5, (f.bytes / largest) * 100)}%` }}
              />
            </div>
            {f.what && (
              <p className="mt-1 text-[11px] leading-snug text-[var(--ink-muted)]">{f.what}</p>
            )}
          </li>
        ))}
      </ul>
      {action}
    </Card>
  );
}
