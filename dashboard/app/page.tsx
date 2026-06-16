import { NodeCard } from "@/components/NodeCard";
import { GpuSparkline } from "@/components/GpuSparkline";
import { PeerList } from "@/components/PeerList";
import { InferenceHistory } from "@/components/InferenceHistory";
import { InferenceStats } from "@/components/InferenceStats";
import { TrackerPanel } from "@/components/TrackerPanel";
import { DiagnosticsPanel } from "@/components/DiagnosticsPanel";

const DAEMON_URL = process.env.NEXT_PUBLIC_DAEMON_URL ?? "http://localhost:8000";

export default function Dashboard() {
  return (
    <main className="min-h-screen p-6 space-y-6">
      <header className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold tracking-tight">DSCP</h1>
          <p className="text-sm text-muted-foreground">Decentralized Shareable Compute Protocol</p>
        </div>
      </header>

      <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-3">
        <NodeCard daemonUrl={DAEMON_URL} />
        <GpuSparkline daemonUrl={DAEMON_URL} />
        <PeerList daemonUrl={DAEMON_URL} />
      </div>

      <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-3">
        <InferenceHistory daemonUrl={DAEMON_URL} />
        <TrackerPanel daemonUrl={DAEMON_URL} />
        <DiagnosticsPanel daemonUrl={DAEMON_URL} />
      </div>

      <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-3">
        <InferenceStats daemonUrl={DAEMON_URL} />
      </div>
    </main>
  );
}
