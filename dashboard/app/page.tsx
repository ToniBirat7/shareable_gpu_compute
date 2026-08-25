// The orchestrator surface: who is online, and what the pool is training.
//
// The inference-era components (NodeCard, PeerList, InferenceStats,
// InferenceHistory, TrackerPanel, DiagnosticsPanel, GpuSparkline) are still in
// components/ but are not mounted here. They read a different set of endpoints
// on the same daemon, none of them under /api/v1, and none of them served by
// `scripts/ops/orchestrator.py`. Mounting both would mean half the page is
// permanently unreachable depending on which one is running.

import { WorkerFleet } from "@/components/WorkerFleet";
import { JobBoard } from "@/components/JobBoard";

export default function Dashboard() {
  return (
    <main className="min-h-screen p-6 space-y-6">
      <header>
        <h1 className="text-2xl font-bold tracking-tight">DSCP</h1>
        <p className="text-sm text-muted-foreground">
          Decentralized Shareable Compute Protocol
        </p>
      </header>

      <div className="grid gap-4 lg:grid-cols-3">
        <WorkerFleet />
        <JobBoard />
      </div>
    </main>
  );
}
