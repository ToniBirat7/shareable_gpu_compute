"use client";

import useSWR from "swr";
import { Card, CardHeader, CardTitle, CardContent } from "@/components/ui/card";
import {
  Table,
  TableHeader,
  TableBody,
  TableRow,
  TableHead,
  TableCell,
} from "@/components/ui/table";
import { Progress } from "@/components/ui/progress";

interface TrackerNode {
  node_id: string;
  failures: number;
  avg_latency_ms: number | null;
  sample_count: number;
  reliability: number;
}

interface TrackerResponse {
  count: number;
  nodes: TrackerNode[];
}

const fetcher = (url: string) => fetch(url).then((r) => r.json());

function shortNodeId(id: string) {
  if (id.length <= 16) return id;
  return `${id.slice(0, 8)}…${id.slice(-6)}`;
}

export function TrackerPanel({ daemonUrl }: { daemonUrl: string }) {
  const { data, error } = useSWR<TrackerResponse>(
    `${daemonUrl}/tracker/scores`,
    fetcher,
    { refreshInterval: 10000 }
  );

  const nodes = data?.nodes ?? [];

  return (
    <Card>
      <CardHeader className="pb-2 flex flex-row items-center justify-between">
        <CardTitle className="text-base">Peer Tracker</CardTitle>
        <span className="text-sm text-muted-foreground">
          {error ? "error" : `${data?.count ?? 0} node${(data?.count ?? 0) !== 1 ? "s" : ""}`}
        </span>
      </CardHeader>
      <CardContent className="px-0">
        {nodes.length === 0 ? (
          <p className="text-sm text-muted-foreground px-6 pb-4">
            {error ? "Cannot reach daemon" : "No peer history yet"}
          </p>
        ) : (
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>Node</TableHead>
                <TableHead className="text-right">Latency</TableHead>
                <TableHead>Reliability</TableHead>
                <TableHead className="text-right">Fails</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {nodes.map((n) => (
                <TableRow key={n.node_id}>
                  <TableCell className="font-mono text-xs" title={n.node_id}>
                    {shortNodeId(n.node_id)}
                  </TableCell>
                  <TableCell className="text-right text-xs tabular-nums">
                    {n.avg_latency_ms != null ? `${n.avg_latency_ms.toFixed(1)} ms` : "—"}
                  </TableCell>
                  <TableCell className="w-32">
                    <div className="flex items-center gap-2">
                      <Progress value={n.reliability * 100} className="h-1.5 flex-1" />
                      <span className="text-xs tabular-nums w-10 text-right">
                        {(n.reliability * 100).toFixed(0)}%
                      </span>
                    </div>
                  </TableCell>
                  <TableCell className="text-right text-xs tabular-nums text-muted-foreground">
                    {n.failures}
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        )}
      </CardContent>
    </Card>
  );
}
