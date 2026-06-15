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
import { Badge } from "@/components/ui/badge";

interface Job {
  job_id: string;
  model_name: string;
  latency_ms: number;
  node_path: string[];
  spot_check_passed: boolean | null;
  streaming?: boolean;
}

interface HistoryResponse {
  count: number;
  jobs: Job[];
}

const fetcher = (url: string) => fetch(url).then((r) => r.json());

function shortId(id: string) {
  return id.slice(0, 8);
}

function shortModel(name: string) {
  const parts = name.split("/");
  return parts[parts.length - 1];
}

export function InferenceHistory({ daemonUrl }: { daemonUrl: string }) {
  const { data, error } = useSWR<HistoryResponse>(
    `${daemonUrl}/inference/history?limit=10`,
    fetcher,
    { refreshInterval: 5000 }
  );

  const jobs = data?.jobs ?? [];

  return (
    <Card>
      <CardHeader className="pb-2 flex flex-row items-center justify-between">
        <CardTitle className="text-base">Inference History</CardTitle>
        <span className="text-sm text-muted-foreground">
          {error ? "error" : `${data?.count ?? 0} job${(data?.count ?? 0) !== 1 ? "s" : ""}`}
        </span>
      </CardHeader>
      <CardContent className="px-0">
        {jobs.length === 0 ? (
          <p className="text-sm text-muted-foreground px-6 pb-4">
            {error ? "Cannot reach daemon" : "No inference jobs yet"}
          </p>
        ) : (
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>ID</TableHead>
                <TableHead>Model</TableHead>
                <TableHead className="text-right">Latency</TableHead>
                <TableHead>Path</TableHead>
                <TableHead>Check</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {jobs.map((job) => {
                const path = (job.node_path ?? []).join(" → ") || "local";
                const sc =
                  job.spot_check_passed === true
                    ? "pass"
                    : job.spot_check_passed === false
                    ? "fail"
                    : job.streaming
                    ? "stream"
                    : "—";
                const scVariant =
                  sc === "pass"
                    ? "default"
                    : sc === "fail"
                    ? "destructive"
                    : "secondary";
                return (
                  <TableRow key={job.job_id}>
                    <TableCell className="font-mono text-xs text-muted-foreground">
                      {shortId(job.job_id)}
                    </TableCell>
                    <TableCell className="text-xs" title={job.model_name}>
                      {shortModel(job.model_name)}
                    </TableCell>
                    <TableCell className="text-right text-xs tabular-nums">
                      {job.latency_ms.toFixed(0)} ms
                    </TableCell>
                    <TableCell className="text-xs text-muted-foreground" title={path}>
                      {path.length > 20 ? `${path.slice(0, 18)}…` : path}
                    </TableCell>
                    <TableCell>
                      <Badge variant={scVariant} className="text-xs py-0 px-1">
                        {sc}
                      </Badge>
                    </TableCell>
                  </TableRow>
                );
              })}
            </TableBody>
          </Table>
        )}
      </CardContent>
    </Card>
  );
}
