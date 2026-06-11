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

interface Peer {
  multiaddr: string;
}

interface PeersResponse {
  peers: Peer[];
}

const fetcher = (url: string) => fetch(url).then((r) => r.json());

function shortAddr(addr: string) {
  const parts = addr.split("/");
  const p2pIdx = parts.findIndex((p) => p === "p2p");
  if (p2pIdx !== -1 && parts[p2pIdx + 1]) {
    const id = parts[p2pIdx + 1];
    return `…${id.slice(-12)}`;
  }
  if (addr.length > 40) return `${addr.slice(0, 20)}…${addr.slice(-10)}`;
  return addr;
}

export function PeerList({ daemonUrl }: { daemonUrl: string }) {
  const { data, error } = useSWR<PeersResponse>(`${daemonUrl}/peers`, fetcher, {
    refreshInterval: 5000,
  });

  const peers = data?.peers ?? [];

  return (
    <Card>
      <CardHeader className="pb-2 flex flex-row items-center justify-between">
        <CardTitle className="text-base">Swarm Peers</CardTitle>
        <span className="text-sm text-muted-foreground">
          {error ? "error" : `${peers.length} peer${peers.length !== 1 ? "s" : ""}`}
        </span>
      </CardHeader>
      <CardContent className="px-0">
        {peers.length === 0 ? (
          <p className="text-sm text-muted-foreground px-6 pb-4">
            {error ? "Cannot reach daemon" : "No peers discovered yet"}
          </p>
        ) : (
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>#</TableHead>
                <TableHead>Multiaddr</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {peers.map((peer, i) => (
                <TableRow key={peer.multiaddr}>
                  <TableCell className="text-muted-foreground w-8">{i + 1}</TableCell>
                  <TableCell className="font-mono text-xs" title={peer.multiaddr}>
                    {shortAddr(peer.multiaddr)}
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
