"use client";

import { useEffect, useState } from "react";
import { Chip } from "@/components/ui";

type Kind = "https" | "local" | "plain";

/** How this page reached the browser: over HTTPS, from this machine, or in
 *  the clear across a network. */
export function transportOf(protocol: string, hostname: string): Kind {
  if (protocol === "https:") return "https";
  const host = hostname.replace(/^\[|\]$/g, "").toLowerCase();
  if (host === "localhost" || host === "::1" || /^127\./.test(host)) return "local";
  return "plain";
}

const SAID: Record<Kind, { tone: "good" | "neutral" | "warn"; label: string; why: string }> = {
  https: {
    tone: "good",
    label: "Encrypted",
    why: "This page is served over HTTPS, on a certificate the pool's owner supplied.",
  },
  local: {
    tone: "neutral",
    label: "This machine",
    why: "This page comes from this machine, so the browser's side of it crosses no network.",
  },
  plain: {
    tone: "warn",
    label: "Not encrypted",
    why:
      "This page is served over plain HTTP: anything typed into it, the owner's token included, " +
      "crosses the network readable. A browser cannot check the pool's own key, so use the page " +
      "from the coordinator's machine, or give the coordinator one (DEPLOYMENT.md, the page certificate). " +
      "Machines and the desktop app talk to the pool encrypted either way.",
  },
};

/** Says which of the three this page is on (ZERO_SETUP 4.15). Nothing until
 *  mounted, since the server that rendered it cannot know. */
export function Transport() {
  const [kind, setKind] = useState<Kind | null>(null);
  useEffect(() => setKind(transportOf(location.protocol, location.hostname)), []);
  if (!kind) return null;
  const { tone, label, why } = SAID[kind];
  return (
    <span title={why} className="cursor-help whitespace-nowrap">
      <Chip tone={tone}>{label}</Chip>
      <span className="sr-only">{why}</span>
    </span>
  );
}
