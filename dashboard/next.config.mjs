/** @type {import('next').NextConfig} */

import { execFileSync } from "node:child_process";

// Two builds of the same pages.
//
// `DSCP_EXPORT=1 next build` writes static files to `out/`, which the
// coordinator serves from its own port beside `/api/v1` (D36): no Node at run
// time, no second address. The API is then the same origin, so the base is
// empty (`lib/orchestrator.ts`) and nothing is rewritten.
//
// Without it this is the server build: `next dev`, or the standalone server in
// the Dockerfile, proxying `/api/daemon` on to an orchestrator elsewhere.
const exporting = process.env.DSCP_EXPORT === "1";

// The export's build id is the commit, not Next's random one: the release packs
// these files into the worker, and `release.sh` exports once per pass, so a
// random id made the desktop package's worker a different binary from the one
// SHA256SUMS names, and a desktop agent that took its pool over served no
// release mirror (4.7). The chunks are already named by their content.
function commitId() {
  try {
    return execFileSync("git", ["rev-parse", "HEAD"], { encoding: "utf8" }).trim();
  } catch {
    return null;
  }
}

const nextConfig = exporting
  ? {
      output: "export",
      generateBuildId: commitId,
      trailingSlash: true,
      env: { NEXT_PUBLIC_DSCP_SAME_ORIGIN: "1" },
    }
  : {
      output: "standalone",
      // Next 16's `next dev` writes an AGENTS.md when an agent runs it; the
      // repository's own rules are in CLAUDE.md, and the file is not ours.
      agentRules: false,
      async rewrites() {
        const daemonUrl = process.env.DAEMON_URL ?? "http://localhost:8000";
        return [
          {
            source: "/api/daemon/:path*",
            destination: `${daemonUrl}/:path*`,
          },
        ];
      },
    };

export default nextConfig;
