/** @type {import('next').NextConfig} */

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

const nextConfig = exporting
  ? {
      output: "export",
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
