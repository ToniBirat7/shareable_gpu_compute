import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  output: "standalone",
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
