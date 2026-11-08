import fs from "node:fs";
import os from "node:os";
import path from "node:path";

import react from "@vitejs/plugin-react";
import { defineConfig, type Plugin } from "vite";

// The dashboard's design system and components are imported, not copied (D31):
// `@dash` is `../dashboard`, and a token edited there is the desktop's too.
const dashboard = path.resolve(import.meta.dirname, "../dashboard");

/** Development only: what the Rust side answers inside the app, answered here
 *  from the same files, so the UI can be built and checked in a browser against
 *  a real agent. `vite build` does not include it. */
function devBridge(): Plugin {
  const home = process.env.DSCP_HOME ?? path.join(os.homedir(), ".dscp");
  const orchestrator = process.env.DSCP_ORCHESTRATOR ?? "";
  let devPool: Record<string, unknown> | null = null;
  // As `agent::load_settings`: what the app saved, over the defaults.
  const settings = (): Record<string, unknown> & { orchestrator: string } => {
    const defaults = {
      orchestrator, web_url: orchestrator.replace(/\/$/, ""), node_name: "",
      enrolment_secret: "", vram_limit_gb: null, manage_agent: true,
    };
    try {
      return { ...defaults, ...JSON.parse(fs.readFileSync(path.join(home, "desktop.json"), "utf8")) };
    } catch {
      return defaults;
    }
  };
  const pausedUntil = (): number | undefined => {
    try {
      return JSON.parse(fs.readFileSync(path.join(home, "paused"), "utf8")).until;
    } catch {
      return undefined;
    }
  };
  return {
    name: "dscp-dev-bridge",
    apply: "serve",
    configureServer(server) {
      server.middlewares.use("/__dev/", async (req, res) => {
        const url = new URL(req.url ?? "/", "http://dev");
        const send = (code: number, body: unknown) => {
          res.statusCode = code;
          res.setHeader("content-type", "application/json");
          res.end(JSON.stringify(body));
        };
        // The window's own requests carry this header. A page on another
        // origin cannot send it without a preflight the dev server refuses,
        // and without it `<img src=".../__dev/free">` emptied the downloads
        // of any developer who opened that page (U53).
        if (req.headers["x-dscp-dev"] !== "1") return send(403, { error: "not from the app's window" });
        try {
          if (url.pathname === "/status") {
            const raw = fs.readFileSync(path.join(home, "status.json"), "utf8");
            const s = JSON.parse(raw);
            s.fresh = Date.now() / 1000 - s.updated_at < 75 && !s.stopped;
            s.managed = false;
            const until = pausedUntil();
            if (until && until > Date.now() / 1000) s.paused_until = until;
            return send(200, s);
          }
          // As `agent::cannot_lend`: what the agent last said (a Mac is known
          // inside the app without asking).
          if (url.pathname === "/lend") {
            let said: { problems?: { code: string }[] } = {};
            try {
              said = JSON.parse(fs.readFileSync(path.join(home, "status.json"), "utf8"));
            } catch {
              // No agent has run here.
            }
            return send(200, said.problems?.find((p) => p.code === "no-nvidia-here") ?? null);
          }
          if (url.pathname === "/pause") {
            const f = path.join(home, "paused");
            if (url.searchParams.get("on") !== "1") fs.rmSync(f, { force: true });
            else {
              // As `agent::pause_end` works it out inside the app.
              const span = url.searchParams.get("span");
              const now = new Date();
              const morning = new Date(now);
              morning.setHours(8, 0, 0, 0);
              if (morning <= now) morning.setDate(morning.getDate() + 1);
              const until = span === "hour" ? now.getTime() + 3_600_000 : span === "tomorrow" ? morning.getTime() : 0;
              fs.writeFileSync(f, until ? JSON.stringify({ until: Math.floor(until / 1000) }) : "");
            }
            return send(200, {});
          }
          if (url.pathname === "/pair") {
            fs.writeFileSync(path.join(home, "pair.request"), "");
            return send(200, {});
          }
          if (url.pathname === "/log") {
            let log = "";
            try {
              log = fs.readFileSync(path.join(home, "agent.log"), "utf8").split("\n").filter(Boolean).slice(-200).join("\n");
            } catch {
              // No log yet.
            }
            return send(200, { log });
          }
          if (url.pathname === "/restart") {
            return send(200, {});
          }
          if (url.pathname === "/free") {
            fs.writeFileSync(path.join(home, "clear.request"), "");
            return send(200, {});
          }
          if (url.pathname === "/settings") return send(200, settings());
          // As `agent::has_pool`: joined, or a coordinator set by hand.
          if (url.pathname === "/has-pool") return send(200, devPool !== null || settings().orchestrator.trim() !== "");
          // Joining is the worker's, and the dev bridge runs no worker: these
          // keep a pretend pool in memory so the screens can be built.
          if (url.pathname === "/pool") return send(200, devPool);
          if (url.pathname === "/leave") {
            devPool = null;
            return send(200, {});
          }
          if (url.pathname === "/discover") {
            return send(200, { found: true, source: "the cable", pool_id: "40bca4eaf9d2b097ff8dbaa4d61767ed",
                               name: "Physics Lab", words: "paper water dusk ouch" });
          }
          if (url.pathname === "/join") {
            const link = url.searchParams.get("link") ?? "";
            if (!link.includes("dscp1,") && !url.searchParams.get("at") && !url.searchParams.get("pool")) {
              return send(400, { error: "That is not a join link or a code. Paste the whole link, or type the code and the coordinator's address." });
            }
            devPool = { pool_id: "40bca4eaf9d2b097ff8dbaa4d61767ed", name: "Physics Lab",
                        bases: [orchestrator || "http://192.168.10.5:47615"], node_id: os.hostname(), tier: 2 };
            return send(200, devPool);
          }
          if (url.pathname.startsWith("/api/")) {
            const r = await fetch(`${orchestrator}/api/v1/${url.pathname.slice(5)}${url.search}`);
            return send(r.status, await r.json());
          }
          send(404, { error: "no such dev route" });
        } catch (e) {
          send(500, { error: e instanceof Error ? e.message : String(e) });
        }
      });
    },
  };
}

export default defineConfig({
  plugins: [react(), devBridge()],
  resolve: {
    alias: { "@dash": dashboard, "@": dashboard },
    // The dashboard has its own node_modules. Two copies of React in one page
    // is two sets of hooks, and the shared components would break.
    dedupe: ["react", "react-dom", "lucide-react"],
  },
  // `lib/orchestrator.ts` reads two Next.js build-time variables; the desktop
  // never calls the orchestrator from the page, so they are simply absent.
  define: {
    "process.env.NEXT_PUBLIC_DAEMON_URL": "undefined",
    "process.env.NEXT_PUBLIC_DSCP_SAME_ORIGIN": "undefined",
  },
  clearScreen: false,
  server: { port: 1420, strictPort: true, fs: { allow: [import.meta.dirname, dashboard] } },
  build: { target: "es2022", outDir: "dist", chunkSizeWarningLimit: 400 },
});
