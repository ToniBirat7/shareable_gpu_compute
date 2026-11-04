# Desktop app

The Tier 2 client: a tray icon and a window over the worker, installed together with it, in sync with the web dashboard.
The decision is D31 in [`../DECISIONS.md`](../DECISIONS.md).
Built and checked on Linux on 2026-09-23 (see *What was verified*); the Windows and macOS installers are configured and have not been built.

## The shape of it

```
                 the pool (orchestrator, /api/v1) - the only shared state
                    ^                         ^
        heartbeats, |                         | the same GETs
        jobs, pause | worker token            | (made from Rust, not the page)
                    |                         |
  +-----------------+----+          +---------+-----------------------+
  | dscp-worker agent    |  files   | DSCP desktop (Tauri)            |
  |  - trains, yields    | <------> |  - tray: status, pause, quit    |
  |  - status.json  -----+--------> |  - window, only while open      |
  |  - reads: paused,    |          |    (React, the dashboard's      |
  |    pair.request <----+--------- |     design system)              |
  +----------------------+          +---------------------------------+
         $DSCP_HOME                          ^ web dashboard reads the
                                             | same /api/v1: nothing to sync
```

Three rules keep the app, the web dashboard and the worker from disagreeing:

1. **Pool state lives only at the orchestrator.** The app's Pool page and the dashboard read the same routes; there is no cache to go stale.
2. **Machine state is published by the agent**, not reconstructed by the app: `$DSCP_HOME/status.json`, written by `worker/src/status.rs` on every change and every heartbeat.
3. **Every control goes through the agent.** The app never talks to the orchestrator as the machine. Pausing is a file the agent's guard reads; pairing is a file the agent answers.

## Files in `$DSCP_HOME`

| File | Written by | Read by | Meaning |
|---|---|---|---|
| `status.json` | agent | app, `dscp-worker status` | what the agent is doing; schema below |
| `paused` | app, `dscp-worker pause` | agent (guard, every 2 s) | exists = the owner paused sharing; empty until resumed, or `{"until": <unix s>}` for a pause the guard lifts at that time by removing the file (F17) |
| `pair.request` | app | agent (every 1 s) | mint a pairing code; the agent deletes it and answers in `status.json` |
| `clear.request` | app ("Free N GB") | agent (between jobs) | empty the downloads (`storage::downloads`: models, datasets, hf-cache, pip-cache) as `dscp storage clear` does, refused while a job runs; the agent deletes it either way and answers in `cleared` |
| `agent-stop-<pid>` | app, on Windows | the agent with that pid (every 1 s) | exists = stop, as SIGTERM asks where there is one; the agent deletes it, stops its trainer and detaches. By pid, so a service's agent in the same home is never asked |
| `desktop.json` | app | app | the app's settings: coordinator, web URL, name, memory limit, whether it runs the agent |
| `pool.json` | `dscp-worker join`, which the app runs | agent, app | the pool this machine joined: its id, name and addresses, this machine's name and tier; nothing secret (D36) |
| `agent.log` | agent started by the app | a person, and the app's Settings (its last 200 lines, F21) | its output, truncated on each start |
| `told-closing` | app | app | that this machine was told once, on the window's first close, that the app goes on in the tray (F21) |

`status.json`, schema 1:

| Field | |
|---|---|
| `state` | `starting`, `idle`, `training`, `paused`, `yielded`, `offline`, `stopped`, derived from the fields below so it cannot contradict them |
| `node_id`, `device_id`, `tier` | identity and tier of this node in the pool |
| `version`, `aligned_from` | current package version and any version it self-aligned from |
| `orchestrator`, `pin` | active coordinator URL and the certificate key pin when TLS is active |
| `connected`, `last_contact` | the last heartbeat's outcome and when one last succeeded |
| `yielded`, `yield_reason` | the guard's verdict; `paused` is the owner's |
| `job` | model, mode, group, stage of total, layers, start time; null when idle |
| `last_job` | the job before, once one has ended: id, model, mode, the `steps` this machine ran of it, how its part `ended` (`finished`, `cancelled`, `failed`, `stepped-aside`, `stopped`), start and end; carried across a restart of the agent (F19) |
| `fetching` | `{kind, model, bytes, total}` while the job in hand waits on a download: `model` measured from its folder every 2 s, with `total` the size the fetcher writes to `fetch.size` before its first byte (null until then), or `dataset` from the transfer every second, with the pool's size; null otherwise (F22) |
| `cleared` | `{bytes, error, at}`, the answer to the last `clear.request` (F22) |
| `gpu_name`, `vram_total_gb`, `vram_free_gb` | the card, as the agent measured it at start (with `DSCP_VRAM_LIMIT_GB` applied) |
| `interfaces` | what the agent advertises (D28) |
| `pairing` | `{code, expires_at}` after a `pair.request` |
| `problems`, `problem` | structured problems catalogue list and settled string representation |
| `storage` | disk usage report for models, datasets, and cache |
| `runtime_build` | `{phase, step, steps, started_at}` while an agent with no runtime builds one before it joins, null otherwise; the agent rewrites the file every 20 s meanwhile, so minutes of downloading do not read as a dead agent |
| `pid`, `updated_at`, `stopped` | how the app tells a live agent from a dead one's last word: fresh means written in the last 75 s by a running process that has not said it stopped |

A reader that sees a newer `schema` than it knows shows what it understands.

## Pausing

`paused` is `Signal::Paused` in `worker/src/guard.rs`, so it does exactly what a battery yield does: the trainer is stopped, the orchestrator is told `yielded` with reason `paused`, the agent stops polling for work, and the dashboard shows "paused by owner".
Unlike the sensors it is not debounced and not held: it fires on the first sample and releases on the first clear one, because a person pressed it.
It works with `DSCP_GUARD=0`, which turns off the machine's opinions about batteries and games, not its owner's say.
Measured: pause to `paused` in the app and at the orchestrator in 1.6 s; resume to `idle` in 1.6 s.

## Pairing with the web

Settings, *Follow this machine on the web*: the app writes `pair.request`, the agent calls `POST /api/v1/devices/{id}/pair` with its worker token, and the code appears in the app.
*Open on the web* opens `{web}/join?code=GPU-XXXX`, and the join page claims it without retyping.
The code grants the browser a view of this device, nothing more, exactly as when it is typed.

## Joining a pool

Settings, *Join a pool*: one field for the link the pool's owner sent, or for a code, in which case a second field asks for the coordinator's address.
The app runs the bundled `dscp-worker join` with what was pasted, shows the worker's own sentence if it fails, and restarts the agent it manages so that it is in the pool just joined.
What was pasted is passed as arguments and never through a shell, and is refused before a process is started unless it is one word of the characters a link is made of.
Once joined the card shows the pool's name, this machine's name and whether it is a contributor or an anchor, and the fields that said the same things by hand (coordinator, web address, machine name, secret) are not shown: the agent reads `pool.json`, and a name other than the one its key enrolled under is a registration the pool refuses.
*Leave this pool* asks once, because coming back needs a new invitation; it removes `pool.json` and keeps the machine's key, so rejoining is the same machine.
**The `dscp://` scheme (2026-10-14).** The app registers it (`tauri-plugin-deep-link`: the `.desktop` file's `MimeType` and `Exec ... %u`, the Windows registry, the macOS plist), and `dscp://join/dscp1,...` opens the window on Settings with the link in the Join card and a line naming the coordinator it leads to.
It is never joined by itself: a click on a stranger's page must not move a machine into a pool, so a person reads it and presses Join.
A second launch hands its link to the running app (`tauri-plugin-single-instance` with `deep-link`); anything but a join link of the pasted kind is dropped (`offerable`, tested).
The coordinator's join page has *Open this invitation in it* beside the command.
Checked: the `.deb`'s entry, the Join card through the dev bridge (`?offer=<link>` stands in for the click), the join page at 1280 and 375 px. Not yet clicked in a browser with the package installed: node-a has no virtual display and the app's window would open on the owner's screens.

## Who runs the agent

With *Run the worker from this app* on (the default), the app starts the bundled `dscp-worker agent` at launch when no live agent is publishing, with the settings as environment (`DSCP_ORCHESTRATOR`, `DSCP_NODE_ID`, `DSCP_VRAM_LIMIT_GB`, `DSCP_ENROLMENT_SECRET`, `DSCP_TIER=2`).
It starts nothing for no pool: until one is joined by link or a coordinator is set by hand, the window, the Pool page and the tray say *No pool yet* and offer Join, and no runtime is built (S10, U33).
There is no default coordinator, and the web address defaults to the coordinator's own, which serves its pages (D36).
On a machine that joined by link only the memory limit is passed, and the other four are removed from the agent's environment, since any of them would win over `pool.json`.
Quit in the tray, or SIGTERM to the app (a logout), asks the agent to stop by SIGTERM on Unix or the `agent-stop-<pid>` file on Windows; the agent stops its trainer and detaches from the orchestrator.
An agent that something else started - a lab machine's service - is watched and never started twice or stopped.
Changing the coordinator, name, memory limit or secret restarts an agent the app started.

## The window

Four pages: **This machine** (state, pause, GPU memory, time shared, credits, current stage and loss, the week), **Network** (is there a cable, what each path carries, interfaces, measured links, the wired island), **Pool** (machines and jobs, from the dashboard's own routes) and **Settings**.
The components are the dashboard's (`@dash/components/ui`, `devices`, `theme`), and the tokens are `dashboard/app/globals.css` itself, imported through Vite, so a colour changed there is changed here.
Two departures, both for cost: the loss curve is a small SVG instead of recharts (about a megabyte), and the breathing "live" dot does not animate.
The page never calls the network: every request is a Tauri command, and the orchestrator GETs are restricted in Rust to paths under `/api/v1`.

## Cost, measured

Release build on node-a (Arch, Hyprland, RTX 3060), PSS summed over the app and its children, CPU over 30-60 s idle:

| | processes | memory | CPU |
|---|---|---|---|
| tray only, as started at login (`--hidden`) | 1 | 40 MB | 0.03% |
| window open, idle | 6 (app, WebKit web + network, sandboxed image decoder) | 324 MB | 3.6% |
| window closed again | 2 (app, WebKit network) | 165 MB | 0.07% |

The window is created when asked for and destroyed on close, which is what ends the WebKit renderer; the network process and the libraries already loaded stay until the app exits.
Before two fixes the open window cost 13.5% of a core: the dashboard's infinite breathing animation (about 4.5 points in WebKitGTK) and a full re-render on every two-second poll even when nothing changed. Both are gone; `usePoll` drops identical answers.

Package: as of v0.12.4 the release asset is `dscp-desktop_0.4.4_amd64.deb` (7.0 MiB, productName and version in `src-tauri/tauri.conf.json`) and depends on `libwebkit2gtk-4.1-0`, `libgtk-3-0` and `libayatana-appindicator3-1`.

## Building

Builds land under `/run/media/tonibirat/New Volume/dscp/target-desktop` (`src-tauri/.cargo/config.toml:6`).

```
cd desktop && npm install
./scripts/sidecar.sh               # the static worker, copied where Tauri bundles it from
npx tauri build --bundles deb      # or appimage, rpm; on Windows nsis/msi, on macOS dmg
```

Developing the page without the app: `DSCP_HOME=... DSCP_ORCHESTRATOR=... npm run dev` serves it on :1420 with a dev-only bridge (`vite.config.ts`) that answers the Tauri commands from the same files, so it runs against a real agent in a browser.
`npx tauri dev` runs the real app against that server.
`./scripts/ops/verify.sh` type-checks the page and tests and lints the Rust side.

## Per platform

| | Built | What the installer does |
|---|---|---|
| **Linux** | yes, `.deb`; `.rpm` and AppImage configured | app and worker in `/usr/bin`, desktop entry, icons, and a `ufw` profile and a `firewalld` service for ports 47599 to 47620, allowed by the package where a firewall is on (`src-tauri/linux/`) |
| **Windows** | no | NSIS, per machine, adds an inbound firewall rule for TCP 47599-47620, the block the `.deb` opens, by port because the trainer and the peer sync listen from Python (D28: a bare cable is a Public network) in `src-tauri/windows/hooks.nsh`; start-at-login is a per-user logon entry, consistent with D20. The Windows worker cross-builds (`dscp.exe`) and handles stop by file (`agent-stop-<pid>`), while the Tauri NSIS package has not been run |
| **macOS** | no | `Info.plist` carries the Local Network usage string macOS 15 asks for before reaching a cable peer. Needs a macOS worker build; training there is MPS, v2 (D3) |

## What was verified

On node-a, against a real orchestrator and a real agent:

- the agent publishes `status.json`; `dscp-worker pause` / `resume` / `status` work, and the orchestrator shows the yield as `paused`;
- pairing from the app: a code minted by the agent and claimed by the web API;
- the four pages, rendered in Chromium (Playwright) and in WebKitGTK offscreen, the engine the Linux app uses, against the live agent;
- pause from the window reaches the orchestrator;
- the release app starting the bundled static agent from its settings (name and memory limit applied at the orchestrator), and SIGTERM to the app stopping it, which detached, left no process, and wrote `stopped`;
- the app attaching to an agent it did not start, and closing without stopping it;
- the costs above.

Joining (2026-10-02) was checked in two halves and not yet as one: the worker's `join` end to end from an empty home (`tests/integration/test_coordinator.sh`), and the Settings card in Chromium against the development bridge, which keeps a pretend pool. The packaged app running the bundled worker's `join` waits for the next `.deb` build.

Not verified: the tray's menu by hand (it is built and updated; appindicator menus are not scriptable here), start-at-login, and anything on Windows or macOS.

## Not done

- Windows and macOS desktop installers, which wait on GUI bundling (the Windows worker binary itself cross-compiles in O13).
- An installer that registers the agent as a service on a Tier 1 machine from the same package; the app detects one that `install.sh` set up.
- Notifications (a job finished, the machine was paused for a week).
- Signing: the `.deb` has no dpkg signature. On the v0.8.0 release it is listed in the Ed25519-signed `SHA256SUMS`, and the worker inside it is byte-identical to the release binary; a local build carries whatever `sidecar.sh` last built.
