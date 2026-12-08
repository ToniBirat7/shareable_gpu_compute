# Zero setup: from a framework that works to one anyone can install

The plan behind D36 (`../DECISIONS.md`), which the owner decided on 2026-10-01.
Written 2026-10-01 from an audit of what a person has to do today, on each kind of machine, before a job runs.
Where it changes a locked decision it says so, and section 9 records what was decided.

## 1. The goal, and the one test for it

DSCP is to be open sourced as a framework that people on one premise (a lab, a department, an office, a flat) use together for fine-tuning and inference, over a cable, over Wi-Fi, or both.
Nobody types an address, picks a tier, opens a port by hand, installs Python, or reads a log to find out why nothing happened.
When the software cannot fix something itself (no supported GPU, a driver too old, a disk too small, a network that blocks it) it says exactly that, in the same words in the terminal, the desktop app and the web page, with the one thing the person can do about it.

**The acceptance test.**
Two people who have never seen the project, two machines that have never run it, one of them with nothing but a browser's download folder.
Person one installs the app and clicks *Start a pool here*.
Person two installs the app and joins from the link or code person one's screen shows.
Within ten minutes, with no terminal and no address typed by either, a fine-tuning job submitted from the web page is training across both machines, both see it move in real time, and a prompt typed into the web page is answered by the pool.
Then the cable between them is pulled, a lid is closed, and the first machine is rebooted, and each of those shows on both screens as what it is and resolves by itself.

Every item below exists to make that test pass, and the test is run on machines wiped between attempts.

## 2. What a person has to do today

Measured against the repository at v0.10.1, not against intent.

### To run the coordinator (the "parent")

| Step today | Evidence | Hassle |
|---|---|---|
| Clone the repository and install `uv` | `reference/DEPLOYMENT.md`, *Running the orchestrator* | needs git, a toolchain, and knowing this is the step |
| `uv run scripts/ops/orchestrator.py --host 0.0.0.0 --port 8000 --db ...` | same | a command line, a port, a database path |
| Set `DSCP_ENROLMENT_SECRET` and `DSCP_OPERATOR_TOKEN` | `reference/API.md`, *Authentication* | without them the queue is open to the network |
| Install Node, `npm install`, `npm run dev` with `NEXT_PUBLIC_DAEMON_URL` | *The dashboard* | a second runtime and a second address to type |
| Write systemd units, a backup timer and a snapshot timer | `packaging/systemd/` | hand-edited paths; done by hand on node-c on 2026-09-30 |
| Open TCP 8000 and 47599-47620 in the firewall | *Two machines and a cable* | per distribution, per profile, needs root |
| Warm the model mirror | *The model mirror* | optional, but the first worker waits for the whole download without it |

The coordinator is the only part of the system with no installer at all.

### To contribute a machine (the "child")

| Step today | Evidence | Hassle |
|---|---|---|
| `curl ... install.sh \| sh` | `scripts/install.sh` | returns 404 while the repository is private; Linux x86_64 only |
| `dscp-worker provision` | `worker/src/main.rs` | needs a Python 3.10-3.14 already on the machine; several GB; a separate command a person can skip |
| Set `DSCP_ORCHESTRATOR=http://<address>:<port>` | `agent()` defaults to `127.0.0.1:8000` | the address has to be learned from someone and typed |
| Set `DSCP_TIER` | "Tier is declared, not detected" | the person has to know what a tier is |
| Set `DSCP_ENROLMENT_SECRET` | `desktop.json`, unit files | a secret passed around by hand |
| Open TCP 47599-47620 inbound | `reference/DEPLOYMENT.md` | root, per profile; a wrong rule looks like a dead peer |
| On NetworkManager, create a link-local profile for the cable | *Two machines and a cable* | one `nmcli` line, but only if you know to |
| Enable a systemd unit, or tick start-at-login | `packaging/systemd/`, the app's Settings | node-a's unit was installed and left disabled on 2026-09-30 |

The desktop app removes the terminal from some of these (it starts the agent, pauses, pairs with the web), but its first launch still says *set the coordinator in Settings*, and it does not provision the runtime.

### To use the pool

| Step today | Evidence | Hassle |
|---|---|---|
| Submit a job from the Jobs page | `dashboard/components/jobs.tsx` | works; the page fetches `config.json` from the Hub itself |
| Name the model by directory basename, not Hub id | `CLAUDE.md`, *Gotchas* | `HuggingFaceTB/SmolLM2-360M` silently looks in the wrong place |
| Build a corpus | `daemon/data/source.py` imports `datasets` | `provision` does not install `datasets`; a machine without it cannot build one (node-c, 2026-09-28) |
| Ask the pool a question | `POST /jobs` with `mode: "generate"` | a job per prompt, text returned in `progress.outputs`; no chat page, no streaming, no API a tool can point at |
| See it live | SWR polling every 4-8 s; `GET /events` (SSE) exists and no page uses it | "real time" is a poll |

### What already works without anyone doing anything

This is the part the plan must not break, and most of it took a sprint each.

- The cable is found and used with nothing typed (D28): IPv6 link-local, every interface advertised, the cable dialled first, Wi-Fi as the fallback, measured rather than assumed.
- A job plans itself: groups, stages, layer splits, which machine listens and which dials (D6, D16, D17).
- Weights are fetched by the worker that needs them, verified by digest, under a cache cap (D15, #30, #34).
- Machines join and leave a running job at outer-sync boundaries; an empty pool sleeps and wakes (D23, Sprints A-E), rehearsed by `scripts/ops/netns_pilot.py`.
- A laptop steps aside for its owner (battery, heat, a game, another process on the card, a pause) and comes back (D18).
- The worker binary is static, signed, carries its own trainer, and upgrades itself against a compiled-in key (D4).
- Each device has a key, a history and credits (D14, D24); a browser pairs with one click.

## 3. The gaps, in the order they hurt

| # | Gap | Who meets it | Size |
|---|---|---|---|
| G1 | The coordinator has no installer: a clone, `uv`, Node, units, secrets | whoever starts a pool, first | large |
| G2 | The coordinator's address is typed on every machine | everyone who joins | medium |
| G3 | The runtime is a separate command, needs a system Python, and lacks `datasets` | everyone who joins | medium |
| G4 | The firewall is opened by hand, and a closed port looks like a dead peer | everyone, intermittently | medium |
| G5 | Role (tier) and secrets are environment variables | everyone who joins | small |
| G6 | Problems are log lines; there is no shared catalogue and no repair | whoever something breaks for | medium |
| G7 | Inference is a job per prompt with no chat page and no standard API | everyone who wants an answer rather than an adapter | medium |
| G8 | The web pages poll; the event stream is unused | everyone watching | small |
| G9 | Linux x86_64 only; no Windows or macOS worker (O13) | most laptops | large |
| G10 | One version per pool is enforced by failure (`FrameTooLarge`), not by the pool | every upgrade | small |
| G11 | The repository is not ready to be public: private, CI removed, licence stated two ways (`pyproject.toml` says MIT, `README.md` and `LICENSE` say Apache 2.0) | every outside user | small, but blocks everything |
| G12 | A model is named by directory basename | whoever submits | small |

## 4. The design

### 4.1 One program, and it carries the coordinator

Today there are three things to install (the worker binary, a repository checkout for the orchestrator, a Node project for the dashboard) and one of them is packaged.
The worker binary already carries `daemon/` and the trainer (`worker/build.rs`, since 0.9.0) and already provisions a Python runtime.
So the coordinator needs nothing new on disk except its dependencies:

- **`dscp coordinator`** starts the orchestrator from the embedded `daemon/` with the provisioned runtime's interpreter.
  The orchestrator stays Python (D9); what changes is who launches it and where its code comes from.
  `provision` gains a coordinator profile (`fastapi`, `uvicorn`, and nothing from the torch index), which is megabytes, so a machine that only coordinates never downloads PyTorch.
- **The dashboard is exported as static files and served by the coordinator itself** at `/`, embedded in the binary beside `daemon/`.
  No Node at run time, no second port, no `NEXT_PUBLIC_DAEMON_URL`: the page and the API share an origin.
  `next.config.mjs` is `output: "standalone"` today; the pages are client-rendered over `/api/v1`, so a static export is a configuration change plus removing the `/api/daemon` rewrite; every page is already a client component, and the one dynamic route (`runs/[jobId]`) has to read its id in the browser.
- **Secrets are generated, not chosen.**
  First start creates the enrolment secret, the operator token and the pool's signing key under `$DSCP_HOME/coordinator/`, mode 0600, and never prints them into a log.
  A person only ever handles a join link (4.2).
- **Service installation is a subcommand**, `dscp service install [--coordinator]`, which writes the user or system unit (and on Windows the logon task, D20) with this machine's real paths, enables it, and installs the backup and snapshot timers with it.
  What was done by hand on node-c becomes one line, and the desktop app calls the same code behind *Start a pool here*.
- **The binary is renamed `dscp`**, with `dscp-worker` kept as an alias for a release cycle, since it is no longer only a worker.

**Built 2026-10-01** (Sprint L), with three things the plan did not foresee:

- **The port is 47615, not 8000.** Inside the range every firewall instruction already opens, and 8000 was taken by another project on both machines this has run on.
- **The web page could not act on a secured coordinator.** It never sent the operator token, so submit, cancel and the artefact download all answered 401. `dscp coordinator link` prints a link whose fragment carries the token; the page keeps it in the browser and sends it as a header.
- **The rename is an alias.** The file, the release asset and every unit keep `dscp-worker`, because a running `upgrade` looks for that asset; `dscp` is a link beside it (a shim in the `.deb`).

`tests/integration/test_coordinator.sh` is the wiped-home half of section 1's test and runs in `verify.sh`: an empty `DSCP_HOME`, one command, then authentication, every page, the scripts' API base, the page and the owner's link in headless Chromium, backup, snapshot, the units through `systemd-analyze`, and a clean stop.

### 4.2 Finding the pool without typing an address

D8 rejected multicast discovery as *the* mechanism because campus AP isolation blocks exactly that, and D28 rejected it on the wire because the coordinator already knows every address.
Both stand.
What is missing is not discovery between workers, it is a new machine's **first contact** with a coordinator it has never heard of.
That is solved by a ladder, tried top to bottom, where every rung is optional and none is required:

1. **A join link.**
   The coordinator shows `https://<host>:<port>/join#<pool-id>.<token>` as text, as a QR code, and as a short code (`GPU-XXXX`, the pairing format already in use).
   The link carries every address the coordinator listens on, the pool's public key fingerprint and a short-lived enrolment token, so clicking it (the app registers the `dscp://` scheme) or pasting it is the whole of joining.
   This rung works under AP isolation, across subnets, and over a relay, because it involves no discovery at all.
2. **What this machine already knows.**
   The last coordinator it reached, and any `DSCP_ORCHESTRATOR` an administrator set, which is how an imaged lab fleet joins with no click.
3. **The campus DNS.**
   A `_dscp._tcp` SRV record in the machine's search domain: one record set once by an administrator makes every machine on the network find the pool. Unicast, so AP isolation does not touch it.
4. **The cable.**
   A machine with a wired interface asks its link-local neighbours (the all-nodes address, `ff02::1`, on that interface only) whether one of them is, or knows, a coordinator.
   Two laptops and a cable with no Wi-Fi at all then find each other.
   This is the one rung that amends a rejection, and it is in section 9 for that reason.
5. **The local network, opportunistically.**
   mDNS (`_dscp._tcp.local`), answered by coordinators and listened for by a joining machine.
   On a home or office network it makes the pool appear in the app with no link at all; on a campus network with isolation it finds nothing and costs a second. Also in section 9.
6. **Asking.**
   The app shows a field for a link, a code or an address, with the reason every rung above came up empty.

Whatever rung finds a coordinator, the machine trusts it only after checking the pool's key fingerprint against the link's, or, on rungs 3-5 where there is no link, after the person confirms the pool's name and a four-word fingerprint shown on both screens.
A machine never joins a pool because something on the network said it was one.

**Built 2026-10-02** (Sprint M, first part): rungs 1 and 2, and the typed half of rung 6.

- **`dscp coordinator invite`** (and *Add a machine* on the Fleet page) makes a link and a code; **`dscp join <link>`** or `dscp join <code> --at <address>` is the whole of joining; `dscp agent` and `dscp service install` then need no environment.
- **The link is `http://<address>:<port>/join#dscp1,p=...,o=...,a=...,t=...`**, not base64: it is one shell word with nothing to quote, it reads as what it is, and opened in a browser it is the coordinator's join page showing the two commands.
- **An invitation, not the secret.** It expires (a day by default), carries the tier its issuer chose inside its MAC, and buys only enrolling a key. The joined machine keeps nothing secret: `pool.json` holds the pool's id, name and addresses, and its own key is its credential from then on.
- **Three things the plan did not foresee.**
  Registration had to accept a machine's own token, since a joined machine has no secret to re-register with after every job and after a coordinator restart; it now proves its key again when its token has been rotated away.
  A name is a credential's scope, so an invitation cannot take one somebody holds: a second `lab-pc` becomes `lab-pc-2dcf`.
  And the code is `GPU-XXXX-XXXX`, twice the pairing code, because this one carries authority.
- **The fingerprint check is a proof, not a comparison**: whoever answers signs a nonce, and the key has to hash to the id in the link. Over plain HTTP that stops a stale address, a second coordinator and a typo, and does not stop somebody who can rewrite the traffic; it is not TLS, and the page says nothing that implies it is.
- **Left for the second part**: ~~the cable and mDNS rungs with the four-word confirmation they need, and the role proposal of 4.3~~, built 2026-10-30 (below and in 4.3).
- **The QR code, built 2026-10-15**: `coordinator invite` at a terminal prints the link as a QR code in half blocks, light modules filled as `qrencode -t UTF8` draws them, so a phone opens the join page and the page's `dscp://` link opens the app.
  Piped, it prints none, and a link too long for 80 columns gets none rather than a wrapped one that scans as nothing; `test_coordinator.sh` reads it back with `zbarimg`.
- **Rung 3, built 2026-10-14**: `dscp join <code>` with no `--at` looks up `_dscp._tcp` under the machine's search domains (lowest priority, then most weight).
  Nothing is sent to what DNS named until it has proved the key of the pool it says it is and the person has typed yes to that pool's name and **four words** (`daemon/words.txt`, the EFF short list: four of 1296 from the pool id, 41 bits), which `coordinator invite` and the page print beside the code.
  The code carries authority, so a forged answer from the network costs a refusal and never an invitation; with no terminal to ask at, it refuses and says to give the link or `--at`.
- **Rungs 4 and 5, built 2026-10-30** (`worker/src/discovery.rs`, `daemon/first_contact.py`): after rung 3, `dscp join <code>` asks the cable, then mDNS, about 350 ms each, and with nothing found says what every rung found.
  The cable: `DSCP-DISCOVER/1 cable` to `ff02::1` on each wired interface, port 47615 over UDP; a coordinator answers `DSCP-COORDINATOR/1 <port>` only to a query that reached that group on a wired interface (its socket is bound to the group with the interface as scope, so a query on Wi-Fi or sent unicast reaches nothing).
  mDNS: a one-shot PTR query for `_dscp._tcp.local` to `ff02::fb` port 5353 on every interface the worker uses, answered to the asker with an SRV that names the port; the socket shares 5353 with avahi. With nothing heard over IPv6 it asks 224.0.0.251 the same way, which the coordinator answers on every IPv4 address it uses, so a network with IPv6 off still finds the pool (S16).
  A reply carries no secret. The address it came from is dialled with its interface (`first-contact.dscp.invalid`, resolved by the worker to the scoped link-local address, since a URL cannot carry a zone), and the same proof and four words as rung 3 come before the code is sent.
  The packages' firewall profiles open UDP 47615 and 5353 beside the TCP block, the Windows installer's rule included; a coordinator installed by curl opens nothing, so `coordinator invite` prints the command for the ufw or firewalld it sees (S18).
  `tests/integration/test_join_cable.sh`, two namespaces with a wire and a second link: found over the cable and nothing sent before yes, a typed yes joins, no answer on the second link, found by mDNS with no wire, a forged pool refused before the code is sent, a silent network in about 2 s.
  Not yet crossed a real cable between two machines.
- **The `dscp://` scheme, built 2026-10-14** (`DESKTOP_APP.md`): it fills the desktop app's Join card with the link, and a person presses Join.

`tests/integration/test_coordinator.sh` carries it from an empty home: the link printed, opened in a browser, joined unquoted, nothing secret left behind, a forged pool refused, a code and a taken name, an agent told nothing registering at the invitation's tier, and coming back by its key after the coordinator restarts.

### 4.3 Parent or child: the software proposes, a person confirms once

Tier is an administrative fact (D16): a job is sized against Tier 1 alone, so a laptop that calls itself an anchor breaks the promise the scheduler makes.
That does not mean a person has to know the word.

- **`dscp doctor` already knows most of what decides it**, and gains the rest: is there a battery (a laptop), is it on a wire, how long has it been up, does it sleep on idle, how much disk and RAM, can a peer reach its listening port.
- **The first machine on a premise is offered *Start a pool here***, with a plain statement of what that means ("this computer coordinates and should stay on") and a warning if it is on battery or Wi-Fi only.
- **Every later machine is offered *Join <pool name>*** and is a contributor by default.
  The app suggests *also keep this machine available as an always-on anchor* only to a machine with no battery, a wire and days of uptime, and the coordinator's owner approves it from the web page, because Tier 1 is the pool's decision and not the machine's.
- **The coordinator can move.**
  `dscp coordinator handover <machine>` copies the database (SQLite's backup API, as `backup_db.py` does), the keys and the mirror index to another machine and redirects workers, so the first laptop that started a pool is not the pool forever.
  One coordinator at a time (D26); this is a move, not replication.

**Built 2026-10-30**, but for the handover: `dscp doctor` prints the role facts (battery, wire, uptime, sleep on idle from logind, disk, RAM, whether a peer reached the port) and, with no pool, *Start a pool here* and its warning; a Tier 2 machine with no battery, a wire and three days up is told to ask the owner.
The Fleet page shows the same suggestion on its card (`anchor_suggestion` in `GET /api/v1/workers`, `daemon/models/roles.py`) beside the existing *Make anchor* button; nothing changes a tier but that button.
The handover is not built: D37's `takeover` and `reclaim` move the pool.

### 4.4 Provisioning that cannot be skipped and cannot half-finish

- **No system Python.**
  `provision` fetches a pinned standalone CPython build (verified by digest, mirrored by the coordinator like any model file) instead of looking for an interpreter. D4 already asks for a relocatable interpreter rather than a venv over the system's.
  **Built 2026-10-08** (`reference/DEPLOYMENT.md`): python-build-standalone 3.12.15 by digest, unpacked as the runtime and as the coordinator's, a machine's own Python only when that cannot be fetched; `provision` ran to its self-check in a `debian:bookworm-slim` container with no Python. The coordinator hands on the one it built on (`GET /api/v1/runtime/<build>`), and an agent asks its pool before GitHub; not run to a job's first step in such a container (node-a's Docker has no GPU runtime, and a machine without a GPU is assigned nothing).
- **It happens on first need, with a progress bar**, not as a command: the agent provisions when it first starts without a runtime, the app shows the download, and a machine with a partial runtime resumes rather than restarts (the staging rename is already atomic; resume granularity is one wheel, and the coordinator's mirror makes those LAN-speed).
  **Built 2026-10-08, without the bar**: an agent with no runtime installs one before it joins, says `runtime-building` while it does and `runtime-failed` with the reason if it cannot; run in a container with no Python, from nothing to waiting for its pool. The app shows the sentence, not a percentage.
  **The bar, 2026-11-03**: `status.json` carries `runtime_build`, the step of four (fetching Python, installing PyTorch, installing transformers and its libraries, checking that it trains), and *This machine* draws it with the time so far.
  Steps, not a percentage: the minutes are pip's downloads, which nothing outside pip can measure.
  The pool's page cannot show it: the agent builds before it registers, so the coordinator does not know the machine yet.
  A stop during the build ends pip within a second and reads as stopped, not as `runtime-failed`.
  **2026-11-05 (S12, S13)**: a failed build names its cause from pip's last lines and keeps all of pip's output in `logs/pip.log`.
  The agent stays up and tries again after 10 min, doubling to 6 h, so `Restart=always` never rebuilds a runtime every 30 s.
  A runtime off this release's torch or transformers pins is rebuilt beside the old one at start, and if that fails the old one keeps training under `runtime-behind`.
- **`datasets` and everything a corpus build imports are in the runtime**, checked by the same self-check that imports `transformers` today.
  **Built 2026-10-08**: `datasets` 5.1.0 in every new runtime, and added in place by the agent to one built before (beside the cipher, on the same thread); a Hub dataset streamed from a fresh runtime in a container. Not in the self-check, so an older runtime is not rebuilt whole for it.
- **The coordinator does not mirror wheels (decided 2026-10-11, the owner's word).**
  The design said it would, so thirty laptops on campus Wi-Fi pull PyTorch once and twenty-nine times from the room; it is not built, and not planned.
  A coordinator that served wheels would run its code on every machine of the pool, and a CUDA PyTorch is gigabytes per architecture, which every standby would hold a copy of.
  What the coordinator does hand on is the standalone CPython (`GET /api/v1/runtime/<build>`), a single file checked against a digest compiled into the binary.
- **The wheel follows the card** (the existing table, cu126 or cu129 by compute capability), and a card with no supported wheel is a named problem (4.6), not a matmul failing minutes into a job.

### 4.5 Ports and firewalls: test, fix, or say exactly what to run

A closed port is the commonest reason two healthy machines cannot train together, and today it is indistinguishable from a dead peer.

- **Every machine tests its own reachability at start**: it asks the coordinator to dial its listening port back, on each interface, and records the answer.
  **Built 2026-10-04** (`reference/API.md`, *Dialled back*), at start and every ten minutes, and, since 2026-10-05, once from each address the machine advertises that has a route to the coordinator (the coordinator still dials only where it was asked from); an address closed beside one that is open is its own problem, `port-closed-on`.
  A cable between two machines that the coordinator is not on cannot be tested this way and is still measured by the peers themselves.
  `dscp doctor` reads the answer from the agent's own `status.json` (`reach_checked` and the `port-closed` problems, 2026-10-30), so it says yes or no without asking the coordinator, and unknown before a round has come back.
- **Where the software can open the port, it does**: the Windows installer adds a rule for the same port block (already written, `src-tauri/windows/hooks.nsh`; by port, since Python listens too); on Linux the `.deb`/`.rpm` ships a `ufw` application profile and a `firewalld` service file, applied by the package's post-install where those tools are active.
  **Built 2026-10-05** (`desktop/src-tauri/linux/`, `tests/integration/test_firewall_pkg.sh`): opened only where a firewall is on, taken back on removal and kept across an upgrade; not yet installed on a machine running either firewall.
- **Where it cannot**, the problem names the firewall, the interface and the exact command, and the scheduler meanwhile makes that machine the dialling end of every link (which end listens and which half of the model a machine holds are already separate questions, `reference/DEPLOYMENT.md`, *What will bite*).
- **A machine that can only dial is still useful**, and the planner already prefers reachability over throughput; this makes the reason visible instead of inferred.

### 4.6 One catalogue of problems, the same everywhere

Today a failure is a log line, and the three surfaces (terminal, app, web) each say what they happen to know.

- **Every condition a person can act on gets a stable code, a sentence and a remedy**, defined once (`daemon/problems.py`, mirrored into the worker at build time as the trainer is): what is wrong, whether the software is already retrying, and the one thing to do if it is not.
- **Three classes.**
  *Fixing itself* (a stalled download, a lost link, a peer that left): shown, never asks for anything.
  *Fixable with one action* (a port, a disk nearly full, a paused machine, a driver update): shown with the action, and a button where the app can do it.
  *Cannot run here* (no supported GPU, less memory than any stage needs, an unsupported OS): said once, plainly, with what would change it, and the machine is still welcome to coordinate or to use the pool.
- **`dscp doctor --fix`** applies every remedy that needs no judgement (re-provision a broken runtime, clear a stale staging directory, re-register, re-create a unit), and lists the rest.
- **The agent runs the same checks continuously**, publishes current problems in `status.json` (the `problem` field exists; it becomes a list with codes), and reports them to the coordinator, so the pool's owner sees "3 machines cannot be dialled" rather than three slow jobs.
- **A job that cannot be placed says which requirement no machine meets**, as admission already does for disk and memory; the catalogue makes those the same sentences everywhere.

### 4.7 One version per pool, kept by the pool

Machines on different versions fail as `FrameTooLarge`, far from the cause.

- **The coordinator states the version the pool runs** in the registration reply.
- **A worker on another version upgrades or downgrades itself to it** before taking work, through the existing signed `upgrade` path, fetching the release from the coordinator's mirror so a closed network needs no internet.
  **Built 2026-10-08** (`reference/API.md`, *A machine turned away aligns itself*): the coordinator serves the signed release it is, and an agent turned away replaces itself and starts again as the pool's version; the desktop app says so on *This machine* and in a system notification. Not run on two real machines on two versions.
  A binary a package put where only an administrator writes (`/usr/bin` from the `.deb`, Program Files) aligns into this user's own copy, `$DSCP_HOME/bin/dscp-worker`, and starts again as that; started from the package again it goes to that copy without fetching it, and the desktop app starts the copy when it is a later release than the one it carries (S8).
- **The coordinator's own upgrade is explicit** (`dscp coordinator upgrade`, built 2026-10-11), installs the signed release, restarts the coordinator's unit at once, and the workers follow.
  The first design drained running jobs to a boundary and hibernated them; the owner chose a plain restart on 2026-10-11, since the pool's state is in its database and every machine retries and re-registers by its own key, so the gap is seconds.
  A button on the page is not built.
- **The desktop package updates the same way**, since it carries the worker; Tauri's updater checks the same signature chain.

### 4.8 Real time, everywhere, from one stream

- **The pages subscribe to `GET /events`** (it exists, with keepalives and the proxy headers) and fall back to polling only when the stream drops; SWR's cache is updated from events, so no page is rewritten around it. **Built for the dashboard 2026-10-08** (`dashboard/lib/live.ts`): an event revalidates the queries it touches, each query is asked at most every 30 s while the stream is open, and at its own interval when it is not.
- **The same stream feeds the desktop app** through its Rust side, replacing the two-second poll of pool routes while the window is open. **Built 2026-10-08** (`desktop/src-tauri/src/live.rs`): held only while the window exists, let go after 40 s without a `ping`, each event handed to the page, which asks again only for what it touches; the machine's own `status.json` is still read every two seconds.
- **Resumption is shown as a fact, not inferred from a gap**: "asleep since 18:02, resumes from step 4,210 when a machine returns", "node-c stepped aside (card in use), its group rejoins at the next sync", each from state the coordinator already holds (D23, D33).
  **The first half built 2026-10-08**: a job records when it went to sleep (`asleep_since`, kept across a coordinator restart), and the run's card says "Asleep since 19:17: nobody is attached. It resumes from step 4,210 when a machine joins." A group sitting out a sync is said the same way on the run's page since the same day: "Group 1 sits out this sync: node-c stepped aside (in use). It rejoins at the next sync, and is let go after one more missed."
- **Each person sees their own machine and the pool on the same screen**: what it is doing now, what it earned, and why it is idle when it is.

### 4.9 Inference as a first-class use, not a job type

Fine-tuning is the half that is built. Inference today is `mode: "generate"`: a job per prompt, measured at 35-44 tokens/s across two machines.

- **An OpenAI-compatible endpoint on the coordinator** (`/v1/chat/completions`, `/v1/models`, streaming), so any existing tool, notebook or editor plugin points at the pool by changing a base URL.
- **A served model is a long-lived placement**, planned like a job and kept warm while there is demand, released when the pool needs the memory for training or nobody has asked for a while; it uses the same stages, boundaries and guards.
- **Adapters the pool trained are served from the pool**: finish a fine-tune, click *Try it*, and the base stays loaded while the adapter is attached.
- **A chat page in the web UI and the app**, streaming tokens, showing which machines answered.
- **Honest limits, stated in the UI**: tokens per second fall with every boundary crossed over Wi-Fi, a machine stepping aside interrupts an answer, and a model larger than the pool can hold is refused with the arithmetic.

**Many people at once, and what the wire buys** (the owner's direction, 2026-10-02; D37).
The endpoint is to serve a department the way a hosted model does: several people asking at the same moment, from any tool that speaks the OpenAI API, inside the premise's network.

- **Requests share a forward pass.**
  A served placement decodes every active conversation in one batch per token (continuous batching: a request joins at the next token and leaves when it ends), so ten people cost one pipeline, not ten.
  Each stage keeps its own half of every conversation's key-value cache; nothing but the boundary activation crosses a link.
- **Two different costs cross a boundary, and they want different things from the network.**
  *Decoding* sends `2 h` bytes per conversation per token (10 KB at `h = 5120`, half that at int8), so bandwidth is irrelevant and the round trip is everything: one per boundary per token, measured on 2026-09-24 for a 4 KB hop at 5.62 ms median and 64.9 ms p99 over Wi-Fi against 0.356 and 0.911 ms over the cable (`research/WIRED_LINKS.md` section 10).
  *Reading the prompt* sends `2 T h` bytes once: a 4,000-token prompt at `h = 5120` is 41 MB a boundary, four seconds at 10 MB/s of Wi-Fi and a third of a second on gigabit.
  So Wi-Fi answers chat-length prompts well and long documents slowly, and a switch is what makes a pool feel like a service when many people paste long prompts.
- **What was measured here**: Qwen2.5-7B at nf4 split node-c 0-23 / node-a 23-28 over Wi-Fi, greedy, 42-44 tokens/s (2026-09-29); Qwen3-4B at bf16, which node-a cannot hold alone, 35-36 tokens/s.
  For scale, published figures for llama.cpp's RPC backend on a 70B at Q4 across two nodes are 2.8 tokens/s on gigabit and 6.1 on 2.5 GbE, and exo lost 90% of single-GPU throughput on two nodes; the pipeline split is the cheap kind of distribution, and a layer boundary is the only thing it sends.
- **No stage waits, and nothing is sliced to get that** (`research/TENSOR_VS_PIPELINE.md`, 2026-10-03).
  One conversation through `P` stages leaves each stage idle `(P-1)/P` of the time; the batch fills that with other conversations, and when a pass's compute starts to grow with the batch, the conversations are split into one cohort per stage so every stage always has one.
  Tensor parallelism reaches the same end by summing partial results twice per layer, 56 round trips a token at 7B against one, and is refused between machines (D5).
- **A draft model, after batching** (Q6).
  A small model of the target's own family proposes several tokens and the pipeline checks them in one pass, which costs one round trip per boundary however many it carries; under greedy decoding the answer is the same, token for token.
  It needs the key-value cache to give back a rejected suffix, so the static cache keeps a length per conversation that can move back.
  It spends the same spare capacity batching does, so it is for one person asking, and it turns itself off when the batch is large.
- **Fairness and limits are the coordinator's**: a key per person (minted by the owner, revocable, never the operator token), a queue with a cap on conversations in flight and on tokens per request, round-robin between people rather than first come, and usage recorded per key.
- **It listens where the owner says**: the premise's network by default, never a public address by itself (`SECURITY.md`), and behind 4.15's encryption before it is offered to anybody the owner would not show a prompt to.
- **Bigger than Wi-Fi allows, on a switch.**
  D21 sizes split fine-tuning at 7-40B, and at 32B a Wi-Fi boundary takes about as long as the compute it feeds (`research/WIRED_LINKS.md` section 4: a margin of 0.8-2.2x on Wi-Fi, 19x on gigabit).
  On a switched segment the link stops being the limit and the pool's summed memory becomes it, so a 70B at nf4 (about 40 GB of weights) is a question of how many cards are on the switch.
  Unmeasured: nothing above 14B has been held by this pool, and no job has run on a real switch (O11).

### 4.10 Every platform people actually have

O13 is unchanged in content and moves up in priority, because "zero setup" on a campus is mostly Windows laptops.

- **Windows worker**: the networking is portable; the open work is a graceful stop (no SIGTERM), the Task Scheduler logon entry (D20), and the installer's firewall rule. Signed through SignPath Foundation once the project is public (`reference/DEPLOYMENT.md`, *Signing*).
- **macOS worker**: builds as a coordinator and a pool client first; training on MPS is D3's v2 work and stays there.
- **Linux**: `.deb` exists; `.rpm` and AppImage are configured and unbuilt; an `aarch64` worker for the coordinator role on small boards.
- **A machine with no supported GPU is a first-class citizen** as a coordinator or a client, and is told so instead of being told it failed.

### 4.11 Ready to be public

None of this is engineering depth, and all of it blocks an outside user's first minute.

- **Make the repository public**, which is what makes the install line and `upgrade` work at all.
- **One licence, stated once**: `LICENSE` and `README.md` say Apache 2.0 and `pyproject.toml` says MIT. Fix the manifest (and `Cargo.toml`, `package.json`) to match the file.
- **CI back**, since it was removed in August 2026: `verify.sh --fast` on every push, the full run and a release build on a tag. An open project without it cannot take a contribution.
- **`SECURITY.md`** (how to report, what the trust model is and is not: one premise, not the open internet) and a code of conduct beside the existing `CONTRIBUTING.md`.
- **History checked for secrets** before the switch; the release key's private half has never been in the tree, and that should be confirmed rather than assumed.
  **Checked 2026-10-09** with `scripts/ops/history_check.sh`, to be run again at the switch: 921 commits on every branch, gitleaks' 144 findings all public keys or test placeholders (allowed by name in `scripts/ops/gitleaks.toml` and `gitleaks.ignore`), and the release key's private half in none of 4261 objects in six forms it could have been pasted as.
- **A quickstart that is the acceptance test of section 1**, at the top of `README.md`, and nothing else on the first screen.
- **No telemetry.** A framework run inside institutions should not phone home, and saying so is a feature.

### 4.12 Any machine can coordinate: succession by vote

The owner's direction of 2026-10-02 (D37): the pool must not die with the machine that started it, the machines choose the coordinator among themselves, and every machine keeps the folders a coordinator needs, because any of them may be chosen.
4.3's handover covered a coordinator that leaves on purpose; this covers one that is simply gone.

**One coordinator at a time, still.**
D26's single writer stands: SQLite has one writer, and two coordinators planning the same job is the failure this section exists to prevent.
What changes is that the others hold a copy and one of them can take over.

- **Every eligible machine is a standby.**
  It keeps `data/replica/` (4.13): the orchestrator's database as of the last snapshot the coordinator sent, with a term and a sequence number.
  The database is megabytes; a snapshot is SQLite's backup API, the code `backup_db.py` already runs, sent on every job state change and every outer close.
  The big files (global weights, merged adapters, corpora) are content-addressed and fetched by digest through the mirror the pool already has, so a standby pulls only what it lacks.
  **Revised by D39 (2026-10-05)**: that holds up to 2 GB a job. A full-weight job's weights are mirrored to nobody, and a successor takes them from the groups, which hold what they were last served.
  **The database half built 2026-10-05** (`reference/API.md`, *The pool's state on every machine*): pulled, not pushed, by each agent at its heartbeat, so a copy is at most thirty seconds behind and not exact to the outer close; the files are next.
  Not WAL streaming: Litestream has no failover and LiteFS needs FUSE and a Consul lease, which is two more things to install on a student's laptop.
  What a takeover loses is what a coordinator restart loses today: the steps since the last outer close.
- **Who is eligible is the same fact as who may anchor** (4.3): no battery or on mains, days of uptime, room on the disk, a port others can dial.
  A laptop is eligible when nothing better exists, and the pool says so.
- **An election happens in three cases**: a majority has not heard the coordinator for 90 seconds (three heartbeats, the bound the barrier already uses); the owner presses *Move the pool to the best machine*; or the coordinator says it is leaving.
- **Each machine casts one ballot, signed with its own key**, for the next term.
  It votes for the best candidate **it can actually dial**, ranked by a rule every machine computes the same way from the replicated roster: anchors before contributors, wired before wireless, the freshest replica, the longest uptime, then the device id.
  **The rule built 2026-10-05** (`daemon/succession.json`), with no battery ranked before a battery, between the cable and the replica.
  A candidate whose replica is older than the voter's is refused, which is Raft's rule and for Raft's reason: the winner must not have forgotten a job the others remember.
  Reachability is why this is a vote and not a formula: the coordinator is the hub of every outer sync, and the best machine on paper is useless if half the room cannot reach it.
- **The winner needs ballots from more than half of the roster**, the machines that were heartbeating when the last snapshot was taken.
  That is what stops two coordinators: a cable island cut off from the Wi-Fi cannot elect one while the larger half still has one.
- **Two machines cannot make a majority of one.**
  With one machine left, nothing is elected automatically: its owner is offered *Take over this pool*, which is a person breaking the tie, and the term rises.
  When the old coordinator comes back it sees a higher term and stands down to a standby.
- **Authority moves by certificate, not by copying the pool's key.**
  The pool's private key stays on the machine that made it.
  While it is alive, the coordinator signs for each standby a statement that this device may coordinate this pool, and those statements are in the replica.
  A new coordinator proves itself to a worker with that statement and the ballots, and the worker checks both against the pool id in `pool.json`, which it has had since it joined.
  A key copied to every laptop would let a machine evicted last term mint invitations for ever.
  **Built 2026-10-05** for the claim and for a person's takeover (`reference/API.md`, *A machine in the pool's place*): the pool also signs the roster, because a majority is of something and the candidate cannot be the one who says of what; a machine in the pool's place answers on its own key, repeats the pool's words and invites nobody.
  **And the vote, the same day**: after 90 s of silence a machine that may coordinate stands on the pool's port, 30 s later every machine gives one ballot, written to disk first, to the best candidate it can dial, and a candidate with a majority of the roster holds a claim every machine counts as elected.
  **2026-10-07**: the elected machine starts the coordinator by itself, and a candidate nobody chose in a minute stands aside for one the room can reach, or stands again at the next term when nobody else is standing.
  And every running agent goes where the pool went without a restart, the elected machine's own included; one started in the middle of an outage waits and votes.
  The machine that made the pool, returning or cut off with a minority, finds the pool has moved on and stops coordinating it.
  It takes the pool back on a person's word (`dscp coordinator reclaim`): the stand-in's state sealed to the pool's key, the stand-in stopping, the maker at the next term.
  A job in flight across a takeover is what is left to show (`reference/SESSION_LOG.md`, U5b and U6).
- **Workers follow the highest term they can verify**, and a join link made before the election still works, because it names the pool and every address the roster knows, not one machine.
- **Jobs do not restart.**
  The new coordinator loads the replica exactly as a restarted one loads its database, running stages keep training through the gap as they do through a restart, and the first outer close after the election is where everything rejoins.

Tested in `netns_pilot.py` before any hardware: the coordinator killed mid-interval, a partition with the coordinator on the small side, two machines with one lost, and a returning old coordinator.

### 4.13 One folder tree, chosen once, the same on every machine

Everything DSCP keeps lives under one root, and the tree is the same on a contributor, an anchor and a coordinator, so promotion (4.12) moves no files.
Most of it exists today as `$DSCP_HOME`; what is new is that a person chooses the root once, sees what each folder costs, and can move it.

```
<root>/
  identity/      this machine's key                              never leaves, never copied
  pool.json      the pool this machine joined                    nothing secret
  models/        base model weights                              a cache, capped (D15)
  datasets/      the parts of a dataset leased here (D25)        a cache, capped
  adapters/      what this machine trained, and what resumes it
  data/          a pool's state, when this machine coordinates   the database, or a standby's replica of it
  coordinator/   a pool's keys and the coordinator's own Python
  backups/       copies of a pool's state
  snapshots/     hourly records of unfinished jobs
  runtime/       Python and PyTorch                              made again by itself
  src/           the trainer the binary carries                  made again by itself
  logs/  tmp/
  status.json    what this machine is doing (D31)
```

These are the names the worker already used; nothing moves.
**Built 2026-10-02**: the tree is defined once (`worker/src/storage.rs`), made on every machine when it joins and when its agent starts, with `identity/`, `data/`, `coordinator/` and `backups/` readable by their owner alone; `dscp storage` shows each folder's size, what it is and whether it may be cleared, says when the root is on a USB disk, and `--json` gives the same to the app and the page.
**Built 2026-10-02, the corpus**: one machine builds a job's corpus and the rest fetch it through the coordinator (`GET`/`PUT /corpora/<key>.bin`, `reference/API.md`), streamed both ways, resumed by range when a transfer is cut, and checked against a digest of the whole file before a trainer sees it.
Measured on one machine: 300 MB up in 0.86 s and down in 0.67 s with the coordinator at 80 MB.
**Run as a job 2026-10-03** on node-a: two workers with their own homes, a `file:` dataset, a two-group SmolLM2-135M pre-train; one built the corpus and gave it to the pool, the other waited and fetched it (211,994 bytes), five outer syncs each, no restart (`reference/INCIDENTS.md`).
Not yet run between two machines: node-c is reachable only from the office network.
**Built 2026-10-03**: `dscp storage clear` and `dscp storage move` (a rename on one disk, a copy read back by SHA-256 across two, the old path left as a link).
**Built 2026-10-03**: a cap on built corpora, on a worker's `datasets/` and the coordinator's `corpora/` alike (`DSCP_MAX_DATASETS_GB`, 20 unless set): the least recently used go, never the one a job is about to read.
**Built 2026-10-03**: a builder whose trainer stops, or that cannot hand its corpus over, gives up its claim at once (`DELETE /corpora/<key>.bin`), so the next machine builds instead of waiting 30 minutes.
**Built 2026-10-04**: the coordinator builds the corpus itself at submission when the dataset is an upload and its machine has the tokeniser, in a process of its own, and tells machines that ask to wait for it (`reference/API.md`); run in a job the same day, where both workers fetched and neither built.
**Built 2026-10-04, the chooser**: `scripts/install.sh` gives a machine with no `~/.dscp` its root, asked at a terminal (a number, a typed path, or Enter) and otherwise the internal disk with the most free room, never a USB disk nor one that cannot hold a link; a root elsewhere is that folder with `~/.dscp` linking to it, which is what `dscp storage move` leaves.
A disk that holds a Windows installation (`Windows/System32`) is never offered, from 2026-10-05: on node-a it was the roomiest, and both of that machine's data partitions are NTFS, so the folder tells them apart where the filesystem cannot.
**Built 2026-10-04, leased spans**: where the coordinator holds the corpus, a machine is sent the windows it is leased and the start of the next pass, with a digest, and never the corpus or the dataset (`reference/API.md`).
Left: the cap shown and set from `dscp storage` instead of an environment variable.

- **The installer asks one question**, where to keep it, and shows each disk with its free space and what a first model needs.
  It prefers the largest internal disk and refuses a removable one: node-a's external drive disconnected twice in four days and took a running trainer and its supervisor with it (`reference/GOTCHAS.md`).
- **`dscp storage`**, and the same card in the app and on the web: each folder's size, its cap, what is safe to clear, and *Move to another disk*, which copies, verifies, switches and only then removes.
- **Two caps, not one**: models (D15) and datasets, each a number the person sets and sees, evicted least recently used and never while a job holds the file.
- **A dataset is chosen once, by the person who submits**, as a Hub name, a file dropped on the page (`.jsonl`, `.txt`, `.csv`) or a folder on the coordinator.
  The coordinator tokenises it once into the corpus the trainer already reads and serves it to the pool; each machine fetches only the spans it is leased (D25) into its own `datasets/`.
  Nobody copies a `.bin` by hand, which is how node-c got its corpus for the 7B run.
- **A model is chosen the same way**, by its Hub name or a folder, and named by what it is rather than by a directory's basename (G12).
  A machine in a split fetches only the shards its layers are in, which it already does.
- **Nothing private leaves a folder it should not**: `identity/` and `coordinator/` are mode 0700, excluded from every snapshot sent to a standby, and from `doctor --report`.

### 4.14 Containers are an option for an administrator, not the way to install

Asked on 2026-10-02: the machines have the NVIDIA container toolkit, so should DSCP ship as a container instead of fighting for a zero-setup binary.
No, and the reasons are about who is installing.

- **On Windows a GPU container needs three things before DSCP**: WSL 2 (virtualisation switched on in firmware, an administrator), Docker Desktop, and the NVIDIA toolkit inside it, on Windows 11 22H2 or later.
  The binary needs none of them, and most student laptops are Windows.
- **A container cannot see what the guards watch.**
  The fullscreen guard reads the desktop session, the battery guard reads the host's power state, and the cable rung needs the host's link-local addresses; each would need a privilege that makes the container a worse-isolated binary.
- **It does not remove the hard part.**
  The image still carries Python and PyTorch, 6.8 GB on node-a today, and the driver still has to match on the host.
- **Where it does earn its place is a lab server** an administrator already runs with the toolkit, or a cluster with a scheduler: there an image is the unit they deploy.

So the binary and the desktop package stay the product, and Sprint S publishes one image built from the same release (the binary, with `runtime/` in a volume), documented for Tier 1 machines and coordinators.
node-a's Docker has no NVIDIA runtime (checked 2026-10-02: `runc` only), so the image's GPU path is tested on node-c or not claimed.

### 4.15 Sealed: nothing readable on the network, nothing reachable that should not be

`SECURITY.md` says today that there is no TLS and that anyone who can observe the network can read activations, weights and prompts.
That is acceptable for a pilot among people who share a corridor and not for a framework other institutions install, or for an endpoint people type questions into.

- **The control plane is TLS, pinned to the pool's key.**
  The coordinator's certificate is signed by the pool key, and a machine that joined has the pool's id, so the worker and the desktop app verify the pin with no certificate authority and no warning to click through.
  A browser cannot pin, so the web page is served over HTTPS with a certificate the owner supplies (a campus name) or over HTTP on the premise's network with the page saying which it is; the desktop app is the path that is always sealed.
  **Built 2026-10-05 for the worker** (`reference/API.md`, *Sealed*): a second port, a certificate that is the pool key signed by itself, a pinned verifier in the worker, the port in the join link, and a move-over for machines that joined before.
  The desktop app's reads use the sealed port since 2026-10-08, pinned as the agent is. The page says which it is on since 2026-10-08 (`encrypted`, `this machine` or `not encrypted` in its header); an owner-supplied certificate for the page is wired via `--page-cert` and `--page-key` (`worker/src/coordinator.rs:428`, `daemon/coordinator.py:605`).
- **The data plane is encrypted per connection.**
  Both ends already prove a value derived from the job before a tensor is read; the same exchange yields a key, and frames are sealed with an AEAD.
  Measured before it is the default, as int8 was: the cost has to be small against gigabit, or it is offered and not forced.
  **Measured 2026-10-05** (`reference/INCIDENTS.md`, `scripts/ops/bench_seal.py`): ChaCha20-Poly1305 seals at 14 to 21 times gigabit on one core, so it is the default.
  **Built 2026-10-05** (`reference/API.md`, *Sealed links*): each end offers an X25519 key in its greeting, under the proof, and every frame after is ChaCha20-Poly1305 under what the two make, a key each way, numbered.
  The cipher is `cryptography`, which `provision` installs and an agent adds to a runtime that lacks it, in place.
  A link whose two ends cannot both seal runs in the clear and says so on the job's page; the offer cannot be taken out from the path.
  Files between groups at a peer sync are sealed in `peer.rs` under a key each file's two ends make (X25519, the answer proved by the token), since 2026-10-08; before, a key from the token and a salt, which a recording and the token opened.
  Accepted in `netns_pair.py`: a tap on the cable during split inference sees the greeting and cannot find a single message, and the same run with `DSCP_SEAL=0` fails that check.
- **Every route has an owner.**
  One test walks every route across the 86 served endpoints (`tests/integration/test_route_owners.py`) and asserts which of the five credentials (anyone, joining, device, person, owner) it accepts, so a new route cannot be open by accident.
- **Dependencies are audited in `verify.sh`**: `cargo audit`, `pip-audit` against `uv.lock`, `npm audit` for the two front ends, failing on anything with a fix.
- **The frame parser and the link parser are fuzzed**, since they read bytes from other people's machines.
  **Built 2026-10-05** as seeded mutation tests inside the suites (`tests/unit/test_wire_fuzz.py`, `probe.rs`, `pool.rs`), so they run in `verify.sh` with no new tool.
  Two defects on the first run, both a peer's frame raising something other than `WireError`: malformed JSON, and a tensor dimension past what torch will view.
  **A coverage-guided fuzzer on the Python side built 2026-10-08** (`scripts/ops/fuzz.py`, atheris, a stage of `verify.sh`): the frame reader, a JSON payload, the greeting, a sealed frame and the join link, 15 s each, no findings in about 11 million inputs.
  **`cargo fuzz` on the Rust readers built 2026-10-14** (`worker/fuzz`, `scripts/ops/fuzz_rust.sh`): a join link, a pool's proof and word, a probe's hello, a weights file, a certificate, and a request to a machine that stands to coordinate.
  cargo-fuzz wants a library and the worker is one binary crate, so `worker/fuzz` names the worker's own `src/main.rs` as its library and its `build.rs` as its build script: the sources are compiled once more there and not split, and the binary that is released is the same file as before but for six entry points under `cfg(fuzzing)`.
  Ten minutes a target on the first five and 200 s on the sixth: about 660 million inputs and no finding; a panic planted in the link reader was found in 45,000.
  It needs a nightly toolchain, so it is not a stage of `verify.sh`. The Rust readers are in safe code, where the worst a peer can cause is a panic.
- **Refusing a device for good** (eviction today revokes a token and the key buys another), and a per-person quota, which `SECURITY.md` also lists as missing.
  **Refusing built 2026-10-05** (`reference/API.md`, *Refused for good*): kept on the device, asked at enrol, resume and register, said on the machine as `device-refused`; `tests/integration/test_coordinator.sh` refuses and admits a running agent from the binary.
  **A quota per machine built 2026-10-05**: 6000 requests a minute against each worker token (`DSCP_MACHINE_RPM`), `429` past it.
  Per machine and not per person: a person's share of a served model is the key's `daily_tokens`, which already existed.
- **What it still will not be**: safe on the open internet, or safe against the coordinator, which names the weights and sees every result.

### 4.16 No overhead, by measurement: native code, verified transfers, a machine that identifies itself

The owner's direction of 2026-10-02 (D38), given with two outside blueprints that `research/EXTERNAL_REVIEW_2026-10-02.md` checks claim by claim: low-level code wherever it removes overhead, custom CUDA if it is needed, transfers that stream, are hashed and survive faults, and a program that works out the machine by itself.

**Where the time goes is reported, and that report chooses the work.**

- **Every job carries a time account**: per stage, how much of a step or a decoded token was compute, the boundary codec, the wire, and waiting on a peer or the barrier.
  The trainer reports a step's time and a sync's wait today; the account adds the codec and the wire and puts all four in one place, in the job's progress and on the page.
  **Built 2026-10-04** (`daemon/utils/account.py`, `reference/API.md`): each stage's account is in the job's `progress.stages[]`, a generated token's on the first stage in `progress.outputs[]`, and a step's on one step in ten; the page does not show it yet.
  Its first numbers, on two stages of one card: compute 54 to 90% of a stage's run, waiting 8 to 44%, the int8 codec 2.2% at most, the wire under 1% on a veth (`reference/INCIDENTS.md`).
- **A part over 5% of a step or a token is rewritten lower**, and a part under it is left alone.
  Measured so far: one hop, codec and threads included, is under 1% of a token (D30), and the int8 codec is 1.3% of a step (D32's range against the 0.715 s step of 2026-09-29).
  So neither is the next thing to rewrite, and the account is what will say when that changes.
- **What is large today is decoding itself**: about 11 ms per stage per token in eager HuggingFace at batch 1.
  Batched decoding with a static key-value cache is the first fix (4.9, Sprint Q), and it is PyTorch, not a kernel.

**Custom CUDA, when the account asks for it.**

- **Inside the trainer, compiled on the machine.**
  The runtime carries NVRTC (`nvidia/cuda_nvrtc`), so a kernel is compiled for the card's own architecture at first use and launched on torch's tensors in torch's context.
  Nobody installs a toolkit or a compiler, and there is no binary per GPU generation to build and sign.
- **Never from the supervisor.**
  A second process is a second CUDA context: it cannot see the trainer's tensors, and it costs a second context's memory on a 6 GB card.
- **Every kernel has the PyTorch path beside it**, and a test requires the two to agree to the bit where the arithmetic is exact (the codec) and inside a stated tolerance where it is not.
  A card NVRTC cannot compile for runs the PyTorch path and says so (4.6).
- **Candidates, in the order the measurements suggest**: nf4's dequantise-and-multiply at 30B and above, where bitsandbytes is the known cost; then the int8 codec as one kernel instead of four elementwise ones.

**Everything large is streamed, resumable and verified.**

| What moves | Streamed | Resumes | Verified before use |
|---|---|---|---|
| Model weights, Hub or the coordinator's mirror | yes | by range | the Hub's SHA-256 per file |
| A built corpus (4.13) | yes, both ways | by range (2026-10-02) | SHA-256 of the whole file |
| An uploaded dataset | yes, both ways (2026-10-03) | by range | named by its content going in; SHA-256 of the whole file coming out |
| Outer-sync shards | yes, both ways | both ways (2026-10-03): by range down, by `content-range` up | SHA-256 of the whole file, before it has its name |
| Adapters and checkpoints | yes, both ways | both ways (2026-10-03) | SHA-256 of the whole file, before it has its name |
| The runtime's wheels | by `uv` | by wheel | by `uv`, against the index |
| A release | yes | no (it is megabytes) | Ed25519 over the checksums |
| A standby's replica (4.12) | yes | full sync | SQLite replica log (D37, `daemon/api/orchestrator.py:2738`, `tests/integration/test_replica.py`) |

- **The rows that say no are the work**: the worker sends shards, adapters and checkpoints from the file (built 2026-10-02, with write beside and rename in `trainer.py`; run in a two-group job on node-a's GPU 2026-10-03, 143 MB shards and 269 MB checkpoints, nothing left half written; a digest and a resume each way since 2026-10-03, `reference/API.md`, accepted the same day in a job with one transfer cut each way); a dataset is fetched as a corpus is (built 2026-10-03); and the replica is built this way from its first version (D37, `daemon/api/orchestrator.py:2738`, `tests/integration/test_replica.py`).
  Sending from the file matters most on the small machines: a pre-training group's shard at 1.7B, read whole, is over a gigabyte of a laptop's memory during the one moment its trainer is also at its peak.
- **SHA-256, per file.**
  One core hashes 2.1 GB/s on node-a, seventeen times gigabit; fixed-size content-addressed chunks would deduplicate nothing between two models.
  A digest per span arrives with leased spans (4.13), where no machine holds the whole file to check.
- **Rarely wrong, often cut.**
  TCP and the frame CRC make silent damage rare; what a Wi-Fi transfer does is stop.
  So the design is: keep what arrived, ask for the rest, check the whole.

**The program identifies the machine.**

| It finds | It decides | State |
|---|---|---|
| The card, its compute capability, the driver | which PyTorch build (cu126 or cu129), or that none fits | built (`worker/src/main.rs`) |
| Free and total GPU memory | what the planner may place there (D16) | built |
| Wired and wireless interfaces, link-local addresses | which path carries what (D28) | built |
| Battery, lid, a fullscreen application, temperature | when to step aside (D18) | built |
| Disks, their free space, whether they are removable | the default root, and a warning for a USB disk (4.13) | reported by `dscp storage`; chosen by the installer |
| Whether its port can be dialled | which end of a link dials (4.5) | built: the coordinator dials it back (Sprint O) |
| No supported GPU | that it can coordinate or use the pool, said once (4.6) | Sprint O |

A person is asked what the program cannot know: which pool, and where to keep things.

## 5. What "smart enough to fix itself" means, concretely

The system already recovers from the events a pool actually has; the rehearsal exists to keep it that way.
The plan extends the same idea from jobs to machines:

| Condition | Today | With this plan |
|---|---|---|
| A machine leaves, sleeps, or steps aside | handled, rehearsed | unchanged, and shown as what it is |
| The pool empties overnight | hibernates and wakes | unchanged |
| A download stalls | retried with backoff | unchanged, with progress visible |
| The runtime is missing or broken | a job fails at launch | provisioned or repaired before the machine registers |
| A port is closed | looks like a dead peer | detected at start; machine becomes a dialler; owner told the one command |
| Versions differ | `FrameTooLarge` | the worker moves to the pool's version before taking work |
| The coordinator restarts | jobs resume from the database | unchanged; workers shown "reconnecting", not "offline" |
| The coordinator's machine is going away | the pool is gone | handover to another machine |
| The coordinator's machine is gone without a word | the pool is gone | the machines elect a standby, which loads its replica; jobs rejoin at the next outer close (4.12) |
| The disk fills | admission refuses new jobs | plus a warning before it happens, and the cache evicts under its cap |
| No supported GPU | a late, obscure failure | named at install, with what the machine can still do |
| Something nobody anticipated | a log line | a problem with a code, the log attached, and `dscp doctor --report` to send |

## 6. Build order

Each sprint ends on a machine wiped clean, and each is accepted by the part of section 1's test it makes possible.
Ordered so that every step removes a manual action from a real person, and so the pilot can absorb them as they land.

| Sprint | Delivers | Closes | Accepted when |
|---|---|---|---|
| **L. The coordinator in the box** | `dscp coordinator`, generated secrets, the dashboard served from the coordinator, `dscp service install`, the rename | G1, G5 (secrets) | a wiped machine becomes a coordinator with one command and no repository, and its web page loads from the same port |
| **M. Join by link** | the join link, QR and code; the `dscp://` scheme; rungs 1, 2, 3 and 6 of the ladder; fingerprint check; role proposal | G2, G5 (tier) | a wiped second machine joins from a link with no address typed, and registers with the tier the pool's owner approved |
| **N. Provisioning by itself** | standalone CPython, provision on first need with progress, `datasets` in the runtime, wheels through the mirror, resume; the folder tree, its chooser and `dscp storage` (4.13); a dataset chosen on the page and served as leased spans | G3 | a machine with no Python trains its first job with no command run between install and step 1, on a dataset nobody copied by hand |
| **O. Problems and repair** (built 2026-10-05; its acceptance on three surfaces is not yet walked row by row) | the catalogue, reachability self-test, firewall profiles, `doctor --fix`, problems in `status.json`, the app and the web | G4, G6, G12 | each row of section 5's table is produced on purpose and shows the same sentence on all three surfaces |
| **P. One version, live pages** | the pool's version in registration and self-alignment; pages and app on `/events`; resumption stated | G8, G10 | a worker one version behind joins and is on the pool's version before its first assignment; a lid closing shows on another machine's screen within two seconds |
| **Q. Inference** | the OpenAI-compatible endpoint, warm placements, adapters attached, the chat page; the time account per decoded token (4.16), batched decoding, a key per person, a fair queue, and a draft model if the account asks for one (4.9) | G7 | an unmodified OpenAI client streams an answer from a model split across two machines, and from an adapter the pool trained; eight clients at once are answered from one placement, none starved |
| **R. Windows and macOS** | O13: the Windows worker and installer, the macOS coordinator and client | G9 | section 1's test passes with a Windows laptop as person two |
| **T. Sealed** (built 2026-10-05, and an owner's certificate for the page 2026-10-11; not captured between two real machines) | pinned TLS on the control plane, an encrypted data plane, the route-ownership test, dependency audits, fuzzing, refusing a device, quotas (4.15) | `SECURITY.md`'s *What is not* | a capture of a job and a prompt on the wire shows no activation, weight or text; every route's credential is asserted |
| **U. Succession** | the replica on every standby, the certificates, the election, takeover with a person's say on two machines (4.12) | the coordinator as a single point of failure | the coordinator's process is killed in the middle of an interval and the job finishes on the elected machine with no restart and no person |
| **S. Public** | licence, CI, `SECURITY.md`, the history check, the quickstart, a container image for lab servers (4.14), the repository made public | G11 | a stranger completes section 1's test from the README alone |

Sprint S's cheap parts (the licence line, `SECURITY.md`, CI) can be done at any time and should be done first; only the switch to public waits.
Sprints L, M and N are what the acceptance test needs at all, and are the next three in any order of preference.

**Order from 2026-10-02**, after the owner's direction (D37): N, Q, O, T, U, P, R, S.
N first because the dataset and the folders are what a first job touches; Q next because an answer is what most people want from a pool; T before U because a replica and a ballot are two more things that must not cross the network in the clear; R stays before S because the acceptance test's second person has a Windows laptop.

**What does not wait for any of this**: the two-machine dry run and the pilot (`PILOT.md`).
They test whether the system holds for a week, which is a different question from whether it installs in ten minutes, and each sprint above makes the next pilot easier to start rather than being a condition of the first.

## 7. How each sprint is tested without a second person

- **`scripts/ops/netns_pilot.py` and `netns_switch.py` stay the control-plane rehearsal**, extended as each sprint lands (a worker that arrives on the wrong version, a machine with a closed port, a coordinator handover in the middle of a day).
- **A wiped-machine harness**: a container with no Python, no repository and no `$DSCP_HOME`, in which the release binary alone must reach "registered and idle", run in `verify.sh` so that a change which reintroduces a prerequisite fails locally.
  **Built 2026-10-09** (`tests/integration/test_wiped.sh` in `verify.sh`): `debian:bookworm-slim` on the host's network, the static binary, an empty home; it joins by link, builds its runtime on first need on the Python its pool hands it, and is registered and idle with nothing wrong.
- **The same three surfaces are asserted together**: a test that injects each catalogue problem and checks the CLI text, `status.json` and the API agree, so they cannot drift.
- **The lab-server image (4.14)** is **built 2026-10-11** (`packaging/container/Dockerfile`, `scripts/ops/image.sh`, `tests/integration/test_image.sh` in `verify.sh`): the binary on debian slim, `/data` as `$DSCP_HOME`, one run to `join` and one to be the agent. Documented in `reference/DEPLOYMENT.md`; it is not published to a registry, which waits for the repository to be public.
- **The acceptance test itself is run on node-a and a second laptop**, wiped, before each release that claims a sprint.

## 8. What this plan deliberately leaves out

| | why not |
|---|---|
| Accounts and SSO | still out of scope (ROADMAP); device keys and a join link are enough for one premise, and the schema leaves room |
| Pools that span premises, NAT traversal, relays | D8's relay model stands; "one premise" is the product, and a link that carries a relay address already works |
| More than one coordinator *at a time* | D26; since D37 the others hold a replica and one can be elected (4.12), but two never write |
| Automatic NVIDIA driver installation | changing a kernel module on someone's laptop is theirs to do; the plan names the version needed and stops |
| A cloud-hosted coordinator service | the point is that the institution, or the flat, owns its pool |
| Tensor parallelism between machines, and interleaved pipeline schedules | both multiply the crossings, which are what the pool is short of; a machine with several cards is O15, and starts with one worker per card (`research/TENSOR_VS_PIPELINE.md`) |
| Reputation, payment, or anything adversarial | the trust model is people who can find each other in a corridor (REQUIREMENTS §2) |

## 9. The decisions this needed

Each of these changes or extends a locked decision, so each is a decision for the project's owner and not a task.

1. **Link-local neighbour discovery on a cable (ladder rung 4).**
   D28 rejected multicast discovery on the wire because the coordinator already knows every address.
   That holds once a machine has a coordinator; it does not cover two machines and a cable with no coordinator in common yet.
   Proposed: allow it for first contact only, on wired interfaces only, never for peer addresses.
2. **mDNS as an opportunistic rung (ladder rung 5).**
   D8 rejected it as the mechanism because AP isolation blocks it.
   Proposed: allow it as one rung that is never required, so home and office networks get a pool that appears by itself; cost on macOS is a Local Network prompt, which the app already declares for the cable.
3. **The binary's name** (`dscp`, with `dscp-worker` as an alias), since it becomes the coordinator too.
4. **Workers align themselves to the pool's version without asking.**
   Signed by the same key and fetched from the coordinator, but it is still software replacing itself on someone's machine; the alternative is a prompt in the app.
5. **Whether inference (Sprint Q) comes before Windows (Sprint R).**
   Inference widens what the pool is for; Windows widens who can join it.
6. **When the repository becomes public**, and under which licence the manifests are corrected to (the `LICENSE` file says Apache 2.0).

### Answered 2026-10-01

The owner adopted all six as below; they are D36, and D8 and D28 carry dated amendments.

| # | Answer |
|---|---|
| 1 | Yes: link-local neighbour discovery on wired interfaces, for first contact only |
| 2 | Yes: mDNS as a rung that is never required |
| 3 | Yes: `dscp`, with `dscp-worker` kept as an alias so existing units keep working |
| 4 | Yes for a service; in the desktop app, align and then say so in a notification |
| 5 | Inference (Q) before Windows and macOS (R) |
| 6 | Apache 2.0; public after the pilot and Sprints L and M |

The licence half of 6 needed no decision, since it only makes the manifests agree with the `LICENSE` file, and is done: `pyproject.toml` and both `Cargo.toml` files now say Apache-2.0.

### Answered 2026-10-02

The owner's direction, recorded as D37; D26 carries a dated amendment.

| Question | Answer |
|---|---|
| Wire, Wi-Fi or both | All three, as D28 has it; a switched segment is also where models past D21's 40B are attempted, for inference and for LoRA (4.9) |
| Inference for many people | An OpenAI-compatible endpoint on the premise's network, batched, with a key per person (4.9, Sprint Q) |
| A container instead of the binary | No: the binary and the desktop package stay the product; one image for lab servers (4.14) |
| Who coordinates | Any eligible machine, chosen by a vote of the machines; one at a time (4.12, Sprint U) |
| Where things are kept | One root a person chooses once, the same tree on every machine, with a folder for datasets and one for a coordinator's state (4.13, Sprint N) |
| Leaks and vulnerabilities | Encryption on both planes, every route's credential asserted, audits and fuzzing in `verify.sh` (4.15, Sprint T) |
| Low-level code and custom CUDA | Where a measured job says it pays (over 5% of a step or a token), inside the trainer, compiled on the machine (4.16, D38) |
| Transfers | Streamed, resumed where they were cut, checked by digest before use (4.16, D38) |
| Who works out the hardware | The program; a person is asked which pool and where to keep things (4.16, D38) |
