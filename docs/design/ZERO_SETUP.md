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
- **Left for the second part**: the QR code (a joining machine is a computer, which reads a link or a code more easily than a picture; it earns its place when the desktop app has a camera path), the `dscp://` scheme (the desktop app has a *Join a pool* field that takes the same link or code, `DESKTOP_APP.md`), the DNS record, the cable and mDNS rungs with the four-word confirmation they need, and the role proposal of 4.3.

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

### 4.4 Provisioning that cannot be skipped and cannot half-finish

- **No system Python.**
  `provision` fetches a pinned standalone CPython build (verified by digest, mirrored by the coordinator like any model file) instead of looking for an interpreter. D4 already asks for a relocatable interpreter rather than a venv over the system's.
- **It happens on first need, with a progress bar**, not as a command: the agent provisions when it first starts without a runtime, the app shows the download, and a machine with a partial runtime resumes rather than restarts (the staging rename is already atomic; resume granularity is one wheel, and the coordinator's mirror makes those LAN-speed).
- **`datasets` and everything a corpus build imports are in the runtime**, checked by the same self-check that imports `transformers` today.
- **The coordinator mirrors wheels as it mirrors weights**, so thirty laptops on campus Wi-Fi pull PyTorch once from the Hub and twenty-nine times from the room.
- **The wheel follows the card** (the existing table, cu126 or cu129 by compute capability), and a card with no supported wheel is a named problem (4.6), not a matmul failing minutes into a job.

### 4.5 Ports and firewalls: test, fix, or say exactly what to run

A closed port is the commonest reason two healthy machines cannot train together, and today it is indistinguishable from a dead peer.

- **Every machine tests its own reachability at start**: it asks the coordinator to dial its listening port back, on each interface, and records the answer.
- **Where the software can open the port, it does**: the Windows installer adds the program rule (already written, `src-tauri/windows/hooks.nsh`); on Linux the `.deb`/`.rpm` ships a `ufw` application profile and a `firewalld` service file, applied by the package's post-install where those tools are active.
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
- **The coordinator's own upgrade is explicit** (a button for the pool's owner), drains running jobs to a boundary and hibernates them, restarts, and the workers follow.
- **The desktop package updates the same way**, since it carries the worker; Tauri's updater checks the same signature chain.

### 4.8 Real time, everywhere, from one stream

- **The pages subscribe to `GET /events`** (it exists, with keepalives and the proxy headers) and fall back to polling only when the stream drops; SWR's cache is updated from events, so no page is rewritten around it.
- **The same stream feeds the desktop app** through its Rust side, replacing the two-second poll of pool routes while the window is open.
- **Resumption is shown as a fact, not inferred from a gap**: "asleep since 18:02, resumes from step 4,210 when a machine returns", "node-c stepped aside (card in use), its group rejoins at the next sync", each from state the coordinator already holds (D23, D33).
- **Each person sees their own machine and the pool on the same screen**: what it is doing now, what it earned, and why it is idle when it is.

### 4.9 Inference as a first-class use, not a job type

Fine-tuning is the half that is built. Inference today is `mode: "generate"`: a job per prompt, measured at 35-44 tokens/s across two machines.

- **An OpenAI-compatible endpoint on the coordinator** (`/v1/chat/completions`, `/v1/models`, streaming), so any existing tool, notebook or editor plugin points at the pool by changing a base URL.
- **A served model is a long-lived placement**, planned like a job and kept warm while there is demand, released when the pool needs the memory for training or nobody has asked for a while; it uses the same stages, boundaries and guards.
- **Adapters the pool trained are served from the pool**: finish a fine-tune, click *Try it*, and the base stays loaded while the adapter is attached.
- **A chat page in the web UI and the app**, streaming tokens, showing which machines answered.
- **Honest limits, stated in the UI**: tokens per second fall with every boundary crossed over Wi-Fi, a machine stepping aside interrupts an answer, and a model larger than the pool can hold is refused with the arithmetic.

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
- **A quickstart that is the acceptance test of section 1**, at the top of `README.md`, and nothing else on the first screen.
- **No telemetry.** A framework run inside institutions should not phone home, and saying so is a feature.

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
| **N. Provisioning by itself** | standalone CPython, provision on first need with progress, `datasets` in the runtime, wheels through the mirror, resume | G3 | a machine with no Python trains its first job with no command run between install and step 1 |
| **O. Problems and repair** | the catalogue, reachability self-test, firewall profiles, `doctor --fix`, problems in `status.json`, the app and the web | G4, G6, G12 | each row of section 5's table is produced on purpose and shows the same sentence on all three surfaces |
| **P. One version, live pages** | the pool's version in registration and self-alignment; pages and app on `/events`; resumption stated | G8, G10 | a worker one version behind joins and is on the pool's version before its first assignment; a lid closing shows on another machine's screen within two seconds |
| **Q. Inference** | the OpenAI-compatible endpoint, warm placements, adapters attached, the chat page | G7 | an unmodified OpenAI client streams an answer from a model split across two machines, and from an adapter the pool trained |
| **R. Windows and macOS** | O13: the Windows worker and installer, the macOS coordinator and client | G9 | section 1's test passes with a Windows laptop as person two |
| **S. Public** | licence, CI, `SECURITY.md`, the history check, the quickstart, the repository made public | G11 | a stranger completes section 1's test from the README alone |

Sprint S's cheap parts (the licence line, `SECURITY.md`, CI) can be done at any time and should be done first; only the switch to public waits.
Sprints L, M and N are what the acceptance test needs at all, and are the next three in any order of preference.

**What does not wait for any of this**: the two-machine dry run and the pilot (`PILOT.md`).
They test whether the system holds for a week, which is a different question from whether it installs in ten minutes, and each sprint above makes the next pilot easier to start rather than being a condition of the first.

## 7. How each sprint is tested without a second person

- **`scripts/ops/netns_pilot.py` and `netns_switch.py` stay the control-plane rehearsal**, extended as each sprint lands (a worker that arrives on the wrong version, a machine with a closed port, a coordinator handover in the middle of a day).
- **A wiped-machine harness**: a container with no Python, no repository and no `$DSCP_HOME`, in which the release binary alone must reach "registered and idle", run in `verify.sh` so that a change which reintroduces a prerequisite fails locally.
- **The same three surfaces are asserted together**: a test that injects each catalogue problem and checks the CLI text, `status.json` and the API agree, so they cannot drift.
- **The acceptance test itself is run on node-a and a second laptop**, wiped, before each release that claims a sprint.

## 8. What this plan deliberately leaves out

| | why not |
|---|---|
| Accounts and SSO | still out of scope (ROADMAP); device keys and a join link are enough for one premise, and the schema leaves room |
| Pools that span premises, NAT traversal, relays | D8's relay model stands; "one premise" is the product, and a link that carries a relay address already works |
| More than one coordinator | D26; handover moves it, nothing replicates it |
| Automatic NVIDIA driver installation | changing a kernel module on someone's laptop is theirs to do; the plan names the version needed and stops |
| A cloud-hosted coordinator service | the point is that the institution, or the flat, owns its pool |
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
