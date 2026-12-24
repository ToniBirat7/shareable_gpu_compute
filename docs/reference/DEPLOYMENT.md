# Running DSCP for real

Everything from a laptop that has never heard of this project to a student
downloading the adapter their job produced.

## What a student ends up with

A job produces two files, in the pair PEFT loads:

```
adapter_model.safetensors    the trained LoRA weights, every layer
adapter_config.json          rank, alpha, targets, base model
```

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM

base = AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM2-1.7B")
model = PeftModel.from_pretrained(base, "./adapter")
```

Per D2's Petals ownership split, **workers hold frozen base layers and never
update them; the submitter owns the adapter weights.** Each stage trains
adapters for the layers it holds and uploads that shard; the orchestrator puts
them back in layer order.

It refuses to hand over an incomplete set. A merged adapter missing a layer loads
perfectly and behaves as the untouched base for that layer, so a partial file is
not a partial result, it is a different model that says nothing about being one.

## Installing a worker

```
curl -fsSL https://github.com/ToniBirat7/dscp/releases/latest/download/install.sh | sh
```

One static binary into `~/.local/bin`, and `~/.dscp` for everything it owns.
No root. Nothing starts, because provisioning takes minutes and joining a pool
is a decision rather than a side effect of an install.

> **This needs the repository to be public.** GitHub release assets inherit the
> repository's visibility, and so does `raw.githubusercontent.com`, so on a
> private repository both the script and the binary return 404 to anyone who is
> not signed in. There is no per-release override. v0.1.0 was published to a
> private repository and every download path 404s; the installer works, and
> there is nothing for it to reach.
>
> Two ways forward. Make the repository public, and the line above works
> unchanged. Or keep it private and hand out the binary another way, which is
> what `DSCP_DIST` is for.

Note the `-f`. Without it curl prints its error body and `sh` executes it, so an
unreachable script becomes `sh: line 1: 404:: command not found` rather than a
clear failure. Piping an unauthenticated response into a shell is worth doing
carefully.

```
dscp doctor      what this machine has, and whether it can run
dscp doctor --fix   the same, after mending what needs nobody's judgement
dscp provision   the Python runtime and PyTorch, several GB
DSCP_ORCHESTRATOR=http://orchestrator:8000 DSCP_TIER=2 dscp agent
```

For a lab with no internet, or an imaged fleet, point the same script at a
directory: `DSCP_DIST=/mnt/share sh install.sh`.

### Why the release binary is statically linked, and what that cost

A dynamically linked build needs the glibc it was built against. The build
machine here has 2.44, which is newer than essentially every laptop it would be
handed to, so the binary is built with `crt-static` and `release.sh` fails if it
ever comes out dynamic.

That creates one problem in exchange. **Static glibc loads its NSS modules with
`dlopen` at runtime**, and they are not inside the binary, so any hostname
lookup segfaults. It works perfectly against a bare IP address, which is the
worst possible way to discover this. Both lookup paths therefore avoid glibc:
`reqwest` resolves through `hickory-dns`, and the one `std` lookup that works
out this machine's own dialable address resolves through `hickory-resolver`
first and connects to the address rather than the name.

Verified by watching a static build core-dump on `http://hostname:8123` before
the change and print its address after it.

## The layout on a machine, and getting rid of it

Everything this project writes lives under one root, and that is the point: a
machine lent to the pool should be returnable to exactly the state it was in.

```
$DSCP_HOME/            default ~/.dscp
  identity/            this machine's key
  models/              base weights
  datasets/            the parts of a dataset leased to this machine
  adapters/            what jobs on this machine produced, and what resumes them
  data/                a pool's database, when this machine coordinates
  coordinator/         a pool's keys, and the coordinator's own Python
  backups/ snapshots/  copies of a pool's state, and hourly records of unfinished jobs
  runtime/             the embedded interpreter and PyTorch, several GB
  src/                 the trainer the binary carries
  hf-cache/            Hugging Face downloads
  pip-cache/           wheels, so a reinstall is not a re-download
  logs/
  tmp/                 pip staging, kept off tmpfs on purpose
```

The tree is the same on every machine, whatever it does, because any machine may be chosen to
coordinate (D37); it is made when a machine joins and when its agent starts, and the folders that
hold a key or a pool's state are readable by their owner alone.
`dscp storage` shows what each folder holds and costs and whether it may be cleared, and says so
when the root is on a USB disk (`--json` for a program).
`dscp storage clear <folder>...` empties the folders that can be had again (never a key, a pool's
state or trained work, never a folder that is a link, never while a job runs).
`dscp storage move <new folder>` takes everything to another disk: a rename on one disk, a copy read
back by SHA-256 across two, and the old path left as a link so units, the app and the runtime's own
scripts keep working. It refuses while the agent runs, onto a folder with anything in it, and onto USB.

The only thing outside it is the binary, in `~/.local/bin`.

```
./scripts/ops/teardown.sh          # what would go, and how big it is
./scripts/ops/teardown.sh --yes    # remove it
```

Dry run by default, because what it deletes is usually several gigabytes of
weights that took an hour to fetch. It names a running worker rather than
killing one: stopping somebody's job is their decision, not a script's.

## Provisioning the runtime (#28)

```
dscp provision
```

One command, and it either finishes or changes nothing.

It used to be two.
A bash script created the venv and `provision` filled it, which meant the
documented setup had a step a user could complete and a step they could skip -
and the machine looked provisioned either way.
`provision` builds the whole thing on its own Python (N8, since 2026-10-08):
python-build-standalone's CPython 3.12.15, pinned by digest in `worker/src/provision.rs`
(`CPYTHON`), fetched once into `pip-cache/` (from the pool's coordinator first,
`GET /api/v1/runtime/<build>`, then GitHub; checked by digest either way) and
unpacked as the runtime itself, so a machine needs no Python of its own.
Only when that cannot be had (no route to GitHub) does it fall back to a venv
over a base interpreter it finds (3.12 first, then 3.13, 3.11, 3.10, 3.14,
`python3`; CPython versions need not match across nodes, the torch version must).

**It builds somewhere else and moves it into place when it works.** The runtime
is assembled at `runtime/.staging-<pid>`, asked to prove itself there, and only
then renamed over `runtime/py312`.
Provisioning used to pip-install straight into the live runtime, so a network
drop part-way through - which is the normal outcome, not the unlucky one - left
a directory that imports some of what it needs.
Now a failure costs a staging directory, and whatever was working five minutes
ago is still working.

The self-check is the point of staging.
Spike 3 found a half-written runtime on a slow disk that looked complete and
failed on import; a directory listing is not evidence.
It checks the pinned torch version, `transformers`, `bitsandbytes` on a GPU
machine, and - on a GPU machine - an actual matmul on the card, because
`cuda.is_available()` returning true is exactly what a wheel with no kernels for
this architecture also does.

Retries are built in.
The relevant numbers: LTX-Desktop's release counts show roughly a quarter of
users who begin a runtime download never fetch its second part, llama.cpp loses
about a third at its separately-linked `cudart` zip, and this project's own
node-b download stalled twice and stopped at 6.3 GB of 8.06.
A multi-gigabyte fetch over campus Wi-Fi does not usually fail, it stalls, so
each pip install gets four attempts with a linear backoff and a 60-second
transfer timeout.
`pip-cache/` lives outside the staging directory on purpose, so a retry only
re-pulls whatever was in flight - resume granularity is one wheel, which is the
best pip offers, since it has no range-resume of its own.

Two consequences worth knowing.
A staged build is briefly two runtimes on one disk, so `provision` refuses to
start with less than 12 GB free and says so rather than filling the disk.
And `.staging-` sorts before `py312`, so the runtime lookup skips any directory
whose name begins with a dot - otherwise atomic staging would be defeated from
the lookup side, where nothing in `provision` could catch it.

Every package comes from a hash-locked file in `worker/locks/`, one per PyTorch build, installed with `pip --require-hashes --no-deps` (S14), so two machines of one pool hold the same versions.
A runtime built before the locks, or one a repair has touched, is compared with its lock at every start and by `provision`, and whatever differs is installed from it, PyTorch and its CUDA libraries excepted.

A venv survives being moved because `sys.prefix` follows the running interpreter
and wheel shared objects use `$ORIGIN`-relative RUNPATHs - a wheel cannot know
its install path at build time, so this is true by construction rather than by
luck.
What does not survive is the absolute interpreter path baked into each console
script's `#!` line, so those are rewritten before the move.
Nothing here calls `bin/pip` - it is always `python3 -m pip` - but the first
thing anyone debugging a runtime reaches for is `bin/pip`, and finding it broken
sends them a long way in the wrong direction.

## The model mirror (#34)

Thirty laptops fine-tuning the same 8B model pull the same ~5 GB each, over the
same uplink, at the same time.
The orchestrator can serve those bytes instead.

```
export DSCP_MIRROR_DIR=/srv/dscp-mirror          # on the orchestrator
python -m daemon.models.mirror warm Qwen/Qwen3-4B
python -m daemon.models.mirror status
```

Unset, `DSCP_MIRROR_DIR` is `$DSCP_HOME/data/mirror` on a coordinator the agent started.

Workers need nothing configured: `dscp agent` points its fetcher at
`$DSCP_ORCHESTRATOR/mirror` on its own, and passes its enrolment token with it.
Set `DSCP_MODEL_MIRROR` on a worker only to override that.

Warm a model before a lab session.
A worker asking for one that is not there gets **503 with `Retry-After`** and
waits while the mirror fetches it, which works but means the first worker waits
for the whole download.
The mirror fetches on its own only a model that a job of the pool that has not ended names, by repository or by its basename (a job named by its folder under `models/`, with `DSCP_MODEL_REPO` on its workers), two at a time (D86); a worker asking for any other gets 404, and `warm` is how the operator adds one.

**On a closed network**, put the weights in `$DSCP_MIRROR_DIR/<org>/<model>/`
along with the `manifest.json` a previous fetch wrote, and the mirror serves
them with no upstream at all.

Two things worth knowing:

- **The mirror is trusted for nothing.** Workers verify every file against the
  sha256 in the manifest, so a mirror can withhold a model but cannot substitute
  one. An operator putting the wrong weights in the cache is caught at the
  worker, loudly.
- **`DSCP_MIRROR_UPSTREAM`, not `DSCP_MODEL_MIRROR`,** is where the mirror
  itself fetches from (default: the Hub). They are different variables on
  purpose: the second points a *client* at a mirror, and a mirror that read it
  would ask itself for anything it did not have.
- **A gated model** (Llama, Gemma, some Mistral) needs `HF_TOKEN` where it is
  fetched from the Hub: on the coordinator for a pool with its mirror, otherwise
  on each machine. Only requests to the Hub carry it, and the pool's own token
  only goes to the mirror; neither follows a redirect. Without one, the fetch
  fails with `model-gated`, which says what to accept and where.

The mirror's cache is **not** under D15's cap and is never evicted - evicting a
model thirty machines are about to ask for is the opposite of the point. Size
`DSCP_MIRROR_DIR` deliberately.

## Which PyTorch wheel a machine needs

**Decided by the card, not by the driver.** A recent driver says nothing about
which kernels a wheel was built for, and getting it wrong fails in the worst
available way: cu126 has no `sm_120`, so on a Blackwell card it installs
cleanly, reports `cuda.is_available()` as true, and dies at the first matmul
with *no kernel image is available for execution on the device* - minutes into a
job and a long way from the cause.

| card | compute capability | wheel |
|---|---|---|
| RTX 3060 (Ampere) | sm_86 | cu126 |
| RTX 5070 (Blackwell) | sm_120 | cu129 |

cu129 rather than cu128, which is the first build to carry `sm_120` at all.
**cu128 stops at torch 2.11.0** while cu126 and cu129 both reach 2.13.0, and
choosing it would put one machine on a different torch from every other one.

**The torch version is pinned across the pool and the CUDA build is not.** D14
asks whether two machines agree to a tolerance, and that question needs the same
operator implementations on both sides, which is what the torch version fixes.
The CUDA build has to follow the hardware. Whether two builds of one torch
version agree closely enough is exactly what
`scripts/ops/calibrate_tolerance.py` measures.

## Starting a pool from the binary (D36)

```
dscp coordinator                      # the orchestrator and its web page, on port 47615
dscp coordinator link                 # a link that signs your browser in as the pool's owner
dscp service install --coordinator    # keep it running: the coordinator, a nightly backup, an hourly snapshot
dscp coordinator invite               # a link and a code that let a machine join; --anchor, --hours N
dscp coordinator key add <name>       # a key for one person to use the served models (/v1); --daily-tokens N; also key list, key revoke <id>
dscp coordinator refuse <machine>     # put a machine out for good: its key and its name are refused; admit <machine> lets it back
dscp coordinator upgrade [version]    # the newest signed release in, and the coordinator's unit restarted at once; machines on the old version follow it
```

And on a machine that contributes to it:

```
dscp join <link>                      # or: dscp join GPU-XXXX-XXXX --at <the coordinator's address>
dscp agent                            # start now
dscp service install                  # or start at every login
```

`join` tries every address in the link, has whichever answers prove it holds the pool's key, enrols this machine's own key, and writes `$DSCP_HOME/pool.json`: the pool's id and name, its addresses, this machine's name and tier.
Nothing secret is in that file or anywhere else on the machine; the invitation is used once and not kept.
`agent` then needs no environment: it reads `pool.json`, checks the pool's key again at whichever address answers, and registers with its own key.
`DSCP_ORCHESTRATOR`, `DSCP_NODE_ID` and `DSCP_TIER` still win when they are set, which is how an imaged lab fleet is told, and `dscp coordinator secrets` still prints the shared secret for that case.
A name already taken in the pool gets four characters of the machine's key appended, and `--name` chooses another.
The worker's unit is a user unit with one line of environment (`DSCP_HOME`); it lingers only on an anchor, because a laptop's worker should stop when its owner logs out.
It refuses to replace a `dscp-worker.service` that somebody set up by hand.

No checkout, no `uv`, no Node.
The binary carries `daemon/` and the dashboard's static export, and on first start builds a small Python environment for the orchestrator (no PyTorch) in `$DSCP_HOME/coordinator/venv`; a machine whose training runtime already has what is needed uses that.
It makes the enrolment secret and the operator token itself (`coordinator/secrets.json`, mode 0600), so it is never open, and it binds every address because of that.
Arguments after `coordinator` go to `daemon.coordinator`, so `dscp coordinator --port 8010` keeps an existing pool's port.
The page and the API share the port, so the page needs no address; the owner's link carries the operator token in the URL's fragment, which a browser sends to no server, and the page keeps it in that browser.
`service install` writes user units that call the binary, refuses beside a hand-made `dscp-orchestrator.service` (two orchestrators on one database), and says so if it cannot turn lingering on.
Its runtime is built on the same standalone Python as a worker's, so it needs no `python3` on the machine either (since 2026-10-08).

The rest of this section is the same orchestrator from a checkout, which is what development and the rehearsals use.

## The page over HTTPS (ZERO_SETUP 4.15)

A browser cannot check a pool's own key, so the page is plain HTTP unless the owner supplies a certificate for it, one a campus already vouches for.
Put the certificate (PEM, with its chain) and its private key in the coordinator's folder, both or neither, and restart the coordinator:

```
cp pool.campus.example.pem  $DSCP_HOME/coordinator/page-cert.pem
cp pool.campus.example.key  $DSCP_HOME/coordinator/page-key.pem && chmod 600 $DSCP_HOME/coordinator/page-key.pem
dscp service install --coordinator          # or restart it however it runs
dscp coordinator link                       # now prints https://pool.campus.example:47617/#operator=...
```

- **A third listener, two ports above the coordinator's** (47617 by default, inside the 47599-47620 range every firewall rule opens), beside the plain one on 47615 and the pool-keyed one on 47616.
  The pool-keyed one is what workers and the desktop app pin; this changes nothing about it.
  `--page-port N` after `coordinator` moves it, as `--page-cert` and `--page-key` name other files.
- **The page's header says `encrypted`** when it is reached this way, and `dscp coordinator link` prints the HTTPS address first, one per name the certificate answers for (its alternative names, else its common name), because a browser accepts it at those names and not at an IP address.
- **A certificate that cannot be used costs the page its HTTPS and the pool nothing.**
  A file that is not a PEM, a key that is not the certificate's, a missing file or a port somebody holds is said in the coordinator's output (`page certificate: not used (...)`) and the plain page and the pool go on as before.
  Renewing is replacing the two files and restarting; the coordinator does not watch them.

## The lab-server image (ZERO_SETUP 4.14)

For an administrator who already runs the NVIDIA container toolkit, or a cluster with a scheduler, where an image is the unit that gets deployed.
It is the static binary on `debian:bookworm-slim` and nothing else: no Python, no PyTorch, no checkout.
A machine on Windows or a student's laptop should use the binary, not this (4.14 says why).

```
./scripts/ops/image.sh                         # builds dscp-lab:<version>; DSCP_WORKER_STATIC=<file> uses a release's own binary
docker run --rm -v dscp:/data dscp-lab join <link>
docker run -d --gpus all -v dscp:/data dscp-lab agent
```

`/data` is `$DSCP_HOME`: put it on a volume or the machine builds its runtime again at every start.
The first `agent` run builds the runtime there from the pool's Python, which is several GB with PyTorch, and then reports idle.
Run with no arguments the image runs `doctor`.
`dscp coordinator` runs in the same image and wants `-p 47615:47615`.
The image runs as whatever user it is started as (`--user`), and `/data` is writable by any.
`tests/integration/test_image.sh` builds it, joins a pool from a link, and waits for idle; it runs in `verify.sh` and claims no GPU, because the Docker on node-a has no NVIDIA runtime (the GPU path is tested on node-c or not claimed).

## Running the orchestrator

```
uv run scripts/ops/orchestrator.py --port 8000 --db data/orchestrator.db
```

Loopback by default. **Without `DSCP_ENROLMENT_SECRET` this surface has no
authentication at all**, so binding it to `0.0.0.0` puts an unauthenticated job
queue on the campus network. Set the secret first (`API.md`, *Authentication*).

`--host 0.0.0.0` (or `::`) binds **one dual-stack socket**: IPv4 for Wi-Fi and
IPv6 for the link-local address a cabled worker reaches it by. Both are needed
for wire + Wi-Fi.

`--db` is what makes jobs, loss curves and credits survive a restart. Workers
are deliberately never persisted: a stored worker row is a claim about the
present and a database cannot check it.

## The dashboard

```
cd dashboard && npm install && npm run dev
```

Reads `NEXT_PUBLIC_DAEMON_URL`, default `http://localhost:8000`.

`/join?code=GPU-XXXX` claims a pairing code on arrival; the desktop app opens that link.

## The desktop app (D31)

For a student laptop: one package holds the app and the static worker, and the app runs the agent.

The released package is `dscp-desktop_0.4.4_amd64.deb` (as of v0.12.4), listed in its signed `SHA256SUMS` (check with `sha256sum -c --ignore-missing SHA256SUMS` after verifying the signature as `install.sh` does).
To build it instead:

```
cd desktop && npm install
./scripts/sidecar.sh                 # builds the static worker and stages it for bundling
npx tauri build --bundles deb        # -> $CARGO_TARGET_DIR/release/bundle/deb/DSCP_<v>_amd64.deb
sudo apt install ./DSCP_0.4.4_amd64.deb
```

First launch opens the window; set the coordinator in Settings and the agent starts and registers.
Start-at-login is a switch in Settings and starts to the tray only.
On a lab machine where the worker already runs as a service, turn off *Run the worker from this app*: the app then only watches it.

The agent can be driven without the app, on any machine: `dscp pause`, `dscp resume`, `dscp status` (all under the same `DSCP_HOME` as the agent). `status` prints a line each for the state, the machine, the pool, the card, the job and a runtime being built, then the problems in the catalogue's sentences; `status --json` prints `status.json` itself.
`design/DESKTOP_APP.md` has the files they share, the per-platform installers and what has been verified.

## The two-machine run

The shape that has actually been measured: one anchor and one volunteer, over
ordinary Wi-Fi.

**Before anything.** Both machines need the runtime provisioned and the model
present. A cold `import torch` plus CUDA context from a slow disk is about 55
seconds; budget for it rather than reading it as a hang.

1. **Orchestrator, on the anchor.** Bind it where the other machine can reach it.
2. **Dashboard**, pointed at that address.
3. **Both agents.** `DSCP_TIER=1` on the anchor, `DSCP_TIER=2` on the laptop.
   Both appear on the Fleet page within a heartbeat.
4. **Measure the link, both directions.** Spike 1 found a 2.7x difference
   between the two directions of one link between two laptops of the same model
   in the same building, so an unmeasured link is unknown rather than average,
   and the fleet page says so until it is measured.
5. **Submit** from the Jobs page. Pick a preset, choose the precision, submit.
6. **Watch.** The plan bar shows which machine holds which layers. The loss
   curve arrives the long way round: the trainer prints it, the supervisor
   forwards the lines it was already reading, the orchestrator folds them in.
7. **Download** the adapter when every stage has uploaded its shard.

### What will bite

**Which half of the model a node holds and which end of the socket it is are
separate questions.** The Tier 1 machine listens and the volunteer dials,
because a lab machine has a stable address and rules an administrator can
change, and a volunteer's laptop has neither. Conflating the two cost a real run
when a laptop was bound to a port its own firewall dropped while the anchor's
inbound was open the whole time.

**A group of P stages needs P-1 consecutive ports open on whichever machines
answer.** Only 47600 is known open on the test machines here.

**Ping answering while a listening port times out is conclusively a host
firewall**, never AP isolation: client isolation drops layer 2, so ping would
fail too.

**bfloat16 is a GPU optimisation.** On CPU it is about 67 s/step against 1 s for
float32, so a run that fell back to CPU looks like a hang and is not one.

## Two machines and a cable (D28)

The hands-on test for two laptops, with its tools and what to expect, is
[`CABLE_TEST.md`](CABLE_TEST.md).

Plug an Ethernet cable into both machines. That is the setup: no addresses,
no switch, no DHCP. Everything else is the two-machine run above, and the pool
uses the cable for what is heavy and Wi-Fi for everything else.

1. **Check each machine sees its cable.** `dscp net` lists the
   interfaces, what each is classified as, and under *cables a link-local peer
   can be reached through* the port the cable is in. If it says `none`, the
   link is down (the other end is unplugged or asleep) or the OS gave the port
   no link-local address - on NetworkManager see the one-time fix below.
2. **Start the agents as usual.** Each registers every interface; the
   orchestrator's `GET /workers` shows them under `endpoints`.
3. **Wait a minute.** Idle workers probe each other; `GET /workers/links`
   shows the link as `wired` with its throughput, and `islands` names the two
   machines together.
4. **Submit.** A pipeline across the two dials the cable first: the trainer's
   `path` event names a `wired:` candidate. With the orchestrator on one of
   the two, the other's outer-sync shards cross the cable too
   (`heavy transfers : over the cable to ...` in its log).

**Firewall.** The cable is a network with no gateway. Allow TCP 47599-47620
inbound on it, and 8000 on the machine running the orchestrator.
On Linux with ufw, allow the link-local range: `ufw allow in on <port> to any
port 47599:47620 proto tcp`. On Windows, the rule must be for the worker
program and cover the Public profile, because a cable with no gateway is an
"Unidentified network".

**NetworkManager** cycles a wired profile that never gets DHCP and drops the
link-local address between attempts (seen on real hardware, 2026-09-24). Once,
without sudo, then `nmcli con up dscp-cable` whenever the cable is in:
`nmcli con add type ethernet ifname <port> con-name dscp-cable
connection.autoconnect no connection.permissions user:$USER ipv4.method link-local
ipv6.method link-local`. `autoconnect no` keeps the port's usual DHCP profile for
when it is plugged into a router.

**Pull the cable mid-way and nothing fails**: the next job dials Wi-Fi, and a
heavy transfer that fails over the cable retries the usual way.
[`../design/HYBRID_NETWORK.md`](../design/HYBRID_NETWORK.md) has the design, what was verified, and what was not.

## Building a release

```
./scripts/ops/release.sh keygen     # once, ever
./scripts/ops/release.sh v0.12.4
# with the desktop app: build it now (it bundles the worker just built), then sign both
(cd desktop && ./scripts/sidecar.sh --no-build && npx tauri build --bundles deb)
cp "/run/media/tonibirat/New Volume/dscp/target-desktop/release/bundle/deb/DSCP_0.4.4_amd64.deb" dist/dscp-desktop_0.4.4_amd64.deb
./scripts/ops/release.sh v0.12.4
```

Upload every file in `dist/`.

With `DSCP_RELEASE_RUN=<run id>` the Linux binary is taken from that `release-build.yml` run instead of built here, and the script refuses unless the run built `HEAD` exactly.
So commit nothing between the dispatch and the second pass: on 2026-11-07 a docs commit in between was refused as "not a finished release-build of 715383ff", and had to be parked on a branch and the pass rerun.

Builds static, refuses to continue if the result is dynamic, writes `dist/` with
the binary, the installer, `SHA256SUMS` and `SHA256SUMS.sig`, and smoke-tests
the binary with `doctor` before anyone downloads it.
It prints the `gh release create` line rather than running it: publishing is the
one step here that other people can see, and it should be a decision someone
makes.

Without a version argument it builds unsigned if no key is present, which is
right for testing a change.
With one, it refuses to print publish instructions for an unsigned build - the
installer rejects an unsigned release, so publishing one produces a download
that fails for every student who runs the documented command, and the obvious
way out of that is telling them to set `DSCP_INSECURE=1`.

### Signing (#28, D4)

D4 said the binary was signed.
It was not.
`SHA256SUMS` is served from the same GitHub release as the binary it describes,
so whoever can replace one can replace the other: it detects a truncated
download, and authenticates nothing.

`keygen` creates an Ed25519 keypair and writes the public half to three places
at once - `scripts/release-key.pub` for the installer, `worker/release-key.hex`
for the binary, and inline into `scripts/install.sh`, which is fetched by curl
and so cannot read a key from a file beside it.
All three are public and committed.
The private half goes to `~/.dscp-signing/release.key` (override with
`DSCP_SIGNING_KEY`), outside the checkout, because a key inside a working tree
gets committed eventually.

**Back it up.** Losing it breaks nothing already installed; it means no future
release can be signed by the key those installs trust, so every machine needs
reinstalling by hand.

Only `SHA256SUMS` is signed.
It names every asset by digest, so one signature covers all of them and adding
an asset later needs no new signing step.
The chain is: key (compiled in) -> signature -> `SHA256SUMS` -> each asset.

The three public copies can only drift apart by hand, and the symptom of that
drift is every install and every upgrade failing against every release.
Three things check it: `release.sh` verifies its own signature against the
committed public key before it will publish, `cargo test` verifies a fixture
signature made by the private half at keygen time, and
`tests/integration/test_install.sh` compares the installer's inline copy with
`release-key.pub`.

This is Syncthing's pattern, and it is here rather than a paid code-signing
certificate because the paid options do not solve this problem.
Microsoft stated in 2024 that an EV certificate no longer bypasses SmartScreen
and that paying for one on those grounds "is no longer justified"; SmartScreen
reputation needs several weeks and hundreds of clean installs from a wide
audience, which a few-hundred-machine department rollout will never organically
reach; Azure Artifact Signing's organisation validation needs three or more
years of verifiable tax history with no exception process.
If DSCP goes public, [SignPath
Foundation](https://about.signpath.io/product/open-source) is free for
qualifying open source and is named in Microsoft's own documentation - that is
the upgrade path, and it sits on top of this rather than replacing it.
Apple's $99/yr Developer ID is waivable to $0 for educational institutions, for
whenever D3's Apple Silicon work happens.

### Upgrading a worker

```
dscp upgrade             # the latest release
dscp upgrade v0.2.0      # a specific one
```

Fetches, verifies the signature against the key compiled into the running
binary, verifies the digest, and only then replaces itself - by rename, so a
failure at any earlier point leaves the working binary exactly where it was.
A rejected download is deleted rather than left beside the real binary for
somebody to find and run.

`doctor` prints the first eight bytes of the key each binary trusts.
Two workers that disagree there cannot both be upgraded from the same release
page.

**On a private repository, `upgrade` with no argument cannot work.** GitHub
returns 404 for a repository an unauthenticated caller cannot see, and this
binary deliberately carries no token.
Set `DSCP_RELEASE_BASE` to where the release assets are: an `http(s)://` address
(a departmental web server, or `python3 -m http.server` in `dist/`) or a
`file://` path on the machine or a share, which is also what a closed campus
network needs.
The mirror supplies bytes and nothing more: the signature still has to verify
against the compiled-in key, so an untrustworthy mirror can withhold an upgrade
but cannot supply one.

### Building for Windows and macOS (O13)

Not released and not run on either: what is checked is that the worker builds, so a change that breaks one of them is seen on Linux.
It needs a rustup toolchain with the two targets and `cargo-zigbuild`, which lends zig as the C compiler and linker that `ring` needs; the system `cargo` has neither.
On node-a both live on the data partition, outside `PATH`:

```bash
R="/run/media/tonibirat/New Volume/dscp/rust"   # rustup, cargo, and a venv with ziglang and cargo-zigbuild
export RUSTUP_HOME="$R/rustup" CARGO_HOME="$R/cargo" PATH="$R/zig/bin:$R/cargo/bin:$PATH"
cd worker
CARGO_TARGET_DIR="$R/target-win" cargo-zigbuild zigbuild --release --target x86_64-pc-windows-gnu   # a PE32+ .exe
CARGO_TARGET_DIR="$R/target-mac" cargo-zigbuild clippy --target aarch64-apple-darwin --all-targets -- -D warnings
```

Separate target directories, so the Linux build that every harness runs is never rebuilt by a cross build.
The kit was removed from node-a on 2026-12-24 (CI checks both platforms); to make it again:

```bash
R="/run/media/tonibirat/New Volume/dscp/rust"
curl -sSf https://sh.rustup.rs | RUSTUP_HOME="$R/rustup" CARGO_HOME="$R/cargo" sh -s -- -y --no-modify-path
RUSTUP_HOME="$R/rustup" "$R/cargo/bin/rustup" target add x86_64-pc-windows-gnu aarch64-apple-darwin
uv venv "$R/zig" && uv pip install --python "$R/zig" ziglang cargo-zigbuild
```
A macOS binary is checked and not linked: that needs Apple's SDK.
The desktop app is checked the same way from `desktop/src-tauri`, with an empty file standing in for the sidecar (`binaries/dscp-worker-x86_64-pc-windows-gnu.exe`) and `llvm-windres` on `PATH` as `x86_64-w64-mingw32-windres`, which the icon resource needs.
Its macOS check needs Apple's SDK too: `mac-notification-sys` compiles Objective-C against `Cocoa.h`.

A trainer is asked to stop by SIGTERM on Linux and macOS.
On Windows the agent makes `$DSCP_HOME/stop-<job>` instead, which every trainer is told of (`DSCP_STOP_FILE`) and takes as that signal; one that has not gone in 15 s is ended with `taskkill /F`.
A trainer waiting inside a call that does not return to Python is not woken by the file.

## Runbook: the three-node run

Verified 2026-08-25 up to the point of node-b's weights. The reachability matrix in
[`GOTCHAS.md`](GOTCHAS.md) is what decides the layout: **node-c is the only machine every peer
can dial**, so it hosts the orchestrator and both pipeline boundaries.

    node-a  Tier 2  volunteer   DSCP_HOME=/run/media/tonibirat/New Volume/dscp
    node-b  Tier 2  volunteer   DSCP_HOME=~/dscp
    node-c  Tier 1  anchor      DSCP_HOME=~/.dscp

Each home holds `bin/ models/ adapters/ runtime/ logs/ tmp/ hf-cache/ repo/ src/`, and nothing of ours
lives outside it, so `scripts/ops/teardown.sh` removes every trace.
`src/<digest>/` is the trainer and `daemon/` that the worker binary carries (since 0.9.0), unpacked on
first use; it is what a job runs unless `DSCP_REPO` or `DSCP_TRAINER` names another copy. `repo/` is
what `deploy.sh` writes, and the orchestrator on the anchor runs from it.

**1. Orchestrator, on the anchor only.** It must bind `0.0.0.0`; the default loopback is
unreachable from the other two. It cannot live on node-a, whose HTTP port no peer can reach.

    ssh nworks-second
    cd ~/.dscp/repo && ~/.dscp/runtime/py312/bin/python3 scripts/ops/orchestrator.py \
        --host 0.0.0.0 --port 8000 --db ~/.dscp/data/orchestrator.db

**2. Dashboard, on node-a**, pointed at the anchor. node-c has no node/npm and 7 GB of RAM it
needs for training.

    cd dashboard && NEXT_PUBLIC_DAEMON_URL=http://192.168.10.233:8000 \
        DAEMON_URL=http://192.168.10.233:8000 npm run dev

**3. One agent per machine.** Always give `DSCP_ORCHESTRATOR` the anchor's LAN address, never
`127.0.0.1`, even on the anchor itself: the worker reports the interface it reaches that address
on, and a peer told to dial `127.0.0.1` dials itself.

    DSCP_HOME=<home> DSCP_ORCHESTRATOR=http://192.168.10.233:8000 \
    DSCP_NODE_ID=<node-a|node-b|node-c> DSCP_TIER=<2|2|1> \
    DSCP_TRAINER=<home>/repo/worker/trainer.py \
    <home>/bin/dscp-worker agent

`repo/worker/trainer.py`, not `repo/trainer.py`: the trainer finds `daemon/` at its own
grandparent, so the `worker/` level has to be there.

**4. Submit.** The model directory name must equal `model_name`, because the worker resolves
weights as `<models>/<model_name>`, where `<models>` is the cache root: `DSCP_MODEL_DIR` if set, else `<home>/models`.

    POST /api/v1/jobs
    {"model_name": "Qwen3-4B", "config": <config.json verbatim>,
     "dtype": "float32", "seq_len": 2048, "steps": 24, "microbatches": 4}

float32 on purpose: it is the only precision at which this model needs all three machines, it
doubles VRAM without touching the 8.1 GB download, and Spike 8 found bfloat16 verification too
weak to check numerics with.

An agent stays up across jobs: it runs one, re-registers, and goes back to polling.
Verified with two jobs served by one process.

To keep it up across reboots, use the units in [`packaging/systemd/`](../../packaging/systemd/):
`dscp-worker.service` is a **user** unit for a Tier 2 laptop, so it stops at logout, which is
correct - the pool should not be promised a machine that went home.
`dscp-worker@.service` is a **system** unit for a Tier 1 machine, which has to be up whether or
not anyone is logged in, because a job is sized against Tier 1 alone (D16).
Both set `DSCP_ORCHESTRATOR` through `systemctl edit`, so an upgrade that replaces the unit does
not take the address with it.

### A machine with several cards (O15)

One worker per card, each told its card by `DSCP_GPU` (`nvidia-smi`'s index, or a card's UUID).
The first card is exactly what it was: `~/.dscp`, the machine's name, ports 47599 to 47620.
Each card after it differs in three things, so that two workers on one machine are two machines to the pool:

- **Its ports are 30 higher per card.** Card 1 has the probe on 47629, the data plane from 47630, its trainer's loopback socket on 47640 and its peer sync on 47650; card 2 is 60 higher.
  Thirty is more than the block is wide (22), so no two cards meet; the orchestrator reads a worker's block from the data port it registers, so nothing else is told.
  The firewall rule a card names, in `doctor` and in the problem the page shows, is its own block (`sudo ufw allow 47629:47650/tcp` for card 1).
- **Its home is its own**, `~/.dscp-gpu<k>` unless `DSCP_HOME` says otherwise, because a home holds one machine's key, one `pool.json` and one status.
  Each card therefore joins on its own: `DSCP_GPU=1 dscp join <link>` with a link, and the pool lists it as a machine of its own.
- **Its name is `<host>-gpu<k>`** when nothing names it.

Each home builds its own runtime, several GB; point them at one with `dscp storage move` if disk matters.
`packaging/systemd/dscp-worker-card@.service` is the Tier 1 unit, templated on the card (`systemctl enable --now dscp-worker-card@1`).
A job's stages on the cards of one machine reach each other over the loopback and the pool still counts them as separate machines, which is what step three (layers across the cards) will change.


## Model distribution and the cache (#30, D15)

A worker fetches the weights it needs by itself.
Until 2026-08-31 `launch_trainer` simply errored with *"no weights at {}. Set DSCP_MODEL_DIR, or
fetch the model first"*, so a job could be planned onto a machine that had no way to run it, and
every download was a person doing it by hand on every node.

    DSCP_MAX_CACHE_GB=40           the cap D15 asks for; unset means uncapped
    DSCP_MAX_DATASETS_GB=20        built corpora, on a worker and on the coordinator; 20 unless set, 0 for no cap
    DSCP_TIME_ACCOUNT=0            a worker's trainers keep no time account (D38); on unless set to 0
    DSCP_TIME_ACCOUNT_EVERY=10     which training steps wait for the card to say where their time went; 1 is every step
    DSCP_MODEL_DIR=~/.dscp/models  where the cache lives
    DSCP_MODEL_REPO=Qwen/Qwen3-4B  the Hub id, when the job's model name is not one
    DSCP_MODEL_MIRROR=https://...  an internal mirror that speaks the same paths

    python -m daemon.models.fetch <repo> <root> [--cap-gb N] [--verify-only]

### Resume

The three-GPU run recorded node-b's download **stalling twice and stopping at 6.3 GB of 8.06** on
the office uplink, with no way to continue - that is 6.3 GB thrown away and started again.
Partial files are now `<name>.part` and continued with a `Range` header.

The digest is taken over the **finished file**, not over the part just downloaded. A resume is
only correct if the bytes already on disk came from the same revision, and concatenating two
revisions produces a file of exactly the right length that loads and is wrong.
A file that fails its digest has its `.part` deleted, so a retry starts clean rather than
resuming from bytes already known to be bad.

### Where the hashes come from

**`model.safetensors.index.json` has no hashes.** It is a map from tensor name to shard file plus
a `total_size`, and nothing else - worth stating because it is the obvious place to look.

The digests come from the Hub's API, which reports `lfs.sha256` per file: weights are LFS objects
and small JSON files are not, so weights are hashed and a tokenizer config is checked by size.
Both are written to `manifest.json` beside the weights, so a machine can verify itself offline
afterwards.

The index is still used, as a second opinion from a different source: it says which shards must
exist and what they come to, so a download that satisfies the manifest but not the index is
missing a shard.

### The cap, and the floor

Two limits, because they fail differently. The **cap** is the promise a person agrees to when they
install a worker. The **floor** - 10% of the disk - is the safety net: a 40 GB cap on a machine
with 12 GB free would honour the cap and fill the disk, and a full disk is not a slow laptop, it
is a broken one.

Eviction is by last **use**, not last download: a model fetched in September and used weekly is
what the pool needs resident, and one fetched yesterday for a job that failed is not. Use is
recorded when a stage loads weights.

Nothing is deleted on a timer. Eviction happens when a fetch needs room, and if even an empty
cache would not fit, **nothing is deleted at all** - deleting every model a machine has and then
failing is strictly worse than failing first.

### `dscp doctor`

Now reports free disk against the 10% floor, the cache cap, and every cached model checked against
its stored manifest. A model with no manifest reads **"present, unverified"** rather than
"verified": every model on this pool arrived by hand before there was a fetcher, and saying
"verified" about a check that did not run is the false confidence the probe exists to replace.

A damaged model blocks READY, because the alternative is discovering it minutes into a run after
every peer has already loaded.

It also prints the worker's `version` (so does `dscp version`) and a `ports` line: this card's block of 22 ports (47599 to 47620, 30 higher per card above the first) free, or which of them something holds.
That is information and not a failure, since an agent already on the card holds them; it is what tells a person that a second agent would fight the first.

`doctor --fix` runs the same checks, then applies the three remedies that need nobody's judgement and checks again.
It clears a `.staging-` or `.old-` directory whose maker is no longer running (one whose maker is alive is a build in progress and is left).
It runs `provision` when the runtime is absent or cannot run a job, which builds beside the old one and swaps it in whole.
It rewrites a unit `service install` wrote whose binary no longer exists, for the binary it was run from; a unit that starts something, and one a person wrote, are left as they are.
Nothing is restarted, and registering again is not a repair because the agent does it at every start.
What takes a person (a closed port, a full disk, a pool that will not have the machine) is printed last under "left to you", in the sentences `status` shows.

### Not peer to peer

INTELLECT-2 hit this exact wall and **deliberately rejected** peer-to-peer weight transfer: it
exposes worker IPs and invites denial of service. They used trusted relays, which is D8 and is
unbuilt. This fetches from the Hub, which requires no peer to expose an address, and
`DSCP_MODEL_MIRROR` points the same logic at a department mirror for anyone who would rather not
have thirty laptops pull the same 8 GB over one uplink.
