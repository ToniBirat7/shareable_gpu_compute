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
curl -fsSL https://raw.githubusercontent.com/ToniBirat7/shareable_gpu_compute/master/scripts/install.sh | sh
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
dscp-worker doctor      what this machine has, and whether it can run
dscp-worker provision   the Python runtime and PyTorch, several GB
DSCP_ORCHESTRATOR=http://orchestrator:8000 DSCP_TIER=2 dscp-worker agent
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
  runtime/             the embedded interpreter and PyTorch, several GB
  models/              base weights
  adapters/            what jobs on this machine produced
  hf-cache/            Hugging Face downloads
  pip-cache/           wheels, so a reinstall is not a re-download
  tmp/                 pip staging, kept off tmpfs on purpose
```

The only thing outside it is the binary, in `~/.local/bin`.

```
./scripts/ops/teardown.sh          # what would go, and how big it is
./scripts/ops/teardown.sh --yes    # remove it
```

Dry run by default, because what it deletes is usually several gigabytes of
weights that took an hour to fetch. It names a running worker rather than
killing one: stopping somebody's job is their decision, not a script's.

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

## Running the orchestrator

```
uv run scripts/ops/orchestrator.py --port 8000 --db data/orchestrator.db
```

Loopback by default. **This surface has no authentication at all**, so binding
it to `0.0.0.0` puts an unauthenticated job queue on the campus network. Do it
deliberately, on a network you trust, and not before reading that sentence
again.

`--db` is what makes jobs, loss curves and credits survive a restart. Workers
are deliberately never persisted: a stored worker row is a claim about the
present and a database cannot check it.

## The dashboard

```
cd dashboard && npm install && npm run dev
```

Reads `NEXT_PUBLIC_DAEMON_URL`, default `http://localhost:8000`.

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

## Building a release

```
./scripts/ops/release.sh v0.1.0
```

Builds static, refuses to continue if the result is dynamic, writes
`dist/` with the binary, the installer and `SHA256SUMS`, and smoke-tests the
binary with `doctor` before anyone downloads it. It prints the `gh release
create` line rather than running it: publishing is the one step here that other
people can see, and it should be a decision someone makes.

## Runbook: the three-node run

Verified 2026-08-25 up to the point of node-b's weights. The reachability matrix in
[`GOTCHAS.md`](GOTCHAS.md) is what decides the layout: **node-c is the only machine every peer
can dial**, so it hosts the orchestrator and both pipeline boundaries.

    node-a  Tier 2  volunteer   DSCP_HOME=/run/media/tonibirat/TOSHIBA_EXT/dscp
    node-b  Tier 2  volunteer   DSCP_HOME=~/dscp
    node-c  Tier 1  anchor      DSCP_HOME=~/.dscp

Each home holds `bin/ models/ adapters/ runtime/ logs/ tmp/ hf-cache/ repo/`, and nothing of ours
lives outside it, so `scripts/ops/teardown.sh` removes every trace.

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
weights as `<home>/models/<model_name>` unless `DSCP_MODEL_DIR` overrides it.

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


## Model distribution and the cache (#30, D15)

A worker fetches the weights it needs by itself.
Until 2026-08-31 `launch_trainer` simply errored with *"no weights at {}. Set DSCP_MODEL_DIR, or
fetch the model first"*, so a job could be planned onto a machine that had no way to run it, and
every download was a person doing it by hand on every node.

    DSCP_MAX_CACHE_GB=40           the cap D15 asks for; unset means uncapped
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

### `dscp-worker doctor`

Now reports free disk against the 10% floor, the cache cap, and every cached model checked against
its stored manifest. A model with no manifest reads **"present, unverified"** rather than
"verified": every model on this pool arrived by hand before there was a fetcher, and saying
"verified" about a check that did not run is the false confidence the probe exists to replace.

A damaged model blocks READY, because the alternative is discovering it minutes into a run after
every peer has already loaded.

### Not peer to peer

INTELLECT-2 hit this exact wall and **deliberately rejected** peer-to-peer weight transfer: it
exposes worker IPs and invites denial of service. They used trusted relays, which is D8 and is
unbuilt. This fetches from the Hub, which requires no peer to expose an address, and
`DSCP_MODEL_MIRROR` points the same logic at a department mirror for anyone who would rather not
have thirty laptops pull the same 8 GB over one uplink.
