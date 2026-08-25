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
