# The office day: steps 0.2 and 0.3 with the v0.12.0 binary

A runbook, written 2026-10-11 for the first day node-a and node-c are on the same network (`192.168.10.0/24`).
It uses only commands that exist and that `tests/integration/test_coordinator.sh`, `test_align.sh` and the `netns_*` rehearsals already run on one machine.
What none of them has done is cross a real network, so each step below names what it is looking for.
The week itself (0.3) is [`../design/PILOT.md`](../design/PILOT.md); its "Before Monday" list predates the binary's coordinator, so read this page for the setup and that one for what is measured.

**Do not touch what is already running on node-c.**
Its orchestrator (port 8010) and the process behind it belong to its owner.
This runbook starts a second pool in a home of its own, on the binary's ports, beside it.
Use a different `DSCP_HOME` on each machine than the one the existing processes use.

## 0. Before leaving

- The release is v0.12.0 and its assets verify against the committed key (done 2026-10-11). From the build after v0.12.0 `dscp-worker version` and `dscp-worker doctor` print the version; before that a machine's version is on the Fleet page and in `GET /api/v1/workers`.
- The model the job names is in `models/` on both machines under its basename (`SmolLM2-360M`, not `HuggingFaceTB/SmolLM2-360M`).
- `nvidia-smi --query-compute-apps=pid,used_memory --format=csv` is empty on both before a run.
- Plan for node-c's GPU to be free of anything else for the length of the run; ask its owner.

## 1. Put v0.12.0 on both machines

A coordinator at one version turns away a worker at another.
The machines are at 0.11.1 or older, which cannot align themselves, so each is moved once by hand.

```
dscp-worker upgrade v0.12.0        # on each machine; verifies the signature before it replaces itself
```

While the repository is private, `upgrade` cannot ask GitHub (it answers 404 and the binary carries no token), so give it the release from a disk or a web server:

```
python3 -m http.server 8099 --directory <the repository>/dist                    # on node-a, left running
DSCP_RELEASE_BASE=http://127.0.0.1:8099 dscp-worker upgrade v0.12.0              # on node-a
DSCP_RELEASE_BASE=http://<node-a's address>:8099 dscp-worker upgrade v0.12.0     # on node-c
```

The old binaries that do this first hop take an `http(s)://` address only.
From the build after v0.12.0 `DSCP_RELEASE_BASE=file://<folder>` works too (a space in the path is written `%20`).
Either way the signature is checked against the key compiled into the running binary, so a bad copy is refused.
The upgrade keeps the signed list in `$DSCP_HOME/release/`, which is what a coordinator on that home hands to a machine on another version.
So run node-c's upgrade once with `DSCP_HOME=$HOME/.dscp-office-pool` too (or copy `SHA256SUMS` and `SHA256SUMS.sig` there), or that coordinator asks GitHub for them and gets 404.
From here on a worker turned away replaces itself.

## 2. A pool of two, with homes of their own

The coordinator is not a worker: `dscp-worker coordinator` serves the pool and nothing trains on it.
So node-c needs two homes, one for the coordinator and one for its agent, as `test_coordinator.sh` has it.
An invitation is not used up by a join (it is a signed token, good until it expires), so one link joins both machines.

First stop any `dscp-worker agent` already running on a card you are about to use (from the build after v0.12.0 `doctor` has a `ports` line that names the ports something holds), with SIGTERM (`systemctl --user stop dscp-worker`, or the supervisor after its trainer).
A second agent on the same card binds the same ports (47599 and 47600) and the two fight over the GPU.
Do not stop anything that is not yours; node-c's existing processes belong to its owner, who decides.

On node-c (the Tier 1 anchor, as in the dry run):

```
DSCP_HOME=$HOME/.dscp-office-pool dscp-worker coordinator --port 47615   # leave running, or add: service install --coordinator
DSCP_HOME=$HOME/.dscp-office-pool dscp-worker coordinator invite --anchor   # prints a link
DSCP_HOME=$HOME/.dscp-office-pool dscp-worker coordinator link              # the owner's link for the page
```

Then the agent of node-c, and the agent of node-a, each with a home of its own:

```
export DSCP_HOME=$HOME/.dscp-office            # node-a: $HOME/dscp-office
mkdir -p "$DSCP_HOME"
ln -s <the existing home>/runtime "$DSCP_HOME/runtime"   # the Python runtime already built, so PyTorch is not fetched again
ln -s <the existing home>/models  "$DSCP_HOME/models"    # and the weights, which are gigabytes over office Wi-Fi
dscp-worker join <the link> && dscp-worker agent
```

Without the two links each machine spends its first quarter of an hour building a runtime and fetching a model.
The pool's keys and state stay in the new home; only the files that can be rebuilt are shared.

Look for: both machines on the Fleet page within a heartbeat; the page's header says the control plane is encrypted; `dscp-worker status` on each shows no problem.
A closed port shows as `port-closed` with the firewall command to run; run it, do not guess.

## 3. 0.2: one two-group job, one group on each machine

Submit from the page (the owner's link carries the operator token; the job is the owner's to submit) with the shape PILOT.md gives: LoRA or the small pre-train, `recompute: block`, a `file:` dataset.
Look for:

- one agent log says `building it for the pool`, the other `bytes from the pool`;
- the plan shows one group on each machine;
- every outer sync closes, with the sync going machine to machine (the Fleet page marks a link `sealed`);
- no `.tmp.` file is left in either home when the job is `done`.

Record: the time account the job report carries (compute, codec, wire, wait, per step) and the measured link in both directions. These are the first real wire numbers.

## 4. Sprint U on two real machines: the takeover

Needs a third thing to vote with, or a person's word: with two machines the roster has two, a majority is both, so the stand-in cannot be elected alone. Use the person's way.

1. Start a job, let it reach its first outer sync.
2. Before stopping anything, check node-a could stand in: `GET /api/v1/replica/roster` on the coordinator lists it with `dialable` true, enough `free_gb` and a `replica` past `[0, 0]` (its agent has fetched the database, which takes a heartbeat or two). It need not be an anchor: tier only ranks the machines that can.
3. Stop the coordinator on node-c (SIGTERM; this is the pool's own coordinator in `.dscp-office-pool`, not the existing orchestrator).
4. On node-a: `DSCP_HOME=$HOME/dscp-office dscp-worker coordinator takeover`.
5. Look for: node-a's agent keeps running without a restart; the job continues on node-a's coordinator; node-c's agent says who took over and names `dscp follow node-a`; run that on node-c with the agent's home (`DSCP_HOME=$HOME/.dscp-office`), since a person's takeover is followed by another machine only on a person's word.
6. On node-c, with the coordinator not running, `DSCP_HOME=$HOME/.dscp-office-pool dscp-worker coordinator reclaim`. It asks the stand-in for the pool, checks it and serves; do not start the coordinator first. Then `dscp follow off` on node-c's agent.
7. Look for: the job finishes; `shards.before-reclaim/` holds the old set and no job resumed from the past.

If anything stops answering for good: `dscp-worker coordinator takeover` and `reclaim` both leave the maker's own database as `*.before-reclaim`, so nothing is lost by trying again.

## 5. Then the week

Services, backup and snapshot timers on the anchor (`dscp-worker service install --coordinator`), the intervention log from the first minute, one snapshot a day (`scripts/ops/pilot_snapshot.py`), and PILOT.md's table on Friday.

## What to bring back

The job ids, the report's time account, the link rates, every line that was a surprise.
They go in `reference/INCIDENTS.md` as a dated entry, and the roadmap rows 0.2 and 0.3 are ticked from them and from nothing else.
