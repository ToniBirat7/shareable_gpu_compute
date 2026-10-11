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

- The release is v0.12.0 and its assets verify against the committed key (done 2026-10-11). The binary has no `--version`; a machine's version is on the Fleet page and in `GET /api/v1/workers`.
- The model the job names is in `models/` on both machines under its basename (`SmolLM2-360M`, not `HuggingFaceTB/SmolLM2-360M`).
- `nvidia-smi --query-compute-apps=pid,used_memory --format=csv` is empty on both before a run.
- Plan for node-c's GPU to be free of anything else for the length of the run; ask its owner.

## 1. Put v0.12.0 on both machines

A coordinator at one version turns away a worker at another.
The machines are at 0.11.1 or older, which cannot align themselves, so each is moved once by hand.

```
dscp-worker upgrade v0.12.0        # on each machine; verifies the signature before it replaces itself
```

If the repository is private to the machine, set `DSCP_RELEASE_BASE` to a folder holding the release assets (`reference/DEPLOYMENT.md`, *Upgrading a worker*).
From here on a worker turned away replaces itself.

## 2. A pool of two, with a home of its own

On node-c (the Tier 1 anchor, as in the dry run), in a fresh home:

```
export DSCP_HOME=$HOME/.dscp-office
dscp-worker coordinator --port 47615         # leave running, or: dscp-worker service install --coordinator
dscp-worker coordinator invite --anchor      # prints a link
dscp-worker coordinator link                 # the owner's link for the page
```

On node-a, a home of its own so the existing agent is left alone:

```
export DSCP_HOME=$HOME/dscp-office
dscp-worker join <the link>                  # then: dscp-worker agent
```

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
2. Stop the coordinator on node-c (SIGTERM; this is the pool's own coordinator, not the existing orchestrator).
3. On node-a: `dscp-worker coordinator takeover`.
4. Look for: node-a's agent keeps running without a restart; the job continues on node-a's coordinator; node-c's agent, once back, says who took over and names `dscp follow node-a`. Run that.
5. Bring node-c's coordinator back and, on node-c, `dscp-worker coordinator reclaim`.
6. Look for: the job finishes; `shards.before-reclaim/` holds the old set and no job resumed from the past.

If anything stops answering for good: `dscp-worker coordinator takeover` and `reclaim` both leave the maker's own database as `*.before-reclaim`, so nothing is lost by trying again.

## 5. Then the week

Services, backup and snapshot timers on the anchor (`dscp-worker service install --coordinator`), the intervention log from the first minute, one snapshot a day (`scripts/ops/pilot_snapshot.py`), and PILOT.md's table on Friday.

## What to bring back

The job ids, the report's time account, the link rates, every line that was a surprise.
They go in `reference/INCIDENTS.md` as a dated entry, and the roadmap rows 0.2 and 0.3 are ticked from them and from nothing else.
