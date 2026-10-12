# The first two-machine day: steps 0.2 and 0.3 with the v0.12.0 binary

A runbook, written 2026-10-11 for the first day node-a and node-c are on the same network (`192.168.10.0/24`), and rewritten 2026-10-12 for the day they are not.
From home, node-c answers on ssh alone (`ssh nworks-second`), so the two machines meet over Tailscale (node-a `100.121.115.47`, node-c `100.110.244.74`).
Every command below is the same either way; the differences are named where they bite.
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
The binaries already on the machines are older and cannot align themselves, so each is moved once by hand.
Do not replace the binary a service runs: put v0.12.0 beside it, at `~/dscp-office-bin/dscp-worker` on each machine, and use that path for everything below.
(node-c's own is `~/.dscp/bin/dscp-worker`, a 0.11-era build whose usage line has no `coordinator` and no `join`; there is nothing in `~/.local/bin`.)

While the repository is private, `upgrade` cannot ask GitHub (it answers 404 and the binary carries no token), so give it the release from a web server.
Bind it to the tailnet address, so it is not served to the home network:

```
python3 -m http.server 8099 --bind <node-a's tailscale address> --directory <the repository>/dist   # on node-a, left running
```

Copy the binary once, then let `upgrade` check it, with one run per home that will hold a signed list:

```
curl -sf -o ~/dscp-office-bin/dscp-worker http://<node-a's tailscale address>:8099/dscp-worker-x86_64-unknown-linux && chmod +x ~/dscp-office-bin/dscp-worker
sha256sum ~/dscp-office-bin/dscp-worker                 # against dist/SHA256SUMS
DSCP_HOME=<each home> DSCP_RELEASE_BASE=http://<node-a's tailscale address>:8099 ~/dscp-office-bin/dscp-worker upgrade v0.12.0
```

`upgrade` verifies the signature against the key compiled into the running binary and keeps the signed list in `$DSCP_HOME/release/`, which is what a coordinator on that home hands to a machine on another version.
So run it with the coordinator's home too (`.dscp-office-pool` on node-c), or that coordinator asks GitHub for the list and gets 404.
`DSCP_RELEASE_BASE=file://<folder>` exists only from the build after v0.12.0, so v0.12.0 itself answers `GET file://...: builder error`; use http.
From here on a worker turned away replaces itself.

## 2. A pool of two, with homes of their own

The coordinator is not a worker: `dscp-worker coordinator` serves the pool and nothing trains on it.
So node-c needs two homes, one for the coordinator and one for its agent, as `test_coordinator.sh` has it.
An invitation is not used up by a join (it is a signed token, good until it expires), so one link joins both machines, but mint two when the tiers differ: `--anchor` is the invitation's, and it is what the machine registers with.

First stop any `dscp-worker agent` already running on a card you are about to use (from the build after v0.12.0 `doctor` has a `ports` line that names the ports something holds), with SIGTERM (`systemctl --user stop dscp-worker`, or the supervisor after its trainer).
A second agent on the same card binds the same ports (47599 and 47600) and the two fight over the GPU.
Do not stop anything that is not yours; node-c's existing processes belong to its owner, who decides.

On node-c, the coordinator (first start builds its own small runtime, no PyTorch, so node-c's training runtime is not touched):

```
DSCP_HOME=$HOME/.dscp-office-pool dscp-worker coordinator --port 47615   # leave running, or add: service install --coordinator
DSCP_HOME=$HOME/.dscp-office-pool dscp-worker coordinator invite --anchor   # for node-a, which ranks first (step 4)
DSCP_HOME=$HOME/.dscp-office-pool dscp-worker coordinator invite            # for node-c's agent
DSCP_HOME=$HOME/.dscp-office-pool dscp-worker coordinator link              # the owner's link for the page
```

The printed `dscp join <link>` carries node-c's LAN address only, which node-a cannot reach from home.
Use the second form it prints, `dscp join <code> --at <node-c's tailscale address>`.

Then the agent of node-c, and the agent of node-a, each with a home of its own:

```
export DSCP_HOME=$HOME/.dscp-office            # node-a: "/run/media/tonibirat/New Volume/dscp-office", off the 90%-full root disk
mkdir -p "$DSCP_HOME"
ln -s <the existing home>/runtime "$DSCP_HOME/runtime"   # the Python runtime already built, so PyTorch is not fetched again
ln -s <the existing home>/models  "$DSCP_HOME/models"    # and the weights, which are gigabytes over a slow link
dscp-worker join <code> --at <node-c's tailscale address> && dscp-worker agent
```

Do not set `DSCP_NODE_ID` on the agent.
A join enrols the device under the machine's hostname (`tonibirat`, `gpu-vm`) and the session token is bound to that name, so an agent that registers under another name is refused with `401 joining needs an invitation that has not expired` (2026-10-12).
Those hostnames are the names `follow` and the roster use.
On node-a the existing service's binary and home stay as they are; this is a second home on the same card, so the service must not be running (`ss -ltn | grep 47599`).
node-c's `dscp-worker.service` holds 47599 and must be stopped for the run (`systemctl --user stop dscp-worker.service`, started again after); that is an action on a service the owner installed, so ask first.

Without the two links each machine spends its first quarter of an hour building a runtime and fetching a model.
The pool's keys and state stay in the new home; only the files that can be rebuilt are shared.

Look for: both machines on the Fleet page within a heartbeat; the page's header says the control plane is encrypted; `dscp-worker status` on each shows no problem.
A closed port shows as `port-closed` with the firewall command to run; run it, do not guess.

## 3. 0.2: one two-group job, one group on each machine

Submit from the page (the owner's link carries the operator token; the job is the owner's to submit) with the shape PILOT.md gives: LoRA or the small pre-train, `recompute: block`, a `file:` dataset.
Look for:

- one agent log says `building it for the pool`, the other `bytes from the pool`;
- the plan shows one group on each machine;
- every outer sync closes (the Fleet page marks a link `sealed`); over Tailscale the link is a tunnel below `WIRED_MB_S` (60 MB/s), so the sync goes through the coordinator, not machine to machine, and the report says `path: hub`;
- no `.tmp.` file is left in either home when the job is `done`.

Record: the time account the job report carries (compute, codec, wire, wait, per step) and the measured link in both directions. These are the first real wire numbers.

## 4. Sprint U on two real machines: the takeover

Two machines can elect, as long as both are in the roster: the roster is every agent registered with a key, and node-c's coordinator home is not one.
`Tally.elected` is `votes * 2 > of`, so 2 of 2 is elected and 1 of 2 is a claim a person must stand behind (`daemon/models/election.py`).
Both agents give their one ballot to the first of `succession::rank` whose copy of the pool's state is not older than their own: an anchor ranks before a contributor, so node-a, invited with `--anchor`, is asked first (`worker/src/succession.rs`), but a voter with a newer copy refuses it and the next machine wins. On 2026-10-12 that was node-c's own agent both times.
So the election runs by itself, and the manual path is the fallback.
For step 3 (one group on each machine) both machines must be Tier 1 unless a volunteer is there to make the second group (D16); `POST /devices/<id>/tier` changes it and the machine re-registers on its next heartbeat.

1. Start a job, let it reach its first outer sync.
2. Before stopping anything, check node-a could stand in: `GET /api/v1/replica/roster` on the coordinator lists it with `dialable` true, enough `free_gb` and a `replica` past `[0, 0]` (its agent has fetched the database, which takes a heartbeat or two), first in `order`.
3. Stop the coordinator on node-c (SIGTERM; the pool's own coordinator in `.dscp-office-pool`, not the existing orchestrator).
4. Wait. After three unanswered heartbeats node-a stands, one heartbeat later both agents vote, and node-a starts the coordinator at term 2 (about two minutes; the netns rehearsal took 277 s with the build). Neither agent restarts.
5. Look for: `elected: 2 of 2` in node-a's agent log; node-c's agent follows without a command; the job continues and closes another outer sync under node-a's coordinator.
6. Start node-c's coordinator again without `reclaim`: it sees the 2-of-2 claim and stands aside (exit 3).
7. On node-c, with the coordinator not running, `DSCP_HOME=$HOME/.dscp-office-pool dscp-worker coordinator reclaim`. It asks the stand-in for the pool, checks it and serves; do not start the coordinator first.
8. Look for: the job finishes; `shards.before-reclaim/` holds the old set and no job resumed from the past.

Reclaim only accepts a stand-in whose claim is elected (`moved_on` wants `counted.elected`, read from `daemon/models/election.py`; not yet run on a real pair).
A stand-in made by `coordinator takeover` on one vote of two is not, so `reclaim` is expected to answer "nothing to take back" after it; the rehearsals reclaim only after a vote.
The fallback when the vote does not happen: `DSCP_HOME=<node-a's home> dscp-worker coordinator takeover` on node-a, `dscp follow <hostname>` on node-c's agent, and when done `dscp follow off`.
`takeover` and `reclaim` both leave the maker's own database as `*.before-reclaim`, so nothing is lost by trying again.

## 5. Then the week

Services, backup and snapshot timers on the anchor (`dscp-worker service install --coordinator`), the intervention log from the first minute, one snapshot a day (`scripts/ops/pilot_snapshot.py`), and PILOT.md's table on Friday.

## What to bring back

The job ids, the report's time account, the link rates, every line that was a surprise.
They go in `reference/INCIDENTS.md` as a dated entry, and the roadmap rows 0.2 and 0.3 are ticked from them and from nothing else.
