# Two laptops and a cable: the test

How to prove, with your own laptop and a friend's, that an Ethernet cable between them carries DSCP's data intact, and how much faster it is than Wi-Fi.
This is experiment O11 in [`../research/RESEARCH_REGISTER.md`](../research/RESEARCH_REGISTER.md); the design it tests is [`../design/HYBRID_NETWORK.md`](../design/HYBRID_NETWORK.md) (D28).

There are three levels.
Each one proves more and needs more, and each is worth doing on its own.

| Level | What it proves | Needs on each laptop | Time |
|---|---|---|---|
| **1. The cable check** | The cable carries DSCP's own data frames with nothing damaged or lost, and how its speed and latency compare with Wi-Fi | Python 3.8 or newer. Windows, macOS or Linux | 15 minutes |
| **2. DSCP sees the cable** | Both workers find the cable with no configuration and measure it | Linux, an Nvidia GPU, the worker installed and provisioned | 1 hour, most of it the one-time download |
| **3. DSCP uses the cable, and it is faster** | The same real jobs run over the cable and then over Wi-Fi, with seconds per step and tokens per second for each | Level 2 | 20 minutes |

## Is everything ready?

**Level 1: yes, on any laptop.**
`link_check.py` is a single file with no dependencies.

**Levels 2 and 3: yes, if both laptops run Linux on x86_64 with an Nvidia GPU.**
The worker is released for Linux only.
Windows and macOS builds are open item O13, so on a Windows or Mac laptop only level 1 can run today.

What was verified before this guide was written, on one laptop with two network namespaces standing in for two machines (the "cable" had no IPv4 address at all, exactly like a bare cable):

- `link_check.py` found the other machine over the cable by itself, and measured the cable and the routed path with every frame intact.
- `cable_compare.py` ran a two-stage pre-train and a two-stage inference over the cable, then the same two after the cable was pulled, and reported both correctly.
- The orchestrator records which path every pipeline boundary took, and that matches the trainers' own logs.

What that setup cannot show is speed: both "networks" ran at memory speed.
Real numbers are what this test is for.

## What you need

- **An Ethernet cable.** Any Cat5e or Cat6 cable. A crossover cable is not needed: every gigabit port swaps the pairs itself.
- **An Ethernet port on each laptop**, built in or a USB-C or Thunderbolt adapter. A 2.5 GbE USB-C adapter is worth having if you are buying one.
- **Both laptops on mains power.** On battery, many laptops slow the network card and the Wi-Fi to save power, and the numbers stop meaning anything.
- **Both on the same Wi-Fi**, for the comparison. Campus and office Wi-Fi often blocks one laptop from reaching another ("client isolation"); if the Wi-Fi path fails in level 1, see *Wi-Fi did not answer* below. A phone hotspot does not isolate clients, but it is slower than a real access point, so say so when you record the result.

Call your laptop **A** and your friend's **B**.
If one of you is on Linux with a firewall (ufw), make that one A, because A has to accept connections.

## Getting the files to B

The repository is private, so B cannot clone it.
On A, from the repository:

```
./scripts/ops/cable_kit.sh
```

This writes `dist/dscp-cable-kit.tar.gz`.
It holds `link_check.py`, this guide, and a `linux/` folder with the worker for levels 2 and 3.
Copy it to B by USB stick or chat.
On B:

```
tar xzf dscp-cable-kit.tar.gz
cd dscp-cable-kit
```

On Windows, open the archive with 7-Zip or `tar -xzf` in PowerShell, which Windows 10 and 11 include.
For level 1 alone, `link_check.py` is the only file B needs.

## Level 1: the cable check

### 1. Python on both laptops

- **Linux:** already installed. Check with `python3 --version`.
- **macOS:** `python3 --version`. If macOS offers to install the developer tools, accept, and it installs Python with them.
- **Windows:** install Python from python.org, and tick *Add python.exe to PATH* in the installer. Then use `py` where this guide says `python3`.

### 2. Let the test through the firewall

`link_check.py` uses port **47598**, TCP and UDP.

- **Linux with ufw** (check with `systemctl is-active ufw`), on **both** laptops:
  `sudo ufw allow 47598 comment 'dscp link check'`.
  Remove it afterwards with `sudo ufw delete allow 47598`.
- **Windows:** the first time `link_check.py serve` runs, Windows asks whether to allow Python.
  **Tick both Private and Public.**
  A cable with no router behind it is an "Unidentified network", which Windows files under Public; allowing Private only is the most common reason level 1 finds no cable.
- **macOS:** click Allow if macOS asks about Python.

### 3. Linux with NetworkManager: one command, once

NetworkManager treats a cable with no router as a failed connection, and can keep resetting the port.
On a Linux laptop that uses it (`nmcli` exists), give the port a profile that expects no router.
No sudo is needed.
Find the port's name with `ip link` (it starts with `en` or `eth`, for example `enp3s0`), then:

```
nmcli con add type ethernet ifname enp3s0 con-name dscp-cable \
  connection.permissions user:$USER ipv4.method link-local ipv6.method link-local
```

**Delete it after the test** with `nmcli con delete dscp-cable`.
While it exists, plugging that port into a normal router will not get an internet address.

### 4. Plug in the cable and check both laptops

On each laptop:

```
python3 link_check.py check
```

Look at the `wired` line: the port should say `link up`, and on Linux it shows the speed, which should be `1000 Mb/s` or more.
`no link` means the cable is not seen: check both ends, wake both laptops, and try another port or cable.

### 5. Run it

On **A**:

```
python3 link_check.py serve
```

On **B**:

```
python3 link_check.py test
```

B looks for A on every network interface for three seconds, then measures every path it found.
Each path takes about 15 seconds:

- 400 round trips of a 64-byte message and 200 of a 4 KB one, the size of one inference step between two stages;
- 5 seconds of upload and 5 seconds of download in 1 MiB frames, the shape of pipeline training traffic;
- every frame checked against its CRC-32, and the byte and frame counts checked at both ends.

Both screens show the result, and B writes it to `link-check-<name>-<time>.json`.

### 6. Read the result

The part that matters looks like this:

```
=== results ===
path                                                      round trip  4 KB hop      upload    download  data
cable via enp3s0 (wired, 1000 Mb/s, link up)                 0.25 ms   0.31 ms   112.4 MB/s   113.0 MB/s  intact
default route, IPv4 192.168.1.20 (usually Wi-Fi)             4.10 ms   5.20 ms    14.2 MB/s    18.9 MB/s  intact

CABLE WORKS: 1130 MB crossed enp3s0 both ways, every frame's CRC matched and nothing was lost.
CABLE vs WI-FI: 7.9x the upload, 6.0x the download, 16.8x lower round trip ...
```

Those figures are for illustration, not a promise.
What to expect:

- **Gigabit cable:** 110 to 118 MB/s each way (that is the whole 1000 Mb/s line minus protocol overhead), and round trips well under 1 ms.
- **2.5 GbE cable:** about 280 MB/s. Python itself tops out at roughly 1 GB/s on these laptops, so above that the tool is the limit, not the cable.
- **Wi-Fi:** anywhere from 5 to 60 MB/s. Spike 1 measured 9.8 to 26.6 MB/s between two laptops in one building, and a 2.7x difference between the two directions of one link. Round trips of a few milliseconds, with a long tail.
- **`data` must say `intact`.** Anything else is a fault in a cable, an adapter or a driver, and DSCP would refuse those frames.

Below the table, *What that means for DSCP's traffic* turns the speeds into what DSCP moves: one training activation, a 360M model's weights, and an outer-sync shard.

To see the fallback, pull the cable and run `test` again: only the Wi-Fi path is left, and it still works.

## Level 2: DSCP sees the cable

This needs Linux and an Nvidia GPU on both laptops.
A is your laptop, with this repository.

### 1. Install the worker on B

In the kit's folder on B:

```
./linux/install.sh
dscp-worker doctor
dscp-worker provision
```

`provision` downloads Python and PyTorch, several GB, once.
Do it on a fast connection before the day of the test.

### 2. Check each laptop sees the cable

On both:

```
dscp-worker net
```

The cable's port must be listed under *cables a link-local peer can be reached through*.
If it says `none`, go back to level 1, steps 3 and 4.

### 3. The orchestrator, on A

```
export DSCP_ENROLMENT_SECRET=pick-a-long-random-string
uv run scripts/ops/orchestrator.py --host 0.0.0.0 --port 8000 --db data/cable-test.db
```

`--host 0.0.0.0` answers on Wi-Fi and on the cable at once.
Allow the ports on A (ufw): `sudo ufw allow 8000/tcp` and `sudo ufw allow 47599:47620/tcp`.
B's worker listens too, so on B, if it runs ufw: `sudo ufw allow 47599:47620/tcp`.

### 4. Both workers

A's address for B to use is A's Wi-Fi address, which `link_check.py check` prints as *default route leaves from*.
If the Wi-Fi isolates clients, use A's cable address instead: with the NetworkManager profile from level 1 the cable also has a `169.254.x.x` address, shown by `ip -4 addr show enp3s0`.

On **A**:

```
DSCP_ORCHESTRATOR=http://127.0.0.1:8000 DSCP_ENROLMENT_SECRET=<the secret> \
  DSCP_TIER=2 DSCP_VRAM_LIMIT_GB=1.8 dscp-worker agent
```

On **B**:

```
DSCP_ORCHESTRATOR=http://<A's address>:8000 DSCP_ENROLMENT_SECRET=<the secret> \
  DSCP_TIER=2 DSCP_VRAM_LIMIT_GB=1.8 dscp-worker agent
```

`DSCP_VRAM_LIMIT_GB=1.8` makes each worker offer only 1.8 GB of its GPU.
Both test models would otherwise fit on one laptop whole, and a job that runs on one machine sends nothing over any cable.
The limit is what makes the planner split each job across the two, so that every step crosses the cable.

### 5. Check the pool found the cable

On A, after a minute:

```
curl -s http://127.0.0.1:8000/api/v1/workers/links -H "Authorization: Bearer <the secret>"
```

Look for a link of kind `wired` with its measured speed, and an `islands` entry naming both workers.
Idle workers measure each other every ten minutes, so give it up to that long.

## Level 3: the same jobs over the cable, then over Wi-Fi

With both workers running as in level 2, on A:

```
DSCP_ENROLMENT_SECRET=<the secret> uv run scripts/ops/cable_compare.py
```

It runs a two-stage pre-train (SmolLM2-135M, from random weights) and a two-stage inference job (SmolLM2-360M, four prompts) over the cable.
Both laptops download the models by themselves on the first run, through the orchestrator.
Then it asks you to **unplug the cable**, waits until both workers notice (up to two minutes), and runs the same two jobs over Wi-Fi.

It prints, for each job, which path it took, seconds per training step, tokens per second, and the bytes that crossed between the stages.
The inference answers must be identical on both paths: the network changes the speed, never the result.
The whole report goes to `cable-compare-<time>.json`.

The dashboard's job page shows the same thing per stage, in the *Link* column: `cable` or `Wi-Fi / LAN`.

## Troubleshooting

| What you see | Why | What to do |
|---|---|---|
| `check` says `no link` on the wired port | the cable is not seen at all | both ends pushed in, both laptops awake, port lights on; try another port, cable or adapter |
| Linux shows `100 Mb/s` | a damaged or old cable, or a 100 Mb port | a Cat5e or better cable; check both ports are gigabit |
| `link up` but `test` finds no cable | firewall, or A is not running `serve` | step 2 of level 1 on **both** laptops; `serve` running on A |
| Linux: `link up` but no `fe80::` address in `check` | NetworkManager reset the port | step 3 of level 1 |
| Windows: nothing found over the cable | Python allowed on Private networks only | Windows Security, Firewall, *Allow an app*, tick Public for Python |
| Discovery finds nothing at all | multicast blocked by a security tool | `serve` prints A's `fe80::` addresses; on B run `test --peer fe80::...%<B's port name>` |
| **Wi-Fi did not answer** | the access point isolates clients | expected on many campus networks; use a phone hotspot or a home router for the comparison, and record which |
| Slower than the link speed | power saving, an old USB port, or a busy laptop | mains power; a USB 3 port for an adapter; close heavy programs; run again |
| `data` says `DAMAGED` | a faulty cable, adapter or driver | swap the cable, then the adapter; record it, it is a finding |
| Level 3 says a job was not split | the model fitted one laptop | start both agents with `DSCP_VRAM_LIMIT_GB=1.8` |
| Level 3 waits forever after unplugging | a worker still advertises the cable | wait for its heartbeat (30 s); if it stays, restart that worker |

## Recording the result

Keep the JSON files from both levels.
Record in [`../research/RESEARCH_REGISTER.md`](../research/RESEARCH_REGISTER.md), under O11: the two laptops and adapters, the link speed, the Wi-Fi (campus, home or hotspot), and the numbers.
If an access point was used, run level 1 while a video call is going on the same Wi-Fi as well: the inference round trip under load is what O12 asks about.

## Afterwards

- `sudo ufw delete allow 47598`, and the level 2 rules if you added them.
- `nmcli con delete dscp-cable` on any Linux laptop where you created it.
- Stop the agents and the orchestrator with Ctrl-C.
