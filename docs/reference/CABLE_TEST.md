# Two laptops and a cable: the test

How to prove, with your own laptop and a friend's, that an Ethernet cable between them carries DSCP's data intact, and how much faster it is than Wi-Fi.
This is experiment O11 in [`../research/RESEARCH_REGISTER.md`](../research/RESEARCH_REGISTER.md); the design it tests is [`../design/HYBRID_NETWORK.md`](../design/HYBRID_NETWORK.md) (D28).

There are three levels.
Each one proves more and needs more, and each is worth doing on its own.

| Level | What it proves | Needs on each laptop | Time |
|---|---|---|---|
| **1. The cable check** | The cable carries DSCP's own data frames with nothing damaged or lost, and how its speed and latency compare with Wi-Fi | Python 3.8 or newer. Windows, macOS or Linux | 15 minutes |
| **2. DSCP sees the cable** | Both workers find the cable with no configuration and measure it | Linux, an Nvidia GPU, **15 GB free disk**, the worker installed and provisioned | 1 hour, most of it the one-time download |
| **3. DSCP uses the cable, and it is faster** | The same real jobs run over the cable and then over Wi-Fi, with seconds per step and tokens per second for each | Level 2 | 20 minutes |

## Where it stands

**Level 1 passed on real hardware on 2026-09-24**, between two Arch Linux laptops with RTX 3060 GPUs:

| | Cable | Wi-Fi (same laptops, minutes earlier) |
|---|---|---|
| Round trip, 64 bytes, median | 0.11 ms | 3.16 ms |
| Round trip, 4 KB (one inference hop), median | 0.36 ms | 5.62 ms |
| Same, 99th percentile | 0.91 ms | 64.9 ms |
| Upload / download | 58.0 / 57.9 MB/s | 14.4 / 6.0 MB/s |
| Data | 585 MB, every CRC matched, nothing lost | intact |

Read those with three caveats, all recorded under O11:

- The two columns come from two runs, because in the second run the Wi-Fi path did not answer. The laptops were on two differently named Wi-Fi networks ("Nepa works" and "Nepa works 1"), which is the first thing to rule out.
- Both ports reported 100 Mb/s, but 58 MB/s is 464 Mb/s, which a 100 Mb/s link cannot carry. The reported speed was stale; the link was faster than it claimed. It is also only about half of gigabit, which is not explained yet.
- The two runs measured one after the other, not both directions at once.

**Levels 2 and 3 have not run yet**: the second laptop had 4.7 GB free and provisioning needs about 12 GB.

## Is everything ready?

**Level 1: yes, on any laptop.**
`link_check.py` is a single file with no dependencies.

**Levels 2 and 3: yes, if both laptops run Linux on x86_64 with an Nvidia GPU and have 15 GB free.**
The worker is released for Linux only.
Windows and macOS builds are open item O13, so on a Windows or Mac laptop only level 1 can run today.

## What you need

- **An Ethernet cable.** Any Cat5e or Cat6 cable. A crossover cable is not needed: every gigabit port swaps the pairs itself.
- **An Ethernet port on each laptop**, built in or a USB-C or Thunderbolt adapter.
- **Both laptops on mains power.** On battery, many laptops slow the network card and the Wi-Fi.
- **Both on the same Wi-Fi network, with exactly the same name.** "Nepa works" and "Nepa works 1" are two networks, often two bands of one router, and may not route between each other's laptops. `link_check.py` prints the name on both screens and warns when they differ. Campus Wi-Fi often blocks laptops from reaching each other at all; if so, see *Wi-Fi did not answer*.

Call your laptop **A** (the one with the repository) and your friend's **B**.

## Getting the files to B

The repository is private, so B cannot clone it.
On A:

```
./scripts/ops/cable_kit.sh
```

This writes `dist/dscp-cable-kit.tar.gz`: `link_check.py`, this guide, and a `linux/` folder with the worker for levels 2 and 3.
Copy it to B by USB stick or chat.
On B: `tar xzf dscp-cable-kit.tar.gz && cd dscp-cable-kit`.
On Windows, `tar -xzf` works in PowerShell.
The kit contains this project's source code (`linux/repo/daemon`), so treat it as private and delete it from B when the tests are over.

## Level 1: the cable check

### 1. Python on both laptops

- **Linux:** already installed. Check with `python3 --version`.
- **macOS:** `python3 --version`; accept the offer to install the developer tools if it appears.
- **Windows:** install Python from python.org and tick *Add python.exe to PATH*. Use `py` where this guide says `python3`.

### 2. Find the port names

On Linux: `nmcli device` (or `ip -br link`).
The row with type `ethernet` is the cable port (for example `enp3s0`), the row with type `wifi` is Wi-Fi (for example `wlp4s0`).

### 3. Linux with NetworkManager: a profile for a bare cable

NetworkManager treats a cable with no router as a failed connection and keeps retrying DHCP, dropping the port's address between attempts.
That is exactly what made the first real test fail with `Cannot assign requested address`.
So give the port a profile that expects no router, **set not to start by itself**, and switch it on only for the test.
No sudo is needed.
On each Linux laptop, with its own port name, **as one line** (pressing Enter half way creates a second, broken profile of the same name):

```
nmcli con add type ethernet ifname enp3s0 con-name dscp-cable connection.autoconnect no connection.permissions user:$USER ipv4.method link-local ipv6.method link-local
```

Then, with the cable plugged in:

```
nmcli con up dscp-cable
nmcli device
```

The cable port must show `connected` on `dscp-cable`.
If it shows `connecting (getting IP configuration)` on `Wired connection 1`, the `up` did not happen; run it again.
If you made two profiles by accident, `nmcli -t -f NAME,UUID con show | grep dscp-cable` lists them; delete each with `nmcli con delete <uuid>` and add one again.
`link_check.py check` reports all of this.

Because the profile does not start by itself, plugging that port into a normal router later still gets an internet address from the router's usual profile.

### 4. Let the test through the firewall, only where it is needed

The test uses port **47598**, TCP and UDP.

- **Linux with ufw** (`systemctl is-active ufw` says `active`), on both laptops, with your port names and the other laptop's Wi-Fi address (`link_check.py check` prints each laptop's as *default route leaves from*):

  ```
  sudo ufw allow in on enp3s0 to any port 47598 comment 'dscp link check'
  sudo ufw allow in on wlp4s0 from 192.168.10.22 to any port 47598 comment 'dscp link check'
  ```

  The first opens the port on the cable only; the second on Wi-Fi, and only to the other laptop.
  A bare `ufw allow 47598` would open it to everyone on the Wi-Fi, which is not necessary.
- **Windows:** the first time `serve` runs, Windows asks about Python. **Tick both Private and Public**: a cable with no router is an "Unidentified network", which Windows files under Public.
- **macOS:** click Allow if macOS asks about Python.

### 5. Check both laptops

On each: `python3 link_check.py check`.
The wired port should say `link up`, the Wi-Fi name should be the same on both, and on Linux the NetworkManager line should say `connected on 'dscp-cable'`.

### 6. Run it

On **A**: `python3 link_check.py serve`.
On **B**: `python3 link_check.py test`.

B looks for A on every interface for three seconds, then measures every path it found, about 15 seconds each:

- 400 round trips of a 64-byte message and 200 of a 4 KB one, the size of one inference step between two stages;
- 5 seconds of upload and 5 seconds of download in 1 MiB frames, the shape of pipeline training traffic;
- every frame checked against its CRC-32, the byte and frame counts checked at both ends, and on Linux the port's error counters read before and after.

A path that fails is tried once more after 3 seconds.
Both screens show the result, and B writes it to `link-check-<name>-<time>.json`.
**Stop `serve` on A with Ctrl-C as soon as B has finished**: while it runs it answers anyone who can reach port 47598.

### 7. Read the result

The part that matters:

```
cable via enp43s0 (wired, link up)              0.11 ms   0.36 ms   58.0 MB/s   57.9 MB/s  intact
Wi-Fi via wlp0s20f3 (IPv4 192.168.10.123)       3.16 ms   5.62 ms   14.4 MB/s    6.0 MB/s  intact

CABLE WORKS: 585 MB crossed enp43s0 both ways, every frame's CRC matched and nothing was lost.
  link error counters during the test: all zero
CABLE vs WI-FI: 4.0x the upload, 9.6x the download, 15.8x lower round trip ...
```

What to expect:

- **Gigabit cable:** 110 to 118 MB/s each way, round trips well under 1 ms.
- **Wi-Fi:** 5 to 60 MB/s, uneven between directions, round trips of a few milliseconds with a long tail. The tail (99th percentile) is what a pipeline waits on.
- **`data` must say `intact`** and the error counters should stay at zero. Anything else is a fault in a cable, an adapter or a driver.

### Link speed

The speed in the table is what the operating system reports, and it can be stale: the first real test showed 100 Mb/s on both ends while carrying 464 Mb/s.
The tool re-reads it after measuring and says so when the two disagree.
To ask the driver directly, while the cable is in: `ethtool enp3s0 | grep -E 'Speed|Duplex|Link detected'` (install with `sudo pacman -S ethtool` if missing).

To tell a slow link from a slow laptop, measure with iperf3 as well, over the same cable:

```
laptop A:  iperf3 -s
laptop B:  iperf3 -c fe80::<A's cable address>%enp43s0 -t 10
           iperf3 -c fe80::<A's cable address>%enp43s0 -t 10 -R
```

(`sudo pacman -S iperf3`; A's cable address is on its `check` line *link-local addresses*.)
If iperf3 reaches about 940 Mb/s and `link_check.py` does not, the laptop or Python is the limit, not the cable.
If iperf3 stops at the same place, the link is.

### What a better link would change

Not much, for the pipelines: past a margin of about 3-4 the step is compute and the pipeline bubble, and 1 GbE already gives D21's workloads that margin.
A better cable will not fix a link that carried 464 Mb/s: a bad cable drops to 100 Mb/s, it cannot land in between.
What a room of laptops needs next is **a gigabit switch**, because a direct cable joins only two machines and 1-2B pre-training needs three stages, QLoRA 32B four or five.
Faster links (2.5 GbE, USB4) pay off for whole-model traffic, the outer step and model distribution, not for pipelines.
[`../research/WIRED_LINKS.md`](../research/WIRED_LINKS.md) §10 has the numbers.

Before buying anything, look at what the second laptop has:

```
lspci | grep -iE 'ethernet|thunderbolt|usb4'          # the Ethernet chip, and whether USB4 exists
readlink -f /sys/class/net/enp43s0/device/driver        # its driver
ls /sys/bus/thunderbolt/devices 2>/dev/null             # a 'domain' here means USB4 or Thunderbolt
```

## Level 2: DSCP sees the cable

This needs Linux, an Nvidia GPU and **15 GB free** on both laptops.

### 1. Room on B

`df -h ~` on B.
`provision` needs about 12 GB free while it builds (it keeps the old runtime until the new one works), and the two test models are another 1 GB.
If the home disk is short, put everything on a larger one: `export DSCP_HOME=/path/on/that/disk/dscp` in every terminal used below, before `install.sh`.
`dscp-worker doctor` now says BLOCKED when there is not room to provision.

### 2. Install and provision the worker on B

In the kit's folder:

```
./linux/install.sh
dscp-worker doctor
dscp-worker provision
```

`provision` downloads Python and PyTorch, several GB, once.
Do it on a fast connection before the day of the test.

### 3. Both laptops see the cable

`nmcli con up dscp-cable` on each Linux laptop, then `dscp-worker net` on both.
The cable's port must be listed under *cables a link-local peer can be reached through*.

### 4. A secret, and the firewall

On A, make a secret nobody could guess, and send it to B privately:

```
openssl rand -hex 16
```

Open only what the pool uses, only on the cable and only to the other laptop over Wi-Fi.
On **A** (the orchestrator is 8000, the data plane 47599-47620):

```
sudo ufw allow in on enp3s0 to any port 8000,47599:47620 proto tcp comment 'dscp'
sudo ufw allow in on wlp4s0 from <B's Wi-Fi address> to any port 8000,47599:47620 proto tcp comment 'dscp'
```

On **B**, with its port names:

```
sudo ufw allow in on enp43s0 to any port 47599:47620 proto tcp comment 'dscp'
sudo ufw allow in on wlp0s20f3 from <A's Wi-Fi address> to any port 47599:47620 proto tcp comment 'dscp'
```

### 5. The orchestrator, on A

```
export DSCP_ENROLMENT_SECRET=<the secret>
uv run scripts/ops/orchestrator.py --host 0.0.0.0 --port 8000 --db data/cable-test.db
```

`--host 0.0.0.0` answers on Wi-Fi and on the cable at once; the firewall rules above decide who can reach it.
Its traffic is plain HTTP, so the secret crosses the Wi-Fi unencrypted: use a fresh one for each test day, and stop the orchestrator when you are done.

### 6. Both workers

B reaches A's orchestrator over Wi-Fi, at A's Wi-Fi address.
The control plane has to use Wi-Fi, not the cable, because level 3 unplugs the cable half way through.

On **A**:

```
DSCP_ORCHESTRATOR=http://127.0.0.1:8000 DSCP_ENROLMENT_SECRET=<the secret> \
  DSCP_TIER=2 DSCP_VRAM_LIMIT_GB=1.8 dscp-worker agent
```

On **B**:

```
DSCP_ORCHESTRATOR=http://<A's Wi-Fi address>:8000 DSCP_ENROLMENT_SECRET=<the secret> \
  DSCP_TIER=2 DSCP_VRAM_LIMIT_GB=1.8 dscp-worker agent
```

`DSCP_VRAM_LIMIT_GB=1.8` makes each worker offer only 1.8 GB of its GPU.
Both test models would otherwise fit on one laptop whole, and a job that runs on one machine sends nothing over any cable.

### 7. Check the pool found the cable

On A, after a minute:

```
curl -s http://127.0.0.1:8000/api/v1/workers/links -H "Authorization: Bearer $DSCP_ENROLMENT_SECRET"
```

Look for a link of kind `wired` with its measured speed, and an `islands` entry naming both workers.
Idle workers measure each other every ten minutes, so give it up to that long.

## Level 3: the same jobs over the cable, then over Wi-Fi

With both workers running as in level 2, on A:

```
uv run scripts/ops/cable_compare.py
```

(`DSCP_ENROLMENT_SECRET` must be set in that terminal too.)
It runs a two-stage pre-train (SmolLM2-135M, from random weights) and a two-stage inference job (SmolLM2-360M, four prompts) over the cable.
Both laptops download the models by themselves on the first run, through the orchestrator.
Then it asks you to **unplug the cable**, waits until both workers notice (up to two minutes), and runs the same jobs over Wi-Fi.

It prints, for each job, which path it took, seconds per training step, tokens per second, and the bytes that crossed between the stages.
The inference answers must be identical on both paths: the network changes the speed, never the result.
The dashboard's job page shows the same per stage, in the *Link* column.

**Add `--int8` to both phases** (`cable_compare.py --int8`) to also run the pre-train with int8 boundaries (D32).
It should move half the bytes on both paths; what this run adds is the step time, which is what O14 needs before int8 becomes the default.
On the cable the difference may be small, since the cable already hides the bytes; on Wi-Fi it should not be.

## Troubleshooting

| What you see | Why | What to do |
|---|---|---|
| `check` says `no link` | the cable is not seen | both ends pushed in until they click, both laptops awake; another port, cable or adapter |
| Cable path: `Cannot assign requested address` | NetworkManager is still retrying DHCP on the port, on `Wired connection 1` | `nmcli con up dscp-cable` and check `nmcli device` (level 1, step 3) |
| Two `dscp-cable` profiles | Enter pressed half way through `nmcli con add` | delete both by uuid, add one again |
| `link up` but `test` finds no cable | firewall, or `serve` not running on A | step 4 on both; `serve` running |
| Windows: nothing found over the cable | Python allowed on Private networks only | Windows Security, Firewall, *Allow an app*, tick Public for Python |
| Discovery finds nothing | multicast blocked | `serve` prints A's `fe80::` addresses; on B: `test --peer fe80::...%<B's port>` |
| **Wi-Fi did not answer** | different Wi-Fi names, or the access point isolates clients | both on the same network name; else a phone hotspot or home router, and record which |
| Reported speed lower than what was carried | the OS figure is stale | `ethtool <port>`; trust the bytes counted |
| Slower than the link speed | power saving, an old USB port, a busy laptop, or the tool | mains power; iperf3 to tell the link from the laptop |
| `data` says `DAMAGED`, or error counters rise | a faulty cable, adapter or driver | swap the cable, then the adapter; record it |
| `doctor` says TOO LITTLE TO PROVISION | under 12 GB free | free space, or `DSCP_HOME` on a larger disk |
| Level 3 says a job was not split | the model fitted one laptop | both agents with `DSCP_VRAM_LIMIT_GB=1.8` |
| Level 3 waits after unplugging | a worker still advertises the cable | wait 30 s for its heartbeat; restart that worker if it stays |

## Recording the result

Keep the JSON files from every run.
Record under O11 in [`../research/RESEARCH_REGISTER.md`](../research/RESEARCH_REGISTER.md): both laptops and ports, `ethtool`'s speed, the Wi-Fi network (and whether both were on the same one), and the numbers.
For O12, run level 1 again while a video call is going on the same Wi-Fi: the inference round trip under load is the question there.

## Security, and between test days

Everything the test opens is only needed while the test runs.
What each piece exposes:

| Piece | What it exposes | Close it with |
|---|---|---|
| `link_check.py serve` | unauthenticated TCP and UDP 47598 on every interface: anyone reaching it learns the hostname, OS and Wi-Fi address and can ask for 30 s of traffic | Ctrl-C when the test is done |
| The firewall rules | a standing opening for whatever listens on those ports later | delete them (below) |
| The orchestrator | an HTTP service on 8000; the secret crosses Wi-Fi unencrypted | Ctrl-C; a new secret each test day |
| The workers | they run jobs the orchestrator gives them, on the GPU | Ctrl-C; nothing starts them again by itself |
| `dscp-cable` | none as a security matter; it only matters if it starts by itself | made with `autoconnect no` above |
| The kit on B | this project's private source code, and a worker binary built on A, not a signed release | delete it when the tests are over |

**Between test days (keep everything installed, expose nothing)**, on each laptop:

```
# nothing of ours still listening (should print nothing)
ss -ltnup | grep -E ':(47598|8000|4759[9]|476[01][0-9]|4762[0]) '

# the firewall rules this test added: list, then delete each by number, highest first
sudo ufw status numbered | grep -E 'dscp'
sudo ufw delete <number>

# the cable profile stays, but never starts by itself
nmcli con modify dscp-cable connection.autoconnect no
nmcli con down dscp-cable
```

On A also remove the test database if you do not need its jobs: `rm data/cable-test.db`.

**Removing everything from B** when the tests are over for good:

```
nmcli con delete dscp-cable
sudo ufw status numbered          # delete every 'dscp' rule by number
rm -f ~/.local/bin/dscp-worker
rm -rf ~/.dscp                    # or $DSCP_HOME: runtime, models, and this machine's DSCP key
rm -rf ~/Downloads/dscp-cable-kit ~/Downloads/dscp-cable-kit.tar.gz
```

Copy the `link-check-*.json` results off first if you want them.
Nothing else was installed: no service, no autostart entry, no system package.
