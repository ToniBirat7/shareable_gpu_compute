# Spike 1 Runbook - Network Reality Check

**Question:** can two machines on this Wi-Fi actually talk to each other, and how well?

This gates `DECISIONS.md` D7 (QUIC vs TCP) and D8 (relay-first mesh). Everything else in the
project assumes an answer to this, so measure it before writing any more code.

**Time:** ~10 minutes. **People:** you plus one friend on the same Wi-Fi. **Installs:** none.

---

## Before you start

**Python 3.8+ on both machines.** Check with `python3 --version` (macOS/Linux) or `python --version`
(Windows). If Windows has none, install from python.org and tick *"Add Python to PATH"*.

**Both machines on the same Wi-Fi** - the one you are testing, not a phone hotspot.

**Copy `scripts/spike1_netcheck.py` to your friend's machine.** USB stick, email, whatever. It is
one file, stdlib only, and it installs nothing.

---

## The trap: a firewall block looks exactly like AP isolation

If the connection fails, there are two completely different causes with the same symptom:

- **AP / client isolation** - the network blocks peer traffic. Architectural, unfixable by us, and
  makes D8's relay mandatory.
- **Host firewall** - the *server* machine is dropping the inbound connection. Windows Defender
  Firewall does this by default and often blocks silently rather than prompting.

Mistaking the second for the first would send the whole project down the wrong path.

**So run the test in both directions.** If A→B fails but B→A succeeds, it is a firewall on A, not
the network. Only a failure in *both* directions is evidence of AP isolation.

On Windows, when the server starts you may get a "Windows Defender Firewall has blocked some
features" dialog. **Tick "Private networks" and click Allow.** If you missed it, run the server from
an Administrator terminal or temporarily allow the port:

```powershell
netsh advfirewall firewall add rule name="DSCP Spike1" dir=in action=allow protocol=TCP localport=47600
netsh advfirewall firewall add rule name="DSCP Spike1 UDP" dir=in action=allow protocol=UDP localport=47601-47602
```

Remove them afterwards with `netsh advfirewall firewall delete rule name="DSCP Spike1"`.

---

## Run it

### Round 1: your friend hosts

**Friend's machine:**
```bash
python3 spike1_netcheck.py server
```
It prints its own IP address and waits. Have them read it out.

**Your machine:**
```bash
python3 spike1_netcheck.py client <their-ip>
```

Takes about a minute. Leave both windows visible - the server prints `[broadcast] datagram from ...`
if broadcast discovery reaches it, and that line only appears on the server side.

### Round 2: swap

Now **you** run `server` and **they** run `client <your-ip>`. This is the step that separates a
firewall from AP isolation, so do not skip it.

### Collect

Four files: `spike1-result-client.json` and `spike1-result-server.json` from each round. Send them
all back.

---

## What the numbers mean

| Result | Meaning | Consequence |
|---|---|---|
| **TCP connects both directions** | Direct peer-to-peer works | Best case. Relay becomes a fallback rather than the primary path. |
| **TCP fails both directions** | AP / client isolation | Expected on managed campus Wi-Fi. D8's relay-first design is mandatory, and we need the VPS sooner. |
| **TCP fails one direction only** | Host firewall, not the network | Fix the firewall and re-run. Not a network finding. |
| **UDP replies 0/20** | UDP blocked or filtered | QUIC rides UDP/443. The D7 control plane would need to tunnel. Significant. |
| **Broadcast received** | Subnet broadcast forwarded | mDNS-style discovery *could* work here. We still will not use it (D8), but it tells us how permissive the network is. |
| **Broadcast not received** | Broadcast blocked | Confirms D8's rejection of exo-style UDP-broadcast discovery. |

### The two numbers that matter most

**Jitter ratio (max ÷ p50 latency).** Pipeline bubbles are driven by the tail, not the median. A
ratio above ~10x means the straggler problem is real and D13's phi-accrual detector is doing heavy
lifting. Loopback on a quiet machine already shows ~20x, so expect worse over Wi-Fi.

**33.6 MB transfer time.** This is one training activation plus its gradient at seq=2048, hidden=4096,
bf16 - the real per-boundary cost from `FEASIBILITY_REALITY_CHECK.md` §2. The planning assumption
was **0.67 s** at ~400 Mbps effective. Compare against compute, which is ~4.1 s per micro-batch on
a 3060 laptop:

- Well under 0.67 s → compute-bound, as the square-cube law predicts. Good.
- Around 2-4 s → communication rivals compute. Topology must favour network locality.
- Above 4 s → communication dominates. D6's group sizing needs rethinking.

---

## What we do next, per outcome

**Direct P2P works, jitter low.** Proceed to Spike 2 unchanged. Relay becomes a fallback.

**AP isolation confirmed.** Also fine, and expected. Provision a small VPS with headscale plus a
relay, and re-run this test *through* the tunnel to measure the relay penalty. That number then
feeds D6's group sizing, since a relayed hop eats into the compute-versus-communication margin.

**UDP blocked.** D7 changes: the QUIC control plane cannot ride raw UDP here and must tunnel
through the relay alongside the data plane. Worth knowing before writing any transport code.

**Throughput far below the estimate.** Re-run `FEASIBILITY_REALITY_CHECK.md` §2 with the real
number. If communication dominates compute, favour fewer, larger pipeline groups over many small
ones.

---

## Troubleshooting

**"Address already in use"** - a previous server is still running. Close that window, or wait ~30 s.

**Client hangs at "TCP reachability"** - it will time out after 10 s on its own. That timeout *is*
the result.

**`python3: command not found` on Windows** - use `python` instead of `python3`.

**Corporate VPN active on either machine** - turn it off. It will route peer traffic somewhere
unexpected and invalidate the measurement.

**Both machines show the same IP** - you are behind different NATs, or one is on a hotspot. Confirm
both are on the same SSID.
