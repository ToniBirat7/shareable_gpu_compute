# Distribution: Shipping the Worker

How a lab machine or a student laptop goes from nothing to contributing.
Aligned to `DECISIONS.md` D4, D11, D18, D20, D31, D36.

The engine and language decisions live in `DECISIONS.md`. This document is about packaging, code
signing, and onboarding friction, which are mostly independent of both.

---

## 1. The uncomfortable ratio

Shipping a binary is easy. Making it hassle-free is **60-70% of total engineering effort**, and it
is where volunteer-compute projects actually die.

This is not a research problem. It has a 24-year track record (BOINC, 2002) and a modern reference
implementation you can read in an afternoon ([Ollama's `install.sh`](https://github.com/ollama/ollama/blob/main/scripts/install.sh)).
There are no open questions here, only a large amount of unglamorous work.

BOINC's own retrospective is blunt: [friction destroys the volunteer pool](https://github.com/BOINC/boinc/discussions/6958).
When LHC@home's onboarding required a community-maintained, thrice-revised troubleshooting
checklist, that was the signal it had already failed.

---

## 2. "No hassle" is five problems

| # | Problem | Difficulty | Notes |
|---|---|---|---|
| 1 | Ship one file per OS that runs | Easy | Rust static binary |
| 2 | Get a working GPU stack onto the machine | **Medium** | §3 |
| 3 | Find and reach other machines | Medium | Solved by join-link ladder, direct LAN/cable, and relay fallback (D28, D36) |
| 4 | Get past OS gatekeepers without looking like malware | **Medium and expensive** | §4 |
| 5 | Be something a person leaves running | **Hardest** | Not a coding problem. D18 guards. |

Problems 3 is solved by adoption. Problems 4 and 5 are the real cost and neither is technically
interesting. **Tier 1 skips 4 and 5 entirely**, which is most of why D11 ships it first.

---

## 3. The GPU stack

Per D1 the engine is PyTorch, and per D3 v1 is Nvidia-only. That simplifies this considerably
compared to a multi-vendor native engine.

**Modern PyTorch wheels bundle their own CUDA runtime libraries.** There is no separate CUDA
toolkit install. What we ship is an isolated Python environment containing PyTorch, fetched on
first launch into the install directory, never touching a system Python.

**The one hard limit:** the NVIDIA *kernel driver* cannot be auto-installed by anyone. It is a
kernel module requiring admin and sometimes a reboot. Nothing changes this.

In practice that is fine for both tiers. Tier 1 machines are admin-provisioned. Tier 2 users have a
driver because they game. Detect at startup, report the version, and if it is missing or too old,
say so in one sentence rather than a stack trace.

### Size, stated honestly

A CUDA-capable PyTorch stack is **gigabytes**. [LTX-Desktop measures ~10 GB on Windows](https://github.com/Lightricks/LTX-Desktop/blob/main/docs/INSTALLER.md)
for a comparable product. Any claim of a small installer for a training client is wrong.

The pattern that makes this acceptable, which LTX-Desktop also uses: **small signed installer, runtime
fetched on first launch, visible progress, everything isolated inside the install directory.** The
user clicks once; the download is staged and legible.

---

## 4. The trust tax

The worker is a background daemon that opens peer connections, runs the GPU at 100%, and accepts
work from the network. That is, feature for feature, a cryptominer's signature. Windows Defender
[flags exactly this pattern as `Win32/Coinminer`](https://learn.microsoft.com/en-us/answers/questions/487819/why-is-my-app-being-detected-as-a-win32-coinminer)
on legitimate software, routinely.

| | Cost |
|---|---|
| Windows signing | ~$10/month (Microsoft Artifact Signing), or **free via [SignPath Foundation](https://signpath.org/)** for qualifying open-source projects |
| macOS | $99/year Developer Program; notarization mandatory or Gatekeeper blocks outright |
| Antivirus false positives | Recurring vendor submissions, not a one-time task |
| Reputation lag | Even signed, a fresh binary can trip SmartScreen until its hash accumulates history |

Two consequences. **Start signing months before you need it**, because reputation accrues over
time. And this is another argument for the closed cohort: you can walk twenty people in your
department past a SmartScreen prompt. You cannot do that for twenty thousand strangers.

**Tier 1 does not need any of this**, since lab machines are admin-installed. Another reason D11
puts it first.

---

## 5. Delivery per tier

### Tier 1 - lab machines (v1)

Admin-installed, headless, no UI, no guards, no consent flow, no signing urgency.

```bash
curl -fsSL https://<host>/install.sh | sh       # Linux (per-user, no root needed)
# registers a systemd unit, fetches the runtime, joins the mesh
```

This is the entire v1 distribution story and it is a few hundred lines modelled on Ollama's
installer.

**Prefer Linux for Tier 1.** This used to be an accident of which machines the project happened to
have; D20 makes it a recommendation. `systemd` starts at boot, restarts on failure, and does not
care whether anyone is logged in. Windows can do none of those three without either a Service - see
below, it is ruled out - or auto-logon.

**The Windows worker does not register a Windows Service.** It registers a Task Scheduler task at
logon, running in the interactive session. Fully argued in D20; the two-line version is that a
Session 0 process cannot see the user's foreground window, so D18's gaming guard cannot work from
one, and NVIDIA's own position on CUDA in Session 0 under WDDM is undocumented rather than
supported.

A Windows Tier 1 machine therefore stops contributing at logoff, which for an anchor matters more
than it sounds - D16 anchors gang scheduling on Tier 1 and D17 makes a placed pipeline immutable,
so a 17:00 logoff fails every job on that machine. The mitigation is auto-logon to a locked kiosk
account. That is a lab administrator's decision with a real security cost (the password is
recoverable by any local admin), and the installer must never configure it.

### Tier 2 - student laptops (later)

Signed `.exe` / `.dmg` / AppImage with a system tray, the D18 yield guards, a visible on/off
switch, and a live view of contribution and credits earned.

**The app installs per machine, the command line per user** (D20, amended 2026-11-07, U41).
The app's Windows installer asks for an administrator once, to open the inbound firewall rule a Public-profile network otherwise blocks (D28).
`install.ps1` needs no administrator, into the user's own folders as Ollama does, so a student on a managed laptop can still lend.
Either way the agent runs in the interactive session, which D18's guards need.

Autostart is a Task Scheduler logon task rather than the Startup folder, and the difference is
worth the extra work: the task can restart on failure, it can carry a "stop on battery" condition
that implements half of D18's battery guard for free, and `schtasks /query` and `schtasks /delete`
make it something a student can find and remove. Ollama adds itself to the Startup folder silently
and has standing complaints about it ([#8783](https://github.com/ollama/ollama/issues/8783),
[#14237](https://github.com/ollama/ollama/issues/14237)); that is a mistake available to us for
free.

**UI: Tauri desktop client (D31).** Built as a lightweight Tauri tray icon and native window (`desktop/`), communicating with the worker agent via local files in `$DSCP_HOME` without opening local web ports. It shares UI components and design tokens directly with the Next.js dashboard while staying at 7.0 MB packaged (`dscp-desktop_0.4.4_amd64.deb` on v0.12.4). Not Electron: 85 MB versus 7.0 MB for the full package, and this thing idles all day.

### What "leave it running" requires

Per D18, and worth repeating because it is the difference between adoption and uninstallation:
instant off switch, pause on battery by default, yield on thermal or foreign GPU load, and an
honest display of disk used by the model cache (D15). Students uninstall over a surprise 50 GB, and
that is a rational response.

---

## 6. What we are not doing

- **Docker as the student-facing client.** Excellent for our development loop and already used for
  the orchestrator. Not for participants: it requires installing Docker first, and on Windows that
  means WSL2 and admin.
- **A Python package as the entry point.** Requiring a student to have a working Python and a
  CUDA-matched PyTorch is the install-hell we designed D4 to avoid. Python is an implementation
  detail hidden behind the Rust supervisor, never the interface.
- **Hand-rolled NAT traversal.** Handled by the join ladder and opportunistic direct connections (D28, D36).
- **A WebGPU browser client.** Interesting as a zero-install onboarding demo, but it cannot access
  the VRAM we are pooling and cannot run in the background. Not a participant path.

---

## Sources

- [Ollama install.sh](https://github.com/ollama/ollama/blob/main/scripts/install.sh)
- [LTX-Desktop installer notes](https://github.com/Lightricks/LTX-Desktop/blob/main/docs/INSTALLER.md)
- [BOINC: Zero-Config Volunteer Computing proposal](https://github.com/BOINC/boinc/discussions/6958)
- [SmartScreen reputation for Windows app developers](https://learn.microsoft.com/en-us/windows/apps/package-and-deploy/smartscreen-reputation)
- [Win32/Coinminer false positive discussion](https://learn.microsoft.com/en-us/answers/questions/487819/why-is-my-app-being-detected-as-a-win32-coinminer)
- [SignPath Foundation](https://signpath.org/)
- [Tauri](https://tauri.app/)
