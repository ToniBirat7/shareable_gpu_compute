# Every OS, every CPU, NVIDIA only (2026-11-07)

The owner's direction, 2026-11-07: "make everywhere compatible, Mac, Windows, Linux, every OS ... Mac does not have Nvidia graphics cards, and should be limited to nvidia GPUs only for every architecture (auto detection and zero setup burden)".
This document is what that means machine by machine, what the code does today (a read of the tree at `claude/windows`, `file:line` as of that commit), what the platforms themselves allow (sources at the end), and the order the gaps close in.
The decision it records is D40 in `DECISIONS.md`.

## 1. The rule

- **Training and serving run on NVIDIA cards only**, on Linux, Windows and every CPU those cards sit beside (x86_64 and aarch64).
  No Apple GPU, AMD or Intel GPU work is planned; D3's "Apple Silicon in v2" is withdrawn.
- **Every machine installs with one command and nothing to configure**, whatever it is.
  A machine without an NVIDIA card still installs, and is told in one sentence that it cannot lend a GPU and what it can do instead: hold the pool (coordinate), run the app, chat with the pool's models, submit jobs.
- **A Mac is that machine**: it coordinates, runs the app and chats; it never trains.

## 2. The matrix

| Machine | Lends its GPU | Coordinates | App | Torch build (pinned 2.13.0) | Driver |
|---|---|---|---|---|---|
| Linux x86_64, Turing to Hopper (RTX 20-40, A100, H100) | yes | yes | yes | `whl/cu126` | 525.60+ |
| Linux x86_64, Blackwell (RTX 50, B200) | yes | yes | yes | `whl/cu129` | 570+ |
| Linux x86_64, Maxwell to Volta (GTX 9xx, 10xx, V100) | yes | yes | yes | `whl/cu126` | 525.60+ |
| Linux aarch64, Grace Hopper, GB200, DGX Spark (GB10) | yes | yes | yes | `whl/cu126` (Hopper), `whl/cu129` (Blackwell) | as above |
| Jetson (Orin, Thor) | not yet: Tegra needs its own wheels | yes | no | none today | JetPack |
| Windows x86_64 native, Turing to Hopper | yes | yes | yes | `whl/cu126` | 525.60+ |
| Windows x86_64 native, Blackwell | yes | yes | yes | `whl/cu130` (cu129 has no Windows wheel of 2.13.0) | 580.88+ |
| Windows under WSL2 | yes, as Linux x86_64 | yes | the Windows app | as Linux | the Windows driver |
| Windows on Arm | no (no NVIDIA card ships there with stable wheels) | yes | yes | none | - |
| macOS, Apple Silicon or Intel | no | yes | yes | none | - |
| Any machine without an NVIDIA card | no | yes | yes | none | - |

Checked on the index on 2026-11-07: torch 2.13.0 for cp312 is on `cu126` for Linux x86_64, Linux aarch64 and Windows; on `cu129` for Linux only; on `cu130` for all three.
PyTorch 2.15 drops Maxwell, Pascal and Volta and ships only CUDA 13 builds; a pool pinned to 2.13 or 2.14 keeps a student's GTX 1060, and the move past 2.14 is a decision about those cards, taken for the whole pool at once (every machine runs one version).

## 3. Where the code stands (the audit)

Only Linux x86_64 works end to end.
Every other target is stopped first by the release and then by provisioning:

| Step | Linux arm64 | Windows | macOS |
|---|---|---|---|
| A binary is published | no (`release.sh:33` builds one triple; `release.rs:60` names no other) | built in CI, not released | no |
| The installer | refuses (`install.sh:64`) | none (no PowerShell installer) | refuses Darwin (`install.sh:57`); `sha256sum` missing (`install.sh:338`) |
| GPU found | as Linux; Jetson may report no memory | `nvidia-smi` from PATH only; no `driver-missing` (no `/sys`) | `gpu-unsupported` names "Apple" on Intel too, and says "yet" |
| Python for the runtime | x86_64 Linux build, unpacked, could not run | Linux build, and `bin/python3` | Linux build |
| Service at login | systemd | systemd only (`service.rs:151`) | systemd only |
| Guards (battery, full screen) | as Linux | none (`guard.rs:675`) | none |
| Liveness of a process | as Linux | always "running" (`release.rs:245`) | always "running" |
| The desktop app | no sidecar | no sidecar; no `CREATE_NO_WINDOW` (U41) | no sidecar; nothing says it cannot lend |

Fixed on `claude/windows` and `claude/multiplatform` the same day: start at login on macOS and Windows, process liveness on Windows and macOS, shebang paths, the per-platform Python with a start check, `python_in`, the Windows home, cu130 for Blackwell on Windows, pip's temporary folder on Windows, and CI that builds a real runtime on a Windows runner and runs the worker on a Mac.

## 4. What the platforms impose (research)

- **Windows firewall**: a program that is not elevated and listens creates an inbound *block* rule whichever button the person presses, and adding an allow rule needs an administrator.
  A Windows laptop must therefore never need to accept a connection: it dials the coordinator, and a stage boundary it holds goes through the relay unless the installer, which runs elevated, opened the ports (the NSIS hook in `desktop/src-tauri/windows/hooks.nsh` does).
- **Windows paths**: torch's deepest files and a long user name can pass 260 characters, and lifting the limit is an administrator's registry key; the home stays short (`%USERPROFILE%\.dscp`).
- **Windows TDR**: a display GPU's driver kills a kernel that runs past 2 s; long kernels on a laptop card must be split, and the remedy for a person is an administrator's `TdrDelay`.
- **Windows downloads**: PowerShell's `irm | iex` writes no Mark of the Web, so SmartScreen does not stop the installer it runs; the `.exe` it installs is still checked against the release key, as on Linux.
- **macOS**: `curl | sh` sets no quarantine, so the CLI installs without notarization; the app as a `.dmg` needs Developer ID signing and notarization, an Apple account the project does not have yet.
  Login items are a LaunchAgent (`~/Library/LaunchAgents`, `launchctl bootstrap gui/<uid>`).
  A home on an external drive (the owner's Mac, 2026-11-07): launchd itself cannot open a `StandardOutPath` there, even once the program has Full Disk Access, so the plist carries `DSCP_LOG_TO` and the program opens its own log; and without Full Disk Access a program launchd starts cannot write the drive at all, which `service install` finds out with a probe job before it writes any agent (`mac-background-denied`).
- **Hybrid laptops**: asking a sleeping NVIDIA card anything wakes it for seconds; a laptop's card is asked rarely, and on Linux its PCI power state is read first.
- **Jetson**: no `nvidia-smi` before JetPack 6, NVML not on Orin, and wheels from NVIDIA's Jetson index rather than PyTorch's; it is told it cannot lend yet, by `/etc/nv_tegra_release`.
- **Static binaries**: the Linux worker is static glibc and calls `nvidia-smi` rather than loading NVML, which a static binary cannot do; keep it that way.

## 5. The order the gaps close in

Each is done when it runs on the platform itself: a CI runner for Windows and macOS, a real card for the GPU half.

1. **The runtime on every platform** (done today, CI proving it): the Python table, `python_in`, the start check, the Windows home and temp, cu130 on Windows.
2. **Releases for every platform** (done 2026-11-07: `.github/workflows/release-build.yml`, and `DSCP_RELEASE_RUN` in `release.sh`; its first run built all five): `release.sh` builds and signs `x86_64-unknown-linux-gnu`, `aarch64-unknown-linux-gnu`, `x86_64-pc-windows-msvc`, `aarch64-pc-windows-msvc`, `aarch64-apple-darwin` and `x86_64-apple-darwin` (in CI on each OS's runner, signed locally with the release key); `release::asset` maps OS and CPU to its file.
3. **One-line install everywhere**: `install.sh` accepts Darwin and aarch64 and uses `shasum -a 256` where `sha256sum` is missing; a new `install.ps1` (`irm https://github.com/ToniBirat7/dscp/releases/latest/download/install.ps1 | iex`) does the same on Windows: per-user, no administrator, the signature checked, `dscp` on the user's PATH.
4. **Detection that says what a machine is**: `nvidia-smi` looked for where each OS keeps it (System32, the NVSMI folder, `/usr/lib/wsl/lib`); a new `no-nvidia-here` problem, `cannot-run`, for a Mac, Windows on Arm and any machine without an NVIDIA card, whose sentence says what the machine can still do; `driver-missing` on Windows from the video controller; Jetson named.
5. **Start at login without an administrator** (done, `worker/src/login.rs`): on macOS three LaunchAgents keep the coordinator and its nightly copy and hourly snapshot (`launchctl bootstrap gui/<uid>`), and a worker install is refused with `no-nvidia-here`; on Windows a value under the user's own `HKCU\...\CurrentVersion\Run` starts `dscp agent --detach`, which starts the agent again with no console window.
   A Run value rather than a logon task: `schtasks /SC ONLOGON` can need an administrator, the Run key never does.
   Systemd as today on Linux; never at boot on node-a (owner rule).
   A coordinator on Windows is kept by `coordinator keep` (started again 10 s after it stops, an hourly snapshot, a daily copy), from a second Run value; other machines reach it once Windows Firewall is told yes, which needs an administrator once.
6. **The desktop app on Windows and macOS**: a sidecar per OS built in CI (not yet); `CREATE_NO_WINDOW` on every spawn and the share controls hidden behind `no-nvidia-here`, with a `no-gpu` row in the states table the window and the tray read (done 2026-11-07).
7. **Guards off Linux** (done for Windows 2026-11-07; a Mac never trains, so it needs none): battery from `GetSystemPowerStatus`, full screen from `SHQueryUserNotificationState`, and a job object that ends every process the agent started when the agent ends (`worker/src/lifetime.rs`).
   A release the agent aligns to now starts beside it on Windows, where there is no exec, instead of asking the person to start the agent again.
8. **A real Windows laptop with an NVIDIA card**, the step no runner can take: a LoRA job and a chat across it and node-a.

## 6. Sources

- PyTorch release matrix and CUDA support: https://github.com/pytorch/pytorch/blob/main/RELEASE.md, https://dev-discuss.pytorch.org/t/notice-cuda-12-6-wheels-will-no-longer-be-published-from-pytorch-2-15-drops-maxwell-pascal-volta/3432, the index pages under https://download.pytorch.org/whl/ (read 2026-11-07).
- CUDA driver minimums: https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html, https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html
- python-build-standalone: https://gregoryszorc.com/docs/python-build-standalone/main/running.html, its quirks page, and the `SHA256SUMS` of release 20261003.
- nvidia-smi on Windows and WSL: https://docs.nvidia.com/cuda/wsl-user-guide/index.html, https://forums.developer.nvidia.com/t/nvidia-smi-not-found-in-windows-dch-drivers-417-35/68988
- Windows firewall for programs that are not elevated: https://comcomponent.com/en/blog/windows-firewall-business-apps/
- Mark of the Web: https://textslashplain.com/2016/04/04/downloads-and-the-mark-of-the-web/
- Long paths: https://pip.pypa.io/warnings/enable-long-paths
- TDR: https://training.acceleware.com/blog/timeout-detection-windows-display-driver-model-when-running-cuda-kernels-symptoms-solutions-and
- Hybrid laptops: https://docs.nvidia.com/datacenter/tesla/driver-installation-guide/optimus-laptops-and-multi-gpu-desktop-systems.html
- Jetson: https://forums.developer.nvidia.com/t/nvidia-smi-will-work-on-nvidia-jetson-agx-orin/301947
- Installers: https://docs.astral.sh/uv/getting-started/installation/, https://raw.githubusercontent.com/ollama/ollama/main/scripts/install.sh
- Rust targets and runners: https://doc.rust-lang.org/nightly/rustc/platform-support.html, https://docs.github.com/en/actions/reference/runners/github-hosted-runners
