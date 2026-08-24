# Spike 3 Results — Rust Supervisor + Embedded PyTorch Runtime

**Question:** can one native binary provision an isolated Python runtime, supervise it, and run a
training step, with no user setup? That is D4, and D10's one-click install depends on it.

**Answer: yes.** And the exercise surfaced four filesystem constraints that would have caused
support tickets later.

---

## 1. Result

```
=== dscp-worker doctor ===
  DSCP_HOME        : /run/media/tonibirat/TOSHIBA_EXT/dscp
  storage writable : yes
  symlinks         : NO (filesystem limitation)
  python runtime   : Python 3.12.13
  torch            : 2.13.0+cpu
  gpu              : NVIDIA GeForce RTX 3060 Laptop GPU, 6144 MiB, 568 MiB
  verdict          : READY

=== supervising trainer ===
  trainer connected in 1.117s

=== result ===
  loss           : 6.6052513123
  grad_norm      : 2.99702
  params         : 3421696
  device         : cpu
  step wall time : 29.37 ms
  trainer exited : exit status: 0
  total elapsed  : 1.435s

PASS
```

**Supervisor binary: 512 KB** stripped, `opt-level="z"`, LTO. Rust 1.97.1, two dependencies
(`serde`, `serde_json`).

The 512 KB figure is the *supervisor*, not the installer. The embedded runtime is **2.3 GB** of
Python plus CPU torch; a CUDA build is larger. This is consistent with D4's revision of the
"25 MB installer" claim.

---

## 2. Four filesystem findings

All four came from targeting an external NTFS drive. They generalise: users install on external
drives, network shares, and FAT-formatted media.

### 2.1 Symlinks are the binding constraint, and both venv tools need them

The drive is `fuseblk` (exFAT; earlier drafts of this doc said NTFS). Execution works. Symlinks do not: `Function not implemented (errno 38)`.

| Approach | Result |
|---|---|
| `python -m venv` | **fails** — creates `lib64 -> lib` regardless |
| `python -m venv --copies` | **fails** — same, `--copies` does not cover it |
| `uv venv` | **fails** — symlinks the interpreter into `bin/python` |
| **Relocatable standalone interpreter, copied with `cp -rL`** | **works** |

This is the finding that matters: **the embedded runtime cannot be a virtual environment.** It must
be a relocatable interpreter tree copied into place with symlinks dereferenced. That is what
`python-build-standalone` provides and what `uv` itself downloads, so the artefact is available; it
is the *venv layer* that has to go.

The worker's `doctor` reports symlink support explicitly and states that the relocatable path is
used instead, so a user on such a filesystem sees an explanation rather than a failure.

### 2.2 PEP 668 blocks installs into the embedded runtime

The standalone interpreter ships `lib/python3.12/EXTERNALLY-MANAGED`, so `pip install` refuses with
a "this environment is externally managed" error.

Correct for a system Python. Wrong for a private runtime we own outright and no OS package manager
touches. The provisioner disables the marker. **This is not `--break-system-packages` on a system
interpreter**, which would be reckless; it is removing a marker that does not apply.

### 2.3 The filesystem is slow for many small files

Installing CPU torch took **several minutes** to unpack 2.3 GB across thousands of files, versus
well under a minute on the internal disk. `import torch` failed midway with
`No module named 'torch.utils'` while files were still landing.

Consequence for the installer: **verify the runtime by importing it, never by checking that a
directory exists.** A partially-written runtime looks complete on disk. The worker's `doctor` runs
`import torch` for exactly this reason.

### 2.4 Case-insensitivity collides on extraction

Copying the interpreter produced errors like `cannot create directory 'share/terminfo/q': File
exists`, because NTFS is case-insensitive and `q` and `Q` collide. Harmless here, but an installer
extracting an archive must tolerate it rather than abort.

---

## 3. Design decisions validated by building it

**Bind the IPC port before spawning the child.** The supervisor listens first, then spawns, so the
trainer can never race a socket that does not yet exist.

**The supervisor owns the child's lifetime.** `Trainer` implements `Drop`, killing and reaping the
child. If the supervisor dies for any reason, the trainer does not survive holding VRAM. This
matters more on a student laptop than on a server.

**Drain child stdout and stderr on threads.** A child that fills a pipe buffer while nobody reads
blocks forever. Cheap to get right up front, painful to diagnose later.

**One framing convention everywhere.** IPC uses the same length-prefixed frames as the peer wire
format in Spike 2b, with `MAX_FRAME` bounding every read so a hostile or corrupt length cannot
drive unbounded allocation. This is the memory-safety argument for Rust made concrete: the
supervisor validates frames before any bytes reach the interpreter.

**GPU absence is not an error.** The GPU had 568 MiB free during this run, so the trainer correctly
chose CPU. Per D4 the kernel driver cannot be auto-installed by anyone, so detect, degrade, report.

---

## 4. Cache and build layout on the external drive

```
/run/media/tonibirat/TOSHIBA_EXT/dscp/
├── cargo-home/          CARGO_HOME: registry, git deps
├── target/              cargo build output (worker/.cargo/config.toml)
├── runtime/py312/       relocatable interpreter + torch (2.3 GB)
└── pip-cache/           wheel cache
```

Cargo is entirely happy with `CARGO_HOME` and `target` on NTFS. Only the Python venv layer was a
problem, and only because of symlinks.

Rust was **already present** (1.97.1, Arch package). `rustup` is not installed and is not needed.

---

## 5. What this does not yet prove

- Windows and macOS. Service and tray installation, code signing, notarization are all untouched.
- CUDA. The runtime here is CPU torch; a CUDA build is much larger and driver-coupled.
- Runtime *download*. The interpreter was copied from a local `uv` cache, not fetched from a
  release URL with progress and checksum verification.
- Updates, crash recovery, restart-on-failure.

Those belong to the productisation phase, not the spike. The spike asked whether the D4 split is
workable, and it is.

---

## 6. Reproducing

```bash
cd worker
CARGO_HOME=/run/media/tonibirat/TOSHIBA_EXT/dscp/cargo-home cargo build --release

/run/media/tonibirat/TOSHIBA_EXT/dscp/target/release/dscp-worker doctor
/run/media/tonibirat/TOSHIBA_EXT/dscp/target/release/dscp-worker run
```

`DSCP_HOME` overrides the storage root. `run` must be executed from the repository root, since it
locates `worker/trainer.py` relative to the working directory.
