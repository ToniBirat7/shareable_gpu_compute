//! Provisioning: the Python runtime a trainer runs in, built, checked against
//! the pool's pins and repaired (split out of `main.rs`, W25).

use crate::*;

/// Where a freshly built runtime is moved to. `python_path()` finds a runtime by
/// scanning, not by this name, so one built earlier under a different name keeps
/// working; this is only where a new one lands.
pub(crate) const RUNTIME_NAME: &str = "py312";

/// How many times a pip install is retried before provisioning gives up.
///
/// The number that motivates this: LTX-Desktop's release counts show roughly a
/// quarter of users who begin a runtime download never fetch its second part,
/// and llama.cpp loses about a third at its separately-linked cudart zip. Our
/// own node-b download stalled twice and stopped at 6.3 GB of 8.06. A multi-
/// gigabyte fetch over campus Wi-Fi does not usually fail, it usually stalls,
/// and the person watching it has no way to tell those apart.
pub(crate) const PIP_ATTEMPTS: u32 = 4;

/// Is this interpreter the runtime the pool agreed on, and can it actually run?
///
/// "import torch" succeeding is not enough. A CPU wheel on a CUDA machine
/// imports cleanly and then trains an order of magnitude slower without saying
/// so, so a runtime that cannot see the GPU counts as unprovisioned.
///
/// bitsandbytes is in the probe, not an afterthought. Every quantised precision
/// needs it, `nf4` is the default a job is submitted with, and without it a run
/// gets all the way through planning, assignment and a cold model load before
/// failing. A runtime that cannot execute the default precision is not
/// provisioned.
///
/// The version is part of "provisioned". Importing successfully only says a
/// torch is here, not that it is the one the pool agreed on.
pub(crate) fn runtime_ready(py: &Path, want_gpu: bool) -> bool {
    let want_torch = format!(
        "import torch,transformers;assert torch.__version__.split('+')[0]=='{TORCH_VERSION}',torch.__version__;\
         assert transformers.__version__=='{TRANSFORMERS_VERSION}',transformers.__version__"
    );
    let probe = if want_gpu {
        format!("{want_torch};import transformers,bitsandbytes;assert torch.cuda.is_available()")
    } else {
        // bitsandbytes has no CPU path worth having, and a CPU-only machine is
        // not going to be asked for a quantised stage.
        format!("{want_torch};import transformers")
    };
    Command::new(py).args(["-c", probe.as_str()]).status().map(|s| s.success()).unwrap_or(false)
}

/// What a runtime has that the pins say it should not (S13), or None.
///
/// The agent rebuilt a runtime only when there was none, so a release that
/// moved `TORCH_VERSION` left every machine that already had one on the old
/// torch, and D14's arithmetic is only comparable when the operator
/// implementations match. From the installed metadata, which imports nothing:
/// this runs at every start, and importing torch takes seconds.
pub(crate) fn runtime_stale(py: &Path) -> Option<String> {
    let out = Command::new(py)
        .args([
            "-c",
            "import importlib.metadata as m\nfor p in ('torch','transformers'):\n    \
             try: print(p, m.version(p))\n    except Exception: print(p, '')",
        ])
        .stderr(std::process::Stdio::null())
        .output()
        .ok()?;
    stale_against_pins(&String::from_utf8_lossy(&out.stdout))
}

pub(crate) fn stale_against_pins(installed: &str) -> Option<String> {
    let wanted = [("torch", TORCH_VERSION), ("transformers", TRANSFORMERS_VERSION)];
    let off: Vec<String> = wanted
        .iter()
        .filter_map(|(name, pin)| {
            let have = installed
                .lines()
                .find_map(|l| l.strip_prefix(name).and_then(|r| r.strip_prefix(' ')))
                .map(|v| v.trim().split('+').next().unwrap_or("").to_string())
                .unwrap_or_default();
            (have != *pin)
                .then(|| format!("{name} {} (this release pins {pin})", if have.is_empty() { "none" } else { &have }))
        })
        .collect();
    (!off.is_empty()).then(|| off.join(", "))
}

/// Whether this runtime can seal a link to another stage.
///
/// Not part of `runtime_ready`: a runtime built before 2026-10-05 has no
/// cipher and trains exactly as well, and calling it unprovisioned would put
/// a multi-gigabyte rebuild between a machine and one small wheel.
pub(crate) fn can_seal(py: &Path) -> bool {
    Command::new(py)
        .args(["-c", "import cryptography.hazmat.primitives.ciphers.aead"])
        .stderr(std::process::Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

/// Install `spec` into a runtime that has torch, from the lock (S14).
///
/// The lock without torch, so the package and every one beside it are the
/// versions that were locked together, and torch is left alone. Unlocked only
/// under a `DSCP_TORCH_INDEX` override, which has no lock.
pub(crate) fn add_locked(py: &Path, spec: &str, tmp: &Path) -> Result<(), String> {
    match locks::runtime(&torch_index().0) {
        Some(l) => locks::install(py, &l.without_torch(), "repair.lock.txt", locks::PYPI, tmp),
        None => pip_install(py, &[spec], tmp),
    }
}

/// Bring a runtime built before its lock to the lock, torch left alone (S14).
///
/// The lock reached only runtimes built after it: node-a's of August held
/// `huggingface-hub` 1.28.0 while the lock and node-c held 1.33.0, and S14 is
/// that two machines of one pool hold the same packages. From the installed
/// metadata, which imports nothing; only what differs is downloaded.
pub(crate) fn align_runtime(py: &Path) {
    let Some(lock) = locks::runtime(&torch_index().0).map(|l| l.without_torch()) else {
        return;
    };
    let listed = Command::new(py)
        .args([
            "-c",
            "import importlib.metadata as m\nfor d in m.distributions(): print(d.metadata['Name'], d.version)",
        ])
        .stderr(Stdio::null())
        .output();
    let Ok(listed) = listed else { return };
    let off = locks::drift(&String::from_utf8_lossy(&listed.stdout), &lock);
    if off.is_empty() {
        return;
    }
    println!("  runtime          : {} package(s) off the lock ({}); bringing them to it", off.len(), off.join("; "));
    let tmp = home().join("tmp");
    let done = std::fs::create_dir_all(&tmp)
        .map_err(|e| e.to_string())
        .and_then(|()| locks::install(py, &lock, "align.lock.txt", locks::PYPI, &tmp));
    match done {
        Ok(()) => println!("  runtime          : on the lock"),
        Err(e) => eprintln!("  runtime          : left as it was ({e})"),
    }
}

/// Add the cipher to a runtime that is otherwise whole, in place.
pub(crate) fn add_cipher(py: &Path) -> Result<(), String> {
    let tmp = home().join("tmp");
    std::fs::create_dir_all(&tmp).map_err(|e| format!("cannot create {}: {e}", tmp.display()))?;
    add_locked(py, &format!("cryptography=={CRYPTOGRAPHY_VERSION}"), &tmp)
        .map_err(|e| format!("installing cryptography failed: {e}"))?;
    if can_seal(py) {
        Ok(())
    } else {
        Err("cryptography installed and cannot be imported".into())
    }
}

/// Add `datasets` to a runtime that has none, in place, saying so.
pub(crate) fn add_datasets(py: &Path) {
    let has = |py: &Path| {
        Command::new(py)
            .args(["-c", "import datasets"])
            .stderr(std::process::Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
    };
    if has(py) {
        return;
    }
    let tmp = home().join("tmp");
    let spec = format!("datasets=={DATASETS_VERSION}");
    let added = std::fs::create_dir_all(&tmp).map_err(|e| e.to_string()).and_then(|()| add_locked(py, &spec, &tmp));
    match added {
        Ok(()) if has(py) => println!("  added what an `hf:` dataset is streamed with"),
        Ok(()) => eprintln!("  datasets installed and cannot be imported: an `hf:` dataset will not stream here"),
        Err(e) => eprintln!("  could not add datasets ({e}): an `hf:` dataset will not stream here"),
    }
}

/// An agent whose runtime has no cipher gets one, once, without being asked.
///
/// On a thread, because it is a download and the pool should not wait for it
/// to hear from this machine. Until it lands, and for good if it cannot, the
/// machine works with its links in the clear and says so: a stage with no
/// cipher is still a stage, and both ends of a link report which it is.
///
/// Then the package an `hf:` dataset is streamed with, which a runtime built
/// before 2026-10-08 lacks: on the same thread, so two pips never write one
/// runtime at once. Without it such a job fails on this machine and says why.
/// And a runtime built before the locks is brought to them (`align_runtime`).
pub(crate) fn watch_seal() {
    thread::spawn(|| {
        let py = python_path();
        if !py.exists() {
            status::clear("links-unsealed");
            return;
        }
        add_datasets(&py);
        align_runtime(&py);
        if can_seal(&py) {
            status::clear("links-unsealed");
            return;
        }
        match add_cipher(&py) {
            Ok(()) => {
                println!("  added the cipher this machine's links are sealed with");
                status::clear("links-unsealed");
            }
            Err(e) => {
                eprintln!("  links stay in the clear: {e}");
                status::raise(problems::say("links-unsealed", &[]));
            }
        }
    });
}

/// The system interpreter to build the runtime from.
///
/// Not just "python3". A machine's default can be newer than the torch wheels:
/// this was found on an Arch box whose python3 is 3.14 while the pool runs 3.12.
/// Preference order is closest-to-the-pool first, then descending. CPython
/// versions do not have to match across nodes; the torch version does, because
/// that is what fixes the CUDA kernels, and `runtime_ready` checks it.
/// The CPython every runtime is built on (N8): python-build-standalone's
/// relocatable build, pinned by digest. A machine then needs no Python of its
/// own, and every machine of a pool runs the same interpreter rather than
/// whichever its distribution happened to ship.
pub(crate) const CPYTHON_RELEASE: &str = "20261003";
pub(crate) const CPYTHON_VERSION: &str = "3.12.15";
/// Each platform this binary is built for, by Rust's name for its OS and CPU,
/// with python-build-standalone's name for it and the digest its release's
/// `SHA256SUMS` gives. A Mac and a Windows on Arm machine train nothing (no
/// NVIDIA card), and still need a Python to coordinate a pool.
pub(crate) const CPYTHONS: [(&str, &str, &str, &str); 6] = [
    ("linux", "x86_64", "x86_64-unknown-linux-gnu", "f937814031eab4698ca6d07ec606ede1825768f3f3e99af76d9db3900bee03c5"),
    (
        "linux",
        "aarch64",
        "aarch64-unknown-linux-gnu",
        "95c01982c9fcb9d95b0acfdb5eb8a6e0099dd11edf062314a474228d93f2b765",
    ),
    ("windows", "x86_64", "x86_64-pc-windows-msvc", "4b6f0beebbb695a0f3ea237b8c3eaa5bd424f47a7bc25b2fbe3a43390c770f08"),
    (
        "windows",
        "aarch64",
        "aarch64-pc-windows-msvc",
        "2de96a340fecdabe215094345ed3aea1b473e858bd098360f2253299e18f24d2",
    ),
    ("macos", "x86_64", "x86_64-apple-darwin", "a8fd7a91852f19b6d959793ef41fad048631ccb2a334a9ecdf573255298f7978"),
    ("macos", "aarch64", "aarch64-apple-darwin", "316a463172740e71d8dca1f2730784e325f3f720941137b5d674d5801a632213"),
];

/// The pinned CPython for `os` and `arch`: its file name, where it is
/// published, and its digest. None on a platform it is not built for.
pub(crate) fn cpython_for(os: &str, arch: &str) -> Option<(String, String, &'static str)> {
    let (_, _, triple, sha) = CPYTHONS.iter().find(|(o, a, _, _)| *o == os && *a == arch)?;
    let file = format!("cpython-{CPYTHON_VERSION}+{CPYTHON_RELEASE}-{triple}-install_only.tar.gz");
    let url = format!(
        "https://github.com/astral-sh/python-build-standalone/releases/download/{CPYTHON_RELEASE}/{}",
        file.replace('+', "%2B")
    );
    Some((file, url, sha))
}

/// Unpack the pinned CPython at `staged`, an empty folder to be: fetched once
/// into `pip-cache` (a cache: clearing it costs one download), checked against
/// its digest, and made a private interpreter pip may install into.
pub(crate) fn standalone_python(staged: &Path, pool: Option<&str>) -> Result<(), String> {
    let (os, arch) = (std::env::consts::OS, std::env::consts::ARCH);
    let pinned = cpython_for(os, arch).ok_or_else(|| format!("no standalone Python is pinned for {os} on {arch}"))?;
    let cache = home().join("pip-cache");
    std::fs::create_dir_all(&cache).map_err(|e| format!("cannot create {}: {e}", cache.display()))?;
    let tarball = cache.join(&pinned.0);
    if release::digest_file(&tarball).ok().as_deref() != Some(pinned.2) {
        fetch_python(&cache, &tarball, pool, &pinned)?;
    }
    std::fs::create_dir_all(staged).map_err(|e| format!("cannot create {}: {e}", staged.display()))?;
    // The archive holds one folder, `python/`, which becomes the stage itself.
    let out = Command::new("tar")
        .arg("-xzf")
        .arg(&tarball)
        .arg("-C")
        .arg(staged)
        .arg("--strip-components=1")
        .output()
        .map_err(|e| format!("cannot run tar to unpack Python: {e}"))?;
    if !out.status.success() {
        return Err(format!("unpacking Python failed: {}", String::from_utf8_lossy(&out.stderr).trim()));
    }
    // It ships EXTERNALLY-MANAGED (PEP 668): correct for a system Python,
    // wrong for a private one no package manager touches.
    for found in walk_files(staged) {
        if found.file_name().map(|n| n == "EXTERNALLY-MANAGED").unwrap_or(false) {
            let _ = std::fs::remove_file(&found);
        }
    }
    // Unpacked is not running: a build for another CPU unpacks as well as the
    // right one. Asked here, the venv fallback still has its turn.
    let py = python_in(staged);
    match Command::new(&py).arg("--version").output() {
        Ok(out) if out.status.success() => Ok(()),
        Ok(out) => Err(format!("{} does not start: {}", py.display(), String::from_utf8_lossy(&out.stderr).trim())),
        Err(e) => Err(format!("{} does not start: {e}", py.display())),
    }
}

/// The pinned CPython into `tarball`: from the pool's coordinator first, which
/// holds the one it built on, so thirty laptops in a room fetch it from the
/// room; else from where it is published. Trusted for its digest only, so
/// where it came from does not matter.
pub(crate) fn fetch_python(
    cache: &Path,
    tarball: &Path,
    pool: Option<&str>,
    (file, url, sha): &(String, String, &'static str),
) -> Result<(), String> {
    let (want, published) = (*sha, url.as_str());
    let part = cache.join(format!(".{file}.{}.part", std::process::id()));
    let from_pool = pool.map(|p| format!("{p}/api/v1/runtime/{}", file.replace('+', "%2B")));
    let mut why = Vec::new();
    for (url, said) in from_pool.iter().map(|u| (u.as_str(), "the pool")).chain([(published, "GitHub")]) {
        // GitHub's downloads answer 504 now and then, and one answer was the
        // whole of it: the macOS runner then built on its own Python 3.9,
        // which nothing locked installs on (CI, 2026-11-08). The pool's copy
        // is asked once: it has the file or it does not.
        let tries = if said == "GitHub" { PYTHON_TRIES } else { 1 };
        for attempt in 1..=tries {
            println!("  fetching Python {CPYTHON_VERSION} from {said} (about 70 MB, once per machine)");
            let client =
                if said == "the pool" { client::to_pool().and_then(release::for_downloads) } else { release::http() };
            let fetched =
                client.and_then(|c| release::download_to(&c, url, &part)).and_then(|_| release::digest_file(&part));
            let _ = match fetched {
                Ok(got) if got == want => {
                    return std::fs::rename(&part, tarball)
                        .map_err(|e| format!("cannot keep {}: {e}", tarball.display()));
                }
                Ok(got) => {
                    why.push(format!("{said}'s copy hashes to {got}, not {want}"));
                    std::fs::remove_file(&part)
                }
                Err(e) => {
                    let _ = std::fs::remove_file(&part);
                    if attempt < tries && !shutting_down() {
                        println!("  {e}; asking again in {} s", PYTHON_AGAIN.as_secs());
                        thread::sleep(PYTHON_AGAIN);
                        continue;
                    }
                    why.push(format!("{said}: {e}"));
                    Ok(())
                }
            };
            break;
        }
    }
    Err(why.join("; "))
}

/// Tries at the published Python, and the pause between them.
pub(crate) const PYTHON_TRIES: u32 = 3;
pub(crate) const PYTHON_AGAIN: Duration = Duration::from_secs(10);

/// Whether `python --version` said a Python the locked packages install on.
pub(crate) fn supported_python(said: &str) -> bool {
    let version = said.trim().strip_prefix("Python ").unwrap_or_default();
    let mut parts = version.split('.').map(|p| p.parse::<u32>().ok());
    matches!((parts.next(), parts.next()), (Some(Some(3)), Some(Some(minor))) if (10..=14).contains(&minor))
}

/// A Python at `staged` to build on: the pinned standalone one, or a venv
/// over this machine's own when that cannot be had (no network to GitHub, a
/// platform it is not built for). Says which.
pub(crate) fn python_at(staged: &Path, pool: Option<&str>) -> Result<String, String> {
    let standalone = match standalone_python(staged, pool) {
        Ok(()) => return Ok(format!("Python {CPYTHON_VERSION}, standalone")),
        Err(e) => {
            let _ = std::fs::remove_dir_all(staged);
            e
        }
    };
    let Some(base) = base_interpreter() else {
        return Err(format!(
            "no Python to build on: the standalone one could not be had ({standalone}) and this \
             machine has none of its own (3.10 to 3.14)"
        ));
    };
    println!("  the standalone Python could not be had ({standalone}); building on this machine's");
    let made = Command::new(&base)
        .arg("-m")
        .arg("venv")
        .arg(staged)
        .status()
        .map_err(|e| format!("cannot run `{} -m venv`: {e}", base.display()))?;
    if !made.success() {
        return Err(format!(
            "venv creation failed at {}.\n\
             A venv needs symlinks, which NTFS and exFAT do not have: put DSCP_HOME on a \
             native filesystem. On Debian and Ubuntu it also needs `python3-venv`.",
            staged.display()
        ));
    }
    let version = Command::new(&base)
        .arg("--version")
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default();
    Ok(format!("a venv over {} ({version})", base.display()))
}

/// This machine's own Python, 3.10 to 3.14. Not any `python3`: a Mac's is
/// 3.9, which no locked package installs on, and building on it failed as
/// "the package index has no build of it for this machine" (CI, 2026-11-08).
pub(crate) fn base_interpreter() -> Option<PathBuf> {
    for cand in ["python3.12", "python3.13", "python3.11", "python3.10", "python3.14", "python3"] {
        let said = Command::new(cand).arg("--version").output().ok().filter(|o| o.status.success()).map(|o| {
            // Python 3.3 and later write it to stdout; older ones to stderr.
            let mut text = String::from_utf8_lossy(&o.stdout).into_owned();
            text.push_str(&String::from_utf8_lossy(&o.stderr));
            text
        });
        if said.is_some_and(|s| supported_python(&s)) {
            return Some(PathBuf::from(cand));
        }
    }
    None
}

/// Have `cmd` stopped when this process ends. An agent stopped while it built
/// a runtime ahead (`vote.rs`) left pip downloading into a stage nobody would
/// use, for as long as the download took: the agent was gone, so nothing sent
/// it the signal a unit's stop or a Ctrl-C would have. The trainer, the eval,
/// the verifier and the model fetch too (W10): a supervisor killed outright
/// (the OOM killer, `pool.sh`) left its trainer holding the card.
///
/// The kernel sends it when the *thread* that started `cmd` ends, so a child
/// that must outlive a short thread is not started from one: these four are
/// all started from the agent's own loop.
pub(crate) fn dies_with_us(cmd: &mut Command) {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::process::CommandExt;
        let parent = std::process::id() as libc::pid_t;
        // SAFETY: between fork and exec, only `prctl` and `getppid`, both
        // async-signal-safe, and nothing of the parent's memory is touched.
        unsafe {
            cmd.pre_exec(move || {
                libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM);
                // Gone before the line above took effect: nothing will send it.
                if libc::getppid() != parent {
                    return Err(std::io::Error::other("the agent stopped"));
                }
                Ok(())
            });
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = cmd;
}

/// Run one pip install, retrying a transfer that stalls or breaks.
///
/// Resumability is real but its granularity is a wheel: `PIP_CACHE_DIR` lives
/// outside the staging directory on purpose, so a wheel that finished on the
/// first attempt is not fetched again on the second, and a retry only re-pulls
/// whatever was in flight when the network went. For the 2.5 GB torch wheel
/// that still means starting that one file over, which is the best pip offers -
/// it has no range-resume of its own.
pub(crate) fn pip_install(py: &Path, args: &[&str], tmp: &Path) -> Result<(), String> {
    pip_install_with(py, args, tmp, shutting_down)
}

/// Whether this interpreter has pip.
pub(crate) fn has_pip(py: &Path) -> bool {
    Command::new(py)
        .args(["-m", "pip", "--version"])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

/// Give a runtime with no pip the one its interpreter carries (W29).
///
/// node-c's runtime had none on 2026-11-05, and every start spent four
/// attempts and 30 s of backoff on "No module named pip" as though the network
/// were down. `ensurepip` installs from a wheel inside the standard library, so
/// it needs no network and cannot be helped by waiting.
pub(crate) fn ensure_pip(py: &Path, tmp: &Path) -> Result<(), String> {
    if has_pip(py) {
        return Ok(());
    }
    println!("  this runtime has no pip; adding the one its Python carries");
    let out = Command::new(py)
        .args(["-m", "ensurepip", "--upgrade"])
        .env("TMPDIR", tmp)
        .env("PIP_CACHE_DIR", tmp)
        .stdout(Stdio::null())
        .output()
        .map_err(|e| format!("cannot run ensurepip: {e}"))?;
    if out.status.success() && has_pip(py) {
        return Ok(());
    }
    let said = String::from_utf8_lossy(&out.stderr);
    let last = said.lines().rev().find(|l| !l.trim().is_empty()).unwrap_or("it said nothing");
    Err(format!("this runtime has no pip, and `python -m ensurepip` could not add it: {}", last.trim()))
}

pub(crate) fn pip_install_with<F: Fn() -> bool>(
    py: &Path,
    args: &[&str],
    tmp: &Path,
    is_shutting_down: F,
) -> Result<(), String> {
    let mut base: Vec<&str> = vec![
        "-m",
        "pip",
        "install",
        "--no-warn-script-location",
        "--no-input",
        // pip's own retry covers a refused connection. It does not cover a
        // transfer that opens, delivers 6 GB and then goes quiet, which is what
        // actually happens on this network - that is what the timeout is for.
        "--retries",
        "5",
        "--timeout",
        "60",
    ];
    base.extend_from_slice(args);

    let mut last = String::new();
    let mut repaired = false;
    for attempt in 1..=PIP_ATTEMPTS {
        if is_shutting_down() {
            return Err("interrupted by shutdown".into());
        }
        let mut cmd = Command::new(py);
        // TMPDIR is what Python reads first on Unix; Windows reads TEMP and TMP.
        cmd.args(&base)
            .env("PIP_CACHE_DIR", home().join("pip-cache"))
            .env("TMPDIR", tmp)
            .env("TEMP", tmp)
            .env("TMP", tmp);
        cmd.stderr(Stdio::piped());
        dies_with_us(&mut cmd);
        let mut child = cmd.spawn().map_err(|e| format!("pip failed to start: {e}"))?;
        // S12: what pip said is the only account of why a build failed, so it
        // is kept where a person reads, and its last lines name the cause.
        let said = child.stderr.take().map(|err| thread::spawn(move || drain_pip(err, &pip_log())));
        // Polled rather than waited on: a PyTorch download is minutes, and a
        // stop asked for meanwhile has to be one, not a SIGKILL at systemd's 90 s.
        let status = loop {
            if let Some(status) = child.try_wait().map_err(|e| format!("pip: {e}"))? {
                break status;
            }
            if is_shutting_down() {
                let _ = child.kill();
                let _ = child.wait();
                return Err("interrupted by shutdown".into());
            }
            thread::sleep(Duration::from_millis(200));
        };
        let tail = said.and_then(|t| t.join().ok()).unwrap_or_default();
        if status.success() {
            return Ok(());
        }
        // Asked only once pip says it is missing, so a runtime that has it
        // spends nothing on the question. Repaired, it goes again at once.
        if !repaired && tail.iter().any(|l| l.contains("No module named pip")) {
            repaired = true;
            ensure_pip(py, tmp)?;
            continue;
        }
        let (cause, again) = pip_cause(&tail);
        last = format!("pip exited {}: {cause}", status.code().unwrap_or(-1));
        if !again {
            return Err(format!("{last}; all of pip's output is in {}", pip_log().display()));
        }
        if attempt < PIP_ATTEMPTS {
            // Linear, not exponential. The thing being waited out is a campus
            // access point or a saturated uplink, not a rate limit, and making
            // a student wait 8 minutes before the last attempt helps nobody.
            let wait = Duration::from_secs(5 * attempt as u64);
            warn!(
                "  attempt {attempt} of {PIP_ATTEMPTS} failed ({last}); \
                 retrying in {}s. Wheels already downloaded are cached and will \
                 not be fetched again.",
                wait.as_secs()
            );
            for _ in 0..wait.as_secs() {
                if is_shutting_down() {
                    return Err("interrupted by shutdown".into());
                }
                thread::sleep(Duration::from_secs(1));
            }
        }
    }
    Err(format!("{last}, {PIP_ATTEMPTS} times; all of pip's output is in {}", pip_log().display()))
}

pub(crate) fn pip_log() -> PathBuf {
    home().join("logs/pip.log")
}

/// Copy pip's stderr to the terminal and to `log`, and return its last lines.
pub(crate) fn drain_pip(err: impl Read, log: &Path) -> Vec<String> {
    let _ = log.parent().map(std::fs::create_dir_all);
    let mut file = std::fs::OpenOptions::new().create(true).append(true).open(log).ok();
    let mut tail = std::collections::VecDeque::with_capacity(PIP_TAIL);
    for line in BufReader::new(err).lines().map_while(Result::ok) {
        eprintln!("{line}");
        if let Some(f) = file.as_mut() {
            let _ = writeln!(f, "{line}");
        }
        if tail.len() == PIP_TAIL {
            tail.pop_front();
        }
        tail.push_back(line);
    }
    tail.into()
}

pub(crate) const PIP_TAIL: usize = 40;

/// What pip's last lines say went wrong, in words, and whether another
/// attempt could go differently (S12). A full disk or a platform with no
/// wheel fails the same way every time, and an attempt is minutes.
pub(crate) fn pip_cause(tail: &[String]) -> (String, bool) {
    let all = tail.join("\n");
    let has = |needles: &[&str]| needles.iter().any(|n| all.contains(n));
    if has(&["No space left on device", "Errno 28"]) {
        return ("the disk filled up".into(), false);
    }
    // Not the network, so not worth waiting on (W29).
    if has(&["No module named pip"]) {
        return ("this runtime has no pip".into(), false);
    }
    // Before "no build": offline, pip retries, then says it found no version.
    if has(&[
        "ProxyError",
        "NewConnectionError",
        "Temporary failure in name resolution",
        "Read timed out",
        "ConnectionResetError",
        "Connection broken",
        "Max retries exceeded",
        "SSLError",
    ]) {
        return ("the package index could not be reached, or a download broke off".into(), true);
    }
    if has(&["No matching distribution found", "is not a supported wheel", "Could not find a version"]) {
        return ("the package index has no build of it for this machine".into(), false);
    }
    if has(&["Permission denied", "Errno 13"]) {
        return ("it was refused permission to write its files".into(), false);
    }
    let last = tail
        .iter()
        .rev()
        .find(|l| l.starts_with("ERROR:"))
        .or_else(|| tail.iter().rev().find(|l| !l.trim().is_empty()));
    let said: String = last.map(|l| l.trim().chars().take(200).collect()).unwrap_or_else(|| "it said nothing".into());
    (said, true)
}

/// How long an agent whose runtime build failed waits before trying again,
/// by failures so far (S12). In the agent, so `Restart=always` never sees a
/// failure to restart from: it rebuilt the runtime every 30 s, forever.
pub(crate) fn build_backoff(failures: u32) -> Duration {
    Duration::from_secs((600u64 << failures.saturating_sub(1).min(6)).min(6 * 3600))
}

/// Build a complete runtime at `staged`. Nothing outside `staged` and the pip
/// cache is touched, so a failure here costs a directory and no more.
pub(crate) fn build_runtime(staged: &Path, index: &str, want_gpu: bool, pool: Option<&str>) -> Result<(), String> {
    status::building(status::BUILD_PHASES[0]);
    let from = python_at(staged, pool)?;
    println!("  building a runtime on {from}");

    let py = python_in(staged);

    // pip unpacks each wheel before installing it, and the CUDA wheel set is
    // several gigabytes. The default /tmp is tmpfs on most Linux desktops, so
    // leaving TMPDIR alone spends that in RAM and can trip an OOM killer
    // mid-install. Stage it next to the cache instead.
    let tmp = home().join("tmp");
    std::fs::create_dir_all(&tmp).map_err(|e| format!("cannot create {}: {e}", tmp.display()))?;

    // Every package at the version and file that was locked (S14), for the
    // four indexes `index_for` chooses; a `DSCP_TORCH_INDEX` override has no
    // lock and is installed as before, from the pins alone.
    let locked = locks::runtime(index);
    status::building(status::BUILD_PHASES[1]);
    println!("  torch {TORCH_VERSION} from {index}{}", if locked.is_some() { ", hash-locked" } else { "" });
    match &locked {
        Some(l) => locks::install(&py, l.torch, "torch.lock.txt", index, &tmp),
        None => pip_install(&py, &[&format!("torch=={TORCH_VERSION}"), "--index-url", index], &tmp),
    }
    .map_err(|e| format!("installing torch failed: {e}"))?;

    // transformers comes from PyPI, not the torch index, which carries only the
    // torch stack. bitsandbytes and accelerate come with it: QLoRA (D2) is the
    // whole reason an 8B model fits on a laptop, and `nf4` is what a job is
    // submitted with unless someone changes it.
    status::building(status::BUILD_PHASES[2]);
    println!("  transformers, safetensors{}", if want_gpu { ", bitsandbytes, accelerate" } else { "" });
    let tf = format!("transformers=={TRANSFORMERS_VERSION}");
    let st = format!("safetensors=={SAFETENSORS_VERSION}");
    let bnb = format!("bitsandbytes=={BITSANDBYTES_VERSION}");
    let acc = format!("accelerate=={ACCELERATE_VERSION}");
    let aead = format!("cryptography=={CRYPTOGRAPHY_VERSION}");
    let data = format!("datasets=={DATASETS_VERSION}");
    let mut pkgs = vec![tf.as_str(), st.as_str(), aead.as_str(), data.as_str()];
    if want_gpu {
        pkgs.extend([bnb.as_str(), acc.as_str()]);
    }
    match &locked {
        Some(l) => locks::install(&py, l.full, "runtime.lock.txt", index, &tmp),
        None => pip_install(&py, &pkgs, &tmp),
    }
    .map_err(|e| format!("installing transformers failed: {e}"))?;

    // ── the self-check, run before this becomes the runtime ──────────────────
    //
    // This is the point of staging. Spike 3 found a half-written runtime on a
    // slow disk that looked complete and failed on import, and a directory
    // listing is not evidence. Everything above can succeed and still leave
    // something that cannot train, so it is asked to prove it here - where
    // failing costs a staging directory rather than the runtime a machine was
    // using five minutes ago.
    status::building(status::BUILD_PHASES[3]);
    println!("  self-check");
    if !runtime_ready(&py, want_gpu) {
        return Err(format!(
            "the newly built runtime failed its own self-check.\n\
             It has torch {TORCH_VERSION}, transformers and (on a GPU machine) \
             bitsandbytes installed, and one of those cannot be imported or \
             cannot see the card. Nothing has been changed: whatever runtime was \
             here before is still in place.\n\
             The usual cause is a CPU wheel left in the pip cache from an \
             earlier install - `rm -rf {}` and re-run.",
            home().join("pip-cache").display()
        ));
    }
    if want_gpu {
        // A matmul, not just `cuda.is_available()`. cu126 has no sm_120, so on
        // Blackwell it installs cleanly, reports CUDA available, and dies at the
        // first matmul with "no kernel image is available for execution on the
        // device" - minutes into a job and a long way from here.
        let out = Command::new(&py)
            .args([
                "-c",
                "import torch;x=torch.randn(256,256,device='cuda');\
                 assert torch.allclose(x@torch.eye(256,device='cuda'),x,atol=1e-4);\
                 print(torch.cuda.get_device_name(0))",
            ])
            .output()
            .map_err(|e| format!("cannot run the GPU self-check: {e}"))?;
        if !out.status.success() {
            return Err(format!(
                "torch imported and reported CUDA available, but a matmul on the \
                 card failed. This is what a wheel without kernels for this \
                 architecture looks like, and it would otherwise surface minutes \
                 into a real job:\n{}",
                String::from_utf8_lossy(&out.stderr).trim()
            ));
        }
        println!("    matmul on {}", String::from_utf8_lossy(&out.stdout).trim());
    }
    Ok(())
}

/// Every file under `root`, for the one thing that needs to look at all of them.
pub(crate) fn walk_files(root: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else { continue };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else {
                out.push(path);
            }
        }
    }
    out
}

/// Ensure a working embedded runtime exists, without ever being able to leave
/// half of one behind (#28).
///
/// The shape is: build somewhere else, prove it works there, and only then move
/// it into place. Provisioning used to pip-install straight into the live
/// runtime, so a network drop part-way through - which is the normal outcome,
/// not the unlucky one - left a directory that imports some of what it needs.
/// The probe caught most of that on the next run and pip was asked to fix it in
/// place, which is a repair on top of an unknown state rather than a clean
/// build.
///
/// It is also one command now. It used to be two: a bash script created the
/// venv and this filled it, which meant the documented setup had a step a user
/// could complete and a step they could skip, and the machine looked provisioned
/// either way.
pub(crate) fn provision() -> Result<(), String> {
    provision_from(None)
}

/// `provision`, fetching what the pool at `pool` can hand on from there.
pub(crate) fn provision_from(pool: Option<&str>) -> Result<(), String> {
    let (index, why) = torch_index();
    let want_gpu = is_cuda_index(&index);

    let py = python_path();
    if py.exists() && runtime_ready(&py, want_gpu) {
        println!("  runtime already provisioned");
        align_runtime(&py);
        if !can_seal(&py) {
            println!("  adding the cipher its links are sealed with");
            add_cipher(&py)?;
        }
        return Ok(());
    }

    let runtime = home().join("runtime");
    std::fs::create_dir_all(&runtime).map_err(|e| format!("cannot create {}: {e}", runtime.display()))?;
    // Whatever a killed run left behind, before measuring free space against it.
    release::sweep_stale(&runtime);

    // A staged build is briefly two runtimes on one disk. Say so before
    // starting rather than after filling the disk, because the machine this
    // runs on is somebody's laptop and D15 spends the rest of its time keeping
    // models off it.
    if let Some(short) = runtime_room(disk_free_gb(&runtime).map(|(free, _)| free)) {
        return Err(short.lines());
    }

    println!("  torch index {index}\n    ({why})");
    let staged = runtime.join(format!(".staging-{}", std::process::id()));
    let target = runtime.join(RUNTIME_NAME);

    match build_runtime(&staged, &index, want_gpu, pool) {
        Err(e) => {
            // The whole point: the failure costs this directory and nothing
            // else. Whatever was at `target` never stopped working.
            let _ = std::fs::remove_dir_all(&staged);
            Err(e)
        }
        Ok(()) => {
            // Before the move, because after it the staging path is gone and
            // every shebang would name a directory that no longer exists.
            release::rewrite_shebangs(&staged.join("bin"), &staged, &target);
            release::replace_atomically(&staged, &target)?;
            println!("  runtime ready at {}", python_in(&target).display());
            Ok(())
        }
    }
}
