//! Spike 3: the native supervisor from D4.
//!
//! Validates the half of the architecture that is not PyTorch: a single native
//! binary that provisions an isolated Python runtime, launches the trainer as a
//! child process, talks to it over a local socket, and supervises its lifetime.
//!
//! The split exists because D1 chose PyTorch (llama.cpp cannot train) while D10
//! wants a one-click install. Rust owns everything facing the network and the
//! OS; Python owns only the training step. Untrusted tensors from peers are
//! framed and length-checked here, in a memory-safe language, before anything
//! reaches the interpreter.
//!
//!   dscp doctor        what is on this machine, and can we run (`--fix` mends what it can)
//!   dscp provision     ensure the embedded runtime exists
//!   dscp run           provision, launch the trainer, run one step
//!   dscp agent         join an orchestrator: register, heartbeat, take work
//!   dscp coordinator   be the pool's orchestrator, and serve its web page
//!   dscp service       units that keep a coordinator running
//!   dscp upgrade       fetch and verify a newer signed release
//!
//! Installed as `dscp`, with `dscp-worker` kept as the file's name and an alias
//! (D36): it is the coordinator too, and every existing unit names the old one.
//!
//! Everything it owns lives under `~/.dscp`; override with DSCP_HOME.

// `worker/fuzz` builds this file as a library and calls `fuzzing` alone, so
// everything else here is unused in that build and in no other.
#![cfg_attr(fuzzing, allow(dead_code, unused_imports))]

#[macro_use]
mod log;
mod lifetime;
mod locks;
mod login;
mod netif;
mod probe;
mod provision;
mod supervise;

mod agent;
mod assignment;
mod carry;
mod client;
mod coordinator;
mod discovery;
mod dns;
mod doctor;
mod election;
mod embedded;
mod guard;
mod hashid;
mod host;
mod identity;
mod launch;
mod peer;
mod pin;
mod pool;
mod problems;
mod release;
mod service;
mod status;
mod storage;
mod succession;
mod takeover;
mod vote;

use agent::*;
use carry::*;
use doctor::*;
use launch::*;
use provision::*;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{IpAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::OnceLock;
use std::thread;
use std::time::{Duration, Instant};
use supervise::*;

/// Where everything this worker owns lives, when nobody says otherwise.
///
/// `~/.dscp`, because this binary is meant to be installed on other people's
/// laptops. It used to be one developer's external drive, which is a fine
/// default for exactly one machine and wrong for every other one.
fn default_home() -> PathBuf {
    let home = user_home().unwrap_or_else(|| PathBuf::from("."));
    // The cards after the first (O15) each keep a home of their own, since a
    // home holds one machine's key, one pool.json and one status: two workers
    // sharing it would be one worker twice.
    match host::card_index() {
        0 => home.join(".dscp"),
        k => home.join(format!(".dscp-gpu{k}")),
    }
}
const IPC_PORT: u16 = 47610;

/// Where *peers* reach this worker, which is not IPC_PORT.
///
/// IPC_PORT is the loopback socket between this supervisor and the Python child
/// it supervises. The data plane is 47600, which is the port Spike 1's scoped
/// firewall rules actually open. Registering the wrong one advertises an
/// address no peer can reach, and the failure surfaces as a connection timeout
/// at the far end of a job rather than here.
const DATA_PORT: u16 = 47600;
/// One below the data plane, so a stage's `base + j` never collides with it.
const PROBE_PORT: u16 = DATA_PORT - 1;

/// How far a card's block of ports is from the first card's (O15, step two).
///
/// Every port this worker owns is in one block, 47599 to 47620: the probe, the
/// data plane, the supervisor's own socket and the peer sync. Two workers on
/// one machine, one per card, cannot share a block, so the card after the
/// first moves its whole block up by this much and keeps its shape. Thirty is
/// more than the block is wide (22), so no two cards' blocks meet, and the
/// firewall rule a worker names is its own block's.
const CARD_STRIDE: u16 = 30;

fn port_shift() -> u16 {
    host::card_index().saturating_mul(CARD_STRIDE)
}

/// Where this worker's peers reach it (card 0: 47600).
fn data_port() -> u16 {
    DATA_PORT + port_shift()
}

/// Where this worker answers link probes.
fn probe_port() -> u16 {
    PROBE_PORT + port_shift()
}

/// The loopback socket between this supervisor and its trainer.
fn ipc_port() -> u16 {
    IPC_PORT + port_shift()
}
/// How often an idle worker asks whether any link is due a measurement. The
/// orchestrator decides which; this only bounds how often it is asked.
const PROBE_EVERY: Duration = Duration::from_secs(60);

fn home() -> PathBuf {
    std::env::var_os("DSCP_HOME").map(PathBuf::from).unwrap_or_else(default_home)
}

/// The embedded interpreter, whichever version provisioning settled on.
///
/// It used to be `runtime/py312/bin/python3.12` literally. That is only correct
/// on a machine whose base interpreter was 3.12: the bootstrap walks a
/// preference list because a volunteer's laptop is as likely to be ahead of the
/// wheels as behind them, and it settles on 3.13 on the second test machine
/// here. A venv always provides `bin/python3` whatever it was built from, so
/// that is what is looked for, and the directory name is treated as a name
/// rather than as a claim about the version inside it.
fn python_path() -> PathBuf {
    python_path_in(&home().join("runtime"))
}

/// Split out from `python_path` so the staging rule below can be tested without
/// a test having to mutate `DSCP_HOME` in a process running tests in parallel.
fn python_path_in(runtime: &Path) -> PathBuf {
    let mut candidates: Vec<PathBuf> = std::fs::read_dir(runtime)
        .map(|entries| {
            entries
                .filter_map(|e| e.ok())
                .map(|e| e.path())
                .filter(|p| p.is_dir())
                // Never a half-built one. `provision` stages into
                // `runtime/.staging-<pid>`, and because that name sorts before
                // `py312` a scan that did not filter it would prefer the
                // unfinished runtime to the working one - which is the exact
                // failure atomic staging exists to prevent, reintroduced by the
                // lookup rather than by the install.
                .filter(|p| !p.file_name().map(|n| n.to_string_lossy().starts_with('.')).unwrap_or(true))
                .collect()
        })
        .unwrap_or_default();
    // Sorted so the answer does not depend on directory order.
    candidates.sort();
    for dir in &candidates {
        let py = python_in(dir);
        if py.exists() {
            return py;
        }
    }
    // Nothing provisioned yet. Name the path provisioning will create, so the
    // error a caller prints tells them where to look.
    python_in(&runtime.join("py312"))
}

/// The person's own folder: `HOME`, and on Windows, which sets no `HOME`,
/// `USERPROFILE`. Without the second a Windows machine kept everything in
/// `.dscp` under whatever folder the command was run from.
pub(crate) fn user_home() -> Option<PathBuf> {
    ["HOME", "USERPROFILE"].iter().filter_map(std::env::var_os).find(|h| !h.is_empty()).map(PathBuf::from)
}

/// The interpreter of the Python installed at `dir`. On Unix `bin/python3`,
/// standalone and venv alike. On Windows the standalone build keeps
/// `python.exe` at its root and a venv keeps it under `Scripts`.
pub(crate) fn python_in(dir: &Path) -> PathBuf {
    if cfg!(windows) {
        let root = dir.join("python.exe");
        if root.exists() {
            return root;
        }
        return dir.join("Scripts").join("python.exe");
    }
    dir.join("bin").join("python3")
}

// ─────────────────── CUDA wheel selection ───────────────────

/// The NVIDIA driver version, as reported by the kernel module.
fn driver_version() -> Option<(u32, u32)> {
    let out = host::smi().args(["--query-gpu=driver_version", "--format=csv,noheader"]).output().ok()?;
    if !out.status.success() {
        return None;
    }
    host::parse_driver(String::from_utf8_lossy(&out.stdout).lines().next()?)
}

/// Which PyTorch wheel index this machine can actually use.
///
/// CUDA 12.x has minor-version compatibility, so one cu126 build covers every
/// driver from 525 onwards. Picking a single index for the whole pool keeps all
/// peers on the same torch build, which matters more than matching each
/// machine's exact CUDA version: peers exchange raw tensors, and identical
/// kernels keep the numerical tolerance in D14 tight.
/// The card's compute capability as a number: 8.6 for Ampere, 12.0 for Blackwell.
fn compute_capability() -> Option<f64> {
    let out = host::smi().args(["--query-gpu=compute_cap", "--format=csv,noheader"]).output().ok()?;
    if !out.status.success() {
        return None;
    }
    String::from_utf8_lossy(&out.stdout).lines().next()?.trim().parse().ok()
}

/// Which PyTorch wheel this machine needs.
///
/// **Chosen by compute capability, not by driver version.** A recent driver says
/// nothing about which kernels a wheel was built for, and getting this wrong
/// fails in the worst possible way: cu126 has no sm_120 kernels, so on a
/// Blackwell card it imports cleanly, reports `cuda.is_available()` as true,
/// and dies at the first matmul with "no kernel image is available for
/// execution on the device", minutes into a job and a long way from the cause.
///
/// This picked cu126 for any driver at or above 525.60, which was right for
/// every card in the pool until an RTX 5070 joined it.
fn torch_index() -> (String, String) {
    if let Ok(custom) = std::env::var("DSCP_TORCH_INDEX") {
        return (custom, "DSCP_TORCH_INDEX override".into());
    }
    index_for(std::env::consts::OS, compute_capability(), driver_version())
}

/// Whether a wheel index is a CUDA build: `.../whl/cu126`, `cu129`, `cu130`.
/// It listed the first two by name, so a cu130 runtime would have been
/// checked as a CPU one and never asked to run a matmul on the card.
fn is_cuda_index(index: &str) -> bool {
    let last = index.trim_end_matches('/').rsplit('/').next().unwrap_or("");
    last.strip_prefix("cu").is_some_and(|v| !v.is_empty() && v.bytes().all(|b| b.is_ascii_digit()))
}

/// The first driver that runs the cu130 build on Windows (CUDA 13.0 GA).
const CU130_WINDOWS_DRIVER: (u32, u32) = (580, 88);

/// `torch_index` for a machine running `os` with this card and driver.
fn index_for(os: &str, cc: Option<f64>, driver: Option<(u32, u32)>) -> (String, String) {
    let shown = driver.map(host::driver_words).unwrap_or_default();
    match (cc, driver) {
        // Blackwell on Windows: cu129 publishes no Windows wheel of the pinned
        // torch (2.13.0 is there for Linux only), so pip found nothing to
        // install on an RTX 50 laptop. cu130 has it on every platform, the
        // same torch, and wants a 580 driver.
        (Some(cc), Some(v)) if cc >= 10.0 && os == "windows" && v >= CU130_WINDOWS_DRIVER => (
            "https://download.pytorch.org/whl/cu130".into(),
            format!("sm_{} on Windows needs cu130 for this torch version (driver {shown})", (cc * 10.0).round() as u32),
        ),
        (Some(cc), Some(_)) if cc >= 10.0 && os == "windows" => (
            "https://download.pytorch.org/whl/cpu".into(),
            format!(
                "sm_{} on Windows needs driver 580.88 or newer, and this one is {shown}; update it to contribute GPU",
                (cc * 10.0).round() as u32
            ),
        ),
        // Blackwell and anything newer. cu128 is the first build carrying
        // sm_120, but cu129 is the first that also has the torch version this
        // pool is pinned to: cu128 stops at 2.11.0 while cu126 and cu129 both
        // reach 2.13.0. Picking cu128 would mean this machine ran a different
        // torch from every other one, and D14's question is only meaningful
        // when the operator implementations match.
        (Some(cc), Some(_)) if cc >= 10.0 => (
            "https://download.pytorch.org/whl/cu129".into(),
            format!("sm_{} needs cu129 for this torch version (driver {shown})", (cc * 10.0).round() as u32),
        ),
        // Everything from Turing through Hopper.
        (Some(cc), Some(v)) if v >= host::MIN_DRIVER => (
            "https://download.pytorch.org/whl/cu126".into(),
            format!("sm_{} on driver {shown} supports CUDA 12.x", (cc * 10.0).round() as u32),
        ),
        (Some(_), Some(_)) => (
            "https://download.pytorch.org/whl/cpu".into(),
            format!("driver {shown} is older than 525.60; update it to contribute GPU"),
        ),
        // A driver but no readable capability. Refusing to guess would strand a
        // machine that is probably fine, so take the conservative build and say
        // the reasoning was incomplete.
        (None, Some(v)) if v >= host::MIN_DRIVER => (
            "https://download.pytorch.org/whl/cu126".into(),
            format!("driver {shown} supports CUDA 12.x; compute capability unreadable"),
        ),
        _ => ("https://download.pytorch.org/whl/cpu".into(), "no NVIDIA driver detected".into()),
    }
}

/// Fetch a base model into the cache, resumably and under D15's cap.
///
/// Through the embedded runtime, which is where the manifest, the hashing and
/// the eviction live. The supervisor owns the lifecycle and hands the heavy
/// lifting to Python - the same split as the trainer, and for the same reason:
/// a second implementation of a hash check is a second thing to be wrong.
///
/// The repository id is the model name unless `DSCP_MODEL_REPO` says otherwise.
/// A job names `Qwen3-4B`; the Hub calls it `Qwen/Qwen3-4B`, and the mapping is
/// a deployment's business rather than a job's.
fn fetch_model(model_name: &str, model_dir: &std::path::Path, base: &str) -> Result<(), String> {
    let py = python_path();
    if !py.exists() {
        return Err(format!("no runtime at {}; run `dscp provision` first", py.display()));
    }
    let repo = std::env::var("DSCP_MODEL_REPO").unwrap_or_else(|_| model_name.to_string());
    if !repo.contains('/') {
        return Err(format!(
            "cannot fetch {model_name}: it is not a Hugging Face repo id. Set \
             DSCP_MODEL_REPO to one (e.g. Qwen/Qwen3-4B), or place the weights \
             at {} yourself.",
            model_dir.display()
        ));
    }
    let root = model_dir.parent().unwrap_or(&models_dir()).to_path_buf();
    let name = model_dir.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| model_name.to_string());

    let mut cmd = Command::new(&py);
    dies_with_us(&mut cmd);
    // The campus mirror (#34), when the orchestrator is running one. Pointing
    // the fetcher at it is the entire client-side change - it already speaks the
    // Hub's paths - and the token goes with it because the mirror requires an
    // enrolled worker on a pool that has a secret.
    //
    // Derived from the pool's own address rather than configured separately:
    // a mirror that has to be pointed at by hand is one that will be pointed
    // at by nobody, and every worker already knows this URL. From the address
    // this agent found its pool at, which for a machine that joined is its
    // join file and not `DSCP_ORCHESTRATOR` (D106), with the pool's id so the
    // fetcher checks it is talking to that pool.
    if std::env::var("DSCP_MODEL_MIRROR").is_err() {
        let (root, pool) = client::mirror_root(base);
        cmd.env("DSCP_MODEL_MIRROR", format!("{root}/mirror"));
        if !pool.is_empty() {
            cmd.env("DSCP_MIRROR_POOL", pool);
        }
    }
    let token = client::token();
    if !token.is_empty() {
        cmd.env("DSCP_MIRROR_TOKEN", token);
    }
    cmd.arg("-m")
        .arg("daemon.models.fetch")
        .arg(&repo)
        .arg(&root)
        .arg("--name")
        .arg(&name)
        .env("PYTHONPATH", repo_root())
        .current_dir(repo_root());
    if let Ok(cap) = std::env::var("DSCP_MAX_CACHE_GB") {
        cmd.arg("--cap-gb").arg(cap);
    }
    // What the folder will come to, which the fetcher knows from the Hub's
    // manifest before its first byte, so the app can draw a bar (F22).
    let total_file = home().join("fetch.size");
    let _ = std::fs::remove_file(&total_file);
    cmd.arg("--total-file").arg(&total_file);
    // What a person can act on, for the status (T13b): the fetcher's own
    // output goes to the terminal, which for an agent is a service log.
    let problem_file = home().join("fetch.problem");
    let _ = std::fs::remove_file(&problem_file);
    cmd.arg("--problem-file").arg(&problem_file);
    let total =
        || std::fs::read_to_string(&total_file).ok().and_then(|s| s.trim().parse::<u64>().ok()).filter(|&n| n > 0);
    // Inherited, not captured: an 8 GB download is minutes of silence
    // otherwise, and the one thing an operator wants during it is progress.
    let mut child = cmd.spawn().map_err(|e| format!("cannot run the fetcher: {e}"))?;
    // And for the app, measured from the folder (F22): the fetcher prints for
    // a person.
    let measured = std::cell::Cell::new(None::<Instant>);
    let exit = wait_unless(&mut child, || {
        if measured.get().is_none_or(|at| at.elapsed() >= FETCH_MEASURE_EVERY) {
            measured.set(Some(Instant::now()));
            status::fetching("model", storage::size(model_dir), total());
        }
        shutting_down()
    });
    status::fetched();
    let _ = std::fs::remove_file(&total_file);
    if !exit?.success() {
        let named = std::fs::read_to_string(&problem_file).ok().and_then(|s| fetch_problem(&s));
        let _ = std::fs::remove_file(&problem_file);
        if let Some(p) = named {
            let said = p.lines();
            status::raise(p);
            return Err(format!("fetching {repo} failed: {said}"));
        }
        return Err(format!("fetching {repo} failed; see the output above"));
    }
    status::clear("model-gated");
    Ok(())
}

/// The problem the fetcher wrote, if it is one this program knows by code.
fn fetch_problem(said: &str) -> Option<problems::Problem> {
    serde_json::from_str::<problems::Problem>(said).ok().filter(|p| p.code == "model-gated")
}

/// How often a model download in progress is measured for the app.
const FETCH_MEASURE_EVERY: Duration = Duration::from_secs(2);

/// Where cached base models live. One directory, so D15's cap means something.
///
/// `DSCP_MODEL_DIR` is that directory, never one model's folder (W7): read as
/// one model's by the trainer and the eval and as the cache by everything else,
/// set as the docs say it made every job load the cache root as a model, and
/// set to one model it made every job of any model train on that one.
fn models_dir() -> PathBuf {
    std::env::var("DSCP_MODEL_DIR").map(PathBuf::from).unwrap_or_else(|_| home().join("models"))
}

/// Where a job's model is on this machine, and so where it is fetched to.
///
/// Whether `dir` lacks weights a job can load, so the fetcher must run.
///
/// The folder existing was the test, and a fetch that stopped part way (its
/// job ended, the cable went) leaves one: the small files first, then the
/// weights. The next job found it, skipped the fetch, and failed (D113). A
/// `.part` is a download under way; otherwise the weights the index names, or
/// any weights where there is no index, which is how a model placed by hand is
/// kept. The fetcher verifies what is there, so running it costs little.
fn needs_fetch(dir: &std::path::Path) -> bool {
    let Ok(read) = std::fs::read_dir(dir) else { return true };
    let names: Vec<String> = read.flatten().map(|e| e.file_name().to_string_lossy().to_string()).collect();
    if names.iter().any(|n| n.ends_with(".part")) {
        return true;
    }
    for index in ["model.safetensors.index.json", "pytorch_model.bin.index.json"] {
        if let Ok(text) = std::fs::read_to_string(dir.join(index)) {
            let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) else { return true };
            let Some(map) = v.get("weight_map").and_then(|m| m.as_object()) else { return true };
            return map.values().filter_map(|f| f.as_str()).any(|f| !dir.join(f).is_file());
        }
    }
    !names.iter().any(|n| n.ends_with(".safetensors") || n.ends_with(".bin"))
}

/// `models/<name>`, or for a Hub id (`org/name`) a copy already at
/// `models/<name>` without the organisation, which is how a model placed by
/// hand or submitted by basename is kept (U19). Without the second, a machine
/// holding the model fetched all of it again beside itself.
fn local_model_dir(model_name: &str) -> PathBuf {
    local_model_dir_in(&models_dir(), model_name)
}

fn local_model_dir_in(root: &std::path::Path, model_name: &str) -> PathBuf {
    let exact = root.join(model_name);
    if !exact.exists() {
        if let Some((_, base)) = model_name.rsplit_once('/') {
            let short = root.join(base);
            if !base.is_empty() && short.exists() {
                return short;
            }
        }
    }
    exact
}

/// Free and total gigabytes on the filesystem holding `path`.
///
/// `df` rather than a crate: this is one number, on three platforms, and a
/// dependency for it would be a dependency a student has to install.
/// Free space `provision` insists on: a staged CUDA runtime beside the old one.
/// `doctor` checks the same number, so the two cannot disagree about a machine.
const PROVISION_MIN_GB: f64 = 12.0;

/// `runtime-no-room` when the disk under the runtime has less than a staged
/// build needs, else None. Its own problem rather than `runtime-failed`'s
/// reason: the app can free space itself (`free-space`), and the remedy a
/// person can take is `storage`, not an environment variable an app user never
/// sees (AG-3's walkthrough, BACKLOG S25).
fn runtime_room(free_gb: Option<f64>) -> Option<problems::Problem> {
    let free = free_gb.filter(|f| *f < PROVISION_MIN_GB)?;
    Some(problems::say(
        "runtime-no-room",
        &[("free", &format!("{free:.1} GB")), ("need", &format!("{PROVISION_MIN_GB:.0} GB"))],
    ))
}

/// How often an agent measures its own folders. Walking them is a second or
/// two of disk on a machine with a runtime installed; what they hold changes
/// when a model or a dataset arrives, which is minutes apart at most.
const STORAGE_EVERY: Duration = Duration::from_secs(300);
/// Free space under which the owner is told. Below the smallest model the
/// pool trains with room for its corpus, so it is said before a fetch fails.
const DISK_LOW_BYTES: u64 = 5_000_000_000;

/// Keep `status.json` and the heartbeat carrying what `dscp storage` prints.
///
/// One measurement, three readers: the command, the app's card (through the
/// status file) and the page (through the coordinator). On a thread of its
/// own, so a slow disk delays a number and never a heartbeat.
/// How often a machine asks to be dialled back. A firewall is changed by a
/// person, rarely, and the answer is wanted soon after they do.
const REACH_EVERY: Duration = Duration::from_secs(600);

/// The firewall this machine runs, as far as that can be told without root.
fn firewall_kind() -> Option<&'static str> {
    let ufw_on = std::fs::read_to_string("/etc/ufw/ufw.conf")
        .is_ok_and(|s| s.lines().any(|l| l.trim().eq_ignore_ascii_case("ENABLED=yes")));
    if ufw_on {
        Some("ufw")
    } else if std::path::Path::new("/run/firewalld").exists() {
        Some("firewalld")
    } else {
        None
    }
}

/// The command that opens DSCP's TCP block, and the UDP ports given, in the
/// firewall named. A coordinator also needs the UDP ports a cable and mDNS
/// find it on, which a worker does not.
fn firewall_text(kind: Option<&str>, udp: &[u16]) -> String {
    let (lo, hi) = (probe_port(), probe_port() + 21);
    let list = |sep: &str| udp.iter().map(u16::to_string).collect::<Vec<_>>().join(sep);
    match kind {
        Some("ufw") => std::iter::once(format!("sudo ufw allow {lo}:{hi}/tcp"))
            .chain(udp.iter().map(|p| format!("sudo ufw allow {p}/udp")))
            .collect::<Vec<_>>()
            .join(" && "),
        Some("firewalld") => {
            let ports: String = udp.iter().map(|p| format!(" --add-port={p}/udp")).collect();
            format!("sudo firewall-cmd --permanent --add-port={lo}-{hi}/tcp{ports} && sudo firewall-cmd --reload")
        }
        _ if udp.is_empty() => format!("allow incoming TCP {lo} to {hi} in this machine's firewall"),
        _ => format!("allow incoming TCP {lo} to {hi}, and UDP {}, in this machine's firewall", list(" and ")),
    }
}

/// The command that opens a worker's ports in this machine's firewall.
fn firewall_command() -> String {
    firewall_text(firewall_kind(), &[])
}

/// What a coordinator running behind a firewall on this machine should open:
/// none when no firewall is seen, which is not the same as none being there.
pub fn coordinator_firewall() -> Option<(&'static str, String)> {
    let kind = firewall_kind()?;
    Some((kind, firewall_text(Some(kind), &[coordinator::PORT, 5353])))
}

/// What a dial-back says about this machine: nothing, or the problem to show.
fn reach_verdict(seen: &[(u16, bool)], command: &str) -> Option<problems::Problem> {
    let closed: Vec<String> = seen.iter().filter(|(_, ok)| !ok).map(|(p, _)| p.to_string()).collect();
    if closed.is_empty() {
        return None;
    }
    Some(problems::say("port-closed", &[("ports", &closed.join(" and ")), ("command", command)]))
}

/// What a round of dial-backs says, one per address asked from.
///
/// Closed everywhere is the machine's problem as before. Closed at one
/// address and open at another is a different thing to be told: the machine
/// is reached, and the cable or the Wi-Fi it hoped to be reached by is not.
fn reach_round(seen: &[(String, Vec<(u16, bool)>)], command: &str) -> Option<problems::Problem> {
    let shut = |ports: &[(u16, bool)]| ports.iter().any(|(_, ok)| !ok);
    let (closed, open): (Vec<_>, Vec<_>) = seen.iter().partition(|(_, ports)| shut(ports));
    if open.is_empty() {
        // Every address says the same of a port that no firewall rule names.
        return closed.first().and_then(|(_, ports)| reach_verdict(ports, command));
    }
    if closed.is_empty() {
        return None;
    }
    let names =
        |of: &[&(String, Vec<(u16, bool)>)]| of.iter().map(|(at, _)| at.as_str()).collect::<Vec<_>>().join(" and ");
    let mut ports: Vec<u16> =
        closed.iter().flat_map(|(_, p)| p.iter().filter(|(_, ok)| !ok).map(|(p, _)| *p)).collect();
    ports.sort_unstable();
    ports.dedup();
    let ports = ports.iter().map(|p| p.to_string()).collect::<Vec<_>>().join(" and ");
    Some(problems::say(
        "port-closed-on",
        &[("open", &names(&open)), ("closed", &names(&closed)), ("ports", &ports), ("command", command)],
    ))
}

/// What a closed round means when the pool dialled an address that is not
/// this machine's (S19): behind a NAT, the request's source is the router,
/// and a firewall command here cannot help. `said` is `reach_round`'s answer.
fn behind_nat(said: Option<problems::Problem>, saw: &[String], own: &[IpAddr], wsl: bool) -> Option<problems::Problem> {
    let p = said?;
    if p.code != "port-closed" {
        return Some(p);
    }
    // WSL2's default network is a NAT inside Windows: the ports are shut by
    // it, not by a firewall here, so a `ufw` command would not help (S9).
    if wsl {
        return Some(problems::say("wsl-nat", &[]));
    }
    let foreign = saw.iter().find(|a| a.parse::<IpAddr>().is_ok_and(|ip| !own.contains(&ip.to_canonical())));
    match foreign {
        Some(seen) => Some(problems::say("behind-nat", &[("seen", seen)])),
        None => Some(p),
    }
}

/// Whether this Linux is WSL's, from the kernel's own release string.
fn is_wsl(osrelease: &str) -> bool {
    osrelease.to_ascii_lowercase().contains("microsoft")
}

pub(crate) fn on_wsl() -> bool {
    std::fs::read_to_string("/proc/sys/kernel/osrelease").is_ok_and(|r| is_wsl(&r))
}

/// The addresses to ask from: each one this machine advertises that could
/// carry a request to the pool. None of them is one unbound request.
fn reach_from(base: &str) -> Vec<(Option<IpAddr>, String)> {
    let Some(pool) = client::pool_ip(base) else { return vec![(None, String::new())] };
    let from: Vec<_> = netif::endpoints()
        .into_iter()
        .filter_map(|e| {
            let ip = e.addr.parse::<IpAddr>().ok()?;
            (ip.is_ipv4() == pool.is_ipv4() && !netif::is_link_local(&ip))
                .then(|| (Some(ip), format!("{} ({})", e.addr, e.iface)))
        })
        .collect();
    if from.is_empty() {
        vec![(None, String::new())]
    } else {
        from
    }
}

/// Ask the pool to dial this machine back, now and every `REACH_EVERY`.
///
/// A machine cannot see its own firewall from inside, and a closed port looks
/// to everybody else like a dead peer. So it listens, asks, and says what it
/// was told (Sprint O). Only ports this process is really listening on are
/// asked about: the probe listener when it is up, and the data plane's first
/// port for the moment of the test, unless a stage holds it. Asked from each
/// address in turn, since the pool dials back only where it was asked from.
///
/// Not the data port while this machine holds an assignment (W8): the test
/// keeps it for seconds, and a stage that started meanwhile could not bind it.
fn watch_reach(base: String, node_id: String, tier: u8, probing: bool, guards: Arc<guard::Guard>) {
    thread::spawn(move || loop {
        let held = if guards.training() { None } else { probe::bind(data_port()).ok() };
        let mut ports = Vec::new();
        if probing {
            ports.push(probe_port());
        }
        if held.is_some() {
            ports.push(data_port());
        }
        let mut seen = Vec::new();
        let mut saw: Vec<String> = Vec::new();
        let mut failed = None;
        if !ports.is_empty() {
            if let Ok(c) = client::Client::new(&base, &node_id, tier, data_port()) {
                let mut from = reach_from(&base);
                // An address with no route to the pool is not one the pool
                // could have dialled. If none has one, ask as before.
                from.push((None, String::new()));
                for (ip, at) in from {
                    if ip.is_none() && !seen.is_empty() {
                        break;
                    }
                    match c.reachable(&ports, ip, seen.is_empty()) {
                        Ok(Some((answer, address))) => {
                            saw.extend(address);
                            seen.push((at, answer));
                        }
                        // An older pool: nothing learned from any address.
                        Ok(None) => break,
                        Err(e) => failed = Some(e),
                    }
                }
            }
        }
        drop(held);
        match (seen.is_empty(), failed) {
            // Nothing learned: an older pool, or one not answering, which is
            // its own problem and said elsewhere.
            (true, Some(e)) => warn!("  dialled back      : not tested ({e})"),
            (true, None) => {}
            (false, _) => {
                let own: Vec<IpAddr> =
                    netif::locals().iter().flat_map(|l| l.addrs.iter().map(|a| a.to_canonical())).collect();
                let said = behind_nat(reach_round(&seen, &firewall_command()), &saw, &own, on_wsl());
                // What `doctor` reads: a round came back, so no closed port
                // below means the pool reached every port at every address.
                status::update(|s| s.reach_checked = true);
                for code in ["port-closed", "port-closed-on", "behind-nat", "wsl-nat"] {
                    if said.as_ref().map(|p| p.code.as_str()) != Some(code) {
                        status::clear(code);
                    }
                }
                match said {
                    Some(p) => {
                        warn!("  {}", p.lines());
                        status::raise(p);
                    }
                    None => println!(
                        "  dialled back      : the pool reached port {} at {}",
                        ports.iter().map(|p| p.to_string()).collect::<Vec<_>>().join(" and "),
                        seen.iter()
                            .map(|(at, _)| at.as_str())
                            .filter(|a| !a.is_empty())
                            .collect::<Vec<_>>()
                            .join(" and "),
                    ),
                }
            }
        }
        thread::sleep(REACH_EVERY);
    });
}

fn watch_storage() {
    thread::spawn(|| loop {
        measure_storage();
        thread::sleep(STORAGE_EVERY);
    });
}

/// Measure the folders and the disk, tell the pool and the app, and say
/// whether the disk is short.
fn measure_storage() {
    {
        let home = home();
        let report = storage::report(&home, disk_free_gb(&home).map(|(free, _)| (free * 1e9) as u64));
        client::set_storage(report.for_the_pool());
        // Said before it is the reason a download fails halfway.
        match report.free_bytes {
            Some(free) if free < DISK_LOW_BYTES => {
                status::raise(problems::say("disk-low", &[("free", &storage::human(free))]));
            }
            _ => status::clear("disk-low"),
        }
        if report.removable == Some(true) {
            status::raise(problems::say("disk-removable", &[]));
        } else {
            status::clear("disk-removable");
        }
        status::update(|s| s.storage = Some(report));
    }
}

#[cfg_attr(windows, allow(unreachable_code))]
fn disk_free_gb(path: &std::path::Path) -> Option<(f64, f64)> {
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain(Some(0)).collect();
        let (mut free, mut total, mut all_free) = (0u64, 0u64, 0u64);
        // SAFETY: a NUL-terminated path and three integers this function owns.
        let ok = unsafe {
            windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW(
                wide.as_ptr(),
                &mut free,
                &mut total,
                &mut all_free,
            )
        };
        return (ok != 0).then(|| (free as f64 / 1e9, total as f64 / 1e9));
    }
    let out = Command::new("df").args(["-kP"]).arg(path).output().ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    let row = text.lines().nth(1)?;
    let cols: Vec<&str> = row.split_whitespace().collect();
    let total: f64 = cols.get(1)?.parse().ok()?;
    let free: f64 = cols.get(3)?.parse().ok()?;
    Some((free * 1024.0 / 1e9, total * 1024.0 / 1e9))
}

/// Check every cached model against the manifest stored beside it.
///
/// Through the embedded runtime, which is where the hashing and the manifest
/// format live: duplicating either here would be a second implementation to
/// keep in step, and the first sign of drift would be a worker calling good
/// weights damaged.
fn verify_models(models: &std::path::Path) -> Result<Vec<(String, bool, Vec<String>)>, String> {
    if !models.exists() {
        return Ok(Vec::new());
    }
    let py = python_path();
    if !py.exists() {
        return Err("no runtime; run `dscp provision` first".into());
    }
    let mut out = Vec::new();
    let entries = std::fs::read_dir(models).map_err(|e| e.to_string())?;
    for entry in entries.flatten() {
        if !entry.path().is_dir() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().to_string();
        // `checked` is reported separately from `problems`, because "no
        // manifest to check against" and "checked and fine" are different
        // answers and only one of them is reassuring.
        let script = format!(
            "import json,sys; sys.path.insert(0,{repo:?}); \
             from pathlib import Path; from daemon.models import fetch; \
             d=Path({dir:?}); m=fetch.stored_manifest(d); \
             print(json.dumps({{'checked': bool(m), \
                                'problems': fetch.verify(d,m) if m else []}}))",
            repo = repo_root().to_string_lossy(),
            dir = entry.path().to_string_lossy(),
        );
        let got = Command::new(&py).args(["-c", &script]).output();
        let (checked, problems) = match got {
            Ok(o) if o.status.success() => {
                let v: serde_json::Value = serde_json::from_slice(&o.stdout).unwrap_or_default();
                (
                    v.get("checked").and_then(|c| c.as_bool()).unwrap_or(false),
                    v.get("problems")
                        .and_then(|p| p.as_array())
                        .map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect())
                        .unwrap_or_default(),
                )
            }
            // The check could not run at all - no runtime, or an import that
            // failed. Not the same as a clean bill of health, and not reported
            // as one.
            _ => (false, Vec::new()),
        };
        out.push((name, checked, problems));
    }
    Ok(out)
}

/// Where `daemon/` lives, for the embedded runtime to import.
/// Where `daemon/` and `worker/trainer.py` live on this machine.
///
/// `$DSCP_HOME/repo`, which is where `deploy.sh` puts them and what every node's
/// layout has looked like since. The default used to be `dscp_run`, a name that
/// survives only in a superseded sync script, and nothing noticed because the
/// two callers that mattered were handed `DSCP_TRAINER` by `pool.sh`. The one
/// that was not - `fetch_model` - passed this to `current_dir`, which fails with
/// ENOENT for a directory that does not exist, and `Command` reports that as
/// "No such file or directory" about the *program*. So every model fetch on
/// every node failed with a message pointing at the interpreter, and every model
/// this pool has ever trained was placed there by hand.
///
/// Unless `DSCP_REPO` says otherwise, the copy carried in this binary
/// (`embedded`): a worker installed from a release has no other. The layout
/// `deploy.sh` writes is the fallback if that copy cannot be unpacked.
fn repo_root() -> PathBuf {
    std::env::var("DSCP_REPO").map(PathBuf::from).unwrap_or_else(|_| {
        embedded::ensure(&home()).unwrap_or_else(|e| {
            warn!("  could not unpack the embedded trainer, trying {}: {e}", default_repo_root(&home()).display());
            default_repo_root(&home())
        })
    })
}

/// Split out from `repo_root` so the name can be checked against the deployer
/// without a test having to mutate `DSCP_HOME` in a process running tests in
/// parallel - the same reason `python_path_in` exists.
fn default_repo_root(home: &Path) -> PathBuf {
    home.join("repo")
}

// ─────────────────── supervised trainer ───────────────────

/// Length-prefixed framing, identical in shape to the peer wire format in
/// spike2b. Every read is bounded, so a malformed or hostile length cannot make
/// the supervisor allocate without limit.
const MAX_FRAME: u64 = 256 * 1024 * 1024;

fn send_frame(s: &mut TcpStream, payload: &[u8]) -> std::io::Result<()> {
    s.write_all(&(payload.len() as u64).to_be_bytes())?;
    s.write_all(payload)?;
    s.flush()
}

fn recv_frame(s: &mut TcpStream) -> std::io::Result<Vec<u8>> {
    let mut len = [0u8; 8];
    s.read_exact(&mut len)?;
    let n = u64::from_be_bytes(len);
    if n > MAX_FRAME {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("frame of {n} bytes exceeds the {MAX_FRAME} limit"),
        ));
    }
    let mut buf = vec![0u8; n as usize];
    s.read_exact(&mut buf)?;
    Ok(buf)
}

struct Trainer {
    child: Child,
}

impl Trainer {
    fn spawn(script: &Path) -> Result<Self, String> {
        let child = Command::new(python_path())
            .arg("-u")
            .arg(script)
            .arg(ipc_port().to_string())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("could not start trainer: {e}"))?;
        Ok(Trainer { child })
    }
}

impl Drop for Trainer {
    /// The supervisor owns the child's lifetime. If we exit for any reason the
    /// trainer must not be left holding VRAM.
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn run() -> Result<(), String> {
    let d = doctor();
    if !d.ok || !d.lends {
        return Err("machine is not ready; see doctor output above".into());
    }
    println!();
    provision()?;
    println!();

    let script = std::env::current_dir().map_err(|e| e.to_string())?.join("worker/trainer.py");
    if !script.exists() {
        return Err(format!("trainer not found at {}", script.display()));
    }

    // Listen before spawning, so the child never races a missing socket.
    let listener = TcpListener::bind(("127.0.0.1", ipc_port()))
        .map_err(|e| format!("could not bind IPC port {}: {e}", ipc_port()))?;
    listener.set_nonblocking(false).map_err(|e| e.to_string())?;

    println!("=== supervising trainer ===");
    let t0 = Instant::now();
    let mut trainer = Trainer::spawn(&script)?;

    // Drain the child's stderr on a thread so a full pipe can never deadlock it.
    if let Some(err) = trainer.child.stderr.take() {
        std::thread::spawn(move || {
            for line in BufReader::new(err).lines().map_while(Result::ok) {
                if !line.contains("UserWarning") && !line.contains("_conversion_method") {
                    eprintln!("  [trainer] {line}");
                }
            }
        });
    }
    if let Some(out) = trainer.child.stdout.take() {
        std::thread::spawn(move || {
            for line in BufReader::new(out).lines().map_while(Result::ok) {
                println!("  [trainer] {line}");
            }
        });
    }

    let (mut sock, _) = listener.accept().map_err(|e| format!("accept: {e}"))?;
    sock.set_read_timeout(Some(Duration::from_secs(180))).map_err(|e| e.to_string())?;
    println!("  trainer connected in {:?}", t0.elapsed());

    // One training step, requested by the supervisor and executed by Python.
    let req = serde_json::json!({ "op": "train_step", "layers": 4, "hidden": 256 });
    send_frame(&mut sock, req.to_string().as_bytes()).map_err(|e| format!("send: {e}"))?;

    let raw = recv_frame(&mut sock).map_err(|e| format!("recv: {e}"))?;
    let resp: serde_json::Value = serde_json::from_slice(&raw).map_err(|e| format!("bad response: {e}"))?;

    println!();
    println!("=== result ===");
    println!("  loss           : {}", resp["loss"]);
    println!("  grad_norm      : {}", resp["grad_norm"]);
    println!("  params         : {}", resp["params"]);
    println!("  torch          : {}", resp["torch"]);
    println!("  device         : {}", resp["device"]);
    println!("  step wall time : {} ms", resp["step_ms"]);

    send_frame(&mut sock, b"{\"op\":\"shutdown\"}").ok();
    let code = trainer.child.wait().map_err(|e| e.to_string())?;
    println!("  trainer exited : {code}");
    println!("  total elapsed  : {:?}", t0.elapsed());

    let ok =
        resp["loss"].as_f64().is_some_and(|v| v.is_finite()) && resp["grad_norm"].as_f64().is_some_and(|v| v > 0.0);
    if !ok {
        return Err("trainer returned a non-finite loss or a zero gradient".into());
    }
    Ok(())
}

// ─────────────────────── orchestrator agent ───────────────────────

/// Join an orchestrator and stay joined.
///
/// Set by SIGTERM, SIGINT or the stop file, read everywhere that can act on it.
///
/// A handler may only touch async-signal-safe state, so it sets this and
/// nothing else. Everything that matters - stopping the trainer, saying
/// goodbye - happens back on a normal thread, which is also the only place it
/// is safe to make an HTTP request from.
static SHUTDOWN: OnceLock<Arc<AtomicBool>> = OnceLock::new();
static WATCH_SHUTDOWN: OnceLock<()> = OnceLock::new();
/// The agent's guards, for the one stop that has to reach them from anywhere:
/// a trainer that outlives SIGKILL (W30).
static GUARDS: OnceLock<Arc<guard::Guard>> = OnceLock::new();

fn shutdown_flag() -> &'static Arc<AtomicBool> {
    SHUTDOWN.get_or_init(|| Arc::new(AtomicBool::new(false)))
}

/// Whether this machine has been asked to stop.
pub fn shutting_down() -> bool {
    shutdown_flag().load(Ordering::Relaxed)
}

/// Listen for the signals and stop file that mean "stop", so the pool hears about it.
///
/// D23. Before this the supervisor had no handler at all, so `systemctl stop`,
/// a closing lid, a power cut and a crash were one event to the orchestrator:
/// silence. The default disposition for SIGTERM terminates the process without
/// unwinding, so even the `Drop` that kills the trainer did not run - the card
/// was left held by an orphan.
///
/// Failing to register is a warning and not an error. A worker that cannot
/// listen for a signal still works; it just departs the old way, which is the
/// way every worker departed until now.
fn watch_for_shutdown() {
    watch_for_shutdown_at(stop_request(std::process::id()));
    // A release this agent aligned to on Windows is a new process: whoever
    // started the first still asks that pid to stop (the desktop app does).
    if started_as() != std::process::id() {
        watch_for_shutdown_at(stop_request(started_as()));
    }
}

/// The pid this agent was started as: `DSCP_STARTED_AS`, which an agent
/// aligning to the pool's release on Windows passes on, or its own.
pub(crate) fn started_as() -> u32 {
    std::env::var("DSCP_STARTED_AS").ok().and_then(|p| p.parse().ok()).unwrap_or_else(std::process::id)
}

/// Where the desktop app asks the agent it started to stop, on Windows, which
/// has no TERM to send. Named by the agent's pid: a service's agent in the
/// same home is not asked, and a file left by an earlier run names another
/// process, so nothing has to be deleted at start, where a request made in
/// that moment would have been deleted with it.
fn stop_request(pid: u32) -> PathBuf {
    home().join(format!("agent-stop-{pid}"))
}

/// The same, with the file named. The signal handlers are registered once;
/// each file named gets a watcher of its own, once.
fn watch_for_shutdown_at(stop: PathBuf) {
    WATCH_SHUTDOWN.get_or_init(|| {
        for signal in [signal_hook::consts::SIGTERM, signal_hook::consts::SIGINT] {
            if let Err(e) = signal_hook::flag::register(signal, Arc::clone(shutdown_flag())) {
                warn!("  could not listen for signal {signal}: {e}");
            }
        }
    });
    static WATCHED: Mutex<Vec<PathBuf>> = Mutex::new(Vec::new());
    let Ok(mut watched) = WATCHED.lock() else { return };
    if watched.contains(&stop) {
        return;
    }
    watched.push(stop.clone());
    {
        let flag = Arc::clone(shutdown_flag());
        thread::spawn(move || loop {
            if stop.exists() {
                let _ = std::fs::remove_file(&stop);
                flag.store(true, Ordering::Relaxed);
                return;
            }
            thread::sleep(Duration::from_secs(1));
        });
    }
}

/// What the pool runs, pinned.
///
/// D14 asks whether two peers computing the same thing agree to within a
/// measured tolerance, and Spike 8 calibrated that tolerance against one pair
/// of builds. The answer is only meaningful if both sides run the same
/// operators, which is what a version fixes. `provision` used to `pip install
/// torch` with no version at all, and to early-return "runtime already
/// provisioned" whenever any torch imported, so two machines set up a month
/// apart silently ran different builds and both reported themselves ready.
/// DEPLOYMENT.md asserted the opposite.
const TORCH_VERSION: &str = "2.13.0";
const TRANSFORMERS_VERSION: &str = "5.8.1";
const SAFETENSORS_VERSION: &str = "0.8.0";
const BITSANDBYTES_VERSION: &str = "0.49.0";
const ACCELERATE_VERSION: &str = "1.14.0";
/// What the data plane is sealed with (`daemon/net/wire.py`, `Seal`). The
/// coordinator's runtime pins the same one (`coordinator.rs`).
const CRYPTOGRAPHY_VERSION: &str = "50.0.2";
/// What a job's `hf:` dataset is streamed with (`daemon/data/source.py`).
const DATASETS_VERSION: &str = "5.1.0";

/// What reads a stranger's bytes, each by one name, for `worker/fuzz`
/// (`scripts/ops/fuzz_rust.sh`). Whatever arrives, each must come back: a
/// panic is the finding.
#[cfg(fuzzing)]
pub mod fuzzing {
    pub use crate::peer::fuzz as file;
    pub use crate::pin::fuzz as certificate;
    pub use crate::pool::{fuzz_link as link, fuzz_word as word};
    pub use crate::probe::fuzz as hello;
    pub use crate::vote::fuzz as ballot;
}

/// `DSCP_LOG_TO`: this process's output into that file, opened by itself.
///
/// A LaunchAgent names its log this way rather than as `StandardOutPath`:
/// launchd opens that as itself, and macOS keeps it off an external drive
/// whatever the program may do there (exit 78 on a MacBook Air with Full Disk
/// Access granted to the program, 2026-11-07). A log that cannot be opened is
/// an exit, 73, so the job that asked for it is seen to fail.
fn log_to_file_if_asked() {
    #[cfg(unix)]
    if let Some(path) = std::env::var_os("DSCP_LOG_TO").filter(|p| !p.is_empty()) {
        use std::os::unix::io::AsRawFd;
        match std::fs::OpenOptions::new().create(true).append(true).open(&path) {
            // SAFETY: dup2 onto this process's own stdout and stderr; the
            // file stays open through them once `f` is dropped.
            Ok(f) => unsafe {
                libc::dup2(f.as_raw_fd(), 1);
                libc::dup2(f.as_raw_fd(), 2);
            },
            Err(e) => {
                eprintln!("cannot open the log {}: {e}", Path::new(&path).display());
                std::process::exit(73);
            }
        }
    }
}

fn main() {
    log_to_file_if_asked();
    host::confine_to_card();
    let arg = std::env::args().nth(1).unwrap_or_default();
    let result = match arg.as_str() {
        // A doctor that prints BLOCKED and exits zero is worse than no doctor:
        // `dscp-worker doctor && dscp-worker provision` sails straight past it,
        // and so does every setup script anyone writes around this.
        "version" | "--version" | "-V" => {
            println!("dscp-worker {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        "doctor" if std::env::args().any(|a| a == "--fix") => doctor_fix(),
        "doctor" => {
            if doctor().ok {
                Ok(())
            } else {
                Err("this machine cannot run a job yet; see the verdict above".to_string())
            }
        }
        // O5. What this machine hashes to, and each component that went into it.
        //
        // Its own subcommand rather than a line inside `doctor`, because the
        // measurement is "run this, perturb the machine, run it again" and a
        // verdict wrapped around forty lines of readiness output is one nobody
        // can diff.
        "identity" => show_identity(),
        // Which interfaces this machine has, which it would advertise, and which
        // a cable would be reached through.
        "net" => show_network(),
        "provision" => provision(),
        "run" => run(),
        // `--detach`: start it again with no window, and return (what a
        // Windows login starts, `login.rs`).
        "agent" if std::env::args().nth(2).as_deref() == Some("--detach") => {
            login::detach_from(&["agent"], &std::env::args().skip(3).collect::<Vec<_>>(), "agent.log")
        }
        "agent" => agent(),
        // Join a pool from the link or code its owner handed over (D36).
        "join" => pool::join(&std::env::args().skip(2).collect::<Vec<_>>()),
        // The pool this network leads to, proven, for the desktop app to show (S4).
        "discover" => pool::discover(&std::env::args().skip(2).collect::<Vec<_>>()),
        // Go to a stand-in a person put there, which nobody voted for (D37).
        "follow" => pool::follow(&home(), &std::env::args().skip(2).collect::<Vec<_>>()),
        // This machine as the pool's coordinator (D36): the orchestrator and
        // its web page, from what this binary carries. Arguments after the
        // word go to `daemon.coordinator`; `coordinator secrets` prints what a
        // joining machine needs.
        "coordinator" => coordinator::run(&std::env::args().skip(2).collect::<Vec<_>>()),
        // Units that keep the coordinator, its backup and its snapshot running.
        "service" => service::run(&std::env::args().skip(2).collect::<Vec<_>>()),
        "pause" => set_paused(true),
        "resume" => set_paused(false),
        "status" => show_status(std::env::args().nth(2).as_deref() == Some("--json")),
        // What is kept where, what it costs and what may be cleared (D37).
        "storage" => storage::run(
            &home(),
            |path| disk_free_gb(path).map(|(free, _)| (free * 1e9) as u64),
            &std::env::args().skip(2).collect::<Vec<_>>(),
        ),
        // `upgrade v0.2.0` pins a version; with no argument it takes the latest.
        // Either way the signature decides whether it is applied.
        "upgrade" => release::upgrade(std::env::args().nth(2).as_deref()),
        _ => {
            eprintln!(
                "usage: dscp <version|doctor [--fix]|identity|net|provision|run|join <link>|discover [--json]|follow <machine>|off|agent|coordinator [invite|key|link|secrets|backup|snapshot|takeover|upgrade]|service <install|uninstall> [--coordinator]|pause|resume|status [--json]|storage [--json]|upgrade [version]>"
            );
            std::process::exit(2);
        }
    };
    if let Err(e) = result {
        error!("\nFAIL: {e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_request_that_cannot_reach_the_trainer_is_refused_and_the_next_asked_for() {
        // The write failed, the supervisor gave up, and the trainer waited for
        // a file that never came: the stage asked for nothing again, and the
        // client waited out its timeout (serving review, 2026-11-08).
        let inbox = std::env::temp_dir().join(format!("dscp-carry-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&inbox);
        let mut asked = 0;
        let mut told: Vec<serde_json::Value> = Vec::new();
        carry_with(
            || {
                asked += 1;
                if asked == 2 {
                    // The disk is back.
                    std::fs::create_dir_all(&inbox).unwrap();
                }
                Ok((Some(serde_json::json!({"id": format!("r{asked}")})), "running".into()))
            },
            |said| {
                told.extend_from_slice(said);
                Ok(())
            },
            "j1",
            &inbox,
            || false,
            Duration::ZERO,
        );
        assert_eq!(asked, 2);
        assert_eq!(told.len(), 1, "{told:?}");
        assert_eq!((told[0]["event"].as_str(), told[0]["request"].as_str()), (Some("answered"), Some("r1")));
        assert_eq!(told[0]["status"], 503);
        let got: serde_json::Value = serde_json::from_slice(&std::fs::read(inbox.join("next.json")).unwrap()).unwrap();
        assert_eq!(got["id"], "r2");
        std::fs::remove_dir_all(&inbox).unwrap();
    }

    #[test]
    fn a_windows_battery_flag_says_whether_there_is_one() {
        // 128 is "no system battery" (node-b's desktop twin), 255 "cannot tell".
        assert_eq!(windows_battery(128), Some(false));
        assert_eq!(windows_battery(255), None);
        assert_eq!(windows_battery(0), Some(true));
        assert_eq!(windows_battery(8), Some(true));
    }

    #[test]
    fn a_disk_too_small_for_the_runtime_says_so_with_the_app_s_free_space_button() {
        let short = runtime_room(Some(3.1)).expect("3 GB is short of a staged build");
        assert_eq!(short.code, "runtime-no-room");
        assert_eq!(short.action, "free-space");
        assert!(short.sentence.contains("3.1 GB") && short.sentence.contains("12 GB"), "{}", short.sentence);
        assert!(short.remedy.contains("dscp storage move"), "{}", short.remedy);
        assert!(runtime_room(Some(40.0)).is_none());
        // A disk this program cannot measure is not called full.
        assert!(runtime_room(None).is_none());
    }

    #[test]
    fn a_fetch_that_stopped_part_way_is_fetched_again() {
        // D113. node-b's fetch of SmolLM2-360M stopped when its job ended,
        // leaving the config and tokenizer files and no weights; the next job
        // found the folder, skipped the fetch, and failed with "no file named
        // model.safetensors" (2026-11-09).
        let root = std::env::temp_dir().join(format!("dscp-needs-fetch-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let dir = root.join("m");
        assert!(needs_fetch(&dir), "no folder");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), "{}").unwrap();
        std::fs::write(dir.join("merges.txt"), "").unwrap();
        assert!(needs_fetch(&dir), "the small files and no weights");
        std::fs::write(dir.join("model.safetensors.part"), "x").unwrap();
        assert!(needs_fetch(&dir), "a download under way");
        std::fs::remove_file(dir.join("model.safetensors.part")).unwrap();
        std::fs::write(dir.join("model.safetensors"), "x").unwrap();
        assert!(!needs_fetch(&dir), "weights placed by hand, with no manifest");
        // Sharded: every shard the index names, or it is not all here.
        std::fs::remove_file(dir.join("model.safetensors")).unwrap();
        let index =
            r#"{"weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}}"#;
        std::fs::write(dir.join("model.safetensors.index.json"), index).unwrap();
        std::fs::write(dir.join("model-00001-of-00002.safetensors"), "x").unwrap();
        assert!(needs_fetch(&dir), "one shard of two");
        std::fs::write(dir.join("model-00002-of-00002.safetensors"), "x").unwrap();
        assert!(!needs_fetch(&dir), "both shards");
        // A shard gone from a finished fetch is fetched again too.
        std::fs::remove_file(dir.join("model-00002-of-00002.safetensors")).unwrap();
        std::fs::write(dir.join("manifest.json"), "{}").unwrap();
        assert!(needs_fetch(&dir), "a finished fetch missing a shard");
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn a_hub_id_finds_the_copy_kept_under_its_basename() {
        let root = std::env::temp_dir().join(format!("dscp-models-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        // Nothing here: the Hub id's own path, which is where it is fetched to.
        assert_eq!(local_model_dir_in(&root, "HuggingFaceTB/SmolLM2-360M"), root.join("HuggingFaceTB/SmolLM2-360M"));
        std::fs::create_dir_all(root.join("SmolLM2-360M")).unwrap();
        assert_eq!(local_model_dir_in(&root, "HuggingFaceTB/SmolLM2-360M"), root.join("SmolLM2-360M"));
        assert_eq!(local_model_dir_in(&root, "SmolLM2-360M"), root.join("SmolLM2-360M"));
        // A copy under the Hub id's own path is the one used.
        std::fs::create_dir_all(root.join("HuggingFaceTB/SmolLM2-360M")).unwrap();
        assert_eq!(local_model_dir_in(&root, "HuggingFaceTB/SmolLM2-360M"), root.join("HuggingFaceTB/SmolLM2-360M"));
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn a_coordinator_restarting_does_not_end_the_agent() {
        // Unreachable, timed out or busy: asked again at the next poll.
        assert!(!register_ends_agent(false, false));
        // What another try cannot mend.
        assert!(register_ends_agent(true, false));
        assert!(register_ends_agent(false, true));
    }

    #[test]
    fn the_log_repeats_what_is_said_not_every_step_and_token() {
        let mut echo = Echo::default();
        let t = Instant::now();
        let step = r#"{"event": "step", "job_id": "j", "step": 4, "loss": 2.1}"#;
        assert!(echo.wants(step, t), "the first step");
        assert!(!echo.wants(step, t + Duration::from_secs(1)));
        assert!(echo.wants(step, t + ECHO_STEP_EVERY), "then one every so often");
        assert!(!echo.wants(r#"{"event": "token", "request": "r", "text": "the"}"#, t));
        assert!(echo.wants(r#"{"event": "sync", "step": 9}"#, t));
        assert!(echo.wants("Traceback (most recent call last):", t));
        assert!(echo.wants("{not json", t));
    }

    #[test]
    fn a_trainer_line_that_is_not_utf8_costs_a_character_not_the_run() {
        let out: &[u8] = b"{\"event\":\"step\"}\r\ncaf\xe9 au lait\n{\"event\":\"done\"}\n";
        // What the loop read with before, which ended the run at the second line.
        assert!(BufReader::new(out).lines().nth(1).is_some_and(|l| l.is_err()));
        let lines: Vec<String> = trainer_lines(out).collect();
        assert_eq!(lines.len(), 3, "{lines:?}");
        assert_eq!(lines[0], "{\"event\":\"step\"}");
        assert!(lines[1].starts_with("caf") && lines[1].ends_with(" au lait"), "{}", lines[1]);
        assert_eq!(lines[2], "{\"event\":\"done\"}");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_child_started_with_dies_with_us_is_stopped_when_its_starter_goes() {
        let started = thread::spawn(|| {
            let mut cmd = Command::new("sleep");
            cmd.arg("30");
            dies_with_us(&mut cmd);
            cmd.spawn().unwrap()
        });
        let mut child = started.join().unwrap();
        let until = Instant::now() + Duration::from_secs(5);
        let status = loop {
            if let Some(status) = child.try_wait().unwrap() {
                break Some(status);
            }
            if Instant::now() > until {
                let _ = child.kill();
                break None;
            }
            thread::sleep(Duration::from_millis(50));
        };
        use std::os::unix::process::ExitStatusExt;
        assert_eq!(status.and_then(|s| s.signal()), Some(libc::SIGTERM));
    }

    #[test]
    fn a_trainers_last_words_are_sent_until_they_land() {
        let done = vec![serde_json::json!({"event": "step"}), serde_json::json!({"event": "done"})];
        let fail_then_land = |fails: usize| {
            let mut tries = 0;
            let mut batch = done.clone();
            send_last(
                &mut batch,
                |b| {
                    tries += 1;
                    if tries > fails {
                        b.clear();
                    }
                },
                Duration::from_secs(5),
                Duration::from_millis(1),
                || false,
            );
            (tries, batch.is_empty())
        };
        assert_eq!(fail_then_land(0), (1, true));
        assert_eq!(fail_then_land(3), (4, true));

        // Anything else is tried once, as before: a step lost at the end costs
        // a point on a chart, not the job.
        let mut tries = 0;
        let mut steps = vec![serde_json::json!({"event": "step"})];
        send_last(&mut steps, |_| tries += 1, Duration::from_secs(5), Duration::from_millis(1), || false);
        assert_eq!(tries, 1);

        // And never for longer than it is given.
        let began = Instant::now();
        let mut tries = 0;
        let mut batch = done.clone();
        send_last(&mut batch, |_| tries += 1, Duration::from_millis(50), Duration::from_millis(10), || false);
        assert!(began.elapsed() < Duration::from_millis(500), "{:?}", began.elapsed());
        assert!((2..=4).contains(&tries), "{tries}");

        // Nor past a shutdown.
        let mut tries = 0;
        let mut batch = done.clone();
        send_last(&mut batch, |_| tries += 1, Duration::from_secs(5), Duration::from_millis(1), || true);
        assert_eq!(tries, 1);
    }

    #[test]
    fn the_link_keys_are_never_on_the_trainers_command_line() {
        let mut cmd = Command::new("python3");
        cmd.arg("trainer.py");
        hand_link_keys(&mut cmd, "up-key", "down-key");
        assert!(cmd.get_args().all(|a| !a.to_string_lossy().contains("-key")));
        let env: Vec<_> = cmd.get_envs().collect();
        assert_eq!(
            env,
            [
                (std::ffi::OsStr::new("DSCP_LINK_DOWN"), Some(std::ffi::OsStr::new("down-key"))),
                (std::ffi::OsStr::new("DSCP_LINK_UP"), Some(std::ffi::OsStr::new("up-key"))),
            ]
        );

        let mut first = Command::new("python3");
        hand_link_keys(&mut first, "", "down-key");
        assert_eq!(first.get_envs().count(), 1);
    }

    #[test]
    fn anchor_suggestion_needs_a_desktop_wire_and_three_days() {
        #[derive(serde::Deserialize)]
        struct Case {
            name: String,
            has_battery: Option<bool>,
            wired: bool,
            uptime_s: Option<u64>,
            expected: bool,
        }
        #[derive(serde::Deserialize)]
        struct Rules {
            anchor_uptime_s: u64,
            cases: Vec<Case>,
        }
        let rules: Rules = serde_json::from_str(include_str!("../../daemon/roles.json")).unwrap();
        assert_eq!(rules.anchor_uptime_s, anchor_uptime_s());
        for case in rules.cases {
            assert_eq!(anchor_candidate(case.has_battery, case.wired, case.uptime_s), case.expected, "{}", case.name);
        }
    }

    fn doctor_reach_record(name: &str, body: Option<&str>) -> Option<bool> {
        let dir = std::env::temp_dir().join(format!("dscp-doctor-reach-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        if let Some(body) = body {
            std::fs::write(status::file(&dir), body).unwrap();
        }
        let result = peer_reached_port_in(&dir);
        std::fs::remove_dir_all(&dir).unwrap();
        result
    }

    #[test]
    fn doctor_says_yes_after_a_successful_dial_back() {
        assert_eq!(doctor_reach_record("yes", Some(r#"{"reach_checked": true, "problems": []}"#)), Some(true));
    }

    #[test]
    fn doctor_says_no_for_either_closed_port_problem() {
        for code in ["port-closed", "port-closed-on", "behind-nat", "wsl-nat"] {
            let body = format!(r#"{{"reach_checked": false, "problems": [{{"code": "{code}"}}]}}"#);
            assert_eq!(doctor_reach_record(code, Some(&body)), Some(false), "{code}");
        }
    }

    #[test]
    fn doctor_says_unknown_without_a_dial_back_record() {
        assert_eq!(doctor_reach_record("untested", Some(r#"{"problems": []}"#)), None);
        assert_eq!(doctor_reach_record("missing", None), None);
    }

    #[test]
    fn a_pool_named_by_address_is_waited_for_until_something_listens() {
        let open = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = open.local_addr().unwrap().port();
        assert!(answers(&format!("http://127.0.0.1:{port}")));
        assert!(answers(&format!("http://localhost:{port}")));
        drop(open);
        // A port let go of can be taken at once by another test, or by a pool
        // running on this machine, and then it answers: verify failed so on
        // 2026-11-09. One of a few fresh ports nobody holds is enough.
        let closed = (0..5).any(|_| {
            let held = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let port = held.local_addr().unwrap().port();
            drop(held);
            !answers(&format!("http://127.0.0.1:{port}"))
        });
        assert!(closed, "every port let go of was answered");
    }

    #[test]
    fn no_name_is_resolved_through_glibc() {
        // The release binary is static, and static glibc segfaults on the first
        // getaddrinfo (`Cargo.toml`). A debug build links glibc dynamically, so
        // no other test here can see it: the rule is checked in the source.
        let banned = [["to_socket", "_addrs"].concat(), ["ToSocket", "Addrs"].concat(), ["lookup", "_host"].concat()];
        for entry in std::fs::read_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/src")).unwrap() {
            let path = entry.unwrap().path();
            let text = std::fs::read_to_string(&path).unwrap_or_default();
            for word in &banned {
                assert!(
                    !text.contains(word.as_str()),
                    "{} uses {word}; resolve with client::resolve_all",
                    path.display()
                );
            }
        }
    }

    #[test]
    fn a_port_the_pool_could_not_open_is_said_with_the_command() {
        assert!(reach_verdict(&[(47599, true), (47600, true)], "x").is_none());
        let p = reach_verdict(&[(47599, false), (47600, false)], "sudo ufw allow 47599:47620/tcp")
            .expect("two closed ports are a problem");
        assert_eq!(p.code, "port-closed");
        assert!(p.sentence.contains("port 47599 and 47600"), "{}", p.sentence);
        assert_eq!(p.remedy, "sudo ufw allow 47599:47620/tcp");
        // One open and one closed is still a machine a stage cannot listen on.
        let p = reach_verdict(&[(47599, true), (47600, false)], "x").unwrap();
        assert!(p.sentence.contains("port 47600:"), "{}", p.sentence);
        // And whatever firewall this machine has, the remedy names the range.
        assert!(firewall_command().contains("47599") && firewall_command().contains("47620"));
    }

    #[test]
    fn a_coordinators_firewall_command_opens_the_udp_its_discovery_needs() {
        let udp = [47615, 5353];
        assert_eq!(
            firewall_text(Some("ufw"), &udp),
            "sudo ufw allow 47599:47620/tcp && sudo ufw allow 47615/udp && sudo ufw allow 5353/udp"
        );
        assert_eq!(
            firewall_text(Some("firewalld"), &udp),
            "sudo firewall-cmd --permanent --add-port=47599-47620/tcp --add-port=47615/udp \
             --add-port=5353/udp && sudo firewall-cmd --reload"
        );
        assert!(firewall_text(None, &udp).contains("UDP 47615 and 5353"));
        // A worker's is the TCP block alone.
        assert_eq!(firewall_text(Some("ufw"), &[]), "sudo ufw allow 47599:47620/tcp");
    }

    #[test]
    fn a_machine_behind_a_router_is_not_told_to_open_its_firewall() {
        let own: Vec<IpAddr> = vec!["192.168.1.20".parse().unwrap(), "100.64.0.7".parse().unwrap()];
        let shut = || reach_verdict(&[(47599, false), (47600, false)], "sudo ufw allow 47599:47620/tcp");
        // The pool dialled the router, which answers for this machine.
        let p = behind_nat(shut(), &["203.0.113.9".into()], &own, false).unwrap();
        assert_eq!(p.code, "behind-nat");
        assert!(p.sentence.contains("203.0.113.9") && !p.remedy.contains("ufw"), "{}", p.lines());
        // Its own address, as uvicorn writes an IPv4 one on a dual-stack socket.
        assert_eq!(behind_nat(shut(), &["::ffff:192.168.1.20".into()], &own, false).unwrap().code, "port-closed");
        // An older pool that says nothing of where it dialled.
        assert_eq!(behind_nat(shut(), &[], &own, false).unwrap().code, "port-closed");
        // Under WSL's NAT, whatever the pool saw: the remedy is in Windows (S9).
        assert_eq!(behind_nat(shut(), &["203.0.113.9".into()], &own, true).unwrap().code, "wsl-nat");
        assert_eq!(behind_nat(shut(), &[], &own, true).unwrap().code, "wsl-nat");
        assert!(is_wsl("5.15.167.4-microsoft-standard-WSL2"));
        assert!(!is_wsl("6.12.8-arch1-1"));
        assert!(behind_nat(None, &["203.0.113.9".into()], &own, true).is_none());
    }

    #[test]
    fn an_address_the_pool_could_not_reach_is_named_beside_the_one_it_could() {
        let wire = ("10.0.0.5 (enp3s0)".to_string(), vec![(47599, true), (47600, true)]);
        let air = ("10.0.1.5 (wlan0)".to_string(), vec![(47599, false), (47600, false)]);
        assert!(reach_round(std::slice::from_ref(&wire), "x").is_none());
        let p = reach_round(&[wire.clone(), air.clone()], "open it").expect("one address is closed");
        assert_eq!(p.code, "port-closed-on");
        assert!(p.sentence.contains("at 10.0.0.5 (enp3s0) and not at 10.0.1.5 (wlan0)"), "{}", p.sentence);
        assert!(p.sentence.contains("port 47599 and 47600:"), "{}", p.sentence);
        assert_eq!(p.remedy, "open it");
        // Closed at every address is the machine's own problem, as it was.
        let p = reach_round(&[air.clone(), air], "x").unwrap();
        assert_eq!(p.code, "port-closed");
    }

    #[test]
    fn a_job_that_is_over_does_not_wait_for_its_checkpoints() {
        // A pool that takes the connection and never answers: the upload
        // started before the cancel would hold `finish` for as long as the
        // client waits, which is what systemd's 90 s ran out on (2026-10-30).
        let silent = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", silent.local_addr().unwrap());
        let root = std::env::temp_dir().join(format!("dscp-over-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let checkpoint = |step: i64| {
            let path = root.join(format!("j-stage0.ckpt-{step}.safetensors"));
            std::fs::write(&path, b"weights").unwrap();
            (path.clone(), serde_json::json!({"path": path, "step": step, "checkpoint": true}))
        };
        let ended = Arc::new(AtomicBool::new(false));
        let mut checkpoints = Checkpoints::new(&base, "n", 2, "j", Arc::clone(&ended));
        let (_, sending) = checkpoint(10);
        checkpoints.held.push(sending);
        checkpoints.release();
        thread::sleep(Duration::from_millis(300));
        let (waiting, held) = checkpoint(20);
        checkpoints.held.push(held);

        ended.store(true, Ordering::Relaxed);
        let started = Instant::now();
        checkpoints.finish();
        assert!(started.elapsed() < Duration::from_secs(2), "waited {:?}", started.elapsed());
        assert!(!waiting.exists(), "a checkpoint of a job that is over is not kept");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_shutting_down_agent_does_not_wait_for_peer_sync() {
        let root = std::env::temp_dir().join(format!("dscp-peer-shutdown-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let mine = root.join("mine.safetensors");
        let want = root.join("want.safetensors");
        std::fs::write(&mine, b"weights").unwrap();
        let c = client::Client::new("http://127.0.0.1:9", "node1", 2, 47600).unwrap();

        let started = Instant::now();
        let res = carry_peer_with(&c, "job1", 1, &mine, &want, || true);
        assert!(!res);
        assert!(started.elapsed() < Duration::from_millis(100), "waited {:?}", started.elapsed());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn what_a_job_that_ended_while_this_machine_was_off_left_is_cleared() {
        let dir = std::env::temp_dir().join(format!("dscp-sweep-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let names = [
            "gone-stage1.global-4.safetensors",
            "gone-stage1.rng.json",
            "gone-stage3.optim.safetensors",
            "gone-eval.json",
            "solo-resume.safetensors",
            "solo-resume.part",
            "live-stage0.global-2.safetensors",
            "live-stage0.rng.json",
            "other-stage2.rng.json",
            "gone-stage1x.safetensors",
        ];
        for n in names {
            std::fs::write(dir.join(n), b"x").unwrap();
        }
        let asked = std::cell::RefCell::new(Vec::new());
        let swept = sweep_ended(&dir, |job| {
            asked.borrow_mut().push(job.to_string());
            match job {
                "gone" => Some("cancelled".into()),
                "solo" => Some("failed".into()),
                "live" => Some("running".into()),
                _ => None,
            }
        });
        assert_eq!(swept, ["gone", "solo"]);
        // Asked once a job, and never for what is not a stage's file.
        assert_eq!(*asked.borrow(), ["gone", "live", "other", "solo"]);
        let mut left: Vec<String> =
            std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.file_name().to_string_lossy().into()).collect();
        left.sort();
        assert_eq!(
            left,
            [
                "gone-eval.json",
                "gone-stage1x.safetensors",
                "live-stage0.global-2.safetensors",
                "live-stage0.rng.json",
                "other-stage2.rng.json",
            ]
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn only_a_python_the_locked_packages_install_on_is_built_on() {
        assert!(supported_python("Python 3.12.15\n"));
        assert!(supported_python("Python 3.10.0"));
        assert!(supported_python("Python 3.14.1"));
        assert!(!supported_python("Python 3.9.6"), "a Mac's own");
        assert!(!supported_python("Python 3.15.0"));
        assert!(!supported_python("Python 2.7.18"));
        assert!(!supported_python(""));
    }

    #[test]
    fn a_stage_leaves_behind_only_what_a_later_run_reads() {
        let dir = std::env::temp_dir().join(format!("dscp-stage-files-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let names = [
            "j-resume.safetensors",
            "j-resume.optim.safetensors",
            // What a resume fetch that gave up kept (`fetch_kept`).
            "j-resume.part",
            "j-resume.optim.part",
            "j-stage1.ckpt-40.safetensors",
            "j-stage1.ckpt-40.optim.safetensors",
            "j-stage1.sync-3.safetensors",
            "j-stage1.global-4.safetensors",
            "j-stage1.rng.json",
            "j-stage1.safetensors",
            "j-stage1.optim.safetensors",
            "j-stage10.ckpt-40.safetensors",
            "j-stage0.ckpt-40.safetensors",
            "k-stage1.ckpt-40.safetensors",
            "j-eval.json",
        ];
        for n in names {
            std::fs::write(dir.join(n), b"x").unwrap();
        }
        let left = || {
            let mut v: Vec<String> =
                std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.file_name().to_string_lossy().into()).collect();
            v.sort();
            v
        };
        // A run that stopped short: hibernated, yielded, the machine shut down.
        clear_stage_files(&dir, "j", 1, false);
        assert_eq!(
            left(),
            [
                "j-eval.json",
                "j-stage0.ckpt-40.safetensors",
                "j-stage1.global-4.safetensors",
                "j-stage1.optim.safetensors",
                "j-stage1.rng.json",
                "j-stage1.safetensors",
                "j-stage10.ckpt-40.safetensors",
                "k-stage1.ckpt-40.safetensors",
            ]
        );
        // And one whose finished weights were delivered, or that the orchestrator ended.
        clear_stage_files(&dir, "j", 1, true);
        assert_eq!(
            left(),
            [
                "j-eval.json",
                "j-stage0.ckpt-40.safetensors",
                "j-stage10.ckpt-40.safetensors",
                "k-stage1.ckpt-40.safetensors"
            ]
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn a_child_waited_on_is_stopped_when_the_agent_stops_or_its_time_is_up() {
        // A model fetch, an eval and a verifier were waited on with nothing
        // watching for a stop, so each ran on to its end (W17), and a verifier
        // that hung blocked the agent for good (W18).
        let mut fetch = Command::new("sleep").arg("30").spawn().unwrap();
        let began = Instant::now();
        let asked = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&asked);
        thread::spawn(move || {
            thread::sleep(Duration::from_millis(300));
            flag.store(true, Ordering::Relaxed);
        });
        assert!(wait_unless(&mut fetch, || asked.load(Ordering::Relaxed)).unwrap_err().contains("shutdown"));
        assert!(began.elapsed() < Duration::from_secs(5), "{:?}", began.elapsed());

        for (until, asked) in [(Some(Instant::now() + Duration::from_millis(300)), false), (None, true)] {
            let mut card = Command::new("sleep").arg("30").spawn().unwrap();
            let gone = Arc::new(AtomicBool::new(false));
            let began = Instant::now();
            stop_when(card.id(), "job", &gone, until, move || asked);
            let status = card.wait().unwrap();
            gone.store(true, Ordering::Relaxed);
            assert!(!status.success());
            assert!(began.elapsed() < TRAINER_TERM_GRACE, "stopped by TERM, at {:?}", began.elapsed());
        }
        // And one that ends first is left alone.
        let mut quick = Command::new("true").spawn().unwrap();
        let gone = Arc::new(AtomicBool::new(false));
        stop_when(quick.id(), "job", &gone, None, || false);
        assert!(quick.wait().unwrap().success());
        gone.store(true, Ordering::Relaxed);
    }

    #[test]
    fn a_runtime_off_the_pins_is_rebuilt() {
        let both = format!("torch {TORCH_VERSION}+cu126\ntransformers {TRANSFORMERS_VERSION}\n");
        assert_eq!(stale_against_pins(&both), None);
        let old = format!("torch 2.12.1+cu126\ntransformers {TRANSFORMERS_VERSION}\n");
        let why = stale_against_pins(&old).unwrap();
        assert!(why.contains("torch 2.12.1") && why.contains(TORCH_VERSION), "{why}");
        assert!(stale_against_pins("torch \ntransformers \n").unwrap().contains("torch none"));
        // A runtime that cannot say is rebuilt rather than trusted.
        assert!(stale_against_pins("").is_some());
    }

    #[test]
    fn a_gated_model_reaches_the_status() {
        // As `daemon/problems.py` writes it.
        let said = r#"{"code": "model-gated", "kind": "one-action", "sentence": "org/x is gated.", "remedy": "Set HF_TOKEN."}"#;
        let p = fetch_problem(said).unwrap();
        assert_eq!((p.code.as_str(), p.remedy.as_str()), ("model-gated", "Set HF_TOKEN."));
        assert!(fetch_problem(r#"{"code": "disk-low", "kind": "x", "sentence": "s", "remedy": ""}"#).is_none());
        assert!(fetch_problem("not json").is_none());
    }

    #[test]
    fn a_failed_build_says_why_and_is_kept() {
        let lines = |s: &str| s.lines().map(String::from).collect::<Vec<_>>();
        let (cause, again) = pip_cause(&lines(
            "Collecting torch\nERROR: Could not install packages due to an OSError: [Errno 28] No space left on device",
        ));
        assert!(cause.contains("disk filled") && !again, "{cause}");
        let (cause, again) = pip_cause(&lines(
            "WARNING: Retrying (Retry(total=4)) after connection broken by \
             'NewConnectionError(...)': /whl/cu126/torch/\nERROR: Could not find a version that satisfies",
        ));
        assert!(cause.contains("could not be reached") && again, "offline reads as no version found: {cause}");
        let (cause, again) =
            pip_cause(&lines("ERROR: Could not find a version that satisfies the requirement torch==9"));
        assert!(cause.contains("no build") && !again, "{cause}");
        let (cause, again) =
            pip_cause(&lines("ERROR: Exception:\nrequests.exceptions.ReadTimeoutError: Read timed out."));
        assert!(cause.contains("could not be reached") && again, "{cause}");
        let (cause, again) = pip_cause(&lines("ERROR: something new\n  hint: whatever"));
        assert_eq!((cause.as_str(), again), ("ERROR: something new", true));
        assert_eq!(pip_cause(&[]).0, "it said nothing");

        let root = std::env::temp_dir().join(format!("dscp-pip-log-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let log = root.join("logs/pip.log");
        let said: String = (0..100).map(|i| format!("line {i}\n")).collect();
        let tail = drain_pip(said.as_bytes(), &log);
        assert_eq!(tail.len(), PIP_TAIL);
        assert_eq!(tail.last().unwrap(), "line 99");
        drain_pip("again\n".as_bytes(), &log);
        let kept = std::fs::read_to_string(&log).unwrap();
        assert!(kept.starts_with("line 0\n") && kept.ends_with("line 99\nagain\n"), "appended, not replaced");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_macs_uptime_and_sleep_are_read_from_what_it_prints() {
        // A MacBook Air on macOS 26, 2026-11-07.
        assert_eq!(
            mac_boot_second("{ sec = 1792286024, usec = 270429 } Sun Oct 18 06:58:44 2026\n"),
            Some(1_792_286_024)
        );
        assert_eq!(mac_boot_second("garbage"), None);
        let pmset =
            " Sleep On Power Button 1\n sleep                1 (sleep prevented by powerd)\n displaysleep         2\n";
        assert_eq!(mac_sleeps(pmset), Some(true));
        assert_eq!(mac_sleeps(" sleep                0\n"), Some(false));
        assert_eq!(mac_sleeps(" displaysleep 2\n"), None, "the display is not the machine");
    }

    #[test]
    fn a_build_that_keeps_failing_is_tried_less_and_less_often() {
        let mins: Vec<u64> = (1..=9).map(|n| build_backoff(n).as_secs() / 60).collect();
        assert_eq!(mins, [10, 20, 40, 80, 160, 320, 360, 360, 360]);
    }

    #[test]
    fn a_runtime_without_pip_is_given_it_rather_than_retried() {
        // node-c, 2026-11-05: its runtime had no pip, and every start spent
        // four attempts and 30 s of backoff on "No module named pip" as though
        // the network were down.
        let root = std::env::temp_dir().join(format!("dscp-no-pip-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let venv = root.join("v");
        let made = Command::new("python3").args(["-m", "venv", "--without-pip"]).arg(&venv).status();
        if !made.map(|s| s.success()).unwrap_or(false) {
            eprintln!("no python3 venv here; skipped");
            return;
        }
        let py = python_in(&venv);
        assert!(!has_pip(&py), "the venv was made without pip");

        ensure_pip(&py, &root).expect("ensurepip adds it");
        assert!(has_pip(&py));
        // And a missing pip is not a network fault to wait out.
        assert!(!pip_cause(&["/x/python3: No module named pip".to_string()]).1);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn pip_install_aborts_promptly_when_shutting_down() {
        let root = std::env::temp_dir().join(format!("dscp-pip-shutdown-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();

        let started = Instant::now();
        let res = pip_install_with(Path::new("python3"), &["nonexistent"], &root, || true);
        assert!(res.is_err());
        assert!(res.unwrap_err().contains("shutdown"));
        assert!(started.elapsed() < Duration::from_millis(100), "waited {:?}", started.elapsed());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn status_says_what_the_agent_is_doing_in_lines_not_the_document() {
        let v = serde_json::json!({
            "state": "training", "node_id": "lab0", "tier": 2, "version": "0.12.7",
            "orchestrator": "https://10.0.0.1:47616", "connected": true, "last_contact": 990,
            "gpu_name": "RTX 3060", "vram_free_gb": 6.09, "vram_total_gb": 6.44,
            "job": {"job_id": "15955223842d", "model": "SmolLM2-1.7B", "mode": "lora", "group": 1,
                    "stage": 0, "total_stages": 1, "layers": [0, 24]},
            "runtime_build": null, "interfaces": [{"addr": "192.168.1.81"}],
        });
        let shown = status_summary(&v, 1000);
        assert!(shown.starts_with("=== dscp status ===\n  state            : training\n"), "{shown}");
        assert!(shown.contains("  pool             : https://10.0.0.1:47616, heard 10s ago\n"), "{shown}");
        assert!(shown.contains("  gpu              : RTX 3060, 6.1 of 6.4 GB free at start\n"), "{shown}");
        assert!(
            shown.contains("  job              : 15955223842d SmolLM2-1.7B lora, group 1, stage 1 of 1, layers 0-24\n")
        );
        assert!(!shown.contains("runtime") && !shown.contains("192.168"), "{shown}");

        let v = serde_json::json!({
            "state": "starting", "connected": false, "last_contact": 0, "job": null,
            "runtime_build": {"phase": "installing PyTorch", "step": 2, "steps": 4, "started_at": 900},
        });
        let shown = status_summary(&v, 1000);
        assert!(shown.contains(", lost, last heard never\n"), "{shown}");
        assert!(shown.contains("  runtime          : building, step 2 of 4: installing PyTorch\n"), "{shown}");
        assert!(!shown.contains("job "), "{shown}");
    }

    /// W30. On the pilot a trainer hung in the driver outlived SIGKILL, and
    /// its agent sat blocked behind it, answering and offered work, for twelve
    /// hours. No process can be made to outlive SIGKILL on purpose; pid 1 can
    /// be made to outlive this user's, which is the same thing to the agent.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_trainer_that_outlives_sigkill_takes_the_machine_out_of_the_pool() {
        if unsafe { libc::geteuid() } == 0 {
            return; // as root the signals would reach pid 1
        }
        let gone = Arc::new(AtomicBool::new(false));
        let said = std::cell::RefCell::new(String::new());
        let quick = Duration::from_millis(200);
        stop_trainer_within(1, "job-w30", &gone, "test", quick, quick, |why| *said.borrow_mut() = why.to_string());
        assert!(said.borrow().contains("outlived SIGKILL"), "{}", said.borrow());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_trainer_that_ignores_sigterm_but_dies_on_sigkill_is_not_the_card() {
        use std::os::unix::process::ExitStatusExt;
        let mut child = Command::new("sh").args(["-c", "trap '' TERM; sleep 30"]).spawn().unwrap();
        thread::sleep(Duration::from_millis(100));
        let gone = Arc::new(AtomicBool::new(false)); // nothing reads its output here
        let mut said = false;
        stop_trainer_within(
            child.id(),
            "job-w30",
            &gone,
            "test",
            Duration::from_millis(300),
            Duration::from_millis(500),
            |_| said = true,
        );
        assert!(!said, "a killed trainer is not a machine that needs a reboot");
        assert_eq!(child.wait().unwrap().signal(), Some(libc::SIGKILL));
    }

    #[test]
    fn a_process_is_running_until_it_is_reaped_or_a_zombie() {
        assert!(still_running(std::process::id()) || cfg!(not(target_os = "linux")));
        let mut child = Command::new("true").spawn().unwrap();
        thread::sleep(Duration::from_millis(200)); // exited, not yet reaped: a zombie
        assert!(!still_running(child.id()));
        child.wait().unwrap();
        assert!(!still_running(child.id()));
    }

    #[cfg(unix)]
    #[test]
    fn a_stop_during_a_pip_install_ends_it_and_does_not_wait_for_pip() {
        use std::os::unix::fs::PermissionsExt;
        let root = std::env::temp_dir().join(format!("dscp-pip-midway-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        // Stands in for a pip fetching a PyTorch wheel: busy for longer than any stop may take.
        let pip = root.join("python3");
        std::fs::write(&pip, "#!/bin/sh\nexec sleep 60\n").unwrap();
        std::fs::set_permissions(&pip, std::fs::Permissions::from_mode(0o755)).unwrap();

        let started = Instant::now();
        let res = pip_install_with(&pip, &[], &root, || started.elapsed() > Duration::from_millis(500));
        assert!(res.unwrap_err().contains("shutdown"));
        assert!(started.elapsed() < Duration::from_secs(3), "waited {:?} for pip", started.elapsed());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_checkpoint_is_moved_aside_before_the_trainer_can_rewrite_it() {
        let root = std::env::temp_dir().join(format!("dscp-ck-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let live = root.join("j-stage0.safetensors");
        std::fs::write(&live, b"weights at 19").unwrap();
        std::fs::write(root.join("j-stage0.optim.safetensors"), b"moments at 19").unwrap();
        let v = serde_json::json!({"event": "adapter", "path": live.to_str().unwrap(),
                                   "step": 19, "checkpoint": true, "optimizer_tensors": 3});

        let held = snapshot_checkpoint(&v);
        let aside = root.join("j-stage0.ckpt-19.safetensors");
        assert_eq!(held["path"].as_str().unwrap(), aside.to_str().unwrap());
        assert!(!live.exists(), "the live name is free for the next checkpoint");
        // The trainer writes its next one while this one is still uploading.
        std::fs::write(&live, b"weights at 39").unwrap();
        assert_eq!(std::fs::read(&aside).unwrap(), b"weights at 19");
        // `upload` finds the moments by the adapter's stem, so they moved with it.
        assert_eq!(std::fs::read(root.join("j-stage0.ckpt-19.optim.safetensors")).unwrap(), b"moments at 19");

        remove_checkpoint(&held);
        assert!(!aside.exists() && !root.join("j-stage0.ckpt-19.optim.safetensors").exists());
        // Never the live file, whatever an event names.
        remove_checkpoint(&v);
        assert!(live.exists());
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn a_checkpoint_still_waiting_is_replaced_by_a_newer_one() {
        let root = std::env::temp_dir().join(format!("dscp-pd-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let at = |step: i64| {
            let path = root.join(format!("j-stage0.ckpt-{step}.safetensors"));
            std::fs::write(&path, b"w").unwrap();
            std::fs::write(root.join(format!("j-stage0.ckpt-{step}.optim.safetensors")), b"m").unwrap();
            serde_json::json!({"path": path.to_str().unwrap(), "step": step})
        };
        let pending = Pending::default();
        pending.offer(at(19));
        pending.offer(at(39));
        assert!(!root.join("j-stage0.ckpt-19.safetensors").exists(), "its copy goes with it");
        assert!(!root.join("j-stage0.ckpt-19.optim.safetensors").exists());
        assert_eq!(pending.take().unwrap()["step"], 39);
        pending.close();
        assert!(pending.take().is_none(), "closed and drained");
        assert!(root.join("j-stage0.ckpt-39.safetensors").exists(), "not deleted before it is sent");
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn a_held_checkpoint_goes_once_its_sync_is_over_and_not_before() {
        // Trainer order at a sync step: step, eval, adapter, sync, synced.
        assert!(!releases_checkpoints("adapter"));
        assert!(!releases_checkpoints("sync"));
        assert!(!releases_checkpoints("eval"));
        for after in ["synced", "sync_failed", "step", "done", "error"] {
            assert!(releases_checkpoints(after), "{after}");
        }
    }

    #[test]
    fn a_reply_that_never_arrived_does_not_rewind_the_run() {
        // `#[derive(Default)]` gave `restart_at: 0`, and the reporter asks
        // whether it is a real step. `flush` returns the default on any failed
        // progress POST - a transient network error, the most ordinary thing on
        // this pool - so one dropped report told the supervisor to rewind to
        // step 0. Live, node-b threw away 99 steps mid-run and started again
        // from a random initialisation, with no spike recorded anywhere.
        let absent = assignment::Reply::default();
        assert_eq!(absent.restart_at, assignment::NO_RESTART);
        assert!(
            !(absent.restart_at > assignment::NO_RESTART),
            "an absent reply must not look like a rollback to step 0"
        );

        // Zero is a real rewind target and must still be honoured when the
        // orchestrator actually sends it.
        let rewound = assignment::Reply { state: String::new(), restart_at: 0, dropped: Vec::new() };
        assert!(rewound.restart_at > assignment::NO_RESTART);
    }

    #[test]
    fn a_full_batch_goes_at_once() {
        assert!(should_flush(PROGRESS_BATCH, Duration::from_millis(1)));
    }

    #[test]
    fn a_fast_model_sends_its_tokens_at_most_once_a_gap() {
        // A report a token, and a first stage on a fast card makes a pass in
        // under 10 ms: past the 6,000 requests a minute a machine may send
        // (I15). Two hundred tokens a millisecond apart now go in a few reports.
        let (tx, rx) = mpsc::channel();
        let feeding = thread::spawn(move || {
            for i in 0..200 {
                tx.send(serde_json::json!({"event": "token", "text": i})).unwrap();
                thread::sleep(Duration::from_millis(1));
            }
        });
        let (began, mut reports, mut tokens) = (Instant::now(), 0, 0);
        let mut sent_at = Instant::now() - SPOKEN_GAP;
        while let Ok(v) = rx.recv_timeout(Duration::from_secs(2)) {
            let mut batch = vec![v];
            gather_until(&rx, &mut batch, sent_at + SPOKEN_GAP);
            sent_at = Instant::now();
            reports += 1;
            tokens += batch.len();
        }
        feeding.join().unwrap();
        assert_eq!(tokens, 200);
        let most = (began.elapsed().as_millis() / SPOKEN_GAP.as_millis()) as usize + 2;
        assert!(reports <= most, "{reports} reports in {:?}", began.elapsed());
    }

    #[test]
    fn a_report_that_cannot_be_sent_keeps_the_answer_and_drops_the_steps() {
        let step = |i: u64| serde_json::json!({"event": "step", "step": i});
        let token = |i: u64| serde_json::json!({"event": "token", "text": i});
        let mut batch: Vec<_> = (0..6).map(|i| if i % 2 == 0 { step(i) } else { token(i) }).collect();
        trim_kept(&mut batch, 4);
        assert_eq!(batch, vec![token(1), token(3), step(4), token(5)]);
        // Only pieces of answers left, past the limit: the oldest go.
        let mut batch: Vec<_> = (0..6).map(token).collect();
        trim_kept(&mut batch, 4);
        assert_eq!(batch, (2..6).map(token).collect::<Vec<_>>());
    }

    #[test]
    fn a_steady_stream_still_flushes_on_the_deadline() {
        // The bug this replaced: the deadline was a receive timeout, so events
        // arriving faster than it reset it forever and nothing was ever sent.
        assert!(!should_flush(3, Duration::from_millis(500)));
        assert!(should_flush(3, PROGRESS_FLUSH));
    }

    #[test]
    fn an_empty_batch_is_sent_only_as_a_keepalive() {
        assert!(!should_flush(0, PROGRESS_FLUSH));
        assert!(!should_flush(0, PROGRESS_KEEPALIVE - Duration::from_millis(1)));
        // A trainer waiting at a sync says nothing, and the reply is the only
        // way to tell it the job is over.
        assert!(should_flush(0, PROGRESS_KEEPALIVE));
    }

    #[test]
    fn a_challenge_parses_exactly_what_the_orchestrator_sends() {
        // Captured from a real `GET /verify/work`. This seam breaks silently:
        // a field the orchestrator renamed would leave `serde` filling in a
        // default, and the verifier would recompute a different micro-batch and
        // report that an honest stage disagreed.
        let body = r#"{
            "job_id": "abc123", "node_id": "lab0", "step": 20, "microbatch": 0,
            "layers": [0, 12], "dtype": "float32",
            "indices": [3, 9, 27], "count": 64, "weights_at": 20,
            "group_id": 1, "groups": 2, "model_name": "Qwen3-8B",
            "microbatches": 1, "batch": 2, "seq_len": 256,
            "dataset": null, "lora_rank": 8, "lora_alpha": 16
        }"#;
        let ch: client::Challenge = serde_json::from_str(body).expect("parses");
        assert_eq!(ch.node_id, "lab0");
        assert_eq!(ch.layers, (0, 12));
        assert_eq!(ch.indices, vec![3, 9, 27]);
        assert_eq!(ch.weights_at, 20);
        assert_eq!(ch.group_id, 1);
        assert_eq!(ch.batch, 2);
        // `null` and not an empty string: a verifier handed `""` would parse an
        // empty spec instead of falling back to the corpus the claimant used.
        assert!(ch.dataset.as_ref().filter(|s| s.is_object()).is_none());
        // A claim that names no windows: the verifier rebuilds the stream.
        assert!(ch.windows_query().is_none());
    }

    #[test]
    fn a_challenge_that_names_windows_asks_the_pool_for_those() {
        // D20: a leased stage trained what it was handed, so the verifier
        // reads the claim's own windows rather than rebuilding a stream.
        let body = r#"{
            "job_id": "abc123", "node_id": "lab0", "step": 40, "microbatch": 1,
            "layers": [0, 12], "indices": [3], "count": 64, "weights_at": 40,
            "windows": [4017, 12, 999], "corpus": "0123abcd.bin", "width": 513
        }"#;
        let ch: client::Challenge = serde_json::from_str(body).expect("parses");
        assert_eq!(
            ch.windows_query(),
            Some(vec![("width", "513".to_string()), ("windows", "4017,12,999".to_string())])
        );
        let no_corpus: client::Challenge =
            serde_json::from_str(&body.replace("\"0123abcd.bin\"", "\"\"")).expect("parses");
        assert!(no_corpus.windows_query().is_none());
    }

    #[test]
    fn a_challenge_never_carries_the_committed_values() {
        // The whole point of sending indices alone. A verifier given the values
        // could echo them back and pass everything without computing anything,
        // and `Challenge` having no field for them is what makes that
        // impossible rather than merely discouraged.
        let body = r#"{
            "job_id": "j", "node_id": "n", "step": 1, "microbatch": 0,
            "layers": [0, 4], "dtype": "float32", "indices": [1],
            "count": 8, "weights_at": 0, "values": [0.5]
        }"#;
        let ch: client::Challenge = serde_json::from_str(body).expect("parses");
        assert_eq!(ch.indices, vec![1]);
        // `values` is not a field, so it is dropped rather than available.
        let json = serde_json::to_value(&ch.indices).unwrap();
        assert_eq!(json, serde_json::json!([1]));
    }

    #[test]
    fn a_half_built_runtime_is_never_chosen_over_a_working_one() {
        // `.staging-1234` sorts before `py312`, so a scan that took the first
        // directory it found would prefer the runtime that is still being
        // built - defeating atomic staging from the lookup side, where nothing
        // in `provision` could catch it. This is the test that pins the filter.
        let root = std::env::temp_dir().join(format!("dscp-pp-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        // Where each platform keeps its interpreter (`python_in`).
        let at = |dir: &str| python_in(&root.join(dir));
        for (dir, said) in [(".staging-1234", b"half"), ("py312", b"real")] {
            std::fs::create_dir_all(at(dir).parent().unwrap()).unwrap();
            std::fs::write(at(dir), said).unwrap();
        }

        assert_eq!(python_path_in(&root), at("py312"));

        // And with only a staging directory present, provisioning has not
        // happened: the answer is where a runtime *will* go, not a path into
        // something unfinished.
        std::fs::remove_dir_all(root.join("py312")).unwrap();
        assert_eq!(python_path_in(&root), at("py312"));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn the_default_repo_root_is_where_the_deployer_puts_the_repo() {
        // The two used to disagree: this defaulted to `dscp_run`, `deploy.sh`
        // writes `repo`. Nothing caught it because the callers that mattered
        // were handed `DSCP_TRAINER` by `pool.sh`, and the one that was not
        // passed the path to `current_dir` - so every model fetch failed with
        // ENOENT reported as if the *interpreter* were missing.
        //
        // Read from the deployer rather than restated here, because a constant
        // asserted against itself is what let this drift in the first place.
        let deploy =
            std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../scripts/ops/deploy.sh"))
                .expect("deploy.sh");
        let subdir = deploy
            .lines()
            .find_map(|l| l.trim().strip_prefix("cp worker/trainer.py \"$h/"))
            .and_then(|rest| rest.split('/').next())
            .expect("deploy.sh no longer copies the trainer to a known place");
        let home = std::path::Path::new("/somewhere");
        assert_eq!(
            default_repo_root(home),
            home.join(subdir),
            "the supervisor looks for the repo somewhere the deployer does not write it"
        );
        assert_eq!(default_repo_root(home).join("worker/trainer.py"), home.join(subdir).join("worker/trainer.py"),);
    }

    #[test]
    fn each_card_gets_a_build_its_platform_publishes() {
        let idx = |os, cc, drv| index_for(os, cc, drv).0.rsplit('/').next().unwrap().to_string();
        // An RTX 5070: cu129 on Linux; on Windows cu129 has no wheel of the
        // pinned torch, so cu130, which wants a 580 driver.
        assert_eq!(idx("linux", Some(12.0), Some((570, 86))), "cu129");
        assert_eq!(idx("windows", Some(12.0), Some((581, 15))), "cu130");
        assert_eq!(idx("windows", Some(12.0), Some((572, 16))), "cpu");
        assert!(index_for("windows", Some(12.0), Some((572, 16))).1.contains("580.88"));
        // An RTX 3060 on either.
        assert_eq!(idx("linux", Some(8.6), Some((535, 0))), "cu126");
        assert_eq!(idx("windows", Some(8.6), Some((560, 94))), "cu126");
        assert_eq!(idx("macos", None, None), "cpu");
        for (index, cuda) in [
            ("https://download.pytorch.org/whl/cu126", true),
            ("https://download.pytorch.org/whl/cu130/", true),
            ("https://download.pytorch.org/whl/cpu", false),
            ("https://pypi.org/simple", false),
            ("https://example.org/cuda", false),
        ] {
            assert_eq!(is_cuda_index(index), cuda, "{index}");
        }
    }

    #[test]
    fn every_platform_built_for_has_its_own_pinned_python() {
        // The x86_64 Linux build unpacked on an Arm or a Mac, passed its
        // digest, and could not run.
        for (os, arch) in [
            ("linux", "x86_64"),
            ("linux", "aarch64"),
            ("windows", "x86_64"),
            ("windows", "aarch64"),
            ("macos", "x86_64"),
            ("macos", "aarch64"),
        ] {
            let (file, url, sha) = cpython_for(os, arch).unwrap_or_else(|| panic!("{os} {arch}"));
            let triple = file.trim_start_matches("cpython-3.12.15+20261003-").trim_end_matches("-install_only.tar.gz");
            let os_part = if os == "macos" { "apple-darwin" } else { os };
            assert!(triple.starts_with(arch) && triple.contains(os_part), "{os} {arch}: {file}");
            assert!(url.ends_with(&file.replace('+', "%2B")) && sha.len() == 64, "{url}");
        }
        assert!(cpython_for("freebsd", "x86_64").is_none() && cpython_for("linux", "riscv64").is_none());
        let shas: std::collections::HashSet<_> = CPYTHONS.iter().map(|c| c.3).collect();
        assert_eq!(shas.len(), CPYTHONS.len(), "one digest each");
    }

    #[test]
    fn the_interpreter_is_where_each_platform_keeps_it() {
        let root = std::env::temp_dir().join(format!("dscp-py-in-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        if cfg!(windows) {
            // A venv keeps it under Scripts; the standalone build at its root.
            assert_eq!(python_in(&root), root.join("Scripts").join("python.exe"));
            std::fs::create_dir_all(&root).unwrap();
            std::fs::write(root.join("python.exe"), b"").unwrap();
            assert_eq!(python_in(&root), root.join("python.exe"));
        } else {
            assert_eq!(python_in(&root), root.join("bin").join("python3"));
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn moving_a_runtime_repoints_its_console_scripts() {
        // A venv survives being moved for everything this worker does, because
        // `sys.prefix` follows the running interpreter and wheel shared objects
        // use $ORIGIN-relative RUNPATHs. The exception is the absolute path each
        // console script bakes into its `#!` line, which would otherwise name a
        // staging directory that no longer exists.
        let root = std::env::temp_dir().join(format!("dscp-sb-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let staged = root.join(".staging-7");
        let target = root.join("py312");
        std::fs::create_dir_all(staged.join("bin")).unwrap();
        let pip = staged.join("bin/pip");
        std::fs::write(&pip, format!("#!{}/bin/python3\nprint('hi')\n", staged.display())).unwrap();
        // A real binary sitting in bin/ must be stepped over, not mangled.
        std::fs::write(staged.join("bin/python3"), [0x7f, b'E', b'L', b'F', 0, 1, 2]).unwrap();

        release::rewrite_shebangs(&staged.join("bin"), &staged, &target);

        let got = std::fs::read_to_string(&pip).unwrap();
        assert!(got.starts_with(&format!("#!{}/bin/python3", target.display())), "{got}");
        assert!(!got.contains(".staging-7"));
        assert_eq!(std::fs::read(staged.join("bin/python3")).unwrap(), [0x7f, b'E', b'L', b'F', 0, 1, 2]);

        let _ = std::fs::remove_dir_all(&root);
    }

    /// D23. Before this the supervisor had no handler at all, so SIGTERM took
    /// the default disposition: the process died without unwinding, the `Drop`
    /// that stops the trainer never ran, and the card was left held by an
    /// orphan while the orchestrator learned of the departure from silence.
    ///
    /// The handler may only touch async-signal-safe state, so all it does is
    /// set this flag. That it *only* sets a flag is the property worth pinning:
    /// anything else in a handler is a hang or a crash waiting for the one
    /// moment nobody is watching.
    #[test]
    fn a_term_signal_is_noticed_rather_than_killing_the_supervisor_outright() {
        let root = std::env::temp_dir().join(format!("dscp-stop-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir(&root).unwrap();
        let stop = root.join("agent-stop-1");
        assert!(!super::shutting_down(), "the flag starts clear");
        // Twice, as a restarted agent loop would: one handler, one watcher.
        super::watch_for_shutdown_at(stop.clone());
        super::watch_for_shutdown_at(stop.clone());
        assert!(!super::shutting_down(), "registering must not set it");

        std::fs::write(&stop, b"").unwrap();
        for _ in 0..400 {
            if super::shutting_down() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert!(super::shutting_down(), "the stop file was not noticed");
        assert!(!stop.exists(), "the stop file must be removed");
        super::shutdown_flag().store(false, std::sync::atomic::Ordering::Relaxed);

        signal_hook::low_level::raise(signal_hook::consts::SIGTERM).unwrap();
        // Delivery is not instantaneous, and a test that assumed it was would
        // fail once a fortnight on a loaded machine.
        for _ in 0..200 {
            if super::shutting_down() {
                let _ = std::fs::remove_dir_all(&root);
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        panic!("SIGTERM was raised and the supervisor did not notice");
    }

    /// O15, step two: every port a worker owns is in its card's block, and no
    /// two cards' blocks share a port.
    #[test]
    fn each_cards_block_of_ports_is_its_own() {
        let block = |k: u16| {
            let shift = k * CARD_STRIDE;
            [PROBE_PORT, DATA_PORT, IPC_PORT, 47620].map(|p| p + shift)
        };
        // Whole span, the data plane's ten boundaries included.
        let span = |k: u16| (PROBE_PORT + k * CARD_STRIDE)..=(47620 + k * CARD_STRIDE);
        for k in 0..16u16 {
            assert!(block(k).iter().all(|p| span(k).contains(p)));
            assert!(*span(k).end() < 65535);
            for j in 0..k {
                assert!(span(j).end() < span(k).start(), "cards {j} and {k} overlap");
            }
        }
        // With no card chosen nothing moves: the first card keeps its ports.
        assert_eq!((data_port(), probe_port(), ipc_port()), (47600, 47599, 47610));
        assert_eq!(CARD_STRIDE as usize, 47620 - 47599 + 1 + 8, "the guard band is eight ports");
    }
}
