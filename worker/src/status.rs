//! What this agent is doing, published as a file for the desktop app (D31).
//!
//! `$DSCP_HOME/status.json`, rewritten whole on every change and at every
//! heartbeat. A file rather than a local port, on purpose:
//!
//! - **no listener**, so nothing new for a firewall to prompt about and nothing
//!   another local user can connect to - the file's permissions are the whole
//!   access model, and they are the same ones that already guard the device key
//!   beside it;
//! - **nothing running when nobody looks**: the desktop app reads it while its
//!   window is open and the tray polls it every few seconds, and the agent pays
//!   one small write per change;
//! - the same on Linux, macOS and Windows, where a Unix socket, a named pipe and
//!   a loopback port would be three code paths.
//!
//! The two things the desktop asks of the agent go the same way, as files the
//! agent watches: `paused` (the guard's `Signal::Paused` reads it) and
//! `pair.request` (answered with a code in `pairing`, because only the agent
//! holds the worker token that minting one needs).
//!
//! Written atomically - a temporary file, then a rename - so a reader never sees
//! half a document.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::netif;
use crate::problems::Problem;

/// Bumped when a field changes meaning. A reader that sees a newer schema shows
/// what it understands and says the worker is newer than it is.
pub const SCHEMA: u32 = 1;

pub fn file(home: &Path) -> PathBuf {
    home.join("status.json")
}

pub fn pause_file(home: &Path) -> PathBuf {
    home.join("paused")
}

pub fn pair_request(home: &Path) -> PathBuf {
    home.join("pair.request")
}

/// Asks the agent to empty its downloads, the folders it fetches again when
/// next needed (`storage::downloads`): "Free N GB" in the app (F22).
pub fn clear_request(home: &Path) -> PathBuf {
    home.join("clear.request")
}

pub fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Job {
    pub job_id: String,
    pub model: String,
    pub mode: String,
    pub group: u32,
    pub stage: u32,
    pub total_stages: u32,
    pub layers: [u32; 2],
    pub started_at: u64,
}

/// The job this machine held last, and how its part in it ended (F19): what
/// the app says happened while nobody was looking. Carried across a restart of
/// the agent, read back from the file the one before wrote.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LastJob {
    pub job_id: String,
    pub model: String,
    pub mode: String,
    /// Steps this machine ran of it.
    pub steps: u64,
    /// `finished`, `cancelled`, `failed`, `released`, `stepped-aside` or `stopped`; see `how`.
    pub ended: String,
    pub started_at: u64,
    pub ended_at: u64,
}

/// A download the job in hand waits on (F22): a model's weights, or a dataset
/// or corpus it trains on. `total` is None while the size is not known: the
/// model fetcher does not say it before it is done.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Fetching {
    /// `model`, `dataset` or `corpus`.
    pub kind: &'static str,
    /// The model of the job it is for.
    pub model: String,
    pub bytes: u64,
    pub total: Option<u64>,
}

/// What the app's last "Free N GB" did: the bytes given back, or why none were.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Cleared {
    pub bytes: u64,
    pub error: String,
    pub at: u64,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Pairing {
    pub code: String,
    pub expires_at: u64,
}

/// The runtime an agent with none builds before it joins (N8): where it is, as
/// one of a few steps, since the minutes go to downloads no step can measure.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct RuntimeBuild {
    pub phase: &'static str,
    pub step: u8,
    pub steps: u8,
    pub started_at: u64,
}

/// The steps of a build, in order, as the app says them.
pub const BUILD_PHASES: [&str; 4] =
    ["fetching Python", "installing PyTorch", "installing transformers and its libraries", "checking that it trains"];

#[derive(Debug, Clone, Serialize)]
pub struct Status {
    pub schema: u32,
    pub version: &'static str,
    pub pid: u32,
    /// The pid this agent was started as: its own, or on Windows, where a
    /// release aligned to starts as a new process, the first one's, which
    /// whoever started it still asks to stop (`started_as` in `main.rs`).
    pub started_as: u32,
    pub started_at: u64,
    pub updated_at: u64,
    pub node_id: String,
    pub device_id: String,
    pub orchestrator: String,
    /// The id of the key `orchestrator` answers TLS on, when it is `https`:
    /// the pool's, or a stand-in's (D37). Empty on a plain address. The
    /// desktop app checks the coordinator's certificate against it.
    pub pin: String,
    /// The version this agent ran before it replaced itself with the pool's
    /// release at this start (4.7), for the app to say so. Empty otherwise.
    pub aligned_from: String,
    pub tier: u8,
    /// `starting`, `idle`, `training`, `paused`, `yielded`, `offline` or
    /// `stopped`. Derived from the fields below by `settle`, never set directly,
    /// so it cannot disagree with them.
    pub state: &'static str,
    pub connected: bool,
    pub last_contact: u64,
    pub yielded: bool,
    pub yield_reason: String,
    pub stopped: bool,
    pub job: Option<Job>,
    /// The job before this one, once one has ended; see `LastJob`.
    pub last_job: Option<LastJob>,
    pub gpu_name: String,
    pub vram_total_gb: f64,
    pub vram_free_gb: f64,
    pub interfaces: Vec<netif::Endpoint>,
    pub pairing: Option<Pairing>,
    /// What is wrong that the owner could act on, or that is fixing itself,
    /// from the one catalogue (`problems.rs`). At most one per code.
    pub problems: Vec<Problem>,
    /// A dial-back round has returned an answer. No reachability problem after
    /// that round means the tested ports answered at every address.
    pub reach_checked: bool,
    /// The same as one string, for an app from before the list. Derived by
    /// `settle`, never set directly.
    pub problem: String,
    /// What `dscp storage` prints, for the app's card: the same report, taken
    /// every few minutes. None until the first one.
    pub storage: Option<crate::storage::Report>,
    /// The runtime being built before this agent joins; None otherwise.
    pub runtime_build: Option<RuntimeBuild>,
    /// What is downloading for the job in hand; None otherwise.
    pub fetching: Option<Fetching>,
    /// The answer to the app's last request to free the disk.
    pub cleared: Option<Cleared>,
}

impl Status {
    pub fn new(node_id: &str, orchestrator: &str, tier: u8) -> Self {
        let t = now();
        Self {
            schema: SCHEMA,
            version: env!("CARGO_PKG_VERSION"),
            pid: std::process::id(),
            started_as: crate::started_as(),
            started_at: t,
            updated_at: t,
            node_id: node_id.to_string(),
            device_id: String::new(),
            orchestrator: orchestrator.to_string(),
            // Pinned while the pool was found, before there was a status.
            pin: if orchestrator.starts_with("https://") { crate::client::pinned() } else { String::new() },
            aligned_from: match std::env::var("DSCP_ALIGNED_TO") {
                Ok(to) if to == env!("CARGO_PKG_VERSION") => std::env::var("DSCP_ALIGNED_FROM").unwrap_or_default(),
                _ => String::new(),
            },
            tier,
            state: "starting",
            connected: false,
            last_contact: 0,
            yielded: false,
            yield_reason: String::new(),
            stopped: false,
            job: None,
            last_job: None,
            gpu_name: String::new(),
            vram_total_gb: 0.0,
            vram_free_gb: 0.0,
            interfaces: Vec::new(),
            pairing: None,
            problems: Vec::new(),
            reach_checked: false,
            problem: String::new(),
            storage: None,
            runtime_build: None,
            fetching: None,
            cleared: None,
        }
    }

    fn settle(&mut self) {
        self.problem = self.problems.iter().map(Problem::lines).collect::<Vec<_>>().join("\n");
        self.state = if self.stopped {
            "stopped"
        } else if self.yielded && self.yield_reason.split(',').any(|r| r == "paused") {
            "paused"
        } else if self.yielded {
            "yielded"
        } else if self.job.is_some() {
            "training"
        } else if self.connected {
            "idle"
        } else if self.last_contact == 0 {
            "starting"
        } else {
            "offline"
        };
    }
}

static CURRENT: Mutex<Option<(PathBuf, Status)>> = Mutex::new(None);

/// Start publishing to `home`. Until this is called, `update` does nothing, so
/// the one-shot subcommands never write a status for an agent that is not
/// running.
pub fn start(home: &Path, mut status: Status) {
    sweep(home);
    if status.last_job.is_none() {
        status.last_job = previous(home);
    }
    if let Ok(mut slot) = CURRENT.lock() {
        *slot = Some((file(home), status));
    }
    update(|_| {});
}

/// Change the published status and write it.
///
/// A failed write is ignored: the status is a window onto the agent for a
/// person, and a full disk must not become a failed job.
pub fn update(change: impl FnOnce(&mut Status)) {
    let Ok(mut slot) = CURRENT.lock() else { return };
    let Some((path, status)) = slot.as_mut() else { return };
    change(status);
    status.updated_at = now();
    status.settle();
    let _ = write(path, status);
}

/// Say that something is wrong. One per code: saying it again replaces it, so
/// a condition checked every few minutes does not pile up.
pub fn raise(problem: Problem) {
    update(|s| {
        s.problems.retain(|p| p.code != problem.code);
        s.problems.push(problem);
    });
}

/// The runtime build has reached `phase`, one of `BUILD_PHASES`. It keeps the
/// time the build started; nothing is written before `start`, so `provision`
/// run by hand publishes nothing.
pub fn building(phase: &'static str) {
    let step = BUILD_PHASES.iter().position(|p| *p == phase).map_or(0, |i| i as u8 + 1);
    update(|s| {
        let started_at = s.runtime_build.as_ref().map_or_else(now, |b| b.started_at);
        s.runtime_build = Some(RuntimeBuild { phase, step, steps: BUILD_PHASES.len() as u8, started_at });
    });
}

/// The build is over, either way.
pub fn built() {
    update(|s| s.runtime_build = None);
}

/// Steps the trainer has reported of the job in hand. Counted here and
/// written when the job ends: written as they came, it would be a write a
/// second for the whole of a run.
static STEPS: AtomicU64 = AtomicU64::new(0);

/// What the pool said of the job in hand as it stopped it: `cancelled`,
/// `failed`, or `rewound` for a loss spike's rewind, else empty.
static TOLD: Mutex<&'static str> = Mutex::new("");

/// The trainer reported a step.
pub fn stepped() {
    STEPS.fetch_add(1, Ordering::Relaxed);
}

/// The pool answered that the job in hand is `state`, or `rewound` when it
/// asked for a rewind. Only these are kept.
pub fn told(state: &str) {
    let word = match state {
        "cancelled" => "cancelled",
        "failed" => "failed",
        "rewound" => "rewound",
        "released" => "released",
        _ => return,
    };
    if let Ok(mut t) = TOLD.lock() {
        *t = word;
    }
}

/// How this machine's part in a job ended. Its own going and its guard come
/// first: a trainer stopped under a yield or a shutdown exits on a signal,
/// which is not the job failing. Then what the pool said, which stopped it;
/// then the trainer's own exit.
pub fn how(ok: bool, yielded: bool, stopping: bool, told: &str) -> &'static str {
    if stopping {
        "stopped"
    } else if yielded {
        "stepped-aside"
    } else if told == "cancelled" {
        "cancelled"
    } else if told == "released" {
        // The pool went on without this machine (W27): its trainer was
        // stopped for that, which is not this machine failing.
        "released"
    } else if told == "failed" || !ok {
        "failed"
    } else {
        "finished"
    }
}

/// The job in hand is over, as `how` says from these: it becomes `last_job`.
/// Not after a rewind, which stops the trainer only to start it again at an
/// earlier step: the job comes straight back, and has not ended.
pub fn ended(ok: bool, yielded: bool, stopping: bool) {
    let steps = STEPS.swap(0, Ordering::Relaxed);
    let told = TOLD.lock().map(|mut t| std::mem::take(&mut *t)).unwrap_or("");
    let ended = how(ok, yielded, stopping, told).to_string();
    let rewound = told == "rewound" && !stopping && !yielded;
    update(|s| {
        let job = s.job.take();
        if let Some(j) = job.filter(|_| !rewound) {
            s.last_job = Some(LastJob {
                job_id: j.job_id,
                model: j.model,
                mode: j.mode,
                steps,
                ended,
                started_at: j.started_at,
                ended_at: now(),
            });
        }
    });
}

/// The last job the agent before this one wrote, if it wrote one.
fn previous(home: &Path) -> Option<LastJob> {
    let mut v: serde_json::Value = serde_json::from_slice(&std::fs::read(file(home)).ok()?).ok()?;
    serde_json::from_value(v.get_mut("last_job")?.take()).ok()
}

/// A download for the job in hand has `bytes` of `total`. Its caller says
/// how often: every second or two, not every megabyte read.
pub fn fetching(kind: &'static str, bytes: u64, total: Option<u64>) {
    update(|s| {
        let model = s.job.as_ref().map(|j| j.model.clone()).unwrap_or_default();
        s.fetching = Some(Fetching { kind, model, bytes, total });
    });
}

/// The download is over, either way.
pub fn fetched() {
    update(|s| s.fetching = None);
}

/// Write the status again unchanged, so a reader that judges an agent by how
/// recently it wrote does not take a long quiet step for a dead one.
pub fn touch() {
    update(|_| {});
}

/// It is no longer so. Writes nothing when it was not raised.
pub fn clear(code: &str) {
    let raised = CURRENT
        .lock()
        .ok()
        .is_some_and(|slot| slot.as_ref().is_some_and(|(_, s)| s.problems.iter().any(|p| p.code == code)));
    if raised {
        update(|s| s.problems.retain(|p| p.code != code));
    }
}

/// What is wrong now, for the heartbeat to tell the pool.
pub fn problems() -> Vec<Problem> {
    CURRENT.lock().ok().and_then(|slot| slot.as_ref().map(|(_, s)| s.problems.clone())).unwrap_or_default()
}

/// Remove the temporary files of agents that were stopped between writing and
/// renaming. Each is named by its process, so without this every such stop
/// leaves one more (node-a, 2026-10-14).
fn sweep(home: &Path) {
    let Ok(entries) = std::fs::read_dir(home) else { return };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        let Some(pid) = name.strip_prefix("status.json.").and_then(|r| r.strip_suffix(".tmp")) else {
            continue;
        };
        let Ok(pid) = pid.parse::<u32>() else { continue };
        if pid != std::process::id() && !crate::release::alive(pid) {
            let _ = std::fs::remove_file(entry.path());
        }
    }
}

fn write(path: &Path, status: &Status) -> std::io::Result<()> {
    let body = serde_json::to_vec_pretty(status).map_err(std::io::Error::other)?;
    let tmp = path.with_extension(format!("json.{}.tmp", std::process::id()));
    std::fs::write(&tmp, body)?;
    // Replaces the old file in one step on every platform std supports,
    // Windows included (MoveFileEx with REPLACE_EXISTING).
    std::fs::rename(&tmp, path)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The tests that publish go through the one `CURRENT`, one at a time.
    static PUBLISHING: Mutex<()> = Mutex::new(());

    fn base() -> Status {
        let mut s = Status::new("lab0", "http://o:8000", 2);
        s.connected = true;
        s.last_contact = 1;
        s
    }

    #[test]
    fn the_state_is_derived_so_it_cannot_disagree_with_the_facts() {
        let mut s = Status::new("lab0", "http://o:8000", 2);
        s.settle();
        assert_eq!(s.state, "starting");

        let mut s = base();
        s.settle();
        assert_eq!(s.state, "idle");

        s.job = Some(Job {
            job_id: "j".into(),
            model: "m".into(),
            mode: "lora".into(),
            group: 0,
            stage: 0,
            total_stages: 2,
            layers: [0, 16],
            started_at: 1,
        });
        s.settle();
        assert_eq!(s.state, "training");

        // A yield outranks the job it interrupts, and the owner's pause is
        // named as such even when a sensor fired alongside it.
        s.yielded = true;
        s.yield_reason = "battery".into();
        s.settle();
        assert_eq!(s.state, "yielded");
        s.yield_reason = "paused,battery".into();
        s.settle();
        assert_eq!(s.state, "paused");

        let mut s = base();
        s.connected = false;
        s.settle();
        assert_eq!(s.state, "offline");
        s.stopped = true;
        s.settle();
        assert_eq!(s.state, "stopped");
    }

    #[test]
    fn a_runtime_build_is_published_by_step_and_keeps_its_start() {
        let _one = PUBLISHING.lock().unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!("dscp-status-build-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        start(&dir, base());
        let read = || -> serde_json::Value { serde_json::from_slice(&std::fs::read(file(&dir)).unwrap()).unwrap() };
        assert!(read()["runtime_build"].is_null());
        building(BUILD_PHASES[0]);
        let first = read()["runtime_build"].clone();
        assert_eq!((first["step"].as_u64(), first["steps"].as_u64()), (Some(1), Some(4)));
        building(BUILD_PHASES[1]);
        let second = read()["runtime_build"].clone();
        assert_eq!(second["phase"], "installing PyTorch");
        assert_eq!(second["step"], 2);
        assert_eq!(second["started_at"], first["started_at"], "the build's start is kept across steps");
        built();
        assert!(read()["runtime_build"].is_null());
        if let Ok(mut slot) = CURRENT.lock() {
            *slot = None;
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    fn a_job(id: &str) -> Job {
        Job {
            job_id: id.into(),
            model: "SmolLM2-135M".into(),
            mode: "lora".into(),
            group: 0,
            stage: 1,
            total_stages: 2,
            layers: [15, 30],
            started_at: 100,
        }
    }

    #[test]
    fn a_part_ends_as_the_machine_then_the_pool_then_the_trainer_say() {
        assert_eq!(how(true, false, false, ""), "finished");
        assert_eq!(how(false, false, false, ""), "failed");
        // Stopped by the pool: the trainer's exit on the signal says nothing.
        assert_eq!(how(false, false, false, "cancelled"), "cancelled");
        assert_eq!(how(true, false, false, "cancelled"), "cancelled");
        assert_eq!(how(true, false, false, "failed"), "failed");
        // A yield or a shutdown stops the trainer too, and is not a failure.
        assert_eq!(how(false, true, false, ""), "stepped-aside");
        assert_eq!(how(false, true, false, "cancelled"), "stepped-aside");
        // Stopped because the pool went on without it, not failed (W27).
        assert_eq!(how(false, false, false, "released"), "released");
        assert_eq!(how(false, true, true, ""), "stopped");
        assert_eq!(how(true, false, true, "failed"), "stopped");
    }

    #[test]
    fn a_job_that_ends_is_the_last_job_with_its_steps_and_how() {
        let _one = PUBLISHING.lock().unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!("dscp-status-last-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        start(&dir, base());
        let read = || -> serde_json::Value { serde_json::from_slice(&std::fs::read(file(&dir)).unwrap()).unwrap() };
        assert!(read()["last_job"].is_null());

        update(|s| s.job = Some(a_job("j1")));
        for _ in 0..412 {
            stepped();
        }
        told("running");
        told("cancelled");
        ended(false, false, false);
        let v = read();
        assert!(v["job"].is_null());
        assert_eq!(v["state"], "idle");
        let last = &v["last_job"];
        assert_eq!((last["job_id"].as_str(), last["model"].as_str()), (Some("j1"), Some("SmolLM2-135M")));
        assert_eq!((last["steps"].as_u64(), last["ended"].as_str()), (Some(412), Some("cancelled")));
        assert_eq!(last["started_at"], 100);
        assert!(last["ended_at"].as_u64().unwrap() >= 100);

        // The next job counts from nothing, and the pool's word went with the last.
        update(|s| s.job = Some(a_job("j2")));
        stepped();
        ended(true, false, false);
        let last = read()["last_job"].clone();
        assert_eq!((last["job_id"].as_str(), last["steps"].as_u64()), (Some("j2"), Some(1)));
        assert_eq!(last["ended"], "finished");

        // With no job in hand there is nothing to end: the last one stays.
        ended(true, false, false);
        assert_eq!(read()["last_job"]["job_id"], "j2");

        // A rewind stops the trainer to start it again: not an ending.
        update(|s| s.job = Some(a_job("j3")));
        stepped();
        told("rewound");
        ended(false, false, false);
        let v = read();
        assert!(v["job"].is_null());
        assert_eq!(v["last_job"]["job_id"], "j2");
        // And the word goes with that attempt: the next one ends as it ends.
        update(|s| s.job = Some(a_job("j3")));
        ended(true, false, false);
        assert_eq!(
            (read()["last_job"]["job_id"].as_str(), read()["last_job"]["steps"].as_u64()),
            (Some("j3"), Some(0))
        );

        // The next agent on this home starts with it.
        start(&dir, base());
        assert_eq!(read()["last_job"]["job_id"], "j3");
        if let Ok(mut slot) = CURRENT.lock() {
            *slot = None;
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_download_is_published_for_the_job_in_hand_and_cleared_when_done() {
        let _one = PUBLISHING.lock().unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!("dscp-status-fetch-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        start(&dir, base());
        let read = || -> serde_json::Value { serde_json::from_slice(&std::fs::read(file(&dir)).unwrap()).unwrap() };
        assert!(read()["fetching"].is_null());
        update(|s| s.job = Some(a_job("j1")));

        fetching("model", 100, None);
        let f = read()["fetching"].clone();
        assert_eq!((f["kind"].as_str(), f["model"].as_str()), (Some("model"), Some("SmolLM2-135M")));
        assert_eq!((f["bytes"].as_u64(), f["total"].is_null()), (Some(100), true));
        fetching("model", 1_100_000, None);
        assert_eq!(read()["fetching"]["bytes"], 1_100_000);

        fetched();
        assert!(read()["fetching"].is_null());
        fetching("dataset", 5, Some(10));
        assert_eq!(
            (read()["fetching"]["kind"].as_str(), read()["fetching"]["total"].as_u64()),
            (Some("dataset"), Some(10))
        );
        fetched();
        if let Ok(mut slot) = CURRENT.lock() {
            *slot = None;
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_reader_sees_a_whole_document_or_the_previous_one() {
        let dir = std::env::temp_dir().join(format!("dscp-status-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = file(&dir);
        let mut s = base();
        s.settle();
        write(&path, &s).unwrap();
        let v: serde_json::Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        assert_eq!(v["schema"], SCHEMA);
        assert_eq!(v["state"], "idle");
        assert_eq!(v["node_id"], "lab0");
        // No temporary file is left behind to be mistaken for state.
        let left: Vec<_> = std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.file_name()).collect();
        assert_eq!(left, vec![std::ffi::OsString::from("status.json")]);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_stopped_agents_temporary_file_is_swept_and_a_running_ones_kept() {
        let dir = std::env::temp_dir().join(format!("dscp-status-sweep-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // Above Linux's largest pid and odd (Windows pids are multiples of 4),
        // so never running; init always is, and on Windows the System process.
        let running = if cfg!(windows) { 4 } else { 1 };
        let kept = format!("status.json.{running}.tmp");
        for name in ["status.json.4194305.tmp", kept.as_str(), "status.json.x.tmp", "other.4194305.tmp"] {
            std::fs::write(dir.join(name), b"{}").unwrap();
        }
        sweep(&dir);
        let mut left: Vec<_> =
            std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.file_name().to_string_lossy().to_string()).collect();
        left.sort();
        assert_eq!(left, ["other.4194305.tmp".to_string(), kept, "status.json.x.tmp".into()]);
        std::fs::remove_dir_all(&dir).ok();
    }
}
