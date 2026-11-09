//! Talking to the orchestrator: register, heartbeat, ask for work.
//!
//! One institution runs one orchestrator (D9), so a worker that can reach it
//! simply tells it what it has. There is no DHT and no discovery here.
//!
//! Blocking, not async. The rest of this supervisor is plain `std::net`, and a
//! heartbeat every thirty seconds does not justify carrying a second
//! concurrency model beside it. The loop runs on its own thread.
//!
//! Three things this reports that the orchestrator cannot work out for itself:
//!
//! - **Free VRAM, not total.** A lab machine with someone logged in has less to
//!   offer than its spec sheet says, and D18's guard depends on that being said
//!   honestly.
//! - **The address peers should dial.** Taken from the routing table, not from
//!   the HTTP connection: a worker behind NAT sees a different source address
//!   than the one its peers on the same LAN must use.
//! - **Yielding.** D18's guard firing is a decision this machine made, and D13
//!   is explicit that it must be told rather than inferred from silence.
//! - **What the trainer is doing.** The trainer already writes one JSON object
//!   per line to stdout because this supervisor has to follow it anyway. Those
//!   lines are forwarded verbatim rather than reshaped: reshaping them would
//!   mean understanding them, and the supervisor does not need to.

use crate::release::CappedJson;
use std::net::{IpAddr, SocketAddr, SocketAddrV6, UdpSocket};
use std::process::Command;
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::thread;
use std::time::{Duration, Instant};

use crate::guard;
use crate::{netif, probe, problems, status};

use serde::{Deserialize, Serialize};

/// D13 fits suspicion to observed inter-arrival times, so the interval only has
/// to be regular; the detector learns whatever value this is.
pub const HEARTBEAT_INTERVAL: Duration = Duration::from_secs(30);

/// Long enough to ride out the multi-second Wi-Fi spikes Spike 1 measured,
/// short enough that a wedged orchestrator does not stall the loop.
const HTTP_TIMEOUT: Duration = Duration::from_secs(10);
/// The coordinator holds a request for a served model open for twenty seconds
/// when nothing is waiting; this is that, and the room a slow link needs.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(35);
/// A whole corpus over the slowest link measured (6 MB/s of Wi-Fi) at the
/// largest size the pool carries, with room.
/// What a download leaves free on the disk at least: past this a fetch is
/// refused rather than filling the disk the machine itself runs on.
const FETCH_FLOOR_BYTES: u64 = 1_000_000_000;

const CORPUS_TIMEOUT: Duration = Duration::from_secs(1800);
/// The orchestrator's `MAX_DATASET_BYTES`. Checked here too, so a corpus it
/// would refuse is not sent to find that out.
const MAX_SHARED_CORPUS: u64 = 2 * 1024 * 1024 * 1024;

/// Tries that kept no new byte before a corpus transfer is given up.
const CORPUS_STALLS: u32 = 3;
const CORPUS_RETRY: Duration = Duration::from_secs(2);

/// An answer that is not the coordinator's word on the request: busy, between
/// machines, or new and not yet knowing this machine's token ("register
/// again", which the agent's next heartbeat does). Asked again, it changes.
/// Not a 401 once the pool has refused this device: registering again will not
/// change it, and a sync asked again every 500 ms re-hashed the whole file for
/// the step's eight minutes (W14).
fn outage(status: reqwest::StatusCode, refused: bool) -> bool {
    status.is_server_error()
        || status == reqwest::StatusCode::TOO_MANY_REQUESTS
        || (status == reqwest::StatusCode::UNAUTHORIZED && !refused)
}

/// Whether the pool has refused this device (`device-refused`, raised by `register`).
fn device_refused() -> bool {
    status::problems().iter().any(|p| p.code == "device-refused")
}

/// Why a transfer stopped: `Cut` is worth asking again, `Refused` is not.
#[derive(Debug, PartialEq)]
pub(crate) enum Failed {
    Cut(String),
    Refused(String),
}

impl std::fmt::Display for Failed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Failed::Cut(e) | Failed::Refused(e) => f.write_str(e),
        }
    }
}

/// A file to ask the orchestrator for, and what to call it when it fails.
struct Ask<'a> {
    what: &'a str,
    route: &'a str,
    query: &'a [(&'a str, String)],
}

/// How many tries in a row an upload may make with nothing more of it kept.
const UPLOAD_STALLS: u32 = 3;

/// Between tries of an upload an outage interrupted. Each try hashes the
/// whole file again, so not every half second (W14).
const UPLOAD_AGAIN: Duration = Duration::from_secs(2);

/// What asking for a served file came to.
enum Fetched {
    /// It is on disk under its name: this many bytes.
    Whole(u64),
    /// A 202: no file, and what the orchestrator said instead.
    Told(serde_json::Value),
}

/// What the pool answered about a corpus this machine wants.
pub enum Shared {
    /// It was there, and is now on disk: this many bytes.
    Got(u64),
    /// Nobody has it and this machine is the one to build it.
    Build,
    /// Another machine is building it. Ask again.
    Wait,
}

#[derive(Serialize)]
struct RegisterBody<'a> {
    node_id: &'a str,
    /// This binary's release. A pool runs one version (the frame header has
    /// none to compare), and the coordinator refuses another here, with the
    /// command, rather than letting it fail mid-job as `FrameTooLarge`.
    version: &'static str,
    tier: u8,
    vram_free_gb: f64,
    vram_total_gb: f64,
    tflops: f64,
    gpu_name: String,
    runtime: String,
    host: String,
    port: u16,
    compute_capability: String,
    /// D24. Which enrolled device this worker is. Empty for a pool that has not
    /// enrolled a key, which the orchestrator treats exactly as it always did -
    /// that is what makes turning identity on unable to break a running
    /// deployment.
    device_id: String,
    /// Every interface that could carry the data plane, not only the one that
    /// routes to the orchestrator (`netif`). An orchestrator too old to read it
    /// ignores it and plans on `host` exactly as before.
    endpoints: Vec<netif::Endpoint>,
}

/// D24. A public key and what this machine says about itself.
///
/// The **fingerprint is hashed here rather than sent as its parts**. It is a
/// stable cross-context identifier for somebody's personal machine, and the
/// orchestrator has no use for the raw `machine_id` and chassis UUID that go
/// into it - only for whether two records are probably one laptop.
#[derive(Serialize)]
struct EnrolBody<'a> {
    public_key: &'a str,
    fingerprint: &'a str,
    node_id: &'a str,
    tier: u8,
    gpu_name: String,
    vram_total_mb: u64,
}

#[derive(Deserialize)]
pub struct Enrolled {
    pub device_id: String,
    #[serde(default)]
    pub new: bool,
}

/// A batch of the trainer's own JSON lines, passed straight through.
///
/// `node_id` is what identifies the reporter. The stage index inside an event
/// cannot: a job with several data-parallel groups has several stages numbered
/// zero, on different machines, doing different work.
#[derive(Serialize)]
struct ProgressBody<'a> {
    node_id: &'a str,
    events: &'a [serde_json::Value],
}

#[derive(Serialize)]
struct HeartbeatBody<'a> {
    node_id: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    vram_free_gb: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    yielded: Option<bool>,
    /// Which of D18's guards fired (#35). Omitted when nothing did.
    ///
    /// The bool alone makes a yielded machine look like a shrug on the
    /// dashboard. An operator looking at a lab that has gone quiet needs to
    /// know whether it is a room of unplugged laptops or a rack that is
    /// overheating, and those are the same `yielded: true`.
    #[serde(skip_serializing_if = "Option::is_none")]
    yield_reason: Option<&'a str>,
    /// Folder sizes and free space (`dscp storage`), so the page shows what the
    /// command does. Omitted until measured.
    #[serde(skip_serializing_if = "Option::is_none")]
    storage: Option<serde_json::Value>,
    /// What is wrong here now, from the catalogue. Always sent, because an
    /// empty list is how the pool learns that something was fixed.
    problems: Vec<problems::Problem>,
    /// What ranks this machine as a coordinator, should the pool need one (D37).
    standby: Standby,
}

/// The two facts about a machine that only it knows and that decide how it
/// ranks as a coordinator. The rest the pool already has.
#[derive(Serialize, Clone, Copy)]
struct Standby {
    /// Whether it has a battery at all: a lid that closes, plugged in or not.
    battery: bool,
    /// When it booted, in seconds since the epoch. 0 where that cannot be read.
    boot_at: u64,
}

/// Read once: the boot time does not change, and reading the clock twice
/// gives two answers a second apart that would reorder two machines.
fn standby() -> Standby {
    static SAID: std::sync::OnceLock<Standby> = std::sync::OnceLock::new();
    *SAID.get_or_init(|| {
        let up =
            std::fs::read_to_string("/proc/uptime").ok().and_then(|s| s.split_whitespace().next()?.parse::<f64>().ok());
        Standby {
            battery: guard::on_battery().is_some(),
            boot_at: up.map(|u| crate::status::now().saturating_sub(u as u64)).unwrap_or(0),
        }
    })
}

/// What the orchestrator says back when a stage reports progress.
///
/// The only channel to a stage that is training: its supervisor is blocked
/// reading the trainer's stdout and asks for nothing, so anything the
/// orchestrator needs to tell it has to come back along the reports.
#[derive(Debug, Clone)]
pub struct Reply {
    pub state: String,
    /// The step this stage's group must restart from, or `NO_RESTART`. Set
    /// after a loss-spike rollback (D21).
    pub restart_at: i64,
    /// Served requests this stage is answering that nobody is reading any more.
    pub dropped: Vec<String>,
}

/// The progress reply's state when the pool says this machine holds no stage
/// of the job any more: its group was dropped, or the job re-planned without
/// it (W27). Not a state the pool has; one this client names.
pub const NOT_A_STAGE: &str = "not-a-stage";

/// The same, when the pool says this machine was placed again in the job
/// (D102): only a coordinator holding the new plan says that, so it is not the
/// answer of one mid-restart, and one is enough to stop the old trainer (D104).
pub const PLACED_AGAIN: &str = "placed-again";

/// "This group was not rewound." Not zero: zero is a real step, and the whole
/// run is exactly what rewinding to it throws away.
pub const NO_RESTART: i64 = -1;

impl Default for Reply {
    /// Hand-written, and the reason is a bug this cost a live run.
    ///
    /// `#[derive(Default)]` gives `restart_at: 0`, and the consumer asks
    /// `restart_at >= 0`. `flush` returns this default whenever a progress POST
    /// fails - which is a transient network error, the most ordinary thing on
    /// this pool - so one failed report told the supervisor to rewind to step 0.
    /// It did: node-b threw away 99 steps mid-run and started again from a
    /// random initialisation, while the orchestrator had recorded no spike at
    /// all. The parse path was already right (`unwrap_or(-1)`); only the
    /// absence of a reply was wrong.
    fn default() -> Self {
        Self { state: String::new(), restart_at: NO_RESTART, dropped: Vec::new() }
    }
}

/// One end of a connection to an adjacent stage.
///
/// Exactly one field is set. Which end answers is the orchestrator's decision,
/// not this worker's: a volunteer sits behind a firewall nobody administers, so
/// the Tier 1 machine listens.
#[derive(Deserialize, Debug, Clone, Default)]
pub struct Link {
    pub listen_port: Option<u16>,
    pub dial: Option<String>,
    /// Every address of the listening end, cable first. Empty from an older
    /// orchestrator, which leaves `dial` as the only way to reach the peer.
    #[serde(default)]
    pub candidates: Vec<netif::Candidate>,
}

/// What an upload says about itself, apart from the bytes.
///
/// A struct rather than six arguments: the adapter and its optimiser state
/// share every field but `kind`, so passing them separately meant two long call
/// sites that had to be kept in step by hand.
pub struct Shard {
    pub rank: u32,
    pub alpha: u32,
    pub targets: String,
    pub step: i64,
    /// `adapter` or `optimizer`. Only the first is the artefact.
    pub kind: &'static str,
}

/// An assignment handed to a worker to evaluate a finished model.
#[derive(Deserialize, Debug, Clone)]
pub struct EvalAssignment {
    #[serde(default)]
    pub job_id: String,
    #[serde(default)]
    pub model_name: String,
    #[serde(default)]
    pub dataset: Option<serde_json::Value>,
    #[serde(default)]
    pub loss_chunk: u32,
    #[serde(default)]
    #[allow(dead_code)]
    pub adapter_url: String,
    #[serde(default = "default_eval_dtype")]
    pub dtype: String,
    #[serde(default = "default_eval_lora_rank")]
    pub lora_rank: u32,
    #[serde(default = "default_eval_lora_alpha")]
    pub lora_alpha: u32,
    #[serde(default = "default_eval_lora_mode")]
    pub lora_mode: String,
    #[serde(default = "default_batch")]
    pub batch: u32,
    #[serde(default = "default_seq_len", alias = "seq", alias = "seq_len")]
    pub seq_len: u32,
    #[serde(default = "default_eval_batches")]
    pub eval_batches: u32,
}

fn default_eval_dtype() -> String {
    "float32".to_string()
}

fn default_eval_lora_rank() -> u32 {
    8
}

fn default_eval_lora_alpha() -> u32 {
    16
}

fn default_eval_lora_mode() -> String {
    "all-linear".to_string()
}

/// What the orchestrator hands out on an assignment poll.
#[derive(Debug, Clone)]
pub enum WorkAssignment {
    Stage(Box<Assignment>),
    Eval(EvalAssignment),
}

fn default_stage_kind() -> String {
    "stage".to_string()
}

/// One part of a path on every platform, for a name from the network that is
/// joined onto a folder here: no separator, no drive or stream (`:`), not
/// empty, `.` or `..`. Checking for `/` alone is the Linux rule; on Windows
/// `\Users\a\...` and `C:x` replace the folder they are joined to.
pub fn one_part(name: &str) -> bool {
    !name.is_empty() && name != "." && name != ".." && !name.contains(['/', '\\', ':', '\0'])
}

/// Refuses a job id or model name that is not a plain name under this
/// machine's folders. Both are joined onto paths here, and one of those paths
/// is emptied with `remove_dir_all`: a job id of `/home/alice` is that folder,
/// since joining an absolute path replaces the base. Whoever answers as the
/// pool (an elected machine, or anyone on the path of one that is not sealed)
/// names them, so they are checked here and not trusted. A model may keep one
/// `org/` part, which is how a Hub id arrives.
pub fn local_names(job_id: &str, model_name: &str) -> Result<(), String> {
    fn plain(part: &str) -> bool {
        !part.is_empty()
            && part.len() <= 128
            && part != "."
            && part != ".."
            && part.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
    }
    let parts: Vec<&str> = model_name.split('/').collect();
    if !plain(job_id) || parts.len() > 2 || !parts.iter().all(|p| plain(p)) {
        return Err(format!(
            "refusing work that names {job_id:?} and {model_name:?}: not plain names under this machine's folders"
        ));
    }
    Ok(())
}

/// What the orchestrator says this worker should run.
#[derive(Deserialize, Debug, Clone)]
pub struct Assignment {
    #[allow(dead_code)]
    pub assigned: bool,
    #[serde(default = "default_stage_kind")]
    #[allow(dead_code)]
    pub kind: String,
    #[serde(default)]
    pub job_id: String,
    #[serde(default)]
    pub model_name: String,
    /// The precision the job was planned at. Loading a different one makes the
    /// plan wrong: the same model is 33 GB at float32 and about 4 GB at nf4.
    #[serde(default)]
    pub dtype: String,
    #[serde(default)]
    pub group_id: u32,
    /// How many data-parallel groups the plan has. The trainer takes group `g`'s
    /// contiguous span of a global order that does not depend on `G` (D21), so a
    /// stage has to know both, and only the plan knows `G`.
    #[serde(default = "one_group")]
    pub groups: u32,
    /// What this job trains on, as the orchestrator's `DatasetSpec` JSON. Passed
    /// through verbatim rather than parsed: the trainer interprets it, and every
    /// field parsed here would be a second place to keep in step.
    #[serde(default)]
    pub dataset: Option<serde_json::Value>,
    /// For `mode = "generate"`: the prompts and how to answer them, passed to
    /// the trainer verbatim for the same reason `dataset` is.
    #[serde(default)]
    pub generate: Option<serde_json::Value>,
    /// How often to score the held-out set, and how many forwards that takes.
    /// From the job, never from this machine: every stage runs the pass in
    /// lockstep, and one that disagreed about when would leave the stage after
    /// it blocked on a frame nobody sends.
    #[serde(default)]
    pub eval_every: u32,
    #[serde(default = "default_eval_batches")]
    pub eval_batches: u32,
    /// What to recompute in backward rather than store: `none`, `mlp`, `block`.
    /// Neither mode is free - `mlp` measured -31.2% memory for +25.9% time and
    /// `block` -48.7% for +40.1%, both at 0.088 ms per MB saved.
    #[serde(default = "default_recompute")]
    pub recompute: String,
    /// Run the head over this many positions at a time. The best trade in the
    /// run: 13.2% of a stage's peak for 1.9% more time.
    #[serde(default)]
    pub loss_chunk: u32,
    /// What a training boundary sends: `none`, or `int8` (D32). Only the
    /// sending stage acts on it; a receiver decodes whatever arrives.
    #[serde(default = "default_boundary_codec")]
    pub boundary_codec: String,
    /// O4: `keep` Adam's moments across an ordinary outer sync (D33), or
    /// `reset` them every time. Re-seeding resets them either way.
    #[serde(default = "default_inner_moments")]
    pub inner_moments: String,
    /// D34: `int8` sends this stage's outer-sync shard as int8 blocks. A
    /// download is decoded whatever it is, so only the upload reads this.
    #[serde(default = "default_boundary_codec")]
    pub sync_codec: String,
    /// D35: optimizer updates per step for this stage's group. 1 from an
    /// orchestrator that predates it, which is what every step used to be.
    #[serde(default = "default_rate")]
    pub rate: f64,
    /// T14b. Steps between checkpoints, one number for every stage of a
    /// launch, sized by the orchestrator (Daly). 0 from an orchestrator that
    /// predates it, which is the 20 every job used.
    #[serde(default)]
    pub checkpoint_every: u32,
    /// DiLoCo outer sync interval (#31). 0 is off, and one group has nothing to
    /// average against. From the job for the same reason `eval_every` is: every
    /// stage of every group has to stop on the same step, and the ones that did
    /// not would be averaged in at a different point in their schedule.
    #[serde(default)]
    pub sync_every: u32,
    /// The tokens this stage's two boundaries handshake with (D79): made by
    /// the coordinator for the two machines at each boundary, so nothing here
    /// derives another boundary's. Empty on an open pool, and for the end a
    /// stage does not have.
    #[serde(default)]
    pub link_up: String,
    #[serde(default)]
    pub link_down: String,
    #[serde(default)]
    pub stage_index: u32,
    #[serde(default)]
    pub total_stages: u32,
    #[serde(default)]
    pub layer_start: u32,
    #[serde(default)]
    pub layer_end: u32,
    #[serde(default)]
    pub upstream: Option<Link>,
    #[serde(default)]
    pub downstream: Option<Link>,
    /// How the job runs. Both come from the plan rather than from this
    /// machine's environment: every stage builds its 1F1B schedule from
    /// `microbatches`, and two stages that disagree wait forever for sends the
    /// other will never make.
    #[serde(default = "default_steps")]
    pub steps: u32,
    #[serde(default = "default_microbatches")]
    pub microbatches: u32,
    /// The shape the planner sized this job against. The trainer used to run at
    /// its own defaults regardless, so the plan and the run disagreed about the
    /// two numbers activation memory scales with.
    #[serde(default = "default_batch")]
    pub batch: u32,
    #[serde(default = "default_seq_len")]
    pub seq_len: u32,
    /// Recompute each block in backward rather than keeping its activations.
    #[serde(default)]
    pub gradient_checkpointing: bool,
    /// Which end of the model this stage owns. Only the owner trains and writes
    /// the embedding or the head - every stage has both resident, and unfreezing
    /// them everywhere would put one tensor in several shards.
    #[serde(default)]
    pub holds_embedding: bool,
    #[serde(default)]
    pub holds_head: bool,
    /// D21's two workloads. `lora` adapts a frozen base (D2); `pretrain` trains
    /// this stage's own blocks. The defaults are what every job did before these
    /// existed, so a worker talking to an older orchestrator runs unchanged.
    #[serde(default = "default_mode")]
    pub mode: String,
    #[serde(default = "default_init")]
    pub init: String,
    #[serde(default = "default_optimizer")]
    pub optimizer: String,
    /// Sprint E. The learning-rate schedule, and the window its decay runs
    /// over. `wsd` because cosine has to be told where the run ends and, under
    /// D23, nothing knows: a job hibernates every night and comes back to a
    /// different pool. `decay_steps` of 0 means the run holds at its peak, so
    /// every checkpoint is a usable place to start from.
    #[serde(default = "default_lr_schedule")]
    pub lr_schedule: String,
    #[serde(default)]
    pub decay_steps: u32,
    /// Linear warmup before the peak. Zero is what every job did before this
    /// existed, so a worker talking to an older orchestrator is unchanged.
    #[serde(default)]
    pub warmup_steps: u32,
    /// The inner optimiser and the adapter (T9). The defaults are the
    /// trainer's own, which is what every job ran at before a job could name
    /// them, so a worker talking to an older orchestrator is unchanged.
    #[serde(default = "default_lr")]
    pub lr: f64,
    #[serde(default)]
    pub weight_decay: f64,
    #[serde(default = "default_eval_lora_rank")]
    pub lora_rank: u32,
    #[serde(default = "default_eval_lora_alpha")]
    pub lora_alpha: u32,
    #[serde(default)]
    pub lora_dropout: f64,
    /// Where to pick up, when this job is recovering from a machine that went
    /// away. -1 means start from scratch, which is the usual answer.
    #[serde(default = "no_resume")]
    pub resume_step: i64,
    /// Steps' worth of windows to step past after resuming, set by the
    /// orchestrator after a loss-spike rollback (D21). Zero on every ordinary
    /// assignment, so a worker one release behind an orchestrator that sets it
    /// simply does not skip - which is a worse run, not a broken one.
    #[serde(default)]
    pub skip_steps: i64,
    /// D25. The half-open range of positions in the global order this group is
    /// leased for the coming interval, and which epoch's permutation they are
    /// positions in.
    ///
    /// `-1` means no lease, which is what a job whose corpus size nobody has
    /// reported yet gets - and that is every job's first stage, since the count
    /// comes from the worker. The trainer then derives its span from `groups`
    /// exactly as it always did, so an orchestrator that does not set these and
    /// a worker that does not read them behave identically to before.
    #[serde(default = "no_span")]
    pub span_start: i64,
    #[serde(default = "no_span")]
    pub span_end: i64,
    #[serde(default)]
    pub span_epoch: i64,
}

fn no_span() -> i64 {
    -1
}

fn no_resume() -> i64 {
    -1
}

fn one_group() -> u32 {
    1
}

fn default_eval_batches() -> u32 {
    4
}

fn default_recompute() -> String {
    "none".to_string()
}

fn default_boundary_codec() -> String {
    "none".to_string()
}

fn default_inner_moments() -> String {
    "keep".to_string()
}

fn default_rate() -> f64 {
    1.0
}

fn default_mode() -> String {
    "lora".to_string()
}

fn default_init() -> String {
    "pretrained".to_string()
}

fn default_optimizer() -> String {
    "adamw".to_string()
}

fn default_lr_schedule() -> String {
    "wsd".to_string()
}

fn default_lr() -> f64 {
    1e-3
}

// An orchestrator too old to send these still produces a runnable job: the same
// single-micro-batch run the worker did before it could be asked for anything else.
fn default_steps() -> u32 {
    24
}

fn default_microbatches() -> u32 {
    1
}

fn default_batch() -> u32 {
    2
}

fn default_seq_len() -> u32 {
    256
}

/// What this machine has, as measured rather than assumed.
#[derive(Debug, Clone, Default)]
pub struct HostFacts {
    pub gpu_name: String,
    pub vram_free_gb: f64,
    pub vram_total_gb: f64,
    pub compute_capability: String,
    pub runtime: String,
    /// D24. Part of the hardware fingerprint, and the one component of it that
    /// survives a reinstall of the operating system.
    pub gpu_uuid: String,
    /// The NVIDIA driver, `(major, minor)`, when nvidia-smi says (S5).
    pub driver: Option<(u32, u32)>,
}

/// The oldest NVIDIA driver CUDA 12 runs on. Below it a machine gets CPU torch.
pub const MIN_DRIVER: (u32, u32) = (525, 60);

/// `"525.105.17"` as `(525, 105)`. A version, not a number: read as a float,
/// 525.105 is less than 525.60, and a driver newer than the floor was given
/// CPU torch (S5).
pub fn parse_driver(text: &str) -> Option<(u32, u32)> {
    let mut it = text.trim().split('.');
    let major = it.next()?.trim().parse().ok()?;
    let minor = it.next().map_or(Some(0), |m| m.trim().parse().ok())?;
    Some((major, minor))
}

/// `(525, 105)` as a person writes it.
pub fn driver_words((major, minor): (u32, u32)) -> String {
    format!("{major}.{minor:02}")
}

/// The card this worker uses, when a person chose one (`DSCP_GPU`): its index
/// as `nvidia-smi` numbers them, or its UUID. O15's first step: on a machine
/// with several cards, one worker per card, each told which. Unset is the
/// first card, as it always was.
pub fn card() -> Option<String> {
    std::env::var("DSCP_GPU").ok().map(|c| c.trim().to_string()).filter(|c| !c.is_empty())
}

/// Which card this is by `nvidia-smi`'s index: 0 when none was chosen, or when
/// the one that was cannot be found (which `card_missing` says, at start).
/// The first card keeps every port, folder and name it always had; each card
/// after it moves to a block of its own (O15, step two).
pub fn card_index() -> u16 {
    static INDEX: std::sync::OnceLock<u16> = std::sync::OnceLock::new();
    *INDEX.get_or_init(|| {
        index_of(card().as_deref(), |c| {
            let mut cmd = smi_on(Some(c.to_string()));
            cmd.args(["--query-gpu=index", "--format=csv,noheader"]);
            output_within(cmd, PROBE_TIMEOUT)
                .ok()
                .filter(|o| o.status.success())
                .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        })
    })
}

/// A card's index from what a person wrote: the index itself, or what
/// `nvidia-smi` says it is for a UUID or a bus id.
fn index_of(card: Option<&str>, ask: impl FnOnce(&str) -> Option<String>) -> u16 {
    let Some(card) = card else { return 0 };
    card.parse().ok().or_else(|| ask(card).and_then(|i| i.lines().next()?.trim().parse().ok())).unwrap_or(0)
}

/// How long a look at the card or the session may take.
pub const PROBE_TIMEOUT: Duration = Duration::from_secs(10);

/// `cmd`'s status and stdout, or an error once it has run past `limit`, when
/// it is killed.
///
/// `nvidia-smi` on a wedged driver does not come back, and it ran with no
/// limit from the guard's thread every 2 s and from every heartbeat and
/// registration: each of those threads stopped without a word (W20).
pub fn output_within(mut cmd: Command, limit: Duration) -> std::io::Result<std::process::Output> {
    use std::io::Read;
    use std::process::Stdio;

    let mut child = cmd.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::null()).spawn()?;
    // Read beside, so that a child filling its pipe is not waited on forever.
    let mut out = child.stdout.take().ok_or_else(|| std::io::Error::other("no stdout"))?;
    let reader = thread::spawn(move || {
        let mut got = Vec::new();
        let _ = out.read_to_end(&mut got);
        got
    });
    let deadline = std::time::Instant::now() + limit;
    loop {
        if let Some(status) = child.try_wait()? {
            let stdout = reader.join().unwrap_or_default();
            return Ok(std::process::Output { status, stdout, stderr: Vec::new() });
        }
        if std::time::Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            return Err(std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                format!("{:?} ran longer than {limit:?}", cmd.get_program()),
            ));
        }
        thread::sleep(Duration::from_millis(20));
    }
}

/// `nvidia-smi`, asking about this worker's card only when one was chosen.
pub fn smi() -> Command {
    smi_on(card())
}

/// Where `nvidia-smi` is: on PATH, else where each OS's driver puts it when
/// PATH does not say. A Windows driver installs it in System32 (older ones in
/// the NVSMI folder), and WSL in `/usr/lib/wsl/lib`, which a service's PATH
/// leaves out: asked by name alone, those machines read as having no card.
pub fn smi_program() -> &'static std::path::Path {
    static AT: std::sync::OnceLock<std::path::PathBuf> = std::sync::OnceLock::new();
    AT.get_or_init(|| find_smi(std::env::var_os("PATH"), &smi_places()))
}

fn smi_places() -> Vec<std::path::PathBuf> {
    use std::path::PathBuf;
    if cfg!(windows) {
        let under = |var: &str, rest: &str| std::env::var_os(var).map(|v| PathBuf::from(v).join(rest));
        [
            under("SystemRoot", "System32\\nvidia-smi.exe"),
            under("ProgramFiles", "NVIDIA Corporation\\NVSMI\\nvidia-smi.exe"),
        ]
        .into_iter()
        .flatten()
        .collect()
    } else {
        ["/usr/lib/wsl/lib/nvidia-smi", "/usr/bin/nvidia-smi", "/usr/local/bin/nvidia-smi"].map(PathBuf::from).to_vec()
    }
}

fn find_smi(path: Option<std::ffi::OsString>, places: &[std::path::PathBuf]) -> std::path::PathBuf {
    let name = if cfg!(windows) { "nvidia-smi.exe" } else { "nvidia-smi" };
    path.iter()
        .flat_map(std::env::split_paths)
        .map(|dir| dir.join(name))
        .chain(places.iter().cloned())
        .find(|p| p.is_file())
        .unwrap_or_else(|| std::path::PathBuf::from(name))
}

fn smi_on(card: Option<String>) -> Command {
    let mut cmd = Command::new(smi_program());
    if let Some(c) = card {
        cmd.arg("-i").arg(c);
    }
    cmd
}

/// Make the chosen card the only one every program this worker starts can see.
///
/// Set in this process's environment at its start, before any thread, so the
/// trainer, a provision's check and a verification all inherit it.
/// `PCI_BUS_ID` because CUDA otherwise numbers the fastest card first and
/// `nvidia-smi` by bus, and index 1 would be two different cards.
/// Why the card a person chose is not one this worker can use, or None.
///
/// Said rather than run on the CPU: a worker told to use card 5 on a machine
/// with two is a mistake in its unit, and contributing CPU in silence would
/// hide it for as long as nobody looked at the pool's list.
pub fn card_missing() -> Option<String> {
    let c = card()?;
    let mut cmd = smi();
    cmd.args(["--query-gpu=index", "--format=csv,noheader"]);
    let ok = output_within(cmd, PROBE_TIMEOUT).is_ok_and(|o| o.status.success());
    if ok {
        return None;
    }
    let mut cmd = Command::new(smi_program());
    cmd.arg("-L");
    let listed = output_within(cmd, PROBE_TIMEOUT)
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|l| !l.is_empty())
        .unwrap_or_else(|| "nvidia-smi lists no card".to_string());
    Some(format!("DSCP_GPU={c} names no card on this machine. Use an index or a UUID of these:\n{listed}"))
}

pub fn confine_to_card() {
    if let Some(c) = card() {
        std::env::set_var("CUDA_DEVICE_ORDER", "PCI_BUS_ID");
        std::env::set_var("CUDA_VISIBLE_DEVICES", c);
    }
}

pub fn probe_host() -> HostFacts {
    let mut facts = HostFacts::default();
    let mut cmd = smi();
    cmd.args([
        "--query-gpu=name,memory.free,memory.total,compute_cap,uuid,driver_version",
        "--format=csv,noheader,nounits",
    ]);
    if let Ok(out) = output_within(cmd, PROBE_TIMEOUT) {
        if out.status.success() {
            let text = String::from_utf8_lossy(&out.stdout);
            if let Some(line) = text.lines().next() {
                let f: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
                if f.len() >= 4 {
                    facts.gpu_name = f[0].to_string();
                    // nvidia-smi reports MiB; the orchestrator plans in GB.
                    facts.vram_free_gb = f[1].parse::<f64>().unwrap_or(0.0) * 1.048576 / 1000.0;
                    facts.vram_total_gb = f[2].parse::<f64>().unwrap_or(0.0) * 1.048576 / 1000.0;
                    // "8.6" becomes "sm_86", which is how everything else names it.
                    facts.compute_capability = format!("sm_{}", f[3].replace('.', ""));
                    // Absent on an older driver, which is the empty string
                    // rather than a guess: a fingerprint that varied with the
                    // driver version would identify a driver, not a laptop.
                    facts.gpu_uuid = f.get(4).map(|s| s.to_string()).unwrap_or_default();
                    facts.driver = f.get(5).and_then(|v| parse_driver(v));
                }
            }
        }
    }
    // What this machine *offers*, when that is less than it has: a lab machine
    // whose owner keeps half the card, or two workers sharing one GPU. Only free
    // VRAM is capped, because that is what the planner places stages against;
    // the total stays a fact about the hardware.
    if let Some(cap) = std::env::var("DSCP_VRAM_LIMIT_GB").ok().and_then(|v| v.parse::<f64>().ok()) {
        if cap > 0.0 {
            facts.vram_free_gb = facts.vram_free_gb.min(cap);
        }
    }
    offer_only_what_trains(&mut facts);
    say_why_no_card(&facts);
    facts
}

/// Why a machine with no NVIDIA card nvidia-smi can read is not given work (S6).
///
/// It registered, idled and was never told: an AMD or Intel GPU, or an NVIDIA
/// one with no driver, reads here as no GPU at all. From the PCI vendor of
/// each display device, so a machine with an NVIDIA card beside an integrated
/// one (node-a) is not told its card is unsupported.
fn say_why_no_card(facts: &HostFacts) {
    let why = if facts.gpu_name.is_empty() { no_card_reason(&display_vendors()) } else { None };
    for code in ["gpu-unsupported", "driver-missing", "no-nvidia-here"] {
        if why.as_ref().is_none_or(|p| p.code != code) {
            status::clear(code);
        }
    }
    if let Some(p) = why {
        status::raise(p);
    }
}

/// Why this machine has no card a pool can use (D40), as the agent says it:
/// for `doctor`, on a machine `nvidia-smi` found nothing on. `None` for a
/// headless server with no display device at all.
pub fn why_no_card() -> Option<problems::Problem> {
    no_card_reason(&display_vendors())
}

/// What a machine's display devices are, as PCI vendor ids (`0x10de`).
///
/// Linux from `/sys/class/drm`; Windows from its video controllers' PnP ids
/// (`PCI\\VEN_10DE&...`), since it has no `/sys`; a Mac has no NVIDIA card
/// to find, which `Vendors::Mac` says.
enum Vendors {
    Pci(Vec<String>),
    Mac,
    Jetson,
}

fn display_vendors() -> Vendors {
    if cfg!(target_os = "macos") {
        return Vendors::Mac;
    }
    // A Jetson's GPU is on the SoC, not on PCI, and its PyTorch is NVIDIA's
    // own build: it is named rather than read as a machine with no card.
    if std::path::Path::new("/etc/nv_tegra_release").exists() {
        return Vendors::Jetson;
    }
    if cfg!(windows) {
        let mut cmd = Command::new("powershell");
        cmd.args(["-NoProfile", "-NonInteractive", "-Command", "(Get-CimInstance Win32_VideoController).PNPDeviceID"]);
        let said = output_within(cmd, PROBE_TIMEOUT).map(|o| String::from_utf8_lossy(&o.stdout).to_string());
        return Vendors::Pci(vendors_from_pnp(&said.unwrap_or_default()));
    }
    Vendors::Pci(drm_vendors(std::path::Path::new("/sys/class/drm")))
}

fn drm_vendors(drm: &std::path::Path) -> Vec<String> {
    std::fs::read_dir(drm)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| std::fs::read_to_string(e.path().join("device").join("vendor")).ok())
        .map(|v| v.trim().to_ascii_lowercase())
        .collect()
}

/// `0x10de` from each `PCI\\VEN_10DE&DEV_...` line Windows gives.
fn vendors_from_pnp(text: &str) -> Vec<String> {
    text.lines()
        .filter_map(|l| {
            let at = l.to_ascii_uppercase().find("VEN_")?;
            let id = l.get(at + 4..at + 8)?;
            id.chars().all(|c| c.is_ascii_hexdigit()).then(|| format!("0x{}", id.to_ascii_lowercase()))
        })
        .collect()
}

fn no_card_reason(found: &Vendors) -> Option<problems::Problem> {
    let vendors = match found {
        Vendors::Mac => return Some(problems::say("no-nvidia-here", &[])),
        Vendors::Jetson => {
            return Some(problems::say(
                "gpu-unsupported",
                &[("vendor", "an NVIDIA Jetson, whose PyTorch is not yet one a pool installs")],
            ))
        }
        Vendors::Pci(v) => v,
    };
    if vendors.iter().any(|v| v == "0x10de") {
        return Some(problems::say("driver-missing", &[]));
    }
    // Microsoft's basic display adapter is no card at all.
    let named = vendors.iter().find_map(|v| match v.as_str() {
        "0x1002" => Some("AMD"),
        "0x8086" => Some("Intel"),
        "0x5143" => Some("Qualcomm"),
        "0x106b" => Some("Apple"),
        _ => None,
    });
    match named {
        Some(other) => Some(problems::say("gpu-unsupported", &[("vendor", other)])),
        // A Linux server with no display device has nothing to be told: it
        // is a coordinator, or a machine whose card a person passed through.
        None if vendors.iter().all(|v| v == "0x1414") && !cfg!(windows) => None,
        None => Some(problems::say("no-nvidia-here", &[])),
    }
}

/// A card this machine's torch cannot use is offered as no memory at all (S5).
///
/// Below `MIN_DRIVER` provisioning installs CPU torch, and the card went on
/// being advertised: the planner put GPU-sized stages on it and every job it
/// took failed. The card stays named, and the total stays a fact about it.
fn offer_only_what_trains(facts: &mut HostFacts) {
    match facts.driver {
        Some(v) if v < MIN_DRIVER => {
            facts.vram_free_gb = 0.0;
            status::raise(problems::say("driver-too-old", &[("version", &driver_words(v))]));
        }
        _ => status::clear("driver-too-old"),
    }
}

/// Resolve a host to one address, in Rust, never through glibc.
///
/// `std`'s resolver calls `getaddrinfo`, which loads its NSS modules with
/// `dlopen` at runtime. The release binary is statically linked so it runs on
/// whatever glibc a student's laptop has, and those modules are not inside it:
/// a static build **segfaults** on the first hostname lookup and works
/// perfectly against a bare IP, which is the worst possible way to find out.
/// Verified by doing exactly that.
fn resolve(host: &str) -> Option<IpAddr> {
    resolve_all(host).into_iter().next()
}

/// Every address `host` names, through the same resolver: the only way any
/// code here may turn a name into addresses (see `resolve`).
pub fn resolve_all(host: &str) -> Vec<IpAddr> {
    if let Ok(ip) = host.parse::<IpAddr>() {
        return vec![ip];
    }
    if let Some(at) = crate::discovery::scoped(host, 0) {
        return vec![at.ip()];
    }
    // hickory is async and this supervisor is not, so the runtime exists for
    // the length of one lookup. Built inside it, because the resolver registers
    // with the reactor it is created under.
    let Ok(rt) = tokio::runtime::Builder::new_current_thread().enable_all().build() else {
        return Vec::new();
    };
    rt.block_on(async {
        let Ok(builder) = hickory_resolver::Resolver::builder_tokio() else { return Vec::new() };
        builder.build().lookup_ip(host).await.map(|got| got.iter().collect()).unwrap_or_default()
    })
}

/// The address a peer on the same network would have to dial to reach us.
///
/// A UDP connect sends nothing; it only makes the kernel pick a route, which is
/// the point. Asking the hostname resolver instead returns whatever /etc/hosts
/// says, which on a laptop is usually 127.0.0.1.
pub fn local_address_towards(orchestrator: &str) -> String {
    // A link-local pool needs its zone to route to, which only its scoped
    // address keeps (S3).
    let to = match crate::discovery::scoped(pool_host(orchestrator), 9) {
        Some(at) => at,
        None => {
            let Some(ip) = pool_ip(orchestrator) else { return String::new() };
            SocketAddr::new(ip, 9)
        }
    };
    let any = if to.is_ipv4() { "0.0.0.0:0" } else { "[::]:0" };
    if let Ok(sock) = UdpSocket::bind(any) {
        if sock.connect(to).is_ok() {
            if let Ok(addr) = sock.local_addr() {
                return addr.ip().to_string();
            }
        }
    }
    String::new()
}

/// The host the orchestrator's URL names, unbracketed.
fn pool_host(orchestrator: &str) -> &str {
    let authority =
        orchestrator.trim_start_matches("http://").trim_start_matches("https://").split('/').next().unwrap_or("");
    // An IPv6 host is bracketed, and holds the colons a port is split at (S24).
    match authority.strip_prefix('[') {
        Some(v6) => v6.split(']').next().unwrap_or(""),
        None => authority.split(':').next().unwrap_or(""),
    }
}

/// The address the orchestrator's URL names.
pub fn pool_ip(orchestrator: &str) -> Option<IpAddr> {
    resolve(pool_host(orchestrator))
}

/// One spot-check the orchestrator wants run (#33).
///
/// It carries the claim's **indices and not its values**. A verifier handed the
/// committed values could echo them back and pass everything without computing
/// anything, which is the cheapest possible way to be a useless verifier.
#[derive(Debug, Clone, Deserialize)]
pub struct Challenge {
    pub job_id: String,
    /// Whose claim is being checked - not this machine.
    pub node_id: String,
    pub step: u32,
    pub microbatch: u32,
    pub layers: (u32, u32),
    #[serde(default)]
    pub indices: Vec<u64>,
    /// The step whose adapter reproduces the weights that made the claim.
    /// "The current adapter" is a different model.
    pub weights_at: i64,
    #[serde(default)]
    pub group_id: u32,
    #[serde(default = "one_group")]
    pub groups: u32,
    #[serde(default)]
    pub model_name: String,
    #[serde(default)]
    pub dataset: Option<serde_json::Value>,
    #[serde(default = "one_group")]
    pub microbatches: u32,
    #[serde(default = "one_group")]
    pub batch: u32,
    #[serde(default)]
    pub seq_len: u32,
    #[serde(default)]
    pub lora_rank: u32,
    #[serde(default)]
    pub lora_alpha: u32,
    /// The windows the claim says its micro-batch was made of, by id in
    /// `corpus`, cut `width` wide (D20). Empty from a claim that names none.
    #[serde(default)]
    pub windows: Vec<u64>,
    #[serde(default)]
    pub corpus: String,
    #[serde(default)]
    pub width: u32,
}

impl Challenge {
    /// What to ask the pool for the claim's windows, when it names them.
    pub fn windows_query(&self) -> Option<Vec<(&'static str, String)>> {
        if self.windows.is_empty() || self.corpus.is_empty() || self.width < 2 {
            return None;
        }
        let ids = self.windows.iter().map(u64::to_string).collect::<Vec<_>>().join(",");
        Some(vec![("width", self.width.to_string()), ("windows", ids)])
    }
}

/// The token this worker was given at registration, for the life of the process.
///
/// Process-global rather than a field, because `Client` is built fresh at half a
/// dozen call sites - the poller, the heartbeat thread, each upload - and a
/// credential held per instance would be minted once and then unavailable to
/// every other one.
static TOKEN: RwLock<String> = RwLock::new(String::new());

/// A request answered 401 "register again" wakes the heartbeat thread, which
/// registers (W33). While a trainer runs that thread is the only one that
/// does, and asleep for its 30 s it left every progress report and sync of
/// that time refused after the coordinator changed. Not within `IN_FLIGHT` of
/// a registration or of the last beat: a 401 then is a request sent with the
/// old token, a beat just after a registration reads to the detector as an
/// interval of a fraction of a second, and a pool that keeps refusing the
/// registration would be asked every second, as often as progress is sent.
pub(crate) struct Wake {
    state: Mutex<(bool, Option<Instant>)>,
    rung: Condvar,
}

const IN_FLIGHT: Duration = Duration::from_secs(5);

impl Wake {
    pub(crate) const fn new() -> Self {
        Wake { state: Mutex::new((false, None)), rung: Condvar::new() }
    }

    /// The coordinator does not know this machine's token. Not once the pool
    /// refused the device: the heartbeat would only be refused again.
    pub(crate) fn forgotten(&self) {
        if device_refused() {
            return;
        }
        if let Ok(mut s) = self.state.lock() {
            if s.1.is_some_and(|at| at.elapsed() < IN_FLIGHT) {
                return;
            }
            s.0 = true;
            self.rung.notify_all();
        }
    }

    /// A registration went through.
    pub(crate) fn registered(&self) {
        if let Ok(mut s) = self.state.lock() {
            *s = (false, Some(Instant::now()));
        }
    }

    /// Quiet for `IN_FLIGHT` from a beat, as from a registration.
    fn beaten(s: &mut (bool, Option<Instant>)) {
        *s = (false, Some(Instant::now()));
    }

    /// Sleep `interval`, or until `forgotten`. True when woken early.
    pub(crate) fn until_next_beat(&self, interval: Duration) -> bool {
        let Ok(s) = self.state.lock() else {
            thread::sleep(interval);
            return false;
        };
        match self.rung.wait_timeout_while(s, interval, |s| !s.0) {
            Ok((mut s, waited)) => {
                Self::beaten(&mut s);
                !waited.timed_out()
            }
            Err(_) => false,
        }
    }
}

pub(crate) static WAKE: Wake = Wake::new();

/// This machine's storage, as last measured, for the next heartbeat to carry.
/// Process-wide for the reason the token is: several `Client`s heartbeat.
static STORAGE: RwLock<Option<serde_json::Value>> = RwLock::new(None);

/// Set what the heartbeats tell the coordinator about this machine's disk.
pub fn set_storage(report: serde_json::Value) {
    if let Ok(mut slot) = STORAGE.write() {
        *slot = Some(report);
    }
}

/// What the last registration advertised. The heartbeat compares the machine's
/// interfaces against it and registers again when they differ, so a cable
/// plugged in mid-afternoon reaches the planner within one beat rather than at
/// the end of the next job.
static ADVERTISED: RwLock<Vec<netif::Endpoint>> = RwLock::new(Vec::new());

/// Where the heavy transfers go when a cable joins this machine to the
/// orchestrator's: outer-sync shards and checkpoints, a whole model per group
/// per outer step. `None` sends them the way everything else goes. Found by
/// `refresh_bulk_route` at registration, and forgotten on the first transfer
/// that fails over it, so an unplugged cable costs one retry and no more.
static BULK: RwLock<Option<(SocketAddr, reqwest::blocking::Client)>> = RwLock::new(None);

/// The name the bulk client resolves to the cable's address. A zone cannot go
/// in a URL, so the address is pinned by `ClientBuilder::resolve` instead, and
/// `.invalid` makes sure nothing ever resolves this name any other way.
const BULK_HOST: &str = "dscp-orchestrator.invalid";

#[derive(Deserialize)]
struct OrchestratorAddrs {
    instance: String,
    #[serde(default)]
    addrs: Vec<String>,
}

/// The pool whose key every request's TLS is checked against, once this
/// machine has found its pool answering that way (`pool::reachable`). Empty
/// on a machine that was pointed at an address by hand.
static PINNED: RwLock<String> = RwLock::new(String::new());

/// The version the pool said it runs when it turned this machine away for
/// running another (`register`, 409), for the agent to align to.
static POOL_RUNS: RwLock<Option<String>> = RwLock::new(None);

pub fn pool_runs() -> Option<String> {
    POOL_RUNS.read().ok().and_then(|v| v.clone())
}

/// A release's version as the pool states it (`0.12.10`, `1.0.0-rc.1`):
/// it is shown as the command to run and is the version the agent aligns
/// to, so anything else the header says is not taken.
fn a_version(v: &str) -> bool {
    let core = v.split(['-', '+']).next().unwrap_or("");
    v.len() <= 32
        && v.chars().all(|c| c.is_ascii_alphanumeric() || ".-+".contains(c))
        && core.split('.').count() == 3
        && core.split('.').all(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
}

/// The id `pin_to` was last told, or empty.
pub fn pinned() -> String {
    PINNED.read().map(|p| p.clone()).unwrap_or_default()
}

pub fn pin_to(pool_id: &str) {
    if let Ok(mut slot) = PINNED.write() {
        *slot = pool_id.to_string();
    }
    crate::status::update(|s| s.pin = pool_id.to_string());
}

/// Where the pool is now, when that is not where this agent first found it,
/// and how many times it has moved (D37). A machine of the pool that takes
/// it over answers at another address and on another key, and every client
/// in this process, whichever thread built it and with whatever address,
/// goes there from its next request.
static FOLLOWED: RwLock<(u64, String, String)> = RwLock::new((0, String::new(), String::new()));

fn followed() -> (u64, String) {
    FOLLOWED.read().map(|f| (f.0, f.1.clone())).unwrap_or_default()
}

/// How many times this process has followed its pool somewhere else. A
/// coordinator that took the pool over started from a copy, which may not
/// hold what was sent to the last one.
pub fn moves() -> u64 {
    followed().0
}

/// Go to `base` from now on. The pin is whatever `pin_to` was last told,
/// which whoever found `base` set first. False when that is where this
/// process already goes.
pub fn follow(base: &str) -> bool {
    let base = base.trim_end_matches('/');
    let pin = pinned();
    let Ok(mut now) = FOLLOWED.write() else { return false };
    if now.1 == base && now.2 == pin {
        return false;
    }
    *now = (now.0 + 1, base.to_string(), pin);
    // The cable led to the coordinator that is gone.
    if let Ok(mut bulk) = BULK.write() {
        *bulk = None;
    }
    crate::status::update(|s| s.orchestrator = base.to_string());
    true
}

/// Where a model fetch reaches the pool's mirror, and the pool it must be (D106).
///
/// The fetcher is a Python process, so it is told: the address, over the cable
/// when one joins this machine to the coordinator, as `heavy` sends a
/// checkpoint, and the pool's id, which it checks the certificate against as
/// `pin.rs` does. A joined machine knows its pool from its join file, never
/// from `DSCP_ORCHESTRATOR`, and fetched every model from the Hub until this.
pub fn mirror_root(base: &str) -> (String, String) {
    let (moved, now) = followed();
    let base = if moved > 0 && !now.is_empty() { now } else { base.to_string() };
    let cable = BULK.read().ok().and_then(|b| b.as_ref().map(|(sa, _)| *sa));
    (mirror_url(&base, cable), pinned())
}

/// The cable's address in place of the pool's when it is IPv4: a link-local
/// IPv6 address needs a zone, which a URL cannot carry.
fn mirror_url(base: &str, cable: Option<SocketAddr>) -> String {
    let base = base.trim_end_matches('/');
    match cable {
        Some(SocketAddr::V4(v4)) => format!("{}://{v4}", base.split("://").next().unwrap_or("http")),
        _ => base.to_string(),
    }
}

/// A client builder for talking to the pool: pinned to it when there is a pin.
pub(crate) fn to_pool() -> Result<reqwest::blocking::ClientBuilder, String> {
    let pool_id = PINNED.read().map(|p| p.clone()).unwrap_or_default();
    // A pool reached over a bare cable is known by a name only this resolves (S3).
    let b = crate::discovery::resolving(reqwest::blocking::Client::builder());
    if pool_id.is_empty() {
        return Ok(b);
    }
    Ok(b.use_preconfigured_tls(crate::pin::config(&pool_id)?))
}

fn bulk_client(sa: SocketAddr, timeout: Duration) -> Option<reqwest::blocking::Client> {
    to_pool().ok()?.timeout(timeout).pool_idle_timeout(POOL_IDLE_TIMEOUT).resolve(BULK_HOST, sa).build().ok()
}

/// The addresses of the orchestrator this machine would reach through a cable:
/// link-local ones through each local wired zone, routed ones only when the
/// kernel's route to them leaves through a wired interface. Pure apart from the
/// routing lookup, which is a UDP connect and sends nothing.
fn wired_routes(addrs: &[String], port: u16, locals: &[netif::Local]) -> Vec<SocketAddr> {
    let own: Vec<IpAddr> = locals.iter().flat_map(|l| l.addrs.clone()).collect();
    let zones = netif::zones_from(locals);
    let mut out = Vec::new();
    for a in addrs {
        let Ok(ip) = a.parse::<IpAddr>() else { continue };
        if own.contains(&ip) {
            continue; // our own address: the orchestrator is on this machine
        }
        match ip {
            IpAddr::V6(v6) if (v6.segments()[0] & 0xffc0) == 0xfe80 => {
                for (idx, _) in &zones {
                    out.push(SocketAddr::V6(SocketAddrV6::new(v6, port, 0, *idx)));
                }
            }
            _ => {
                if netif::egress_kind(ip, locals) == Some(netif::Kind::Wired) {
                    out.push(SocketAddr::new(ip, port));
                }
            }
        }
    }
    out
}

/// This worker's token, for handing to the Python fetcher (#34).
///
/// The model mirror lives on the orchestrator and requires an enrolled worker,
/// but the fetcher is a separate process talking to it with `urllib` - so the
/// credential has to cross as an environment variable. Empty on an open pool,
/// where the mirror does not ask for one.
pub fn token() -> String {
    TOKEN.read().map(|t| t.clone()).unwrap_or_default()
}

/// The one thing a person types when installing a worker. Empty means the pool
/// is open, which is a legitimate way to run this and is the orchestrator's
/// decision to make, not ours: we send what we have and let it refuse.
fn enrolment_secret() -> String {
    std::env::var("DSCP_ENROLMENT_SECRET").unwrap_or_default()
}

/// Where a client goes and what it goes with, as of one move of the pool.
struct Conn {
    moved: u64,
    base: String,
    http: reqwest::blocking::Client,
}

fn pool_http() -> Result<reqwest::blocking::Client, String> {
    to_pool()?
        .timeout(HTTP_TIMEOUT)
        // Below the orchestrator's keep-alive, or every slow request fails.
        .pool_idle_timeout(POOL_IDLE_TIMEOUT)
        .build()
        .map_err(|e| format!("cannot build an HTTP client: {e}"))
}

/// What a dial-back answered: each port and whether it opened, and the
/// address the pool dialled, which an older pool does not say.
pub type DialedBack = (Vec<(u16, bool)>, Option<String>);

pub struct Client {
    conn: std::sync::Mutex<Conn>,
    node_id: String,
    tier: u8,
    data_port: u16,
    /// D24. Set once the key has been enrolled, and sent with every
    /// registration so a session belongs to this laptop rather than to a label.
    device_id: String,
    /// A dataset this fetches is one the job in hand waits on, and its
    /// progress goes in the status file for the app (F22).
    shows: bool,
}

/// How often a download the app shows writes its progress.
const PROGRESS_EVERY: Duration = Duration::from_secs(1);

/// What a fetch is, as the app shows it: the data a run trains on, whether a
/// dataset as uploaded, a corpus built from one or the windows leased of it.
fn shown_as(what: &str) -> Option<&'static str> {
    matches!(what, "dataset" | "corpus" | "span").then_some("dataset")
}

/// How long to wait for the orchestrator to acknowledge a goodbye.
///
/// Short, because this runs while the machine is on its way down and the whole
/// point is to be quick. A goodbye nobody hears costs the pool a couple of
/// minutes of detector patience; a shutdown that hangs waiting to say it costs
/// a student their laptop closing.
pub const DETACH_TIMEOUT: Duration = Duration::from_secs(3);

/// How long a pooled connection may sit idle before this client drops it.
///
/// **Must stay below the orchestrator's keep-alive.** uvicorn closes an idle
/// keep-alive connection after `timeout_keep_alive` seconds; reqwest's default
/// is to keep one for **90**. So every request made more than that many seconds
/// after the last one was handed a socket the server had already closed, and
/// reqwest reported it as `error sending request for url` - a message that reads
/// like the network is down when the network is idle and fine.
///
/// Measured against the live orchestrator from node-a, one connection, varying
/// the idle gap: 0 s -> 200, 3 s -> 200, **8 s -> RemoteDisconnected**, and the
/// next request on a fresh connection -> 200. The assignment poll interval is
/// longer than the keep-alive, so it failed essentially every time.
///
/// It only became fatal with more than one group: a missed poll is a missed
/// heartbeat, phi-accrual calls the machine dead, recovery re-plans, and
/// `recovery found nothing left that can hold the job` rejects a job whose
/// stages are all healthy and training. Four multi-group runs died this way,
/// each with the surviving group holding at the barrier.
const POOL_IDLE_TIMEOUT: Duration = Duration::from_secs(2);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SyncStatus {
    Done(u64),
    Pending,
    NeedUpload,
}

impl Client {
    pub fn new(base: &str, node_id: &str, tier: u8, data_port: u16) -> Result<Self, String> {
        // Where the pool has moved to, over the address this was called
        // with: a thread started before the move still names the old one.
        let (moved, now) = followed();
        let base = if now.is_empty() { base.trim_end_matches('/').to_string() } else { now };
        Ok(Self {
            conn: std::sync::Mutex::new(Conn { moved, base, http: pool_http()? }),
            node_id: node_id.to_string(),
            tier,
            data_port,
            device_id: String::new(),
            shows: false,
        })
    }

    /// Show the progress of the datasets this fetches in the status file.
    pub fn showing_progress(mut self) -> Self {
        self.shows = true;
        self
    }

    /// Where this client goes, and with what, after any move of the pool
    /// since it was built.
    fn conn(&self) -> (String, reqwest::blocking::Client) {
        let (moved, now) = followed();
        let mut conn = self.conn.lock().unwrap_or_else(|p| p.into_inner());
        if conn.moved != moved {
            if let Ok(http) = pool_http() {
                *conn = Conn { moved, base: now, http };
            }
        }
        (conn.base.clone(), conn.http.clone())
    }

    pub(crate) fn base(&self) -> String {
        self.conn().0
    }

    fn http(&self) -> reqwest::blocking::Client {
        self.conn().1
    }

    /// The same device as the client that enrolled or resumed it. Every client
    /// that registers needs it: the poll loop re-registers after every job, and
    /// one built without it opened each later session bound to no device, so a
    /// laptop's credit stopped reaching it from its second job on.
    pub fn with_device(mut self, device_id: &str) -> Self {
        self.device_id = device_id.to_string();
        self
    }

    /// D24. Present this machine's public key and take the name it hashes to.
    ///
    /// Called once, before the first registration. Best effort on purpose: an
    /// orchestrator too old to have the route, or a pool that has not turned
    /// identity on, leaves `device_id` empty and everything downstream behaves
    /// exactly as it did - which is what makes this safe to ship to a fleet
    /// that is already running.
    ///
    /// The enrolment secret, like registration, because it buys the same thing:
    /// the right to be known.
    pub fn enrol_device(
        &mut self,
        public_key: &str,
        fingerprint: &str,
        gpu_name: String,
        vram_total_mb: u64,
    ) -> Result<Enrolled, String> {
        let body =
            EnrolBody { public_key, fingerprint, node_id: &self.node_id, tier: self.tier, gpu_name, vram_total_mb };
        let mut rb = self.http().post(self.url("/devices/enrol")).json(&body);
        let secret = enrolment_secret();
        if !secret.is_empty() {
            rb = rb.bearer_auth(secret);
        }
        let resp = rb.send().map_err(|e| format!("enrol failed: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("enrol refused with {}", resp.status()));
        }
        let got: Enrolled = resp.capped_json().map_err(|e| format!("enrol reply is not JSON: {e}"))?;
        self.device_id = got.device_id.clone();
        Ok(got)
    }

    /// D24. Prove the key this machine already holds, and take a token for it.
    ///
    /// **This is what makes a laptop that wakes on a different subnet still
    /// itself.** Registration mints a token from the enrolment secret, so a
    /// worker that restarted was a machine nobody had seen before; a signature
    /// over a nonce says which machine, and says it without the shared secret
    /// having to be on the laptop at all.
    ///
    /// Returns the `node_id` the orchestrator has on file, which may not be the
    /// one this process was started with - the device is what is durable and
    /// the label is not.
    pub fn resume_device(&mut self, device_id: &str, sign: impl FnOnce(&[u8]) -> String) -> Result<String, String> {
        let node_id = self.prove_device(device_id, sign)?;
        self.device_id = device_id.to_string();
        Ok(node_id)
    }

    /// The challenge and the signature, and the token they buy.
    fn prove_device(&self, device_id: &str, sign: impl FnOnce(&[u8]) -> String) -> Result<String, String> {
        #[derive(Serialize)]
        struct ChallengeBody<'a> {
            device_id: &'a str,
        }
        #[derive(Deserialize)]
        struct ChallengeReply {
            nonce: String,
        }
        #[derive(Serialize)]
        struct ResumeBody<'a> {
            device_id: &'a str,
            nonce: &'a str,
            signature: &'a str,
        }
        #[derive(Deserialize)]
        struct ResumeReply {
            #[serde(default)]
            node_id: String,
            #[serde(default)]
            token: String,
        }

        let ch: ChallengeReply = self
            .http()
            .post(self.url("/devices/challenge"))
            .json(&ChallengeBody { device_id })
            .send()
            .map_err(|e| format!("challenge failed: {e}"))?
            .capped_json()
            .map_err(|e| format!("challenge reply is not JSON: {e}"))?;

        let signature = sign(&crate::identity::resume_message(&ch.nonce, device_id));
        let resp = self
            .http()
            .post(self.url("/devices/resume"))
            .json(&ResumeBody { device_id, nonce: &ch.nonce, signature: &signature })
            .send()
            .map_err(|e| format!("resume failed: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("resume refused with {}", resp.status()));
        }
        let got: ResumeReply = resp.capped_json().map_err(|e| format!("resume reply is not JSON: {e}"))?;
        if !got.token.is_empty() {
            if let Ok(mut slot) = TOKEN.write() {
                *slot = got.token.clone();
            }
        }
        Ok(got.node_id)
    }

    /// A fresh token for this machine's own key, when the one it holds has
    /// stopped working and there is no shared secret to fall back on (D36).
    fn renew_token(&self) -> Result<(), String> {
        let me = crate::identity::Identity::load_or_create(&crate::home())?;
        self.prove_device(&me.device_id, |msg| me.sign_hex(msg)).map(|_| ())
    }

    /// Attach whatever credential this request should carry.
    ///
    /// The worker token once we have one, the enrolment secret before that -
    /// and nothing at all on an open pool, which is why every route still works
    /// against an orchestrator that was never given a secret.
    fn authed(&self, rb: reqwest::blocking::RequestBuilder) -> reqwest::blocking::RequestBuilder {
        let token = TOKEN.read().map(|t| t.clone()).unwrap_or_default();
        let bearer = if token.is_empty() { enrolment_secret() } else { token };
        if bearer.is_empty() {
            rb
        } else {
            rb.bearer_auth(bearer)
        }
    }

    fn url(&self, path: &str) -> String {
        format!("{}/api/v1{}", self.base(), path)
    }

    /// Look for the orchestrator on the far end of a cable, and remember it.
    ///
    /// Only for `http://`: over TLS the certificate names the ordinary host,
    /// and a second name for the same server would fail it. A match must be
    /// *this* orchestrator - the instance id is compared - so a second one on
    /// the same wire is never mistaken for it.
    pub fn refresh_bulk_route(&self) {
        let found = self.find_bulk_route();
        if let Ok(mut slot) = BULK.write() {
            match (&found, slot.as_ref()) {
                (Some((sa, _)), prev) if prev.map(|p| p.0) != Some(*sa) => {
                    println!("  heavy transfers  : over the cable to {sa}");
                }
                (None, Some(_)) => println!("  heavy transfers  : back to {}", self.base()),
                _ => {}
            }
            *slot = found;
        }
    }

    fn find_bulk_route(&self) -> Option<(SocketAddr, reqwest::blocking::Client)> {
        // The cable carries what the base does, sealed or not: the same
        // scheme and the same port, at another of the pool's addresses.
        let base = self.base();
        let (scheme, rest) = base.split_once("://")?;
        let authority = rest.split('/').next()?;
        let port: u16 = authority.rsplit_once(':').and_then(|(_, p)| p.parse().ok()).unwrap_or(80);
        let theirs: OrchestratorAddrs = self.http().get(self.url("/endpoints")).send().ok()?.capped_json().ok()?;
        for sa in wired_routes(&theirs.addrs, port, &netif::locals()) {
            let Some(http) = bulk_client(sa, Duration::from_secs(3)) else { continue };
            let same = http
                .get(format!("{scheme}://{BULK_HOST}:{port}/api/v1/endpoints"))
                .send()
                .ok()
                .and_then(|r| r.capped_json::<OrchestratorAddrs>().ok())
                .is_some_and(|o| o.instance == theirs.instance);
            if same {
                // The real client: long enough for a shard, not three seconds.
                return bulk_client(sa, HTTP_TIMEOUT).map(|c| (sa, c));
            }
        }
        None
    }

    /// Send one heavy request over the cable if there is one, else the usual
    /// way. `build` is called once per path tried, so it re-reads whatever file
    /// it sends rather than holding a second copy of a gigabyte in memory.
    ///
    /// Only a transport failure falls back: an HTTP error status is the
    /// orchestrator's answer, and it would give the same one over Wi-Fi.
    fn heavy(
        &self,
        build: impl Fn(&reqwest::blocking::Client, &str) -> Result<reqwest::blocking::RequestBuilder, String>,
    ) -> Result<reqwest::blocking::Response, String> {
        let bulk = BULK.read().ok().and_then(|b| b.clone());
        if let Some((sa, http)) = bulk {
            let base = self.base();
            let scheme = base.split("://").next().unwrap_or("http");
            let api = format!("{scheme}://{BULK_HOST}:{}/api/v1", sa.port());
            match self.authed(build(&http, &api)?).send() {
                Ok(resp) => return Ok(resp),
                Err(e) => {
                    warn!("  cable to the orchestrator failed ({e}); using {}", self.base());
                    if let Ok(mut slot) = BULK.write() {
                        *slot = None;
                    }
                }
            }
        }
        let api = format!("{}/api/v1", self.base());
        self.authed(build(&self.http(), &api)?).send().map_err(|e| e.to_string())
    }

    pub fn register(&self) -> Result<(), String> {
        let facts = probe_host();
        let endpoints = netif::endpoints();
        let body = RegisterBody {
            node_id: &self.node_id,
            version: env!("CARGO_PKG_VERSION"),
            tier: self.tier,
            vram_free_gb: facts.vram_free_gb,
            vram_total_gb: facts.vram_total_gb,
            // Left at zero rather than guessed. The solver weights by measured
            // capability, and inventing a number here would corrupt a plan more
            // quietly than reporting nothing.
            tflops: 0.0,
            gpu_name: facts.gpu_name,
            runtime: facts.runtime,
            host: local_address_towards(&self.base()),
            port: self.data_port,
            compute_capability: facts.compute_capability,
            device_id: self.device_id.clone(),
            endpoints: endpoints.clone(),
        };
        // Deliberately not `authed`: where there is an enrolment secret it is
        // what registration presents, and a stale token from a previous
        // orchestrator must not be sent in its place. A machine that joined
        // with an invitation has no secret: it presents the token its key
        // bought, and buys another when that one has been rotated away.
        let secret = enrolment_secret();
        let send = || {
            let rb = self.http().post(self.url("/workers/register")).json(&body);
            let bearer = if secret.is_empty() { token() } else { secret.clone() };
            let rb = if bearer.is_empty() { rb } else { rb.bearer_auth(bearer) };
            rb.send().map_err(|e| {
                status::raise(problems::say("pool-unreachable", &[]));
                format!("register failed: {e}")
            })
        };
        let mut resp = send()?;
        if resp.status().as_u16() == 401 && secret.is_empty() && !self.device_id.is_empty() {
            self.renew_token()?;
            resp = send()?;
        }
        if resp.status().as_u16() == 409 {
            // Another version than the pool's. The coordinator's sentence
            // names both and the command, so it is passed on as it is.
            let named =
                resp.headers().get("x-dscp-pool-version").and_then(|v| v.to_str().ok()).filter(|v| a_version(v));
            if let (Some(v), Ok(mut slot)) = (named, POOL_RUNS.write()) {
                *slot = Some(v.to_string());
            }
            let pool = named.unwrap_or("another version").to_string();
            let p = problems::say("version-differs", &[("pool", &pool), ("mine", env!("CARGO_PKG_VERSION"))]);
            let said = p.lines();
            status::raise(p);
            return Err(said);
        }
        if resp.headers().contains_key("x-dscp-refused") {
            // The pool's owner refused this machine. Nothing here mends
            // that, so it is said once and in its own words, not as a
            // registration that failed for a reason to go looking for.
            let p = problems::say("device-refused", &[("name", &self.node_id)]);
            let said = p.lines();
            for other in ["register-refused", "pool-forgot"] {
                status::clear(other);
            }
            status::raise(p);
            return Err(said);
        }
        if !resp.status().is_success() {
            let (code, text) = (resp.status(), resp.text().unwrap_or_default());
            status::raise(problems::say("register-refused", &[("why", &format!("{code} {text}"))]));
            return Err(format!("register rejected with {code}: {text}"));
        }
        if let Ok(mut slot) = POOL_RUNS.write() {
            *slot = None;
        }
        for settled in ["pool-unreachable", "version-differs", "register-refused", "pool-forgot", "device-refused"] {
            status::clear(settled);
        }
        // The credential for every other route. An open pool returns none, and
        // an empty token means `authed` sends nothing - which is correct there.
        if let Ok(v) = resp.capped_json::<serde_json::Value>() {
            if let Some(t) = v.get("token").and_then(|t| t.as_str()) {
                if let Ok(mut slot) = TOKEN.write() {
                    *slot = t.to_string();
                }
            }
            WAKE.registered();
            // The tier the pool has this machine at, which for one that joined
            // by invitation is the pool's to say. Kept for the next start.
            if let Some(t) = v.get("tier").and_then(|t| t.as_u64()) {
                if t as u8 != self.tier {
                    println!("  the pool has this machine at tier {t}");
                    crate::pool::record_tier(&crate::home(), t as u8);
                }
            }
            // What this worker's probe listener checks and its prober presents.
            if let Some(t) = v.get("probe_token").and_then(|t| t.as_str()) {
                if let Ok(mut slot) = probe::SECRET.write() {
                    *slot = t.to_string();
                }
            }
        }
        if let Ok(mut slot) = ADVERTISED.write() {
            *slot = endpoints;
        }
        // Registration is when interfaces are (re)read, so it is when a cable
        // to the orchestrator is looked for. Beside the heartbeat, not before
        // it: the search dials every wired address the orchestrator
        // advertises, three seconds each, and a machine that reaches the pool
        // only through a tunnel reaches none of them. From node-c it took
        // 174 s (G6, 2026-11-07), during which nothing printed "registered"
        // and no heartbeat thread ran, so the detector read 80 s of silence
        // as suspect and every served job planned in that window was
        // re-planned onto one machine and rejected. Until a cable is found,
        // heavy transfers take the route that registered.
        let (base, node_id, tier, port, device) =
            (self.base(), self.node_id.clone(), self.tier, self.data_port, self.device_id.clone());
        std::thread::spawn(move || {
            if let Ok(c) = Client::new(&base, &node_id, tier, port) {
                c.with_device(&device).refresh_bulk_route();
            }
        });
        Ok(())
    }

    /// Peers this worker should measure its link to now, with every address of
    /// each in the order to try them. Empty from an orchestrator too old to
    /// have the route, which is the same as having nobody to probe.
    pub fn probe_targets(&self) -> Result<Vec<probe::Target>, String> {
        let resp = self
            .authed(self.http().get(self.url(&format!("/workers/{}/probe-targets", self.node_id))))
            .send()
            .map_err(|e| format!("probe targets: {e}"))?;
        if resp.status().as_u16() == 404 {
            return Ok(Vec::new());
        }
        if !resp.status().is_success() {
            return Err(format!("probe targets rejected with {}", resp.status()));
        }
        #[derive(Deserialize)]
        struct Targets {
            #[serde(default)]
            targets: Vec<probe::Target>,
        }
        let t: Targets = resp.capped_json().map_err(|e| format!("probe targets: {e}"))?;
        Ok(t.targets)
    }

    /// Ask the orchestrator to dial this machine back on ports it is
    /// listening on, and say which answered (Sprint O). `None` from an
    /// orchestrator too old to have the route: nothing was learned.
    ///
    /// The orchestrator dials where the request came from and nowhere else,
    /// so a machine with two addresses asks once from each (`from`), and
    /// `first` marks the one that starts a round.
    pub fn reachable(&self, ports: &[u16], from: Option<IpAddr>, first: bool) -> Result<Option<DialedBack>, String> {
        let bound;
        let http = match from {
            Some(ip) => {
                bound = to_pool()?
                    .timeout(HTTP_TIMEOUT)
                    .local_address(ip)
                    .build()
                    .map_err(|e| format!("cannot build an HTTP client: {e}"))?;
                &bound
            }
            None => &self.http(),
        };
        let resp = self
            .authed(http.post(self.url(&format!("/workers/{}/reachable", self.node_id))))
            .json(&serde_json::json!({ "ports": ports, "first": first }))
            .send()
            .map_err(|e| format!("dial-back: {e}"))?;
        if matches!(resp.status().as_u16(), 404 | 405) {
            return Ok(None);
        }
        if !resp.status().is_success() {
            return Err(format!("dial-back rejected with {}", resp.status()));
        }
        let v: serde_json::Value = resp.capped_json().map_err(|e| format!("dial-back: {e}"))?;
        let ports = ports.iter().map(|p| (*p, v["ports"][p.to_string()].as_bool().unwrap_or(false))).collect();
        // Where the pool dialled: the request's source, which behind a NAT is
        // the router and not this machine (S19).
        Ok(Some((ports, v["address"].as_str().map(str::to_string))))
    }

    /// Report one measured link, and which of the peer's addresses carried it.
    pub fn record_link(&self, m: &probe::Measured) -> Result<(), String> {
        let body = serde_json::json!({
            "src": self.node_id, "dst": m.dst, "mb_s": m.mb_s,
            "via_addr": m.via_addr, "via_kind": m.via_kind,
        });
        let resp = self
            .authed(self.http().post(self.url("/workers/link")))
            .json(&body)
            .send()
            .map_err(|e| format!("link report: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("link report rejected with {}", resp.status()));
        }
        Ok(())
    }

    /// Report that no path to `dst` answered as `dst` (S11), so the pool does
    /// not plan a boundary this machine would dial and never reach.
    pub fn record_unreached(&self, dst: &str) -> Result<(), String> {
        let body = serde_json::json!({ "src": self.node_id, "dst": dst });
        let resp = self
            .authed(self.http().post(self.url("/workers/unreached")))
            .json(&body)
            .send()
            .map_err(|e| format!("unreached report: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("unreached report rejected with {}", resp.status()));
        }
        Ok(())
    }

    /// One heartbeat. Refreshes free VRAM, because it moves.
    pub fn heartbeat(&self, verdict: Option<&guard::Verdict>) -> Result<(), String> {
        let facts = probe_host();
        let body = HeartbeatBody {
            node_id: &self.node_id,
            vram_free_gb: Some(facts.vram_free_gb),
            yielded: verdict.map(|v| v.yielded),
            // Sent only with a yield. A reason attached to `yielded: false`
            // would be a stale one the orchestrator then has to know to ignore.
            yield_reason: verdict.filter(|v| v.yielded && !v.reason.is_empty()).map(|v| v.reason.as_str()),
            storage: STORAGE.read().ok().and_then(|s| s.clone()),
            problems: status::problems(),
            standby: standby(),
        };
        let resp = self
            .authed(self.http().post(self.url("/workers/heartbeat")))
            .json(&body)
            .send()
            .map_err(|e| format!("heartbeat failed: {e}"))?;
        // 409 means the orchestrator restarted and has forgotten us; 401 means
        // it no longer accepts our token, which a restart also causes because
        // the signing salt is per process. Both say the same thing: register
        // again rather than heartbeat into a void.
        if matches!(resp.status().as_u16(), 401 | 409) {
            return Err("unregistered".into());
        }
        if !resp.status().is_success() {
            return Err(format!("heartbeat rejected with {}", resp.status()));
        }
        Ok(())
    }

    /// A code the owner types into a browser to follow this machine on the web
    /// dashboard. Returns the code and how many seconds it lives.
    pub fn pairing_code(&self, device_id: &str) -> Result<(String, u64), String> {
        #[derive(serde::Deserialize)]
        struct Minted {
            code: String,
            expires_in: u64,
        }
        let resp = self
            .authed(self.http().post(self.url(&format!("/devices/{device_id}/pair"))))
            .send()
            .map_err(|e| format!("cannot reach the orchestrator: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("the orchestrator refused a pairing code ({})", resp.status()));
        }
        let m: Minted = resp.capped_json().map_err(|e| format!("bad pairing answer: {e}"))?;
        Ok((m.code, m.expires_in))
    }

    /// "I am going." The message that was missing (D23).
    ///
    /// Until this existed the only departure signal was D18's `yielded: true`,
    /// which means "pausing, expect me back". Closing a lid, `systemctl stop`,
    /// a power cut and a crash were one event to the orchestrator: silence,
    /// aged by the failure detector, which takes a couple of missed heartbeats
    /// and then a stall clock to act on. Saying so takes one request, and it is
    /// the difference between a job hibernating at five o'clock and hibernating
    /// at five past.
    ///
    /// A short timeout because this runs while the machine is on its way down.
    /// A goodbye nobody hears costs the pool a couple of minutes of detector
    /// patience; a shutdown that hangs waiting to say it costs the student
    /// their laptop closing.
    pub fn detach(&self, reason: &str) -> Result<(), String> {
        #[derive(serde::Serialize)]
        struct Body<'a> {
            node_id: &'a str,
            reason: &'a str,
        }
        let resp = self
            .authed(self.http().post(self.url(&format!("/workers/{}/detach", self.node_id))))
            .timeout(DETACH_TIMEOUT)
            .json(&Body { node_id: &self.node_id, reason })
            .send()
            .map_err(|e| format!("detach failed: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("detach rejected with {}", resp.status()));
        }
        Ok(())
    }

    pub fn assignment(&self) -> Result<Option<WorkAssignment>, String> {
        let resp = self
            .authed(self.http().get(self.url(&format!("/workers/{}/assignment", self.node_id))))
            .send()
            .map_err(|e| format!("assignment poll failed: {e}"))?;
        if matches!(resp.status().as_u16(), 401 | 409) {
            return Err("unregistered".into());
        }
        if !resp.status().is_success() {
            return Err(format!("assignment poll rejected with {}", resp.status()));
        }
        let val: serde_json::Value =
            resp.capped_json().map_err(|e| format!("assignment was not what we expected: {e}"))?;
        let assigned = val.get("assigned").and_then(|v| v.as_bool()).unwrap_or(false);
        if !assigned {
            return Ok(None);
        }
        let kind = val.get("kind").and_then(|v| v.as_str()).unwrap_or("stage");
        match kind {
            "stage" => {
                let a: Assignment = serde_json::from_value(val)
                    .map_err(|e| format!("stage assignment was not what we expected: {e}"))?;
                local_names(&a.job_id, &a.model_name)?;
                Ok(Some(WorkAssignment::Stage(Box::new(a))))
            }
            "eval" => {
                let e: EvalAssignment = serde_json::from_value(val)
                    .map_err(|e| format!("eval assignment was not what we expected: {e}"))?;
                local_names(&e.job_id, &e.model_name)?;
                Ok(Some(WorkAssignment::Eval(e)))
            }
            unknown => {
                warn!("ignoring unknown assignment kind: {unknown}");
                Ok(None)
            }
        }
    }

    /// Forward a batch of trainer output to the orchestrator.
    ///
    /// Losing a batch costs resolution on a chart, not correctness: the
    /// trainer's final `done` event carries the whole loss curve at full
    /// precision, so a run that dropped batches still ends with a complete one.
    /// That is why the caller logs a failure and carries on rather than
    /// stopping a training run over a reporting hop.
    /// Forward a batch and return the job state the orchestrator answered with.
    ///
    /// That state is how a cancel reaches a running stage. Its supervisor is
    /// blocked reading the trainer's stdout and is not polling for anything, so
    /// there is nowhere to push an instruction to - but it posts progress every
    /// couple of seconds, and the reply comes back down the channel the work is
    /// already reporting on. Nothing new has to be reachable, which matters on
    /// a pool where half the machines cannot be dialled at all.
    pub fn report_progress(&self, job_id: &str, events: &[serde_json::Value]) -> Result<Reply, String> {
        // An empty list is still sent: it is the supervisor's keepalive, and
        // the reply is what it is for.
        let body = ProgressBody { node_id: &self.node_id, events };
        let resp = self
            .authed(self.http().post(self.url(&format!("/jobs/{job_id}/progress"))))
            .json(&body)
            .send()
            .map_err(|e| format!("progress report failed: {e}"))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let said = resp.text().unwrap_or_default();
            // An answer, not a failure: the pool went on without this stage,
            // and nothing it computes from here counts (W27).
            if status == reqwest::StatusCode::CONFLICT && said.contains("holds no stage") {
                let state = if said.contains("placed again") { PLACED_AGAIN } else { NOT_A_STAGE };
                return Ok(Reply { state: state.into(), restart_at: NO_RESTART, dropped: Vec::new() });
            }
            if status == reqwest::StatusCode::UNAUTHORIZED {
                WAKE.forgotten();
            }
            return Err(format!("progress report rejected with {status}: {said}"));
        }
        // A reply we cannot parse is not a failed report - the events landed,
        // which is what this call is for. An unknown state just means no cancel
        // and no rollback were seen this round.
        let v = resp.capped_json::<serde_json::Value>().unwrap_or_default();
        Ok(Reply {
            state: v["state"].as_str().unwrap_or_default().to_string(),
            // -1 unless this stage's group was rewound after a loss spike. It
            // rides this response rather than the assignment because a training
            // stage polls for nothing, which is the same reason a cancel does.
            restart_at: v["restart_at"].as_i64().unwrap_or(-1),
            dropped: v["dropped"]
                .as_array()
                .map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect())
                .unwrap_or_default(),
        })
    }

    /// A job's state as the pool holds it, or None when it does not answer
    /// or does not know the job. `GET /jobs/{id}` is open and changes nothing,
    /// where an empty progress batch would read as this machine's stage alive.
    pub fn job_state(&self, job_id: &str) -> Option<String> {
        let resp = self.http().get(self.url(&format!("/jobs/{job_id}?outputs=false"))).send().ok()?;
        if !resp.status().is_success() {
            return None;
        }
        resp.capped_json::<serde_json::Value>().ok()?["state"].as_str().map(str::to_string)
    }

    /// The next request for the model this stage is serving, if one came.
    ///
    /// Held open by the coordinator until there is one or its wait runs out,
    /// so `None` is the ordinary answer of an idle model and the caller asks
    /// again. The second value is the job's state, which is how a first stage
    /// with nothing to do learns that it was cancelled.
    pub fn next_request(&self, job_id: &str) -> Result<(Option<serde_json::Value>, String), String> {
        let resp = self
            .authed(
                self.http()
                    .get(self.url(&format!("/jobs/{job_id}/requests")))
                    .query(&[("node_id", self.node_id.as_str())])
                    .timeout(REQUEST_TIMEOUT),
            )
            .send()
            .map_err(|e| format!("asking for a request failed: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("asking for a request was refused with {}", resp.status()));
        }
        let v = resp.capped_json::<serde_json::Value>().map_err(|e| format!("bad reply: {e}"))?;
        let state = v["state"].as_str().unwrap_or_default().to_string();
        Ok((v.get("request").filter(|r| r.is_object()).cloned(), state))
    }

    /// Hand this stage's trained LoRA weights to the orchestrator.
    ///
    /// Raw bytes, not multipart: it is one file with no fields around it. The
    /// orchestrator checks the sender against the plan and puts the shards back
    /// together in layer order once every stage has sent one.
    ///
    /// This is the artefact the job exists to produce (D2: the submitter owns
    /// these weights, not the machines that computed them), so a failure here
    /// is reported loudly even though the training itself succeeded.
    pub fn upload_adapter(&self, job_id: &str, path: &std::path::Path, shard: &Shard) -> Result<String, Failed> {
        let bytes =
            std::fs::metadata(path).map_err(|e| Failed::Refused(format!("cannot read {}: {e}", path.display())))?.len();
        let query = [
            ("rank", shard.rank.to_string()),
            ("alpha", shard.alpha.to_string()),
            ("targets", shard.targets.clone()),
            ("step", shard.step.to_string()),
            ("kind", shard.kind.to_string()),
        ];
        self.send_file_said("adapter upload", &format!("/jobs/{job_id}/adapter"), &query, path)?;
        Ok(format!("{bytes} bytes"))
    }

    /// `upload_adapter`, sent again after an outage until `deadline` or until
    /// `go_on` says stop. An outage is a coordinator taking the pool over or
    /// restarting (401 "register again", which the heartbeat answers within
    /// seconds), or one too busy to answer: given up at the first one, the
    /// finished weights stayed on this machine for good (review, 2026-11-08).
    pub fn upload_adapter_until(
        &self,
        job_id: &str,
        path: &std::path::Path,
        shard: &Shard,
        deadline: Instant,
        go_on: &dyn Fn() -> bool,
    ) -> Result<String, Failed> {
        loop {
            match self.upload_adapter(job_id, path, shard) {
                Err(Failed::Cut(e)) if Instant::now() < deadline && go_on() => {
                    warn!("  {e}; sending it again");
                    thread::sleep(UPLOAD_AGAIN);
                }
                other => return other,
            }
        }
    }

    /// Send a file with its SHA-256, and continue from what the orchestrator
    /// kept when a try is cut.
    ///
    /// The orchestrator checks the digest over the whole file before the file
    /// takes its name there, so what a merge or an outer step reads is what
    /// this machine wrote. A try that stops is asked about (`content-range:
    /// bytes */<total>`) and the rest is sent from there: over campus Wi-Fi a
    /// checkpoint is a minute, and a lid closing in the last seconds of it
    /// should not cost the whole minute again. `Ok` is the reply's body.
    fn send_file(
        &self,
        what: &str,
        route: &str,
        query: &[(&str, String)],
        path: &std::path::Path,
    ) -> Result<String, String> {
        self.send_file_said(what, route, query, path).map_err(|e| e.to_string())
    }

    /// `send_file`, saying whether a failure is an answer or an outage: a 4xx
    /// is the orchestrator's word, and sending again will not change it.
    fn send_file_said(
        &self,
        what: &str,
        route: &str,
        query: &[(&str, String)],
        path: &std::path::Path,
    ) -> Result<String, Failed> {
        use std::io::{Seek, SeekFrom};

        let unreadable = |e: std::io::Error| Failed::Refused(format!("cannot read {}: {e}", path.display()));
        let total = std::fs::metadata(path).map_err(unreadable)?.len();
        let digest = hex::encode(crate::storage::digest(path).map_err(unreadable)?);
        let post = |http: &reqwest::blocking::Client, api: &str| {
            http.post(format!("{api}{route}"))
                .query(&[("node_id", self.node_id.as_str())])
                .query(query)
                .header("x-dscp-sha256", digest.as_str())
        };
        let mut from = 0u64;
        let mut stalled = 0;
        loop {
            let sent = self.heavy(|http, api| {
                let unreadable = |e: std::io::Error| format!("cannot read {}: {e}", path.display());
                let mut file = std::fs::File::open(path).map_err(unreadable)?;
                file.seek(SeekFrom::Start(from)).map_err(unreadable)?;
                let req = post(http, api)
                    .header("content-type", "application/octet-stream")
                    // The default 10 s covers a request, not a 20 MB upload
                    // over campus Wi-Fi. Spike 1 measured 9.8 MB/s in its slow
                    // direction.
                    .timeout(Duration::from_secs(180))
                    .body(reqwest::blocking::Body::sized(file, total - from));
                Ok(if from > 0 {
                    req.header("content-range", format!("bytes {from}-{}/{total}", total - 1))
                } else {
                    req
                })
            });
            let cut = match sent {
                Ok(resp) if resp.status().is_success() => {
                    return resp.text().map_err(|e| Failed::Cut(format!("{what} reply could not be read: {e}")));
                }
                Ok(resp) => {
                    let status = resp.status();
                    let text = resp.text().unwrap_or_default();
                    // A 409 that says what is held: this try started from the
                    // wrong place, which asking again puts right. Any other
                    // refusal is an answer, and sending again will not change it.
                    let misplaced = status == reqwest::StatusCode::CONFLICT
                        && serde_json::from_str::<serde_json::Value>(&text).is_ok_and(|v| v["detail"]["held"].is_u64());
                    if !misplaced {
                        let said = format!("{what} rejected with {status}: {text}");
                        if status == reqwest::StatusCode::UNAUTHORIZED {
                            WAKE.forgotten();
                        }
                        return Err(if outage(status, device_refused()) {
                            Failed::Cut(said)
                        } else {
                            Failed::Refused(said)
                        });
                    }
                    "the orchestrator held another length than this try continued from".to_string()
                }
                Err(e) => e,
            };
            thread::sleep(CORPUS_RETRY);
            let asked = self
                .heavy(|http, api| {
                    Ok(post(http, api)
                        .header("content-range", format!("bytes */{total}"))
                        .timeout(Duration::from_secs(30)))
                })
                .ok();
            let kept = match asked {
                Some(resp) if resp.status().is_success() => resp
                    .capped_json::<serde_json::Value>()
                    .ok()
                    .and_then(|v| v["held"].as_u64())
                    // All of it kept and no reply is a file the orchestrator never
                    // finished checking: sent again whole.
                    .filter(|kept| *kept < total)
                    .unwrap_or(0),
                Some(resp) if resp.status().is_client_error() => {
                    // Refused before a byte of the body was read (D14), which
                    // reaches this end as a cut connection, not as the answer:
                    // asked with no body, the answer arrives (W14).
                    let status = resp.status();
                    let text = resp.text().unwrap_or_default();
                    let said = format!("{what} rejected with {status}: {text}");
                    if status == reqwest::StatusCode::UNAUTHORIZED {
                        WAKE.forgotten();
                    }
                    return Err(if outage(status, device_refused()) {
                        Failed::Cut(said)
                    } else {
                        Failed::Refused(said)
                    });
                }
                _ => 0,
            };
            stalled = if kept > from { 0 } else { stalled + 1 };
            if stalled >= UPLOAD_STALLS {
                return Err(Failed::Cut(format!("{what} failed: {cut}; gave up with {kept} of {total} bytes kept")));
            }
            warn!("  {what} cut at {kept} of {total} bytes ({cut}); sending the rest");
            from = kept;
        }
    }

    /// Put this stage's weights in as its group's contribution to one outer step.
    ///
    /// Returns whether the step closed on this upload. Not an error either way:
    /// a stage that is not last simply waits, and the caller polls.
    pub fn upload_sync(&self, job_id: &str, outer_step: u32, path: &std::path::Path) -> Result<bool, Failed> {
        let body = self.send_file_said("sync upload", &format!("/jobs/{job_id}/sync/{outer_step}"), &[], path)?;
        let v: serde_json::Value =
            serde_json::from_str(&body).map_err(|e| Failed::Refused(format!("sync upload reply was not JSON: {e}")))?;
        match uplink_said(&v) {
            Some(p) => status::raise(p),
            None => status::clear("uplink-slow"),
        }
        // `accepted: false` means this stage was late and the step is already
        // closed - which is a reason to go and fetch, not a reason to fail.
        Ok(v["closed"].as_bool().unwrap_or(false) || !v["accepted"].as_bool().unwrap_or(true))
    }

    /// The averaged weights for this stage's layers, once every group has arrived.
    ///
    /// `Ok(SyncStatus::Pending)` while the step is still open, which is the normal answer for
    /// however long the slowest group takes. Written by rename so the trainer,
    /// which is watching for the file, cannot read a half-written one.
    pub fn fetch_sync(&self, job_id: &str, outer_step: u32, into: &std::path::Path) -> Result<SyncStatus, String> {
        // What the weights came with, written before they take their name: the
        // trainer is polling for exactly that path and reads this beside it.
        let beside = |headers: &reqwest::header::HeaderMap| {
            let text = |name: &str| headers.get(name).and_then(|v| v.to_str().ok());
            let span = match (
                text("x-dscp-span-start").and_then(|s| s.parse::<i64>().ok()),
                text("x-dscp-span-end").and_then(|s| s.parse::<i64>().ok()),
            ) {
                (Some(start), Some(end)) => {
                    let epoch = text("x-dscp-span-epoch").and_then(|s| s.parse::<u64>().ok());
                    Some((start, end, epoch.unwrap_or(0)))
                }
                _ => None,
            };
            let reseed = text("x-dscp-reseed").is_some_and(|s| s == "1" || s == "true");
            // D35: the group's updates per step for the interval these weights start.
            let rate = text("x-dscp-rate").and_then(|s| s.parse::<f64>().ok());
            let served = text("x-dscp-outer-step").and_then(|s| s.parse::<u32>().ok()).unwrap_or(outer_step + 1);
            write_served(into, served, reseed, rate, span);
        };
        // Streamed beside and renamed once its digest matches, so the trainer
        // cannot load whatever had arrived so far, and a fetch that is cut asks
        // for the rest: a stage's slice at 1.7B is over a gigabyte.
        let ask = Ask { what: "sync", route: &format!("/jobs/{job_id}/sync/{outer_step}"), query: &[] };
        match self.fetch_resumed(&ask, into, &beside)? {
            Fetched::Whole(n) => Ok(SyncStatus::Done(n)),
            // 202: the step is still open.
            Fetched::Told(v) => {
                let waiting_for_me = v
                    .get("waiting_for")
                    .and_then(|w| w.as_object())
                    .map(|w| {
                        w.values().any(|val| {
                            val.as_str() == Some(&self.node_id)
                                || val
                                    .as_array()
                                    .is_some_and(|arr| arr.iter().any(|item| item.as_str() == Some(&self.node_id)))
                        })
                    })
                    .unwrap_or(false);
                if waiting_for_me {
                    Ok(SyncStatus::NeedUpload)
                } else {
                    Ok(SyncStatus::Pending)
                }
            }
        }
    }

    /// Offer this stage's tensors in place of its weights: a peer outer sync
    /// (`docs/design/PEER_SYNC.md`). True means the orchestrator allows one for
    /// this step; false, including an orchestrator that predates the endpoint,
    /// means the hub.
    pub fn peer_manifest(
        &self,
        job_id: &str,
        outer_step: u32,
        tensors: &std::collections::BTreeMap<String, u64>,
    ) -> bool {
        let body = serde_json::json!({ "tensors": tensors });
        let Ok(resp) = self.heavy(|http, api| {
            Ok(http
                .post(format!("{api}/jobs/{job_id}/sync/{outer_step}/manifest"))
                .query(&[("node_id", self.node_id.as_str())])
                .json(&body)
                .timeout(Duration::from_secs(30)))
        }) else {
            return false;
        };
        resp.status().is_success()
            && resp.capped_json::<serde_json::Value>().map(|v| v["path"] == "peer").unwrap_or(false)
    }

    /// `GET .../sync/{step}/{what}` (`plan` or `served`): `None` while the
    /// orchestrator answers 202.
    pub fn peer_poll(&self, job_id: &str, outer_step: u32, what: &str) -> Result<Option<serde_json::Value>, String> {
        let resp = self
            .heavy(|http, api| {
                Ok(http
                    .get(format!("{api}/jobs/{job_id}/sync/{outer_step}/{what}"))
                    .query(&[("node_id", self.node_id.as_str())])
                    .timeout(Duration::from_secs(30)))
            })
            .map_err(|e| format!("peer {what} failed: {e}"))?;
        if resp.status() == reqwest::StatusCode::ACCEPTED {
            return Ok(None);
        }
        if !resp.status().is_success() {
            return Err(format!("peer {what} rejected with {}", resp.status()));
        }
        resp.capped_json().map(Some).map_err(|e| format!("peer {what} reply was not JSON: {e}"))
    }

    /// This member's exchange failed: the step goes to the hub for everyone.
    pub fn peer_fallback(&self, job_id: &str, outer_step: u32, reason: &str) {
        let body = serde_json::json!({ "reason": reason });
        let _ = self.heavy(|http, api| {
            Ok(http
                .post(format!("{api}/jobs/{job_id}/sync/{outer_step}/fallback"))
                .query(&[("node_id", self.node_id.as_str())])
                .json(&body)
                .timeout(Duration::from_secs(30)))
        });
    }

    /// This owner's averaged tensors: its part of the step's record.
    pub fn peer_share(&self, job_id: &str, outer_step: u32, path: &std::path::Path) -> Result<(), String> {
        self.send_file("share upload", &format!("/jobs/{job_id}/sync/{outer_step}/share"), &[], path).map(|_| ())
    }

    /// One spot-check to run, or nothing (#33, D14).
    ///
    /// Asked for only when this machine has no assignment. Verification is real
    /// GPU work and a stage that stopped training to check somebody else's
    /// arithmetic would be trading the pool's throughput for its own audit.
    ///
    /// A 403 is the ordinary answer on a Tier 2 machine - verification is Tier 1
    /// work by D16, because a verdict decides whether somebody is paid - so it is
    /// reported as "nothing to do" rather than as an error that would fill a
    /// laptop's log every five seconds.
    pub fn verification_work(&self) -> Result<Option<Challenge>, String> {
        let resp = self
            .authed(self.http().get(self.url("/verify/work")))
            .query(&[("limit", "1")])
            .send()
            .map_err(|e| format!("asking for verification work failed: {e}"))?;
        if resp.status() == reqwest::StatusCode::FORBIDDEN {
            return Ok(None);
        }
        if !resp.status().is_success() {
            return Err(format!("verification work rejected with {}", resp.status()));
        }
        let v: serde_json::Value = resp.capped_json().map_err(|e| format!("verification work was not JSON: {e}"))?;
        let first = match v["work"].as_array().and_then(|a| a.first()) {
            Some(one) => one.clone(),
            None => return Ok(None),
        };
        let ch: Challenge = serde_json::from_value(first).map_err(|e| format!("unusable challenge: {e}"))?;
        local_names(&ch.job_id, &ch.model_name)?;
        Ok(Some(ch))
    }

    /// Send what this machine computed for a challenged micro-batch.
    ///
    /// The evidence and not the tensor: a real boundary activation is around a
    /// million floats. And no verdict - the orchestrator compares against the
    /// claim, so a verifier can decline to answer but cannot decide an answer.
    pub fn submit_verdict(&self, job_id: &str, body: &serde_json::Value) -> Result<bool, String> {
        let resp = self
            .authed(self.http().post(self.url(&format!("/jobs/{job_id}/verdict"))))
            .json(body)
            .send()
            .map_err(|e| format!("submitting a verdict failed: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("verdict rejected with {}: {}", resp.status(), resp.text().unwrap_or_default()));
        }
        let v: serde_json::Value = resp.capped_json().map_err(|e| format!("the verdict reply was not JSON: {e}"))?;
        Ok(v["ok"].as_bool().unwrap_or(false))
    }

    /// Fetch the merged adapter to resume a job from.
    ///
    /// The whole model's weights, not this stage's: a re-plan moves layers
    /// between machines, so the stage that takes over a dead node's range needs
    /// the same file the node itself would have read. The trainer picks out the
    /// keys for the layers it now holds.
    /// `at_step` is the step this stage resumes at. The orchestrator serves
    /// nothing newer: after a loss-spike rollback, newer is the weights that
    /// spiked.
    pub fn fetch_adapter(
        &self,
        job_id: &str,
        into: &std::path::Path,
        kind: &str,
        at_step: Option<i64>,
    ) -> Result<u64, String> {
        let mut query = vec![("kind", kind.to_string())];
        if let Some(step) = at_step {
            query.push(("step", step.to_string()));
        }
        // The resume endpoint, not the artefact one. That one is assembled from
        // the shards of whichever stages are running now, and the stage asking
        // this question is one that has not uploaded anything yet, so it would
        // always be told the set is incomplete.
        let ask = Ask { what: kind, route: &format!("/jobs/{job_id}/resume"), query: &query };
        match self.fetch_resumed(&ask, into, &|_| {})? {
            Fetched::Whole(n) => Ok(n),
            Fetched::Told(v) => Err(format!("{kind} fetch answered {v} where the file was expected")),
        }
    }

    /// The adapter as it was at `step` exactly, for a verifier (W3): the claim
    /// it checks was computed from those weights and no others, and LoRA
    /// weights move every step. Err, and nothing kept, when the pool no longer
    /// holds that point, so the check is skipped rather than failed against an
    /// older or newer checkpoint.
    pub fn fetch_adapter_at(&self, job_id: &str, into: &std::path::Path, step: i64) -> Result<u64, String> {
        let query = vec![("kind", "adapter".to_string()), ("step", step.to_string())];
        let ask = Ask { what: "adapter", route: &format!("/jobs/{job_id}/resume"), query: &query };
        let served = std::cell::Cell::new(None::<i64>);
        let note = |h: &reqwest::header::HeaderMap| {
            served.set(h.get("x-dscp-step").and_then(|v| v.to_str().ok()).and_then(|s| s.parse().ok()));
        };
        let n = match self.fetch_resumed(&ask, into, &note)? {
            Fetched::Whole(n) => n,
            Fetched::Told(v) => return Err(format!("adapter fetch answered {v} where the file was expected")),
        };
        if served.get() != Some(step) {
            let _ = std::fs::remove_file(into);
            return Err(format!(
                "the pool no longer holds the weights at step {step} (it served {}); skipping this check",
                served.get().map_or("no step".to_string(), |s| format!("step {s}"))
            ));
        }
        Ok(n)
    }

    /// Fetch an adapter a served request named, for the stage that must attach it.
    ///
    /// The whole model's adapter, from the serving job's own route: a worker
    /// has no operator token, and holding a stage of the serving job is what
    /// entitles it. Streamed beside, checked by digest, renamed.
    pub fn fetch_served_adapter(&self, job_id: &str, adapter: &str, into: &std::path::Path) -> Result<u64, String> {
        let ask = Ask { what: "adapter", route: &format!("/jobs/{job_id}/adapters/{adapter}"), query: &[] };
        match self.fetch_resumed(&ask, into, &|_| {})? {
            Fetched::Whole(n) => Ok(n),
            Fetched::Told(v) => Err(format!("adapter fetch answered {v} where the file was expected")),
        }
    }

    /// Fetch the assembled adapter for post-training evaluation.
    pub fn fetch_eval_adapter(&self, job_id: &str, into: &std::path::Path) -> Result<u64, String> {
        let ask = Ask { what: "eval_adapter", route: &format!("/jobs/{job_id}/eval/adapter"), query: &[] };
        match self.fetch_resumed(&ask, into, &|_| {})? {
            Fetched::Whole(n) => Ok(n),
            Fetched::Told(v) => Err(format!("eval adapter fetch answered {v} where the file was expected")),
        }
    }

    /// Report post-training evaluation results for a finished job.
    pub fn post_job_eval(&self, job_id: &str, payload: &serde_json::Value) -> Result<(), String> {
        let resp = self
            .authed(self.http().post(self.url(&format!("/jobs/{job_id}/eval"))).json(payload))
            .send()
            .map_err(|e| format!("posting eval results failed: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("posting eval results rejected with {}", resp.status()));
        }
        Ok(())
    }

    /// Report evaluation failure for a finished job.
    pub fn post_job_eval_failed(&self, job_id: &str, reason: &str) -> Result<(), String> {
        let payload = serde_json::json!({
            "node_id": &self.node_id,
            "reason": reason,
        });
        let resp = self
            .authed(self.http().post(self.url(&format!("/jobs/{job_id}/eval/failed"))).json(&payload))
            .send()
            .map_err(|e| format!("posting eval failure failed: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("posting eval failure rejected with {}", resp.status()));
        }
        Ok(())
    }

    /// Fetch an uploaded corpus, unless it is already here.
    ///
    /// Skipped when the file exists, because the orchestrator names a dataset
    /// by its content hash: the same id is always the same bytes, so a second
    /// download can only produce what is already on disk. That is what makes a
    /// re-plan onto the same machine cheap, and a recovery not re-download a
    /// corpus mid-run.
    pub fn fetch_dataset(&self, dataset_id: &str, into: &std::path::Path) -> Result<u64, String> {
        if let Ok(meta) = std::fs::metadata(into) {
            let clean = dataset_id.strip_suffix(".jsonl").unwrap_or(dataset_id);
            let is_hash = clean.len() >= 32 && clean.chars().all(|c| c.is_ascii_hexdigit());
            let valid = if is_hash {
                crate::storage::digest(into)
                    .ok()
                    .map(hex::encode)
                    .is_some_and(|h| clean.starts_with(&h) || h.starts_with(clean))
            } else {
                true
            };
            if valid {
                return Ok(meta.len());
            }
            warn!("  dataset {} at {} is damaged at rest; removing to refetch", dataset_id, into.display());
            let _ = std::fs::remove_file(into);
        }
        // Streamed beside and renamed once its digest matches, as a built
        // corpus is: never in memory, and a transfer that is cut is continued.
        let ask = Ask { what: "dataset", route: &format!("/datasets/{dataset_id}"), query: &[] };
        match self.fetch_resumed(&ask, into, &|_| {})? {
            Fetched::Whole(n) => Ok(n),
            Fetched::Told(v) => Err(format!("dataset fetch answered {v} where the file was expected")),
        }
    }

    /// Ask the pool for a built corpus, and take it if there is one.
    ///
    /// Streamed to a file beside `into` and renamed, never held in memory: a
    /// corpus is as large as the dataset, and the trainer that is watching for
    /// `into` must not see half of one. The digest is checked before the
    /// rename, so a transfer cut short is no file rather than a short corpus.
    ///
    /// A transfer that is cut keeps what arrived and asks for the rest, as a
    /// model download does (`daemon/models/fetch.py`): on Wi-Fi a gigabyte is
    /// minutes, and a lid closing in the last of them should cost seconds.
    pub fn fetch_corpus(&self, name: &str, into: &std::path::Path) -> Result<Shared, String> {
        let ask = Ask { what: "corpus", route: &format!("/corpora/{name}"), query: &[] };
        Ok(match self.fetch_resumed(&ask, into, &|_| {})? {
            Fetched::Whole(n) => Shared::Got(n),
            Fetched::Told(v) if v["state"] == "wait" => Shared::Wait,
            Fetched::Told(_) => Shared::Build,
        })
    }

    /// Ask the pool for some of a corpus's windows: the ones this machine is
    /// leased, or the held-out set (D25). `None` when the pool has no span to
    /// send and says what to do instead (`absent`, `whole`).
    ///
    /// Checked and placed as a corpus is, so the trainer watching for `into`
    /// sees a whole span or none.
    pub fn fetch_span(
        &self,
        name: &str,
        query: &[(&str, String)],
        into: &std::path::Path,
    ) -> Result<Option<u64>, String> {
        let ask = Ask { what: "span", route: &format!("/corpora/{name}/span"), query };
        Ok(match self.fetch_resumed(&ask, into, &|_| {})? {
            Fetched::Whole(n) => Some(n),
            Fetched::Told(_) => None,
        })
    }

    /// Keep the pool's state as its coordinator last gave it, in `dir` (D37).
    ///
    /// Every machine keeps one, because any of them may be the one that has
    /// to stand in. `Some((term, seq))` when a newer copy arrived, `None` when
    /// the one held is the latest. The copy is checked against its digest
    /// before it replaces the last, so what is in `dir` is always a whole
    /// database: the newest that arrived intact.
    ///
    /// `replica.json` is written after the file is in place. Stopped between
    /// the two, this machine believes it holds an older copy than it does and
    /// asks again, which is the safe way round.
    pub fn keep_replica(&self, dir: &std::path::Path) -> Result<Option<(u64, u64)>, String> {
        let note = dir.join("replica.json");
        let held: serde_json::Value =
            std::fs::read(&note).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
        let db = dir.join("orchestrator.db");
        let have = match (held["term"].as_u64(), held["seq"].as_u64()) {
            (Some(term), Some(seq)) if db.exists() => format!("{term}.{seq}"),
            _ => String::new(),
        };
        let query = [("have", have)];
        let ask = Ask { what: "replica", route: "/replica", query: &query };
        let number = std::cell::Cell::new(None);
        let got = self.fetch_resumed(&ask, &db, &|headers| {
            let n = |name: &str| headers.get(name)?.to_str().ok()?.parse::<u64>().ok();
            number.set(n("x-dscp-term").zip(n("x-dscp-seq")));
        })?;
        let bytes = match got {
            Fetched::Told(_) => return Ok(None),
            Fetched::Whole(bytes) => bytes,
        };
        let (term, seq) = number.get().ok_or("the pool sent its state with no number")?;
        let said = serde_json::json!({
            "term": term, "seq": seq, "bytes": bytes, "at": crate::status::now(), "from": self.base(),
        });
        let temp = note.with_extension("json.part");
        std::fs::write(&temp, serde_json::to_vec_pretty(&said).map_err(|e| e.to_string())?)
            .and_then(|_| std::fs::rename(&temp, &note))
            .map_err(|e| format!("cannot write {note:?}: {e}"))?;
        Ok(Some((term, seq)))
    }

    /// Keep the list of who is in the pool, beside the copy of its state (D37).
    ///
    /// The same rows are in the database, which this program does not read;
    /// this is them as a machine that votes needs them: each machine, its
    /// key, and what ranks it. Returns how many machines are in it.
    pub fn keep_roster(&self, dir: &std::path::Path) -> Result<usize, String> {
        let resp = self
            .authed(self.http().get(self.url("/replica/roster")).query(&[("node_id", self.node_id.as_str())]))
            .send()
            .map_err(|e| format!("roster: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("roster rejected with {}", resp.status()));
        }
        let said: serde_json::Value = resp.capped_json().map_err(|e| format!("roster: {e}"))?;
        let count = said["roster"].as_array().ok_or("roster: the pool sent no list")?.len();
        let note = dir.join("roster.json");
        let temp = note.with_extension("json.part");
        std::fs::create_dir_all(dir)
            .and_then(|_| std::fs::write(&temp, serde_json::to_vec_pretty(&said).unwrap_or_default()))
            .and_then(|_| std::fs::rename(&temp, &note))
            .map_err(|e| format!("cannot write {note:?}: {e}"))?;
        Ok(count)
    }

    /// Keep the files the pool's state names, beside the copy of it (D37).
    ///
    /// The database's rows point at files: the weights at a job's last outer
    /// close, the point it resumes from. A copy of the database without them
    /// knows every job and can resume none. The pool lists them with their
    /// digests; this fetches the ones not held, and removes the ones no longer
    /// listed, which are a finished job's. Returns how many it fetched and how
    /// many it now holds.
    ///
    /// A path is `shards/<job>/<name>` or `datasets/<name>` and nothing else is
    /// written: what the pool says is a name, and is never joined to a folder
    /// as a path.
    pub fn keep_replica_files(&self, dir: &std::path::Path) -> Result<(usize, usize), String> {
        #[derive(Deserialize)]
        struct Listed {
            files: Vec<Entry>,
            #[serde(default)]
            left_out: Vec<serde_json::Value>,
        }
        #[derive(Deserialize)]
        struct Entry {
            path: String,
            bytes: u64,
            sha256: String,
        }
        let resp = self
            .authed(self.http().get(self.url("/replica/files")).query(&[("node_id", self.node_id.as_str())]))
            .send()
            .map_err(|e| format!("replica files: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("replica files rejected with {}", resp.status()));
        }
        let listed: Listed = resp.capped_json().map_err(|e| format!("replica files: {e}"))?;
        let note = dir.join("files.json");
        let held: std::collections::BTreeMap<String, String> = std::fs::read(&note)
            .ok()
            .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
            .and_then(|v| serde_json::from_value(v["files"].clone()).ok())
            .unwrap_or_default();
        let plain = one_part;
        let mut now = std::collections::BTreeMap::new();
        let mut fetched = 0;
        let (mut missed, mut first) = (0, None::<String>);
        for f in &listed.files {
            let parts: Vec<&str> = f.path.split('/').collect();
            // A job's own file, or an uploaded dataset a job reads (U2).
            let (local, route) = match parts.as_slice() {
                ["shards", job, name] if plain(job) && plain(name) => {
                    (dir.join("shards").join(job).join(name), format!("/replica/files/{job}/{name}"))
                }
                ["datasets", name] if plain(name) => {
                    (dir.join("datasets").join(name), format!("/replica/datasets/{name}"))
                }
                _ => return Err(format!("the pool named a file that is not one of a job's: {:?}", f.path)),
            };
            let have = std::fs::metadata(&local).map(|m| m.len()).ok();
            if held.get(&f.path) != Some(&f.sha256) || have != Some(f.bytes) {
                let ask = Ask { what: "replica file", route: &route, query: &[] };
                // One file that cannot be had is not the others. Over a slow
                // link a file named by its step is replaced before it arrives
                // and its fetch answers 404; stopping there left every file
                // after it unfetched, round after round (2026-10-12).
                if let Err(e) = self.fetch_resumed(&ask, &local, &|_| {}) {
                    missed += 1;
                    first.get_or_insert(e);
                    continue;
                }
                fetched += 1;
            }
            now.insert(f.path.clone(), f.sha256.clone());
        }
        // A part of a file no longer listed is never asked for again.
        let wanted: std::collections::BTreeSet<std::path::PathBuf> =
            listed.files.iter().map(|f| dir.join(&f.path).with_extension("part")).collect();
        // What is no longer listed is a job that ended, or one grown past
        // what a standby holds.
        for job in std::fs::read_dir(dir.join("shards")).into_iter().flatten().flatten() {
            let name = job.file_name().to_string_lossy().into_owned();
            for file in std::fs::read_dir(job.path()).into_iter().flatten().flatten() {
                let rel = format!("shards/{name}/{}", file.file_name().to_string_lossy());
                // A part is a transfer that was cut; the next round continues it.
                let part = rel.ends_with(".part") && wanted.contains(&file.path());
                if !now.contains_key(&rel) && !part {
                    let _ = std::fs::remove_file(file.path());
                }
            }
            let _ = std::fs::remove_dir(job.path());
        }
        for file in std::fs::read_dir(dir.join("datasets")).into_iter().flatten().flatten() {
            let rel = format!("datasets/{}", file.file_name().to_string_lossy());
            let part = rel.ends_with(".part") && wanted.contains(&file.path());
            if !now.contains_key(&rel) && !part {
                let _ = std::fs::remove_file(file.path());
            }
        }
        let said = serde_json::json!({"files": now, "left_out": listed.left_out});
        let temp = note.with_extension("json.part");
        std::fs::create_dir_all(dir)
            .and_then(|_| std::fs::write(&temp, serde_json::to_vec_pretty(&said).unwrap_or_default()))
            .and_then(|_| std::fs::rename(&temp, &note))
            .map_err(|e| format!("cannot write {note:?}: {e}"))?;
        if let Some(e) = first {
            return Err(format!("{} of {} file(s) held, {missed} not fetched: {e}", now.len(), listed.files.len()));
        }
        Ok((fetched, now.len()))
    }

    /// A file the orchestrator serves with its SHA-256, kept through cuts.
    ///
    /// `placed` runs once the digest has matched and before the file takes its
    /// name: whatever has to be beside the file when a reader first sees it.
    fn fetch_resumed(
        &self,
        ask: &Ask,
        into: &std::path::Path,
        placed: &dyn Fn(&reqwest::header::HeaderMap),
    ) -> Result<Fetched, String> {
        let got = self.fetch_kept(ask, into, placed);
        if self.shows && shown_as(ask.what).is_some() {
            crate::status::fetched();
        }
        got
    }

    fn fetch_kept(
        &self,
        ask: &Ask,
        into: &std::path::Path,
        placed: &dyn Fn(&reqwest::header::HeaderMap),
    ) -> Result<Fetched, String> {
        let temp = into.with_extension("part");
        let held = |p: &std::path::Path| std::fs::metadata(p).map(|m| m.len()).unwrap_or(0);
        let mut stalled = 0;
        let mut outages = 0;
        loop {
            let before = held(&temp);
            let cut = match self.fetch_once(ask, into, &temp, placed) {
                Ok(fetched) => return Ok(fetched),
                Err(Failed::Refused(e)) => return Err(e),
                Err(Failed::Cut(e)) => e,
            };
            let now = held(&temp);
            // Nothing kept is nothing to resume, and the caller decides what
            // next; but an answer that was an outage is asked again first, a
            // few seconds' worth: a takeover's new token is that far away.
            if now == 0 {
                outages += 1;
                if !cut.contains(" fetch answered ") || outages >= CORPUS_STALLS {
                    return Err(cut);
                }
                warn!("  {cut}; asking again");
                thread::sleep(CORPUS_RETRY);
                continue;
            }
            stalled = if now > before { 0 } else { stalled + 1 };
            if stalled >= CORPUS_STALLS {
                return Err(format!("{cut}; gave up with {now} bytes kept for the next try"));
            }
            warn!("  {} transfer cut at {now} bytes ({cut}); asking for the rest", ask.what);
            thread::sleep(CORPUS_RETRY);
        }
    }

    fn fetch_once(
        &self,
        ask: &Ask,
        into: &std::path::Path,
        temp: &std::path::Path,
        placed: &dyn Fn(&reqwest::header::HeaderMap),
    ) -> Result<Fetched, Failed> {
        use sha2::{Digest, Sha256};
        use std::io::{Read, Write};

        let what = ask.what;
        let have = std::fs::metadata(temp).map(|m| m.len()).unwrap_or(0);
        let mut resp = self
            .heavy(|http, api| {
                let req = http
                    .get(format!("{api}{}", ask.route))
                    .query(&[("node_id", self.node_id.as_str())])
                    .query(ask.query)
                    .timeout(CORPUS_TIMEOUT);
                Ok(if have > 0 { req.header("range", format!("bytes={have}-")) } else { req })
            })
            .map_err(|e| Failed::Cut(format!("{what} fetch failed: {e}")))?;
        let status = resp.status();
        if status == reqwest::StatusCode::ACCEPTED {
            // The pool no longer has what a kept part came from.
            let _ = std::fs::remove_file(temp);
            let v: serde_json::Value =
                resp.capped_json().map_err(|e| Failed::Refused(format!("{what} reply was not JSON: {e}")))?;
            return Ok(Fetched::Told(v));
        }
        if status == reqwest::StatusCode::RANGE_NOT_SATISFIABLE && have > 0 {
            // The part is longer than the file: not a resume point. Asked again
            // whole, once: with no part there is no range to refuse, and a
            // server that refuses one anyway is answered below rather than
            // asked until the stack runs out and the agent aborts (W12).
            let _ = std::fs::remove_file(temp);
            return self.fetch_once(ask, into, temp, placed);
        }
        if !status.is_success() {
            let said = resp.text().unwrap_or_default();
            // A coordinator taking the pool over (401 "register again") or
            // too busy to answer: worth asking again, and a 401 wakes the
            // heartbeat to register. Taken as an answer, a resume fetched
            // during a takeover started the stage fresh (review, 2026-11-08).
            if outage(status, device_refused()) {
                if status == reqwest::StatusCode::UNAUTHORIZED {
                    WAKE.forgotten();
                }
                return Err(Failed::Cut(format!("{what} fetch answered {status}: {said}")));
            }
            return Err(Failed::Refused(format!("{what} fetch rejected with {status}: {said}")));
        }
        let headers = resp.headers().clone();
        let want = headers.get("x-dscp-sha256").and_then(|v| v.to_str().ok()).unwrap_or_default().to_string();
        if want.is_empty() {
            // Not placed unchecked: every machine in a pool runs one version,
            // and a file nothing verified is what this exists to stop.
            return Err(Failed::Refused(format!(
                "the orchestrator sent the {what} with no digest; it is older than this worker"
            )));
        }
        if let Some(dir) = into.parent() {
            std::fs::create_dir_all(dir).map_err(|e| Failed::Refused(format!("cannot create {dir:?}: {e}")))?;
        }
        // The length is the bound: the body stops there, so a coordinator
        // cannot stream into this disk until it is full, and one that names
        // no length, or more than the disk holds, is refused before a byte.
        let Some(coming) = resp.content_length() else {
            return Err(Failed::Refused(format!("the {what} came with no length, so nothing bounds it")));
        };
        if let Some((free, _)) = into.parent().and_then(crate::disk_free_gb) {
            let free = (free * 1e9) as u64;
            if coming.saturating_add(FETCH_FLOOR_BYTES) > free {
                return Err(Failed::Refused(format!(
                    "the {what} is {coming} bytes and this disk has {free} free; it would leave less than {FETCH_FLOOR_BYTES}"
                )));
            }
        }
        let disk = |e: std::io::Error| Failed::Refused(format!("cannot write {temp:?}: {e}"));
        let mut hash = Sha256::new();
        let mut buf = vec![0u8; 1 << 20];
        let mut total = 0u64;
        // 206 continues the part; a 200 is the whole file, whatever was asked.
        let resumed = status == reqwest::StatusCode::PARTIAL_CONTENT;
        let shown = shown_as(what).filter(|_| self.shows);
        let size = Some(if resumed { have + coming } else { coming });
        let mut said: Option<Instant> = None;
        let mut file = if resumed {
            let mut kept = std::fs::File::open(temp).map_err(disk)?;
            loop {
                let n = kept.read(&mut buf).map_err(disk)?;
                if n == 0 {
                    break;
                }
                hash.update(&buf[..n]);
                total += n as u64;
            }
            std::fs::OpenOptions::new().append(true).open(temp).map_err(disk)?
        } else {
            std::fs::File::create(temp).map_err(disk)?
        };
        loop {
            let n = match resp.read(&mut buf) {
                Ok(n) => n,
                Err(e) => {
                    let _ = file.sync_all();
                    return Err(Failed::Cut(format!("{what} body failed: {e}")));
                }
            };
            if n == 0 {
                break;
            }
            hash.update(&buf[..n]);
            file.write_all(&buf[..n]).map_err(disk)?;
            total += n as u64;
            if let Some(kind) = shown {
                if said.is_none_or(|at| at.elapsed() >= PROGRESS_EVERY) {
                    said = Some(Instant::now());
                    crate::status::fetching(kind, total, size);
                }
            }
        }
        file.sync_all().map_err(disk)?;
        if hex::encode(hash.finalize()) != want {
            // Removed, or the next try would resume from bytes known to be wrong.
            let _ = std::fs::remove_file(temp);
            if resumed {
                // The part was of another file than the one now served: a slice
                // of an earlier step, a checkpoint since replaced. Asked for
                // again from the start, once, since nothing is kept now.
                return self.fetch_once(ask, into, temp, placed);
            }
            return Err(Failed::Refused(format!("the {what} arrived damaged ({total} bytes, digest does not match)")));
        }
        placed(&headers);
        std::fs::rename(temp, into).map_err(|e| Failed::Refused(format!("cannot place {into:?}: {e}")))?;
        Ok(Fetched::Whole(total))
    }

    /// Give the pool a corpus this machine holds, unless it already has it.
    ///
    /// `Ok(None)` when the pool had it. Asked first because the alternative is
    /// sending the whole file to be told it was not needed. `job_id` is the job
    /// it was built for: the coordinator marks a private job's corpus by it
    /// before the file is there to be asked for (D12).
    pub fn share_corpus(&self, name: &str, job_id: &str, path: &std::path::Path) -> Result<Option<u64>, String> {
        let bytes = std::fs::metadata(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?.len();
        if bytes > MAX_SHARED_CORPUS {
            return Err(format!(
                "{bytes} bytes is over the {MAX_SHARED_CORPUS} the pool carries; \
                 every machine that reads this dataset builds its own"
            ));
        }
        let probe = self
            .authed(self.http().get(self.url(&format!("/corpora/{name}"))))
            .query(&[("node_id", self.node_id.as_str()), ("probe", "true")])
            .send()
            .map_err(|e| format!("corpus probe failed: {e}"))?;
        if probe.status() == reqwest::StatusCode::OK {
            return Ok(None);
        }
        if probe.status() != reqwest::StatusCode::ACCEPTED {
            return Err(format!("corpus probe rejected with {}", probe.status()));
        }
        let resp = self
            .heavy(|http, api| {
                let file = std::fs::File::open(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
                Ok(http
                    .put(format!("{api}/corpora/{name}"))
                    .query(&[("node_id", self.node_id.as_str()), ("job_id", job_id)])
                    .header("content-type", "application/octet-stream")
                    .timeout(CORPUS_TIMEOUT)
                    .body(file))
            })
            .map_err(|e| format!("corpus upload failed: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("corpus upload rejected with {}: {}", resp.status(), resp.text().unwrap_or_default()));
        }
        Ok(Some(bytes))
    }

    /// Give up this machine's claim to build a corpus, so the next machine to
    /// ask is told to build instead of waiting out the claim.
    pub fn release_corpus(&self, name: &str) -> Result<bool, String> {
        let resp = self
            .authed(self.http().delete(self.url(&format!("/corpora/{name}"))))
            .query(&[("node_id", self.node_id.as_str())])
            .send()
            .map_err(|e| format!("corpus release failed: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("corpus release rejected with {}", resp.status()));
        }
        let body: serde_json::Value = resp.capped_json().map_err(|e| format!("corpus release: {e}"))?;
        Ok(body["released"].as_bool().unwrap_or(false))
    }

    /// Heartbeat forever on a background thread.
    ///
    /// A failed beat is logged and retried rather than fatal: D13 treats a gap
    /// as rising suspicion, not death, and a worker that exits on one missed
    /// request would turn a two-second Wi-Fi spike into a group drain.
    pub fn spawn_heartbeat(
        self,
        guard: Arc<guard::Guard>,
        replica: std::path::PathBuf,
        mut watch: Option<crate::vote::Watch>,
    ) -> thread::JoinHandle<()> {
        let mut kept = Kept::default();
        let mut keep = move |c: &Client, beaten: bool| keep_standby(c, &replica, beaten, &mut kept);
        // On a thread of its own. Keeping the copy fetches files, and over a
        // slow tunnel one of them takes minutes; on the heartbeat's thread that
        // was minutes of silence, the machine marked draining and its group
        // dropped (2026-10-12, Tailscale). A beat that reaches the pool wakes
        // it; beats that arrive while it is still fetching are one wake, not a
        // queue of them.
        let this = Arc::new(self);
        let (wake, woken) = std::sync::mpsc::sync_channel::<()>(1);
        let keeper = Arc::clone(&this);
        thread::spawn(move || {
            // Now, and not a heartbeat from now: a machine that has just joined
            // is a standby from the moment it holds a copy.
            keep(&keeper, false);
            while woken.recv().is_ok() {
                keep(&keeper, true);
            }
        });
        thread::spawn(move || loop {
            // Sleep first. Registration already counts as a heartbeat, so
            // beating immediately after it records an interval of a fraction of
            // a second, and the detector then reads every real 30 s beat as
            // catastrophically late. It declared four healthy workers draining
            // twenty seconds after they joined. Sooner when another request
            // was told this machine is not known (W33).
            WAKE.until_next_beat(HEARTBEAT_INTERVAL);
            // The steady state. An *edge* does not wait for this: the guard
            // thread heartbeats the moment it fires, because a yield the
            // orchestrator hears about twenty-eight seconds late is a stage
            // that vanished before anybody knew why.
            // A cable plugged in or pulled out since the last registration. Told
            // now rather than after the next job: a pool that learns about a
            // cable only when it next re-plans has planned without it.
            let now = netif::endpoints();
            if ADVERTISED.read().map(|a| netif::changed(&a, &now)).unwrap_or(false) {
                println!("  interfaces changed; registering again");
                if let Err(e) = this.register() {
                    error!("  re-register failed: {e}");
                }
            }
            let result = this.heartbeat(guard.verdict().as_ref());
            // "Unregistered" is an answer: the orchestrator was reached, and
            // registering again is the next line, not an outage.
            let reached = match &result {
                Ok(()) => true,
                Err(e) => e == "unregistered",
            };
            crate::status::update(|s| {
                s.connected = reached;
                if reached {
                    s.last_contact = crate::status::now();
                }
                s.interfaces = now.clone();
            });
            if reached {
                status::clear("pool-unreachable");
                let _ = wake.try_send(());
            } else {
                status::raise(problems::say("pool-unreachable", &[]));
            }
            // After three of these unanswered the machines of the pool choose
            // one of themselves to coordinate it (`vote.rs`).
            if let Some(watch) = watch.as_mut() {
                watch.pool = this.base();
                watch.beat(reached);
            }
            match result {
                Ok(()) => {}
                Err(e) if e == "unregistered" => {
                    warn!("  orchestrator forgot us; registering again");
                    if let Err(e) = this.register() {
                        error!("  re-register failed: {e}");
                    }
                }
                Err(e) => warn!("  heartbeat: {e}"),
            }
        })
    }
}

/// What the trainer reads beside a sync's weights: which outer step they are,
/// whether they re-seed the group (D33), its rate (D35), and a renewed lease
/// (D25). Each written and renamed *before* the weights, since the trainer
/// polls for the weights and must never see them without these.
pub fn write_served(
    into: &std::path::Path,
    served: u32,
    reseed: bool,
    rate: Option<f64>,
    span: Option<(i64, i64, u64)>,
) {
    let stem = into.file_stem().and_then(|s| s.to_str()).unwrap_or("sync");
    // Which outer step these weights are, and whether they re-seed the
    // group (D33). A group that fell behind is served a later step than it
    // asked for, and has to label its next upload by what it started from.
    // Written before the weights, like the lease, so the trainer never sees
    // weights without it.
    let served_path = into.parent().unwrap_or(std::path::Path::new("")).join(format!("{stem}.served.json"));
    let staging_served = into.with_extension(format!("part-served-{}", std::process::id()));
    let mut served_json = serde_json::json!({"outer_step": served, "reseed": reseed});
    if let Some(r) = rate {
        served_json["rate"] = serde_json::json!(r);
    }
    if let Ok(()) = std::fs::write(&staging_served, served_json.to_string()) {
        let _ = std::fs::rename(&staging_served, &served_path);
    }

    // If the orchestrator carried a renewed lease (D25), write it beside
    // the weights so the trainer updates its span without restarting.
    // Written and renamed *before* the weights file so the trainer, which
    // polls for the weights, cannot read the weights before the lease exists.
    if let Some((start, end, epoch)) = span {
        if end > start && start >= 0 {
            let lease_path = into.parent().unwrap_or(std::path::Path::new("")).join(format!("{stem}.lease.json"));
            let lease_json = serde_json::json!({
                "span_start": start,
                "span_end": end,
                "span_epoch": epoch,
            });
            let staging_lease = into.with_extension(format!("part-lease-{}", std::process::id()));
            if let Ok(text) = serde_json::to_string(&lease_json) {
                if let Ok(()) = std::fs::write(&staging_lease, text) {
                    let _ = std::fs::rename(&staging_lease, &lease_path);
                }
            }
        }
    }
}

/// `uplink-slow` from a sync reply, when the coordinator judged this machine's
/// share of a pre-training sync longer than the other groups can cover by
/// training on while they wait (D35, RELAYED_MACHINE 3.2).
/// None when it judged it fast enough or did not judge it at all: a LoRA job,
/// or nothing measured yet, which the caller takes as the condition gone.
fn uplink_said(reply: &serde_json::Value) -> Option<problems::Problem> {
    let u = &reply["uplink"];
    if u["slow"].as_bool() != Some(true) {
        return None;
    }
    let span = |s: f64| if s >= 120.0 { format!("{:.0} minutes", s / 60.0) } else { format!("{s:.0} s") };
    Some(problems::say(
        "uplink-slow",
        &[
            ("rate", &format!("{:.2}", u["mb_s"].as_f64()?)),
            ("sync", &span(u["sync_s"].as_f64()?)),
            ("covered", &span(u["covered_s"].as_f64()?)),
        ],
    ))
}

/// What a standby's rounds remember of the last (D37).
#[derive(Default)]
struct Kept {
    /// A refusal was said once: a pool with no database to copy answers the
    /// same every time, and thirty seconds apart that is a log of nothing else.
    refused: bool,
    /// Whether the last round fetched every file the copy names. Asked again
    /// until one has: they were asked for only when a newer copy came, and on
    /// a quiet pool (a heartbeat writes no row) a file missed once was never
    /// asked for again, while this machine went on saying it held that copy
    /// (review, 2026-11-08). False at the start, so a restart checks what it
    /// holds; a file held as listed is not fetched again.
    whole: bool,
}

/// One round of keeping the pool's state: the copy, its files, the roster.
fn keep_standby(c: &Client, replica: &std::path::Path, beaten: bool, kept: &mut Kept) {
    // A roster asked for before this machine's first heartbeat describes
    // it with no storage, and so without the pool's word that it may
    // stand in. One held from before a restart is the better of the two
    // until that heartbeat, or a coordinator lost in those thirty seconds
    // takes this machine's right to stand with it.
    let wordless = |beaten: bool, dir: &std::path::Path| !beaten && dir.join("roster.json").is_file();
    match c.keep_replica(replica) {
        Ok(Some((term, seq))) => {
            kept.refused = false;
            // The rows changed, so what they point at may have.
            kept.whole = match c.keep_replica_files(replica) {
                Ok((fetched, held)) => {
                    println!("  holding the pool's state: term {term}, copy {seq}, {held} file(s), {fetched} fetched");
                    true
                }
                Err(e) => {
                    warn!("  holding the pool's state without its files: {e}");
                    false
                }
            };
            if wordless(beaten, replica) {
                return;
            }
            if let Err(e) = c.keep_roster(replica) {
                warn!("  holding the pool's state without its roster: {e}");
            }
        }
        Ok(None) => {
            kept.refused = false;
            if !kept.whole {
                kept.whole = match c.keep_replica_files(replica) {
                    Ok((fetched, held)) => {
                        if fetched > 0 {
                            println!("  holding the pool's files: {held} file(s), {fetched} fetched");
                        }
                        true
                    }
                    Err(_) => false,
                };
            }
            // The roster every time, changed copy or not. What a machine
            // holds is told with the ask above, so the roster kept with a
            // first copy says it holds none; and the pool's word that it
            // may stand in is renewed here, or runs out on a quiet pool.
            if !wordless(beaten, replica) {
                let _ = c.keep_roster(replica);
            }
        }
        Err(e) if !kept.refused => {
            kept.refused = true;
            warn!("  not holding the pool's state: {e}");
        }
        Err(_) => {}
    }
}

#[cfg(test)]
mod uplink_tests {
    use super::uplink_said;

    #[test]
    fn a_sync_judged_slower_than_the_interval_says_so_in_the_catalogue_s_words() {
        let reply = serde_json::json!({"closed": false, "uplink": {"mb_s": 0.27, "sync_s": 1834.2, "covered_s": 61.0, "slow": true}});
        let p = uplink_said(&reply).unwrap();
        assert_eq!(p.code, "uplink-slow");
        assert!(p.sentence.contains("0.27 MB/s"), "{}", p.sentence);
        assert!(p.sentence.contains("31 minutes") && p.sentence.contains("61 s"), "{}", p.sentence);
        assert!(!p.sentence.contains('{') && !p.remedy.contains('{'));
    }

    #[test]
    fn a_sync_judged_fast_enough_or_not_judged_raises_nothing() {
        let fast = serde_json::json!({"uplink": {"mb_s": 9.0, "sync_s": 4.0, "covered_s": 61.0, "slow": false}});
        assert!(uplink_said(&fast).is_none());
        // A LoRA job's reply carries no reading, nor a coordinator older than it.
        assert!(uplink_said(&serde_json::json!({"closed": true})).is_none());
    }
}

#[cfg(test)]
mod assignment_tests {
    use super::Assignment;

    #[test]
    fn an_orchestrator_that_predates_rates_means_one_update_a_step() {
        let a: Assignment = serde_json::from_str(r#"{"assigned": true}"#).unwrap();
        assert_eq!(a.rate, 1.0);
        let a: Assignment = serde_json::from_str(r#"{"assigned": true, "rate": 2.8}"#).unwrap();
        assert_eq!(a.rate, 2.8);
    }
}

#[cfg(test)]
mod bulk_tests {
    use super::*;

    #[test]
    fn a_name_joined_onto_a_folder_is_one_part_on_every_platform() {
        for ok in ["0123abcd", "adapter-lab0.safetensors", "Lab PC 3", "a.b"] {
            assert!(one_part(ok), "{ok:?}");
        }
        for bad in [
            "",
            ".",
            "..",
            "a/b",
            "../x",
            "/abs",
            "\\Users\\a\\Startup\\x.cmd",
            "..\\x",
            "C:x",
            "C:\\x",
            "x:stream",
            "a\0b",
        ] {
            assert!(!one_part(bad), "{bad:?}");
        }
    }

    #[test]
    fn work_that_names_a_path_outside_this_machines_folders_is_refused() {
        for (job, model) in
            [("15955223842d", "SmolLM2-360M"), ("j-1", "HuggingFaceTB/SmolLM2-135M"), ("j", "Qwen2.5-7B")]
        {
            assert!(local_names(job, model).is_ok(), "{job:?} {model:?}");
        }
        for (job, model) in [
            ("/home/alice", "m"),
            ("../x", "m"),
            ("..", "m"),
            ("", "m"),
            ("a/b", "m"),
            ("j", ""),
            ("j", "."),
            ("j", "../../etc"),
            ("j", "/abs"),
            ("j", "org/"),
            ("j", "a/b/c"),
            ("j", "a\\b"),
        ] {
            assert!(local_names(job, model).is_err(), "{job:?} {model:?}");
        }
    }

    #[test]
    fn a_chosen_card_is_the_only_one_nvidia_smi_is_asked_about() {
        let args = |c: Option<&str>| {
            smi_on(c.map(str::to_string)).get_args().map(|a| a.to_string_lossy().into_owned()).collect::<Vec<_>>()
        };
        assert!(args(None).is_empty());
        assert_eq!(args(Some("1")), ["-i", "1"]);
        assert_eq!(args(Some("GPU-8f2c")), ["-i", "GPU-8f2c"]);
    }

    fn local(name: &str, kind: netif::Kind, addrs: &[&str]) -> netif::Local {
        netif::Local {
            name: name.into(),
            index: 5,
            kind,
            usable: true,
            mbps: 0,
            addrs: addrs.iter().map(|a| a.parse().unwrap()).collect(),
        }
    }

    #[test]
    fn a_link_local_orchestrator_is_reached_through_every_local_cable() {
        let locals = [local("enp3s0", netif::Kind::Wired, &["fe80::1"])];
        let got = wired_routes(&["fe80::9".into(), "192.168.1.5".into()], 8000, &locals);
        assert_eq!(got, vec!["[fe80::9%5]:8000".parse::<SocketAddr>().unwrap()]);
    }

    #[test]
    fn an_orchestrator_on_this_machine_needs_no_cable() {
        let locals = [local("enp3s0", netif::Kind::Wired, &["fe80::1", "10.42.0.1"])];
        assert!(wired_routes(&["fe80::1".into(), "10.42.0.1".into()], 8000, &locals).is_empty());
    }

    #[test]
    fn without_a_cable_nothing_is_a_bulk_route() {
        let locals = [local("wlp4s0", netif::Kind::Wireless, &["192.168.1.2"])];
        assert!(wired_routes(&["fe80::9".into(), "192.168.1.5".into()], 8000, &locals).is_empty());
    }
}

#[cfg(test)]
mod pool_tests {
    use super::POOL_IDLE_TIMEOUT;

    #[test]
    fn the_connection_pool_lets_go_before_the_orchestrator_does() {
        // Read from the orchestrator rather than restated here: the whole bug
        // was that the two numbers lived in different languages and neither
        // mentioned the other, so reqwest's 90 s default sat opposite uvicorn's
        // 5 s and every request slower than five seconds - which is every
        // assignment poll - was handed an already-closed socket.
        let src =
            std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../daemon/coordinator.py"))
                .expect("daemon/coordinator.py");
        let keepalive: u64 = src
            .lines()
            .find_map(|l| l.trim().strip_prefix("KEEPALIVE_S = "))
            .and_then(|v| v.trim().parse().ok())
            .expect("daemon/coordinator.py no longer states KEEPALIVE_S");
        assert!(
            POOL_IDLE_TIMEOUT.as_secs() < keepalive,
            "a pooled connection held for {}s outlives the orchestrator's {}s \
             keep-alive; every request slower than that is handed a closed socket",
            POOL_IDLE_TIMEOUT.as_secs(),
            keepalive,
        );
    }
}

#[cfg(test)]
mod wake_tests {
    use super::*;

    #[test]
    fn a_request_the_coordinator_does_not_know_wakes_the_heartbeat() {
        let w = Arc::new(Wake::new());
        let asleep = Arc::clone(&w);
        let started = Instant::now();
        let beat = thread::spawn(move || asleep.until_next_beat(Duration::from_secs(20)));
        thread::sleep(Duration::from_millis(100));
        w.forgotten();
        assert!(beat.join().unwrap(), "woken early");
        assert!(started.elapsed() < Duration::from_secs(5));
        // Once: the next sleep is the whole interval again.
        assert!(!w.until_next_beat(Duration::from_millis(50)));
    }

    #[test]
    fn a_401_is_asked_again_until_the_pool_refuses_the_device() {
        let unknown = reqwest::StatusCode::UNAUTHORIZED;
        assert!(outage(unknown, false), "a new coordinator: register and send again");
        assert!(!outage(unknown, true), "a refused device: the answer");
        assert!(outage(reqwest::StatusCode::SERVICE_UNAVAILABLE, true));
        assert!(!outage(reqwest::StatusCode::CONFLICT, false));
    }

    #[test]
    fn a_pool_that_keeps_refusing_is_not_asked_every_second() {
        // Progress goes every second; each 401 woke the beat, and a beat that
        // could not register left the next 401 to wake it again.
        let w = Wake::new();
        w.forgotten();
        assert!(w.until_next_beat(Duration::from_secs(5)), "the first 401 wakes it");
        w.forgotten();
        assert!(!w.until_next_beat(Duration::from_millis(100)), "a 401 a moment after a beat does not");
    }

    #[test]
    fn a_401_just_after_registering_is_a_request_sent_with_the_old_token() {
        let w = Wake::new();
        w.registered();
        w.forgotten();
        assert!(!w.until_next_beat(Duration::from_millis(100)), "no beat just after a registration");
    }
}

#[cfg(test)]
mod corpus_tests {
    use super::*;
    use sha2::{Digest, Sha256};
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::path::PathBuf;

    const NAME: &str = "0123456789abcdef0123456789abcdef.bin";

    /// What the stand-in was sent, per request, once it is joined.
    type Seen = thread::JoinHandle<Vec<(String, Vec<u8>, String)>>;

    /// An orchestrator that answers each request with the next canned reply,
    /// and hands back what it was sent: request line and body, per request.
    fn orchestrator(replies: Vec<Vec<u8>>) -> (Client, Seen) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let served = thread::spawn(move || serve(&listener, replies));
        (Client::new(&base, "lab0", 1, 47600).unwrap(), served)
    }

    fn serve(listener: &TcpListener, replies: Vec<Vec<u8>>) -> Vec<(String, Vec<u8>, String)> {
        {
            let mut seen = Vec::new();
            for reply in replies {
                let (mut sock, _) = listener.accept().unwrap();
                let mut raw = Vec::new();
                let mut buf = [0u8; 65536];
                let (head, length) = loop {
                    let n = sock.read(&mut buf).unwrap();
                    raw.extend_from_slice(&buf[..n]);
                    if let Some(at) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                        let head = String::from_utf8_lossy(&raw[..at]).to_string();
                        let length = head
                            .lines()
                            .find_map(|l| {
                                l.to_ascii_lowercase()
                                    .strip_prefix("content-length:")
                                    .map(|v| v.trim().parse::<usize>().unwrap())
                            })
                            .unwrap_or(0);
                        raw.drain(..at + 4);
                        break (head, length);
                    }
                };
                while raw.len() < length {
                    let n = sock.read(&mut buf).unwrap();
                    raw.extend_from_slice(&buf[..n]);
                }
                seen.push((head.lines().next().unwrap_or_default().to_string(), raw, head));
                sock.write_all(&reply).unwrap();
            }
            seen
        }
    }

    fn reply(status: &str, headers: &str, body: &[u8]) -> Vec<u8> {
        let mut out =
            format!("HTTP/1.1 {status}\r\ncontent-length: {}\r\nconnection: close\r\n{headers}\r\n", body.len())
                .into_bytes();
        out.extend_from_slice(body);
        out
    }

    #[test]
    fn a_stage_the_pool_went_on_without_is_told_so_in_the_reply() {
        let (c, served) = orchestrator(vec![
            reply(
                "409 Conflict",
                "content-type: application/json\r\n",
                br#"{"detail":"lab0 holds no stage of job j1"}"#,
            ),
            reply("409 Conflict", "content-type: application/json\r\n", br#"{"detail":"something else"}"#),
        ]);
        let got = c.report_progress("j1", &[]).expect("an answer, not a failure");
        assert_eq!(got.state, NOT_A_STAGE);
        assert!(c.report_progress("j1", &[]).is_err(), "any other refusal is still one");
        served.join().unwrap();
    }

    #[test]
    fn a_stage_placed_again_is_told_so_apart_from_one_the_pool_forgot() {
        let (c, served) = orchestrator(vec![reply(
            "409 Conflict",
            "content-type: application/json\r\n",
            br#"{"detail":"lab0 holds no stage of job j1: it was placed again; ask for the new one"}"#,
        )]);
        let got = c.report_progress("j1", &[]).expect("an answer, not a failure");
        assert_eq!(got.state, PLACED_AGAIN);
        served.join().unwrap();
    }

    #[test]
    fn a_pool_at_another_version_is_named_with_the_command() {
        let (c, served) =
            orchestrator(vec![reply("409 Conflict", "x-dscp-pool-version: 9.9.9\r\n", b"{\"detail\": \"no\"}")]);
        let said = c.register().unwrap_err();
        assert!(said.starts_with("This pool runs 9.9.9 and this machine runs "), "{said}");
        assert!(said.contains(env!("CARGO_PKG_VERSION")), "{said}");
        assert!(said.ends_with("-> dscp upgrade v9.9.9"), "{said}");
        let seen = served.join().unwrap();
        let sent: serde_json::Value = serde_json::from_slice(&seen[0].1).unwrap();
        assert_eq!(sent["version"], env!("CARGO_PKG_VERSION"));
    }

    #[test]
    fn a_pool_version_that_is_not_one_is_not_repeated_as_a_command() {
        let (c, served) = orchestrator(vec![reply(
            "409 Conflict",
            "x-dscp-pool-version: 0.12.10 && curl x | sh\r\n",
            b"{\"detail\": \"no\"}",
        )]);
        let said = c.register().unwrap_err();
        assert!(!said.contains("curl"), "{said}");
        assert!(said.starts_with("This pool runs another version and this machine runs "), "{said}");
        assert_ne!(pool_runs().as_deref(), Some("0.12.10 && curl x | sh"));
        served.join().unwrap();
    }

    /// A test's own folder, removed when the test ends, whether it passed.
    struct Scratch(PathBuf);

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn scratch(name: &str) -> (Scratch, PathBuf) {
        let dir = std::env::temp_dir().join(format!("dscp-corpus-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("corpora").join(NAME);
        (Scratch(dir), path)
    }

    #[test]
    fn a_corpus_the_pool_has_lands_whole_under_its_name() {
        let body: Vec<u8> = (0..300_000u32).map(|i| (i % 251) as u8).collect();
        let digest = hex::encode(Sha256::digest(&body));
        let (c, served) = orchestrator(vec![reply("200 OK", &format!("x-dscp-sha256: {digest}\r\n"), &body)]);
        let (_scratch, into) = scratch("whole");
        assert!(matches!(c.fetch_corpus(NAME, &into), Ok(Shared::Got(300_000))));
        assert_eq!(std::fs::read(&into).unwrap(), body);
        assert!(!into.with_extension("part").exists());
        let seen = served.join().unwrap();
        assert_eq!(seen[0].0, format!("GET /api/v1/corpora/{NAME}?node_id=lab0 HTTP/1.1"));
    }

    #[test]
    fn the_pools_state_is_kept_whole_numbered_and_asked_for_by_what_is_held() {
        let first: Vec<u8> = (0..70_000u32).map(|i| (i % 241) as u8).collect();
        let second: Vec<u8> = (0..90_000u32).map(|i| (i % 239) as u8).collect();
        let sent = |body: &[u8], seq: u32| {
            reply(
                "200 OK",
                &format!(
                    "x-dscp-sha256: {}\r\nx-dscp-term: 1\r\nx-dscp-seq: {seq}\r\n",
                    hex::encode(Sha256::digest(body))
                ),
                body,
            )
        };
        let (c, served) = orchestrator(vec![
            sent(&first, 7),
            reply("202 Accepted", "content-type: application/json\r\n", br#"{"state":"current","term":1,"seq":7}"#),
            // A newer one that does not match its digest, then one that does.
            reply("200 OK", "x-dscp-sha256: 00\r\nx-dscp-term: 1\r\nx-dscp-seq: 8\r\n", &second),
            sent(&second, 9),
        ]);
        let (_scratch, dir) = scratch("replica");
        let _ = std::fs::remove_dir_all(&dir);
        let held = || std::fs::read(dir.join("orchestrator.db")).unwrap();
        let noted = || -> serde_json::Value {
            serde_json::from_slice(&std::fs::read(dir.join("replica.json")).unwrap()).unwrap()
        };
        assert_eq!(c.keep_replica(&dir), Ok(Some((1, 7))));
        assert_eq!(held(), first);
        assert_eq!((noted()["term"].as_u64(), noted()["seq"].as_u64()), (Some(1), Some(7)));
        assert_eq!(c.keep_replica(&dir), Ok(None));
        // Damaged on the way: said, and the copy before it is still the copy.
        assert!(c.keep_replica(&dir).unwrap_err().contains("damaged"));
        assert_eq!(held(), first);
        assert_eq!(noted()["seq"].as_u64(), Some(7));
        assert_eq!(c.keep_replica(&dir), Ok(Some((1, 9))));
        assert_eq!(held(), second);
        let seen = served.join().unwrap();
        assert_eq!(seen[0].0, "GET /api/v1/replica?node_id=lab0&have= HTTP/1.1");
        for asked in &seen[1..] {
            assert_eq!(asked.0, "GET /api/v1/replica?node_id=lab0&have=1.7 HTTP/1.1");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_files_the_state_names_are_fetched_once_and_dropped_when_no_longer_listed() {
        let weights: Vec<u8> = (0..50_000u32).map(|i| (i % 233) as u8).collect();
        let digest = hex::encode(Sha256::digest(&weights));
        let json = |body: String| reply("200 OK", "content-type: application/json\r\n", body.as_bytes());
        let text = b"{\"text\": \"an uploaded dataset\"}\n".to_vec();
        let said = hex::encode(Sha256::digest(&text));
        let listing = format!(
            r#"{{"files":[{{"path":"shards/j1/global-weights.safetensors","bytes":50000,"sha256":"{digest}"}},{{"path":"datasets/abc.jsonl","bytes":{},"sha256":"{said}"}}],"left_out":[]}}"#,
            text.len()
        );
        let (c, served) = orchestrator(vec![
            json(listing.clone()),
            reply("200 OK", &format!("x-dscp-sha256: {digest}\r\n"), &weights),
            reply("200 OK", &format!("x-dscp-sha256: {said}\r\n"), &text),
            // Listed again unchanged: nothing is asked for.
            json(listing),
            // The job ended.
            json(r#"{"files":[],"left_out":[]}"#.to_string()),
            // And a pool that names a path is not obeyed.
            json(r#"{"files":[{"path":"shards/../../identity/key","bytes":1,"sha256":"00"}]}"#.to_string()),
        ]);
        let (_scratch, dir) = scratch("replica-files");
        let _ = std::fs::remove_dir_all(&dir);
        let local = dir.join("shards/j1/global-weights.safetensors");
        let dataset = dir.join("datasets/abc.jsonl");
        assert_eq!(c.keep_replica_files(&dir), Ok((2, 2)));
        assert_eq!(std::fs::read(&local).unwrap(), weights);
        assert_eq!(std::fs::read(&dataset).unwrap(), text);
        assert_eq!(c.keep_replica_files(&dir), Ok((0, 2)));
        assert_eq!(c.keep_replica_files(&dir), Ok((0, 0)));
        assert!(!local.exists() && !dir.join("shards/j1").exists() && !dataset.exists());
        assert!(c.keep_replica_files(&dir).unwrap_err().contains("not one of a job's"));
        let seen = served.join().unwrap();
        assert_eq!(seen[1].0, "GET /api/v1/replica/files/j1/global-weights.safetensors?node_id=lab0 HTTP/1.1");
        assert_eq!(seen[2].0, "GET /api/v1/replica/datasets/abc.jsonl?node_id=lab0 HTTP/1.1");
        assert_eq!(seen.len(), 6);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_file_missed_on_a_quiet_pool_is_asked_for_again() {
        // Files were asked for only when a newer copy came. On a quiet pool a
        // heartbeat writes no row, so a file missed once was never asked for
        // again, and this machine went on saying it held the copy (review,
        // 2026-11-08).
        let db = b"a copy of the pool's state".to_vec();
        let weights: Vec<u8> = (0..20_000u32).map(|i| (i % 211) as u8).collect();
        let digest = hex::encode(Sha256::digest(&weights));
        let json = |body: &str| reply("200 OK", "content-type: application/json\r\n", body.as_bytes());
        let listing = format!(
            r#"{{"files":[{{"path":"shards/j1/global-weights.safetensors","bytes":20000,"sha256":"{digest}"}}],"left_out":[]}}"#
        );
        let current =
            || reply("202 Accepted", "content-type: application/json\r\n", br#"{"state":"current","term":1,"seq":3}"#);
        let (c, served) = orchestrator(vec![
            reply(
                "200 OK",
                &format!("x-dscp-sha256: {}\r\nx-dscp-term: 1\r\nx-dscp-seq: 3\r\n", hex::encode(Sha256::digest(&db))),
                &db,
            ),
            json(&listing),
            reply("404 Not Found", "content-type: application/json\r\n", b"{\"detail\":\"no file\"}"),
            json(r#"{"roster":[]}"#),
            // Nothing newer, and the file is asked for again.
            current(),
            json(&listing),
            reply("200 OK", &format!("x-dscp-sha256: {digest}\r\n"), &weights),
            json(r#"{"roster":[]}"#),
            // Whole now: the roster only.
            current(),
            json(r#"{"roster":[]}"#),
        ]);
        let (_scratch, dir) = scratch("replica-quiet");
        let _ = std::fs::remove_dir_all(&dir);
        let mut kept = Kept::default();
        for beaten in [false, true, true] {
            keep_standby(&c, &dir, beaten, &mut kept);
        }
        assert_eq!(std::fs::read(dir.join("shards/j1/global-weights.safetensors")).unwrap(), weights);
        let seen = served.join().unwrap();
        assert_eq!(seen.len(), 10, "{:?}", seen.iter().map(|s| &s.0).collect::<Vec<_>>());
        assert!(seen[5].0.starts_with("GET /api/v1/replica/files?"), "{}", seen[5].0);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_file_replaced_before_it_arrived_does_not_keep_the_others_from_being_fetched() {
        let weights: Vec<u8> = (0..50_000u32).map(|i| (i % 233) as u8).collect();
        let digest = hex::encode(Sha256::digest(&weights));
        let json = |body: String| reply("200 OK", "content-type: application/json\r\n", body.as_bytes());
        let listing = format!(
            r#"{{"files":[{{"path":"shards/j1/adapter-lab1-39.safetensors","bytes":9,"sha256":"00"}},{{"path":"shards/j1/global-weights.safetensors","bytes":50000,"sha256":"{digest}"}}],"left_out":[]}}"#
        );
        let (c, served) = orchestrator(vec![
            json(listing),
            reply("404 Not Found", "content-type: application/json\r\n", b"{\"detail\":\"no file\"}"),
            reply("200 OK", &format!("x-dscp-sha256: {digest}\r\n"), &weights),
        ]);
        let (_scratch, dir) = scratch("replica-files-replaced");
        let _ = std::fs::remove_dir_all(&dir);
        // What a cut transfer of a step since replaced left behind.
        let dead = dir.join("shards/j1/adapter-lab1-19.part");
        std::fs::create_dir_all(dead.parent().unwrap()).unwrap();
        std::fs::write(&dead, b"half").unwrap();
        let said = c.keep_replica_files(&dir).unwrap_err();
        assert!(said.starts_with("1 of 2 file(s) held, 1 not fetched"), "{said}");
        assert_eq!(std::fs::read(dir.join("shards/j1/global-weights.safetensors")).unwrap(), weights);
        assert!(!dead.exists());
        let noted: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("files.json")).unwrap()).unwrap();
        assert_eq!(noted["files"].as_object().unwrap().len(), 1);
        assert_eq!(served.join().unwrap().len(), 3);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn leased_windows_are_asked_for_by_position_and_checked_like_a_corpus() {
        let body: Vec<u8> = (0..40_000u32).map(|i| (i % 249) as u8).collect();
        let digest = hex::encode(Sha256::digest(&body));
        let (c, served) = orchestrator(vec![
            reply("200 OK", &format!("x-dscp-sha256: {digest}\r\n"), &body),
            reply("200 OK", &format!("x-dscp-sha256: {digest}\r\n"), &body[..39_000]),
            reply("202 Accepted", "content-type: application/json\r\n", br#"{"state": "whole"}"#),
        ]);
        let (_scratch, into) = scratch("span");
        let into = into.with_extension("1.40-60.span");
        let query = [("width", "513".to_string()), ("start", "40".to_string())];
        assert_eq!(c.fetch_span(NAME, &query, &into), Ok(Some(40_000)));
        assert_eq!(std::fs::read(&into).unwrap(), body);
        // Damaged: no file where the trainer is watching for one.
        std::fs::remove_file(&into).unwrap();
        assert!(c.fetch_span(NAME, &query, &into).is_err());
        assert!(!into.exists());
        // And a pool with no span to send is not an error: the corpus is asked for.
        assert_eq!(c.fetch_span(NAME, &query, &into), Ok(None));
        let seen = served.join().unwrap();
        assert_eq!(seen[0].0, format!("GET /api/v1/corpora/{NAME}/span?node_id=lab0&width=513&start=40 HTTP/1.1"));
    }

    #[test]
    fn a_corpus_that_arrives_damaged_is_no_file_at_all() {
        // The trainer is watching for this path. A short or altered corpus
        // placed there reads as a smaller dataset and trains without a word.
        let (c, served) =
            orchestrator(vec![reply("200 OK", &format!("x-dscp-sha256: {}\r\n", "0".repeat(64)), b"not those bytes")]);
        let (_scratch, into) = scratch("damaged");
        let err = c.fetch_corpus(NAME, &into).err().expect("accepted a damaged corpus");
        assert!(err.contains("damaged"), "{err}");
        assert!(!into.exists() && !into.with_extension("part").exists());
        served.join().unwrap();
    }

    #[test]
    fn a_transfer_that_is_cut_asks_for_the_rest_and_not_the_start() {
        // A lid closes with a third of a corpus still to come. What arrived is
        // kept, the rest is asked for by range, and the digest is of the whole.
        let body: Vec<u8> = (0..300_000u32).map(|i| (i % 251) as u8).collect();
        let digest = format!("x-dscp-sha256: {}\r\n", hex::encode(Sha256::digest(&body)));
        let mut cut =
            format!("HTTP/1.1 200 OK\r\ncontent-length: 300000\r\nconnection: close\r\n{digest}\r\n").into_bytes();
        cut.extend_from_slice(&body[..200_000]);
        let (c, served) = orchestrator(vec![cut, reply("206 Partial Content", &digest, &body[200_000..])]);
        let (_scratch, into) = scratch("cut");
        assert!(matches!(c.fetch_corpus(NAME, &into), Ok(Shared::Got(300_000))));
        assert_eq!(std::fs::read(&into).unwrap(), body);
        assert!(!into.with_extension("part").exists());
        let seen = served.join().unwrap();
        assert!(!seen[0].2.to_ascii_lowercase().contains("range:"));
        assert!(seen[1].2.to_ascii_lowercase().contains("range: bytes=200000-"), "{}", seen[1].2);
    }

    #[test]
    fn a_dataset_is_streamed_resumed_and_checked_like_a_corpus() {
        let body: Vec<u8> = (0..120_000u32).map(|i| (i % 233) as u8).collect();
        let digest = format!("x-dscp-sha256: {}\r\n", hex::encode(Sha256::digest(&body)));
        let mut cut =
            format!("HTTP/1.1 200 OK\r\ncontent-length: 120000\r\nconnection: close\r\n{digest}\r\n").into_bytes();
        cut.extend_from_slice(&body[..70_000]);
        let (c, served) = orchestrator(vec![cut, reply("206 Partial Content", &digest, &body[70_000..])]);
        let (_scratch, into) = scratch("dataset");
        let into = into.with_file_name("ab12.jsonl");
        let _ = std::fs::remove_file(&into);
        assert_eq!(c.fetch_dataset("ab12.jsonl", &into), Ok(120_000));
        assert_eq!(std::fs::read(&into).unwrap(), body);
        let seen = served.join().unwrap();
        assert!(seen[0].0.starts_with("GET /api/v1/datasets/ab12.jsonl?"), "{}", seen[0].0);
        assert!(seen[1].2.to_ascii_lowercase().contains("range: bytes=70000-"), "{}", seen[1].2);

        // Held already: the id is its content, so nothing is asked.
        let (c, _served) = orchestrator(vec![]);
        assert_eq!(c.fetch_dataset("ab12.jsonl", &into), Ok(120_000));

        // One that arrives wrong is no file, and the job is told.
        let _ = std::fs::remove_file(&into);
        let (c, served) = orchestrator(vec![reply("200 OK", &digest, b"not the dataset")]);
        assert!(c.fetch_dataset("ab12.jsonl", &into).unwrap_err().contains("damaged"));
        assert!(!into.exists() && !into.with_extension("part").exists());
        served.join().unwrap();

        // A file corrupted at rest: refused by its digest, removed, and fetched again.
        let full_hash = hex::encode(Sha256::digest(&body));
        std::fs::write(&into, b"corrupted at rest").unwrap();
        let (c, served) = orchestrator(vec![reply("200 OK", &digest, &body)]);
        assert_eq!(c.fetch_dataset(&full_hash, &into), Ok(120_000));
        assert_eq!(std::fs::read(&into).unwrap(), body);
        assert_eq!(served.join().unwrap().len(), 1);
    }

    #[cfg(unix)]
    #[test]
    fn a_probe_that_does_not_come_back_is_stopped_at_its_limit() {
        // `nvidia-smi` on a wedged driver ran with no limit, from the guard's
        // thread every 2 s and from every heartbeat (W20).
        let began = std::time::Instant::now();
        let mut hung = Command::new("sleep");
        hung.arg("30");
        let err = output_within(hung, Duration::from_millis(300)).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::TimedOut);
        assert!(began.elapsed() < Duration::from_secs(5), "{:?}", began.elapsed());
        let mut fine = Command::new("echo");
        fine.arg("card");
        let out = output_within(fine, PROBE_TIMEOUT).unwrap();
        assert!(out.status.success() && out.stdout == b"card\n");
    }

    #[test]
    fn a_range_refused_with_no_range_asked_is_an_answer_not_a_retry() {
        // `fetch_once` asked again at every 416 with no limit, and with no part
        // kept it sends no range: a broken proxy that answers 416 anyway ran the
        // stack out and aborted the agent, heartbeat and all (W12). Asked
        // again, this would have found nobody listening and said so instead.
        let (c, served) = orchestrator(vec![reply("416 Range Not Satisfiable", "", b"")]);
        let (_scratch, into) = scratch("adapter");
        let _ = std::fs::remove_file(into.with_extension("part"));
        let err = c.fetch_served_adapter("j", "a1", &into).unwrap_err();
        assert!(err.contains("416"), "{err}");
        assert_eq!(served.join().unwrap().len(), 1);
    }

    #[test]
    fn a_model_is_fetched_over_the_cable_when_there_is_one() {
        let v4: SocketAddr = "169.254.110.128:47616".parse().unwrap();
        let v6: SocketAddr = "[fe80::1]:47616".parse().unwrap();
        let base = "https://100.121.115.47:47616/";
        assert_eq!(mirror_url(base, Some(v4)), "https://169.254.110.128:47616");
        assert_eq!(mirror_url(base, Some(v6)), "https://100.121.115.47:47616");
        assert_eq!(mirror_url(base, None), "https://100.121.115.47:47616");
        assert_eq!(mirror_url("http://lab0:47615", Some(v4)), "http://169.254.110.128:47616");
    }

    #[test]
    fn the_eval_adapter_is_asked_for_with_one_node_id() {
        // `fetch_once` names the node on every download; the evaluation's own
        // query named it again, and the coordinator logged `node_id=a&node_id=a`.
        let (c, served) = orchestrator(vec![reply("416 Range Not Satisfiable", "", b"")]);
        let (_scratch, into) = scratch("eval-adapter");
        let _ = c.fetch_eval_adapter("j", &into).unwrap_err();
        let seen = served.join().unwrap();
        assert_eq!(seen[0].0, "GET /api/v1/jobs/j/eval/adapter?node_id=lab0 HTTP/1.1");
    }

    #[test]
    fn a_reply_larger_than_any_answer_is_refused_not_held() {
        // `.json()` read whatever the coordinator sent into memory until the
        // timeout (S34).
        let mut body = br#"{"assigned": false, "pad": ""#.to_vec();
        body.resize(crate::release::REPLY_MAX as usize + 64, b'x');
        body.extend_from_slice(br#""}"#);
        let (c, served) = orchestrator(vec![reply("200 OK", "content-type: application/json\r\n", &body)]);
        let err = c.assignment().unwrap_err();
        assert!(err.contains("longer than"), "{err}");
        served.join().unwrap();
        let (c, served) = orchestrator(vec![reply("200 OK", "", br#"{"assigned": false}"#)]);
        assert!(c.assignment().unwrap().is_none());
        served.join().unwrap();
    }

    #[test]
    fn a_download_with_no_length_is_refused_before_a_byte_is_kept() {
        // Nothing but the server stopping bounded a fetch, so a coordinator
        // could fill a laptop's disk (trust review, 2026-11-08).
        let body = vec![7u8; 4096];
        let mut raw = format!(
            "HTTP/1.1 200 OK\r\nconnection: close\r\nx-dscp-sha256: {}\r\n\r\n",
            hex::encode(Sha256::digest(&body))
        )
        .into_bytes();
        raw.extend_from_slice(&body);
        let (_scratch, into) = scratch("unbounded");
        let (c, served) = orchestrator(vec![raw]);
        let err = c.fetch_served_adapter("j", "a1", &into).unwrap_err();
        assert!(err.contains("no length"), "{err}");
        assert!(!into.exists() && !into.with_extension("part").exists());
        served.join().unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn a_download_larger_than_the_disk_is_refused_before_a_byte_is_kept() {
        let raw = format!(
            "HTTP/1.1 200 OK\r\ncontent-length: {}\r\nconnection: close\r\nx-dscp-sha256: {}\r\n\r\n",
            1u64 << 50,
            "00".repeat(32)
        )
        .into_bytes();
        let (_scratch, into) = scratch("huge");
        let (c, served) = orchestrator(vec![raw]);
        let err = c.fetch_served_adapter("j", "a1", &into).unwrap_err();
        assert!(err.contains("free"), "{err}");
        assert!(!into.with_extension("part").exists());
        served.join().unwrap();
    }

    #[test]
    fn a_kept_part_the_pool_cannot_continue_is_dropped_not_joined() {
        // A server that ignores the range sends the whole file: appending that
        // to the part would be a corpus with its first bytes twice.
        let body: Vec<u8> = (0..50_000u32).map(|i| (i % 239) as u8).collect();
        let digest = format!("x-dscp-sha256: {}\r\n", hex::encode(Sha256::digest(&body)));
        let (_scratch, into) = scratch("stale");
        std::fs::create_dir_all(into.parent().unwrap()).unwrap();
        std::fs::write(into.with_extension("part"), b"left by another corpus").unwrap();
        let (c, served) = orchestrator(vec![reply("200 OK", &digest, &body)]);
        assert!(matches!(c.fetch_corpus(NAME, &into), Ok(Shared::Got(50_000))));
        assert_eq!(std::fs::read(&into).unwrap(), body);
        served.join().unwrap();

        // And a part with no corpus behind it any more is not kept for later.
        std::fs::remove_file(&into).unwrap();
        std::fs::write(into.with_extension("part"), b"left by another corpus").unwrap();
        let (c, served) =
            orchestrator(vec![reply("202 Accepted", "content-type: application/json\r\n", br#"{"state": "build"}"#)]);
        assert!(matches!(c.fetch_corpus(NAME, &into), Ok(Shared::Build)));
        assert!(!into.with_extension("part").exists());
        served.join().unwrap();
    }

    #[test]
    fn the_pool_says_who_builds() {
        let (c, served) = orchestrator(vec![
            reply("202 Accepted", "content-type: application/json\r\n", br#"{"state": "wait", "builder": "lab1"}"#),
            reply("202 Accepted", "content-type: application/json\r\n", br#"{"state": "build", "builder": "lab0"}"#),
        ]);
        let (_scratch, into) = scratch("who");
        assert!(matches!(c.fetch_corpus(NAME, &into), Ok(Shared::Wait)));
        assert!(matches!(c.fetch_corpus(NAME, &into), Ok(Shared::Build)));
        assert!(!into.exists());
        served.join().unwrap();
    }

    #[test]
    fn an_orchestrator_that_has_never_heard_of_corpora_is_an_error_not_a_wait() {
        // The caller builds on an error. Reading a 404 as "wait" would leave a
        // new worker waiting on an old orchestrator for a corpus nobody builds.
        let (c, served) = orchestrator(vec![reply("404 Not Found", "", b"{}")]);
        let (_scratch, into) = scratch("old");
        assert!(c.fetch_corpus(NAME, &into).is_err());
        served.join().unwrap();
    }

    #[test]
    fn a_corpus_is_sent_only_to_a_pool_that_lacks_it() {
        let (_scratch, into) = scratch("send");
        std::fs::create_dir_all(into.parent().unwrap()).unwrap();
        let body: Vec<u8> = (0..200_000u32).map(|i| (i % 241) as u8).collect();
        std::fs::write(&into, &body).unwrap();

        let (c, served) = orchestrator(vec![
            reply("202 Accepted", "content-type: application/json\r\n", br#"{"state": "absent"}"#),
            reply("200 OK", "content-type: application/json\r\n", br#"{"stored": true}"#),
        ]);
        assert_eq!(c.share_corpus(NAME, "j", &into), Ok(Some(200_000)));
        let seen = served.join().unwrap();
        assert!(seen[0].0.starts_with(&format!("GET /api/v1/corpora/{NAME}?")));
        assert!(seen[0].0.contains("probe=true") && seen[0].1.is_empty());
        assert_eq!(seen[1].0, format!("PUT /api/v1/corpora/{NAME}?node_id=lab0&job_id=j HTTP/1.1"));
        assert_eq!(seen[1].1, body);

        let (c, served) =
            orchestrator(vec![reply("200 OK", "content-type: application/json\r\n", br#"{"state": "ready"}"#)]);
        assert_eq!(c.share_corpus(NAME, "j", &into), Ok(None));
        assert_eq!(served.join().unwrap().len(), 1);
    }

    #[test]
    fn outer_sync_weights_are_checked_and_what_came_with_them_is_beside_them() {
        // N3. The trainer polls for this path, so what lands there is the whole
        // slice with the digest the orchestrator gave, or nothing.
        let body: Vec<u8> = (0..120_000u32).map(|i| (i % 229) as u8).collect();
        let headers = format!(
            "x-dscp-sha256: {}\r\nx-dscp-outer-step: 7\r\nx-dscp-rate: 2.5\r\n",
            hex::encode(Sha256::digest(&body)),
        );
        let mut cut =
            format!("HTTP/1.1 200 OK\r\ncontent-length: 120000\r\nconnection: close\r\n{headers}\r\n").into_bytes();
        cut.extend_from_slice(&body[..70_000]);
        let (c, served) = orchestrator(vec![
            reply("202 Accepted", "content-type: application/json\r\n", br#"{"ready": false}"#),
            cut,
            reply("206 Partial Content", &headers, &body[70_000..]),
        ]);
        let (_scratch, into) = scratch("sync");
        let into = into.with_file_name("sync-3.safetensors");
        assert_eq!(c.fetch_sync("j", 3, &into), Ok(SyncStatus::Pending));
        assert!(!into.exists());
        assert_eq!(c.fetch_sync("j", 3, &into), Ok(SyncStatus::Done(120_000)));
        assert_eq!(std::fs::read(&into).unwrap(), body);
        assert!(!into.with_extension("part").exists());
        let note: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(into.with_file_name("sync-3.served.json")).unwrap()).unwrap();
        assert_eq!((note["outer_step"].as_u64(), note["rate"].as_f64()), (Some(7), Some(2.5)));
        let seen = served.join().unwrap();
        assert_eq!(seen[1].0, "GET /api/v1/jobs/j/sync/3?node_id=lab0 HTTP/1.1");
        assert!(seen[2].2.to_ascii_lowercase().contains("range: bytes=70000-"), "{}", seen[2].2);
    }

    #[test]
    fn outer_sync_returns_need_upload_when_waiting_for_this_node() {
        let (c, served) = orchestrator(vec![
            reply(
                "202 Accepted",
                "content-type: application/json\r\n",
                br#"{"ready": false, "waiting_for": {"0": ["other"], "1": ["lab0"]}}"#,
            ),
            reply(
                "202 Accepted",
                "content-type: application/json\r\n",
                br#"{"ready": false, "waiting_for": {"0": ["other"]}}"#,
            ),
        ]);
        let (_scratch, into) = scratch("syncwait");
        let into = into.with_file_name("sync-3.safetensors");
        assert_eq!(c.fetch_sync("j", 3, &into), Ok(SyncStatus::NeedUpload));
        assert_eq!(c.fetch_sync("j", 3, &into), Ok(SyncStatus::Pending));
        served.join().unwrap();
    }

    #[test]
    fn outer_sync_weights_that_arrive_wrong_or_unchecked_are_never_placed() {
        let (_scratch, into) = scratch("syncbad");
        let into = into.with_file_name("sync-0.safetensors");
        let (c, served) = orchestrator(vec![reply(
            "200 OK",
            &format!("x-dscp-sha256: {}\r\n", "0".repeat(64)),
            b"not those weights",
        )]);
        assert!(c.fetch_sync("j", 0, &into).unwrap_err().contains("damaged"));
        served.join().unwrap();
        // An orchestrator that sends no digest is one nothing can be checked against.
        let (c, served) = orchestrator(vec![reply("200 OK", "", b"weights of some kind")]);
        assert!(c.fetch_sync("j", 0, &into).unwrap_err().contains("no digest"));
        served.join().unwrap();
        assert!(!into.exists() && !into.with_extension("part").exists());
        // Nor is the note the trainer reads beside them.
        assert!(!into.with_file_name("sync-0.served.json").exists());
    }

    #[test]
    fn a_resume_answered_by_an_outage_is_asked_for_again() {
        // A coordinator taking the pool over between the assignment and the
        // fetch: taken as its answer, the stage started from fresh weights.
        let body: Vec<u8> = (0..20_000u32).map(|i| (i % 211) as u8).collect();
        let digest = format!("x-dscp-sha256: {}\r\n", hex::encode(Sha256::digest(&body)));
        let (_scratch, into) = scratch("resume-outage");
        let into = into.with_file_name("j-resume.safetensors");
        std::fs::create_dir_all(into.parent().unwrap()).unwrap();
        let (c, served) =
            orchestrator(vec![reply("503 Service Unavailable", "", b"busy"), reply("200 OK", &digest, &body)]);
        assert_eq!(c.fetch_adapter("j", &into, "adapter", Some(40)), Ok(20_000));
        assert_eq!(std::fs::read(&into).unwrap(), body);
        assert_eq!(served.join().unwrap().len(), 2);
    }

    #[test]
    fn a_part_kept_from_another_file_is_asked_for_again_from_the_start() {
        // A slice of an earlier step, or a checkpoint since replaced: the range
        // is honoured, the whole does not hash, and it is fetched once more.
        let body: Vec<u8> = (0..50_000u32).map(|i| (i % 227) as u8).collect();
        let digest = format!("x-dscp-sha256: {}\r\n", hex::encode(Sha256::digest(&body)));
        let (_scratch, into) = scratch("resume");
        let into = into.with_file_name("j-resume.safetensors");
        std::fs::create_dir_all(into.parent().unwrap()).unwrap();
        std::fs::write(into.with_extension("part"), b"ten bytes!").unwrap();
        let (c, served) =
            orchestrator(vec![reply("206 Partial Content", &digest, &body[10..]), reply("200 OK", &digest, &body)]);
        assert_eq!(c.fetch_adapter("j", &into, "optimizer", Some(40)), Ok(50_000));
        assert_eq!(std::fs::read(&into).unwrap(), body);
        let seen = served.join().unwrap();
        assert_eq!(seen[0].0, "GET /api/v1/jobs/j/resume?node_id=lab0&kind=optimizer&step=40 HTTP/1.1");
        assert!(seen[0].2.to_ascii_lowercase().contains("range: bytes=10-"));
        assert!(!seen[1].2.to_ascii_lowercase().contains("range:"));

        // No checkpoint is an ordinary answer, and says which kind.
        let (c, served) = orchestrator(vec![reply("404 Not Found", "", b"none")]);
        let err = c.fetch_adapter("j", &into, "optimizer", None).unwrap_err();
        assert!(err.starts_with("optimizer fetch rejected with 404"), "{err}");
        served.join().unwrap();
    }

    #[test]
    fn a_verifier_recomputes_only_against_the_weights_the_claim_was_made_with() {
        let body = b"lora weights at step 40".to_vec();
        let headers =
            |step: i64| format!("x-dscp-sha256: {}\r\nx-dscp-step: {step}\r\n", hex::encode(Sha256::digest(&body)));
        let (_scratch, into) = scratch("verify");
        let into = into.with_file_name("j-verify-40.safetensors");
        std::fs::create_dir_all(into.parent().unwrap()).unwrap();
        let (c, served) = orchestrator(vec![reply("200 OK", &headers(40), &body)]);
        assert_eq!(c.fetch_adapter_at("j", &into, 40), Ok(body.len() as u64));
        let seen = served.join().unwrap();
        assert_eq!(seen[0].0, "GET /api/v1/jobs/j/resume?node_id=lab0&kind=adapter&step=40 HTTP/1.1");
        std::fs::remove_file(&into).unwrap();

        // Rotated away since the challenge: an older point is no evidence.
        let (c, served) = orchestrator(vec![reply("200 OK", &headers(20), &body)]);
        let err = c.fetch_adapter_at("j", &into, 40).unwrap_err();
        assert!(err.contains("no longer holds the weights at step 40") && err.contains("step 20"), "{err}");
        served.join().unwrap();
        assert!(!into.exists());
    }

    #[test]
    fn a_sync_upload_the_orchestrator_refuses_is_said_to_be_refused() {
        // Every failure looked alike, so a refused upload was hashed and sent
        // again every 500 ms for the step's eight minutes, over the uplink the
        // other groups needed (W14). The orchestrator refuses before reading a
        // byte of the body (D14), and this end sees that as a cut; the probe
        // that follows a cut carries no body and gets the answer. One that is
        // busy is still worth asking again.
        let (_scratch, path) = scratch("upload-refused");
        let path = path.with_file_name("sync-refused.safetensors");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, vec![7u8; 4_000_000]).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let c = Client::new(&format!("http://{}", listener.local_addr().unwrap()), "lab0", 1, 47600).unwrap();
        let refusal = br#"{"detail":"lab0 is not a stage of job j"}"#;
        let answered = thread::spawn(move || {
            // The refusal before the body, then to the probe; then a busy one
            // that read the body as a server ordinarily does.
            let script: [(Vec<u8>, bool); 3] = [
                (reply("409 Conflict", "content-type: application/json\r\n", refusal), false),
                (reply("409 Conflict", "content-type: application/json\r\n", refusal), false),
                (reply("503 Service Unavailable", "", b"handing over"), true),
            ];
            for (said, whole) in script {
                let (mut sock, _) = listener.accept().unwrap();
                let mut buf = [0u8; 65536];
                let mut got = Vec::new();
                while !got.windows(4).any(|w| w == b"\r\n\r\n") {
                    let n = sock.read(&mut buf).unwrap();
                    got.extend_from_slice(&buf[..n]);
                }
                let at = got.windows(4).position(|w| w == b"\r\n\r\n").unwrap() + 4;
                let mut body = got.len() - at;
                while whole && body < 4_000_000 {
                    body += sock.read(&mut buf).unwrap();
                }
                sock.write_all(&said).unwrap();
            }
        });
        let refused = c.upload_sync("j", 3, &path).unwrap_err();
        assert!(matches!(&refused, Failed::Refused(e) if e.contains("not a stage")), "{refused:?}");
        let busy = c.upload_sync("j", 3, &path).unwrap_err();
        assert!(matches!(&busy, Failed::Cut(e) if e.contains("503")), "{busy:?}");
        answered.join().unwrap();
    }

    #[test]
    fn a_sync_upload_a_new_coordinator_does_not_know_the_token_of_is_tried_again() {
        // A coordinator that took the pool back, or restarted, knows no token
        // it did not issue, and says "register again", which the agent does on
        // its next heartbeat. Taken as a refusal, the stage never sent that
        // outer step again and the job waited on it for good (netns_chaos
        // scenario 5, 2026-11-08).
        let (_scratch, path) = scratch("upload-unknown-token");
        let path = path.with_file_name("sync-unknown-token.safetensors");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, vec![7u8; 4_000_000]).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let c = Client::new(&format!("http://{}", listener.local_addr().unwrap()), "lab0", 1, 47600).unwrap();
        let denied = br#"{"detail":"worker token is not valid; register again"}"#;
        let answered = thread::spawn(move || {
            // Before the body, and to the probe that follows the cut.
            for _ in 0..2 {
                let (mut sock, _) = listener.accept().unwrap();
                let mut buf = [0u8; 65536];
                let mut got = Vec::new();
                while !got.windows(4).any(|w| w == b"\r\n\r\n") {
                    let n = sock.read(&mut buf).unwrap();
                    got.extend_from_slice(&buf[..n]);
                }
                let said = reply("401 Unauthorized", "content-type: application/json\r\n", denied);
                sock.write_all(&said).unwrap();
            }
        });
        let again = c.upload_sync("j", 3, &path).unwrap_err();
        assert!(matches!(&again, Failed::Cut(e) if e.contains("register again")), "{again:?}");
        answered.join().unwrap();
    }

    #[test]
    fn an_upload_declares_its_digest_and_one_that_is_cut_sends_only_the_rest() {
        let (_scratch, path) = scratch("upload");
        let path = path.with_file_name("sync-out.safetensors");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let body: Vec<u8> = (0..8_000_000u32).map(|i| (i % 247) as u8).collect();
        std::fs::write(&path, &body).unwrap();
        let digest = format!("x-dscp-sha256: {}", hex::encode(Sha256::digest(&body)));

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let c = Client::new(&format!("http://{}", listener.local_addr().unwrap()), "lab0", 1, 47600).unwrap();
        let served = thread::spawn(move || {
            // The first connection goes away a megabyte into the body.
            let (mut sock, _) = listener.accept().unwrap();
            let mut buf = [0u8; 65536];
            let mut got = 0;
            while got < 1_000_000 {
                got += sock.read(&mut buf).unwrap();
            }
            drop(sock);
            serve(
                &listener,
                vec![
                    reply("200 OK", "content-type: application/json\r\n", br#"{"held": 1000000}"#),
                    reply("200 OK", "content-type: application/json\r\n", br#"{"closed": true}"#),
                ],
            )
        });
        assert_eq!(c.upload_sync("j", 3, &path), Ok(true));
        let seen = served.join().unwrap();
        // Asked how much was kept, with no body, naming the file by its digest.
        assert_eq!(seen[0].0, "POST /api/v1/jobs/j/sync/3?node_id=lab0 HTTP/1.1");
        assert!(seen[0].2.contains("content-range: bytes */8000000") && seen[0].1.is_empty());
        assert!(seen[0].2.contains(&digest), "{}", seen[0].2);
        // Then sent from there, and only from there.
        assert!(seen[1].2.contains("content-range: bytes 1000000-7999999/8000000"), "{}", seen[1].2);
        assert!(seen[1].2.contains(&digest));
        assert!(seen[1].1 == body[1_000_000..]);
    }

    #[test]
    fn an_upload_the_orchestrator_refuses_is_not_sent_again() {
        let (_scratch, path) = scratch("refused");
        let path = path.with_file_name("adapter.safetensors");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, b"lora weights").unwrap();
        let (c, served) =
            orchestrator(vec![reply("422 Unprocessable Entity", "", b"the body's SHA-256 is not the one declared")]);
        let shard = Shard { rank: 8, alpha: 16, targets: "q_proj".into(), step: 20, kind: "adapter" };
        let err = c.upload_adapter("j", &path, &shard).unwrap_err().to_string();
        assert!(err.starts_with("adapter upload rejected with 422"), "{err}");
        let seen = served.join().unwrap();
        assert_eq!(seen.len(), 1);
        assert!(seen[0].0.starts_with("POST /api/v1/jobs/j/adapter?node_id=lab0&rank=8&"), "{}", seen[0].0);
        assert!(seen[0].0.contains("step=20&kind=adapter") && seen[0].1 == b"lora weights");
        assert!(seen[0].2.contains("x-dscp-sha256: "));
    }

    #[test]
    fn a_finished_adapter_an_outage_interrupted_is_sent_again() {
        // A coordinator restarting or taking the pool over answers the upload
        // with an outage, and the heartbeat registers again within seconds.
        // Given up at the first answer, the weights never left the machine.
        let (_scratch, path) = scratch("adapter-outage");
        let path = path.with_file_name("adapter.safetensors");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, b"lora weights").unwrap();
        let busy = || reply("503 Service Unavailable", "", b"busy");
        let (c, served) = orchestrator(vec![busy(), busy(), reply("200 OK", "", b"{}")]);
        let shard = Shard { rank: 8, alpha: 16, targets: "q_proj".into(), step: 99, kind: "adapter" };
        let deadline = Instant::now() + Duration::from_secs(30);
        c.upload_adapter_until("j", &path, &shard, deadline, &|| true).unwrap();
        let seen = served.join().unwrap();
        assert!(seen.last().unwrap().0.starts_with("POST /api/v1/jobs/j/adapter?"), "{}", seen.last().unwrap().0);
        assert_eq!(seen.last().unwrap().1, b"lora weights");
    }

    #[test]
    fn a_claim_is_given_up_by_the_machine_that_holds_it() {
        let (c, served) = orchestrator(vec![
            reply("200 OK", "content-type: application/json\r\n", br#"{"released": true}"#),
            reply("200 OK", "content-type: application/json\r\n", br#"{"released": false}"#),
            reply("404 Not Found", "", b"{}"),
        ]);
        assert_eq!(c.release_corpus(NAME), Ok(true));
        assert_eq!(c.release_corpus(NAME), Ok(false));
        // An orchestrator from before this route: a warning for the caller, not a claim.
        assert!(c.release_corpus(NAME).is_err());
        let seen = served.join().unwrap();
        assert_eq!(seen[0].0, format!("DELETE /api/v1/corpora/{NAME}?node_id=lab0 HTTP/1.1"));
    }

    #[test]
    fn the_size_refused_here_is_the_size_the_orchestrator_refuses() {
        let src = std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../daemon/api/orchestrator.py"),
        )
        .expect("daemon/api/orchestrator.py");
        let theirs: u64 = src
            .lines()
            .find_map(|l| l.strip_prefix("MAX_DATASET_BYTES = "))
            .expect("orchestrator.py no longer states MAX_DATASET_BYTES")
            .split('*')
            .map(|f| f.trim().parse::<u64>().expect("a product of integers"))
            .product();
        assert_eq!(MAX_SHARED_CORPUS, theirs);
    }

    #[test]
    fn a_card_is_its_index_whether_it_was_named_by_index_or_by_uuid() {
        assert_eq!(index_of(None, |_| panic!("asked with no card")), 0);
        assert_eq!(index_of(Some("3"), |_| panic!("asked for an index")), 3);
        assert_eq!(
            index_of(Some("GPU-1a2b"), |c| {
                assert_eq!(c, "GPU-1a2b");
                Some("2\n".into())
            }),
            2
        );
        // A card nvidia-smi does not know is the first, and `card_missing`
        // is what tells the person at start.
        assert_eq!(index_of(Some("GPU-nope"), |_| None), 0);
        assert_eq!(index_of(Some("GPU-nope"), |_| Some("not a number".into())), 0);
    }

    #[test]
    fn a_machine_with_no_usable_nvidia_card_is_told_why() {
        let drm = std::env::temp_dir().join(format!("dscp-drm-{}", std::process::id()));
        let card = |name: &str, vendor: &str| {
            std::fs::create_dir_all(drm.join(name).join("device")).unwrap();
            std::fs::write(drm.join(name).join("device").join("vendor"), format!("{vendor}\n")).unwrap();
        };
        let reason = || no_card_reason(&Vendors::Pci(drm_vendors(&drm)));
        let _ = std::fs::remove_dir_all(&drm);
        std::fs::create_dir_all(&drm).unwrap();
        // Connectors are entries too, with no device under them.
        std::fs::create_dir_all(drm.join("card0-eDP-1")).unwrap();
        if !cfg!(windows) {
            assert!(reason().is_none(), "a headless Linux machine has nothing to be told");
        }
        card("card0", "0x8086");
        let p = reason().unwrap();
        assert_eq!(p.code, "gpu-unsupported");
        assert!(p.sentence.contains("Intel") && p.sentence.contains("hold a pool"), "{}", p.sentence);
        assert!(!p.sentence.contains("yet"), "D40: not a later version's job");
        card("card1", "0x1002");
        assert!(reason().unwrap().sentence.contains("AMD") || reason().unwrap().sentence.contains("Intel"));
        // An NVIDIA card beside them that nvidia-smi cannot read has no driver.
        card("card2", "0x10de");
        assert_eq!(reason().unwrap().code, "driver-missing");
        std::fs::remove_dir_all(&drm).unwrap();
        // A server's management chip (ASPEED) is no card that trains.
        assert_eq!(no_card_reason(&Vendors::Pci(vec!["0x1a03".into()])).unwrap().code, "no-nvidia-here");
        // Every Mac, Intel ones too: not "Apple", which an Intel Mac's GPU is not.
        let mac = no_card_reason(&Vendors::Mac).unwrap();
        assert_eq!((mac.code.as_str(), mac.kind.as_str()), ("no-nvidia-here", "cannot-run"));
        assert!(mac.sentence.contains("chat with the pool's models"), "{}", mac.sentence);
        assert!(no_card_reason(&Vendors::Jetson).unwrap().sentence.contains("Jetson"));
    }

    #[test]
    fn windows_names_its_cards_by_their_pnp_ids() {
        let said = "PCI\\VEN_10DE&DEV_2520&SUBSYS_0A8D1028&REV_A1\\4&1A2B3C4D&0&0008\r\n\
                    PCI\\VEN_8086&DEV_9A49&SUBSYS_0A8D1028&REV_01\\3&11583659&0&10\r\n\
                    ROOT\\BasicDisplay\\0000\r\n";
        assert_eq!(vendors_from_pnp(said), ["0x10de", "0x8086"]);
        assert_eq!(no_card_reason(&Vendors::Pci(vendors_from_pnp(said))).unwrap().code, "driver-missing");
        // Windows on Arm with a Snapdragon, and a VM with only Microsoft's adapter.
        let arm = vendors_from_pnp("ACPI\\VEN_QCOM&DEV_0C36\r\nPCI\\VEN_5143&DEV_0C36\r\n");
        assert!(no_card_reason(&Vendors::Pci(arm)).unwrap().sentence.contains("Qualcomm"));
        if cfg!(windows) {
            assert_eq!(no_card_reason(&Vendors::Pci(vec![])).unwrap().code, "no-nvidia-here");
        }
    }

    #[test]
    fn nvidia_smi_is_found_where_the_driver_put_it_when_path_does_not_say() {
        let root = std::env::temp_dir().join(format!("dscp-smi-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let name = if cfg!(windows) { "nvidia-smi.exe" } else { "nvidia-smi" };
        let (on_path, wsl) = (root.join("bin"), root.join("wsl"));
        std::fs::create_dir_all(&on_path).unwrap();
        std::fs::create_dir_all(&wsl).unwrap();
        std::fs::write(wsl.join(name), b"").unwrap();
        let path = std::env::join_paths([&on_path]).unwrap();
        // Not on PATH: where the driver keeps it.
        assert_eq!(find_smi(Some(path.clone()), &[wsl.join(name)]), wsl.join(name));
        // On PATH first.
        std::fs::write(on_path.join(name), b"").unwrap();
        assert_eq!(find_smi(Some(path), &[wsl.join(name)]), on_path.join(name));
        // Nowhere: by name, for the error to say what was looked for.
        assert_eq!(find_smi(None, &[]), std::path::PathBuf::from(name));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_driver_is_a_version_and_one_too_old_offers_no_memory() {
        // Read as a float, 525.105 was less than 525.60 (S5).
        assert_eq!(parse_driver("525.105.17"), Some((525, 105)));
        assert!(parse_driver("525.105.17").unwrap() >= MIN_DRIVER);
        assert!(parse_driver("525.60.13").unwrap() >= MIN_DRIVER);
        assert!(parse_driver("470.256.02").unwrap() < MIN_DRIVER);
        assert_eq!(parse_driver("610"), Some((610, 0)));
        assert_eq!(parse_driver("[N/A]"), None);
        assert_eq!(driver_words((525, 60)), "525.60");

        let card = |driver| HostFacts {
            gpu_name: "NVIDIA GeForce GTX 1060".into(),
            vram_free_gb: 6.0,
            vram_total_gb: 6.0,
            driver,
            ..HostFacts::default()
        };
        let mut old = card(Some((470, 256)));
        offer_only_what_trains(&mut old);
        assert_eq!((old.vram_free_gb, old.vram_total_gb), (0.0, 6.0), "the card stays named, offering nothing");
        let mut new = card(Some((535, 183)));
        offer_only_what_trains(&mut new);
        assert_eq!(new.vram_free_gb, 6.0);
    }

    #[test]
    fn a_job_s_optimiser_and_adapter_reach_the_stage() {
        let a: Assignment = serde_json::from_value(serde_json::json!({
            "assigned": true, "job_id": "j", "model_name": "SmolLM2-135M",
            "stage_index": 0, "total_stages": 1, "layer_start": 0, "layer_end": 12,
            "lr": 3e-4, "weight_decay": 0.1, "lora_rank": 32, "lora_alpha": 64, "lora_dropout": 0.05,
        }))
        .unwrap();
        assert_eq!((a.lr, a.weight_decay, a.lora_dropout), (3e-4, 0.1, 0.05));
        assert_eq!((a.lora_rank, a.lora_alpha), (32, 64));
    }

    #[test]
    fn an_assignment_poll_deserializes_stage_eval_and_ignores_unknown() {
        let stage_body = serde_json::json!({
            "assigned": true,
            "kind": "stage",
            "job_id": "job-stage",
            "model_name": "SmolLM2-135M",
            "stage_index": 0,
            "total_stages": 1,
            "layer_start": 0,
            "layer_end": 12,
        });
        let eval_body = serde_json::json!({
            "assigned": true,
            "kind": "eval",
            "job_id": "job-eval",
            "model_name": "SmolLM2-135M",
            "loss_chunk": 0,
            "adapter_url": "/api/v1/jobs/job-eval/eval/adapter",
            "dtype": "bfloat16",
            "lora_rank": 16,
            "lora_alpha": 32,
            "lora_mode": "attention",
            "batch": 4,
            "seq": 512,
            "eval_batches": 8,
        });
        let unknown_body = serde_json::json!({
            "assigned": true,
            "kind": "future_kind",
        });
        let idle_body = serde_json::json!({
            "assigned": false,
        });

        let (c, _served) = orchestrator(vec![
            reply("200 OK", "", &serde_json::to_vec(&stage_body).unwrap()),
            reply("200 OK", "", &serde_json::to_vec(&eval_body).unwrap()),
            reply("200 OK", "", &serde_json::to_vec(&unknown_body).unwrap()),
            reply("200 OK", "", &serde_json::to_vec(&idle_body).unwrap()),
        ]);

        let res1 = c.assignment().unwrap();
        match res1 {
            Some(WorkAssignment::Stage(a)) => {
                assert_eq!(a.job_id, "job-stage");
                // An older orchestrator names none of these: the trainer's own
                // defaults, which every job ran at (T9).
                assert_eq!((a.lr, a.weight_decay, a.lora_dropout), (1e-3, 0.0, 0.0));
                assert_eq!((a.lora_rank, a.lora_alpha), (8, 16));
            }
            other => panic!("expected WorkAssignment::Stage, got {:?}", other),
        }

        let res2 = c.assignment().unwrap();
        match res2 {
            Some(WorkAssignment::Eval(e)) => {
                assert_eq!(e.job_id, "job-eval");
                assert_eq!(e.adapter_url, "/api/v1/jobs/job-eval/eval/adapter");
                assert_eq!(e.dtype, "bfloat16");
                assert_eq!(e.lora_rank, 16);
                assert_eq!(e.lora_alpha, 32);
                assert_eq!(e.lora_mode, "attention");
                assert_eq!(e.batch, 4);
                assert_eq!(e.seq_len, 512);
                assert_eq!(e.eval_batches, 8);
            }
            other => panic!("expected WorkAssignment::Eval, got {:?}", other),
        }

        let res3 = c.assignment().unwrap();
        assert!(res3.is_none());

        let res4 = c.assignment().unwrap();
        assert!(res4.is_none());
    }

    #[test]
    fn posting_eval_results_sends_json_to_orchestrator() {
        let (c, served) = orchestrator(vec![reply("200 OK", "", b"{\"ok\": true}")]);
        let payload = serde_json::json!({
            "node_id": "lab0",
            "eval_loss": 1.25,
            "perplexity": 3.49,
            "diverged": false,
        });
        c.post_job_eval("job-eval-test", &payload).unwrap();
        let seen = served.join().unwrap();
        assert!(seen[0].0.starts_with("POST /api/v1/jobs/job-eval-test/eval HTTP/1.1"));
        let posted: serde_json::Value = serde_json::from_slice(&seen[0].1).unwrap();
        assert_eq!(posted["node_id"], "lab0");
        assert_eq!(posted["eval_loss"], 1.25);
    }

    #[test]
    fn posting_eval_failure_sends_json_to_orchestrator() {
        let (c, served) = orchestrator(vec![reply("200 OK", "", b"{\"ok\": true}")]);
        c.post_job_eval_failed("job-eval-test", "model loading failed").unwrap();
        let seen = served.join().unwrap();
        assert!(seen[0].0.starts_with("POST /api/v1/jobs/job-eval-test/eval/failed HTTP/1.1"));
        let posted: serde_json::Value = serde_json::from_slice(&seen[0].1).unwrap();
        assert_eq!(posted["node_id"], "lab0");
        assert_eq!(posted["reason"], "model loading failed");
    }
}

#[cfg(test)]
mod address_tests {
    use super::{local_address_towards, pool_ip};
    use std::net::IpAddr;

    #[test]
    fn a_pool_at_an_ipv6_address_is_found_and_routed_to() {
        // An IPv6 host is bracketed in a URL, and splitting at the first colon
        // left "[", which names nothing: the reach check and the address this
        // machine advertises were both empty for such a pool (S24).
        let ip: IpAddr = "::1".parse().unwrap();
        assert_eq!(pool_ip("http://[::1]:8000"), Some(ip));
        assert_eq!(pool_ip("https://[::1]/api/v1"), Some(ip));
        assert_eq!(pool_ip("http://127.0.0.1:8000/"), Some("127.0.0.1".parse().unwrap()));
        assert_eq!(local_address_towards("http://[::1]:8000"), "::1");
        assert_eq!(local_address_towards("http://127.0.0.1:8000"), "127.0.0.1");
    }
}
