//! What the orchestrator tells this machine: the stage it is to run, with
//! everything the trainer needs to launch, and the replies to its progress
//! reports (split out of `client.rs`, W25).

use serde::Deserialize;

use crate::netif;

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

pub(crate) fn one_group() -> u32 {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_orchestrator_that_predates_rates_means_one_update_a_step() {
        let a: Assignment = serde_json::from_str(r#"{"assigned": true}"#).unwrap();
        assert_eq!(a.rate, 1.0);
        let a: Assignment = serde_json::from_str(r#"{"assigned": true, "rate": 2.8}"#).unwrap();
        assert_eq!(a.rate, 2.8);
    }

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
}
