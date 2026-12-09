//! Launching a trainer: the command a stage, a served model or an evaluation
//! runs as, and starting it (split out of `main.rs`, W25).

use crate::*;

/// Run post-training evaluation on a finished model.
///
/// Fetches the assembled adapter from the coordinator via the device-authenticated
/// route, launches `trainer.py --eval`, and posts the resulting metrics.
pub(crate) fn launch_eval(
    e: &assignment::EvalAssignment,
    base: &str,
    node_id: &str,
    tier: u8,
    guards: Option<&Arc<guard::Guard>>,
) -> Result<(), String> {
    let py = python_path();
    if !py.exists() {
        return Err(format!("no runtime at {}; run `dscp provision` first", py.display()));
    }
    let script =
        std::env::var("DSCP_TRAINER").map(PathBuf::from).unwrap_or_else(|_| repo_root().join("worker/trainer.py"));
    if !script.exists() {
        return Err(format!(
            "no trainer at {}. This binary carries one; DSCP_REPO or DSCP_TRAINER is pointing elsewhere",
            script.display()
        ));
    }
    let model_dir = local_model_dir(&e.model_name);
    if needs_fetch(&model_dir) {
        eprintln!("  no weights at {}; fetching", model_dir.display());
        fetch_model(&e.model_name, &model_dir, base)?;
    }

    let adapters_dir = home().join("adapters");
    let _ = std::fs::create_dir_all(&adapters_dir);
    let adapter_path = adapters_dir.join(format!("{}-eval.safetensors", e.job_id));
    let c = client::Client::new(base, node_id, tier, data_port())?;

    println!("  fetching adapter for evaluation: {}", e.job_id);
    let n = c.fetch_eval_adapter(&e.job_id, &adapter_path)?;
    println!("  fetched eval adapter ({n} bytes)");

    let eval_out_path = home().join("adapters").join(format!("{}-eval.json", e.job_id));
    let _ = std::fs::remove_file(&eval_out_path);

    let mut cmd = Command::new(&py);
    dies_with_us(&mut cmd);
    if std::env::var_os("PYTORCH_CUDA_ALLOC_CONF").is_none() {
        cmd.env("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True");
    }
    cmd.arg(&script)
        .arg("--eval")
        .arg("--job-id")
        .arg(&e.job_id)
        .arg("--model-dir")
        .arg(&model_dir)
        .arg("--adapter-in")
        .arg(&adapter_path)
        .arg("--eval-out")
        .arg(&eval_out_path)
        .arg("--dtype")
        .arg(&e.dtype)
        .arg("--lora-rank")
        .arg(e.lora_rank.to_string())
        .arg("--lora-alpha")
        .arg(e.lora_alpha.to_string())
        .arg("--lora-mode")
        .arg(&e.lora_mode)
        .arg("--batch")
        .arg(e.batch.to_string())
        .arg("--seq")
        .arg(e.seq_len.to_string())
        .arg("--eval-batches")
        .arg(e.eval_batches.to_string());

    let questions_path = repo_root().join("daemon/evals/benchmarks/micro_eval.json");
    if !questions_path.exists() {
        let _ = std::fs::remove_file(&adapter_path);
        let _ = std::fs::remove_file(&eval_out_path);
        return Err(format!(
            "missing micro_eval.json at {}. This file ships with the build; an absent file means a broken build",
            questions_path.display()
        ));
    }
    cmd.arg("--questions").arg(&questions_path);
    if let Some(spec) = &e.dataset {
        let datasets = home().join("datasets");
        cmd.arg("--dataset").arg(spec.to_string()).arg("--dataset-dir").arg(&datasets);
    }
    if e.loss_chunk > 0 {
        cmd.arg("--loss-chunk").arg(e.loss_chunk.to_string());
    }

    let _ = std::fs::remove_file(stop_file(&e.job_id));
    cmd.env("DSCP_STOP_FILE", stop_file(&e.job_id));
    cmd.stdout(Stdio::piped());

    println!("  launching eval on {}", py.display());
    let mut child = cmd.spawn().map_err(|err| format!("could not start eval trainer: {err}"))?;
    let stdout = child.stdout.take().ok_or("the eval trainer has no stdout")?;

    let gone = Arc::new(AtomicBool::new(false));
    if let Some(g) = guards {
        if g.hold(child.id(), &e.job_id, Arc::clone(&gone)) {
            stop_yielded(child.id(), &e.job_id, &gone);
        }
    }
    stop_when(child.id(), &e.job_id, &gone, None, shutting_down);

    let reader = BufReader::new(stdout);
    for line in reader.lines().map_while(Result::ok) {
        if let Some(rest) = line.strip_prefix("NOTE: ") {
            eprintln!("  {}", rest);
        } else if !line.starts_with('{') {
            println!("  {}", line);
        }
    }

    let status = child.wait().map_err(|err| format!("waiting for eval child failed: {err}"))?;
    gone.store(true, Ordering::Relaxed);
    if let Some(g) = guards {
        g.release();
    }

    if guards.is_some_and(|g| g.yielded()) {
        let _ = std::fs::remove_file(&adapter_path);
        let _ = std::fs::remove_file(&eval_out_path);
        return Err("evaluator yielded".into());
    }

    if !status.success() {
        let _ = std::fs::remove_file(&adapter_path);
        let _ = std::fs::remove_file(&eval_out_path);
        return Err(format!("eval process exited with status {status}"));
    }

    if !eval_out_path.exists() {
        let _ = std::fs::remove_file(&adapter_path);
        return Err(format!("eval trainer did not produce output at {}", eval_out_path.display()));
    }
    let content = std::fs::read_to_string(&eval_out_path)
        .map_err(|err| format!("failed to read eval result from {}: {err}", eval_out_path.display()))?;
    let mut payload = serde_json::from_str::<serde_json::Value>(&content)
        .map_err(|err| format!("failed to parse eval result JSON: {err}"))?;

    if let Some(obj) = payload.as_object_mut() {
        obj.insert("node_id".to_string(), serde_json::Value::String(node_id.to_string()));
    }

    let _ = std::fs::remove_file(&adapter_path);
    let _ = std::fs::remove_file(&eval_out_path);

    println!("  posting eval result for {}", e.job_id);
    c.post_job_eval(&e.job_id, &payload)?;
    println!("  evaluation recorded for {}", e.job_id);

    Ok(())
}

/// Give the trainer its boundaries' tokens, in its environment rather than on
/// its command line (W2): any user on a shared lab machine reads every
/// process's `/proc/<pid>/cmdline`. A process's environment is readable by its
/// own user only. Each token is one boundary's, made by the coordinator for
/// the two machines at its ends (D79).
pub(crate) fn hand_link_keys(cmd: &mut Command, up: &str, down: &str) {
    for (name, key) in [("DSCP_LINK_UP", up), ("DSCP_LINK_DOWN", down)] {
        if !key.is_empty() {
            cmd.env(name, key);
        }
    }
}

/// Launch the embedded runtime against an assignment.
///
/// The arguments mirror the plan exactly. The layer range in particular has to
/// match: a stage that disagrees about which layers it owns computes the wrong
/// ones and produces wrong gradients without failing.
/// Everything a stage's trainer is started with: its command, and where a
/// served one is left its requests. Fetches the model and the checkpoint it
/// resumes from on the way, which is most of what can go wrong before it runs.
pub(crate) fn trainer_command(
    a: &assignment::Assignment,
    base: &str,
    node_id: &str,
    tier: u8,
) -> Result<(Command, Option<PathBuf>), String> {
    let py = python_path();
    if !py.exists() {
        return Err(format!("no runtime at {}; run `dscp provision` first", py.display()));
    }
    // Where the trainer lives differs by machine: a peer gets a synced subset
    // under DSCP_HOME, a development box runs it from the repo. Both are
    // legitimate, so it is configurable rather than assumed.
    let script =
        std::env::var("DSCP_TRAINER").map(PathBuf::from).unwrap_or_else(|_| repo_root().join("worker/trainer.py"));
    if !script.exists() {
        return Err(format!(
            "no trainer at {}. This binary carries one; DSCP_REPO or DSCP_TRAINER is pointing elsewhere",
            script.display()
        ));
    }
    let model_dir = local_model_dir(&a.model_name);
    if needs_fetch(&model_dir) {
        // Fetch rather than refuse. D17 admits a new group by transferring the
        // whole model to each of its nodes, and until now that was a person
        // doing it by hand on every machine - the reason a job could be planned
        // onto a laptop that had no way to run it.
        eprintln!("  no weights at {}; fetching", model_dir.display());
        fetch_model(&a.model_name, &model_dir, base)?;
    }

    let mut cmd = Command::new(&py);
    dies_with_us(&mut cmd);
    // Set here rather than only inside the trainer, because the caching
    // allocator reads this when CUDA initialises and an import can get there
    // first. Fragmentation, not exhaustion, is what OOMs a card shared with
    // somebody else's work: the failure is no free *contiguous* block.
    // `env_remove` is deliberately not called - an operator who exported their
    // own tuning keeps it, because `env` only sets what we name here and the
    // child otherwise inherits.
    if std::env::var_os("PYTORCH_CUDA_ALLOC_CONF").is_none() {
        cmd.env("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True");
    }
    cmd.arg(&script)
        .arg("--job-id")
        .arg(&a.job_id)
        .arg("--stage-idx")
        .arg(a.stage_index.to_string())
        .arg("--total-stages")
        .arg(a.total_stages.to_string())
        .arg("--model-dir")
        .arg(&model_dir)
        .arg("--layer-start")
        .arg(a.layer_start.to_string())
        .arg("--layer-end")
        .arg(a.layer_end.to_string())
        .arg("--steps")
        .arg(a.steps.to_string())
        .arg("--microbatches")
        .arg(a.microbatches.to_string())
        .arg("--batch")
        .arg(a.batch.to_string())
        .arg("--seq")
        .arg(a.seq_len.to_string());
    if a.gradient_checkpointing {
        cmd.arg("--gradient-checkpointing");
    }
    cmd.arg("--recompute").arg(&a.recompute);
    // D21. Passed always rather than only for `pretrain`, because `lora` and
    // `pretrained` are the trainer's own defaults and naming them makes the
    // command line say what the run is - which is what an operator reading a
    // stuck process sees.
    cmd.arg("--mode").arg(&a.mode).arg("--init").arg(&a.init).arg("--optimizer").arg(&a.optimizer);
    // Sprint E. Named on the command line rather than left to the trainer's own
    // default for the reason `--mode` is: what an operator reads off a stuck
    // process should say what the run actually is.
    if !a.lr_schedule.is_empty() {
        cmd.arg("--lr-schedule").arg(&a.lr_schedule);
    }
    if a.decay_steps > 0 {
        cmd.arg("--decay-steps").arg(a.decay_steps.to_string());
    }
    if a.warmup_steps > 0 {
        cmd.arg("--warmup-steps").arg(a.warmup_steps.to_string());
    }
    // T9. Always named, for the reason `--mode` is; an adapter's three are
    // read by a LoRA run alone.
    cmd.arg("--lr").arg(a.lr.to_string()).arg("--weight-decay").arg(a.weight_decay.to_string());
    cmd.arg("--lora-rank").arg(a.lora_rank.to_string()).arg("--lora-alpha").arg(a.lora_alpha.to_string());
    cmd.arg("--lora-dropout").arg(a.lora_dropout.to_string());
    // Which end of the model this stage owns. Only the owner trains and writes
    // the embedding or the head; without these the trainer defaults both to
    // false, and a from-scratch run then trains its blocks against an embedding
    // table nobody updates and writes a shard set with no embedding in it.
    if a.holds_embedding {
        cmd.arg("--holds-embedding");
    }
    if a.holds_head {
        cmd.arg("--holds-head");
    }
    hand_link_keys(&mut cmd, &a.link_up, &a.link_down);
    if a.loss_chunk > 0 {
        cmd.arg("--loss-chunk").arg(a.loss_chunk.to_string());
    }
    // Only when it is not the trainer's own default, so the command line of
    // an ordinary run reads as it always has.
    if a.boundary_codec != "none" {
        cmd.arg("--boundary-codec").arg(&a.boundary_codec);
    }
    if a.inner_moments != "keep" {
        cmd.arg("--inner-moments").arg(&a.inner_moments);
    }
    if a.sync_codec != "none" {
        cmd.arg("--sync-codec").arg(&a.sync_codec);
    }
    if a.rate > 1.0 {
        cmd.arg("--rate").arg(a.rate.to_string());
    }
    if let Some(spec) = &a.dataset {
        // Only the first stage reads data - since D12's amendment the labels
        // travel forward with the activation - so only it fetches a corpus. The
        // others are handed the spec anyway, because a re-plan can make any
        // stage the first one and re-fetching then would stall a running job.
        //
        // The uploaded dataset itself is not fetched here any more: it is what
        // a corpus is built from, and a stage that is sent the corpus, or only
        // the windows it is leased, never reads it. `carry_corpus` fetches it
        // when this machine turns out to be the builder.
        let datasets = home().join("datasets");
        cmd.arg("--dataset")
            .arg(spec.to_string())
            .arg("--dataset-dir")
            .arg(&datasets)
            // The trainer asks for the built corpus before building it, and
            // `carry_corpus` below answers: one machine in a pool builds.
            .arg("--corpus-share")
            .arg("--eval-every")
            .arg(a.eval_every.to_string())
            .arg("--eval-batches")
            .arg(a.eval_batches.to_string());
        // D25. Passed only when the orchestrator actually leased a span. Not
        // sending it is what keeps a worker one release ahead of an
        // orchestrator that has never heard of leases behaving as it always
        // did: the trainer then derives the span from `--groups`.
        if a.span_end > a.span_start && a.span_start >= 0 {
            println!("  leased corpus positions [{}, {}) of epoch {}", a.span_start, a.span_end, a.span_epoch,);
            cmd.arg("--span-start")
                .arg(a.span_start.to_string())
                .arg("--span-end")
                .arg(a.span_end.to_string())
                .arg("--span-epoch")
                .arg(a.span_epoch.to_string());
        }
    }
    // Which group this stage is in, and how many there are - always, not only
    // with a dataset. They sat inside the dataset block, so a job with no
    // dataset passed `--sync-every` to a trainer that believed it was alone
    // (`--groups` defaults to 1) and never once synced: two groups trained
    // side by side and nothing said so. Found by `netns_pair.py --scenario sync`.
    cmd.arg("--group-id").arg(a.group_id.to_string()).arg("--groups").arg(a.groups.to_string());
    // DiLoCo (#31). Outside the dataset block on purpose: a job with no
    // dataset still has groups. And not only when there is more than one: a
    // lone group syncs when the job asks, because an outer close is the only
    // moment another group can be admitted (D17). Gated on `groups > 1`, a job
    // on one Tier 1 anchor never took on a laptop (2026-09-30).
    if a.sync_every > 0 {
        cmd.arg("--sync-every").arg(a.sync_every.to_string());
    }
    if let Some(spec) = a.generate.as_ref().filter(|g| g.is_object()) {
        // In a file, not on the command line: a job may send 256 prompts of
        // 16,000 characters, and one argument over 128 KiB (32 KiB on Windows)
        // fails the spawn on every worker (W5).
        let path = generate_file(&a.job_id);
        std::fs::write(&path, spec.to_string()).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
        cmd.arg("--generate-file").arg(&path);
    }
    // A served model (Q2): where the next request is left for the trainer.
    // Emptied first, so a request fetched for a trainer that has since died is
    // not answered to a client that gave up on it.
    let inbox = a
        .generate
        .as_ref()
        .filter(|g| g["serve"].as_bool().unwrap_or(false))
        .map(|_| home().join("serve").join(&a.job_id));
    if let Some(dir) = &inbox {
        let _ = std::fs::remove_dir_all(dir);
        std::fs::create_dir_all(dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
        cmd.arg("--serve-dir").arg(dir);
    }
    if !a.dtype.is_empty() {
        cmd.arg("--dtype").arg(&a.dtype);
    }
    add_link(&mut cmd, "upstream", a.upstream.as_ref())?;
    add_link(&mut cmd, "downstream", a.downstream.as_ref())?;

    // Where this stage writes the weights it trained. Named by job and stage so
    // two jobs on one machine cannot overwrite each other's output.
    let adapter = home().join("adapters").join(format!("{}-stage{}.safetensors", a.job_id, a.stage_index));
    cmd.arg("--adapter-out").arg(&adapter);
    // Checkpoint during the run, not only at the end, because the end is
    // exactly what a machine that goes away never reaches. The interval is a
    // trade: too long and a lost node costs more, too short and every stage
    // stops to write a file and the link carries little else. The
    // orchestrator sizes it (T14b), one number for every stage of a launch,
    // since a group is recoverable only at a step all its stages hold.
    let every = if a.checkpoint_every > 0 { a.checkpoint_every } else { 20 };
    cmd.arg("--checkpoint-every").arg(every.to_string());

    // Resuming. The merged adapter is the whole model's, because a re-plan
    // moves layers between machines and this stage may now hold a range that
    // belonged to the node that disappeared.
    if a.resume_step >= 0 {
        // Always, whether or not the checkpoint arrives: the trainer runs
        // `steps - start_step` iterations, and a stage that fell back to a fresh
        // start with a different count would leave its peers waiting on frames
        // it never sends. Where the run is belongs to the job, not to the file.
        cmd.arg("--start-step").arg(a.resume_step.to_string());
        let resume = home().join("adapters").join(format!("{}-resume.safetensors", a.job_id));
        let c = client::Client::new(base, node_id, tier, data_port())?;
        if a.skip_steps > 0 {
            // Past the windows a rollback retired. The run really is at
            // `resume_step`; it just must not be handed the data that produced
            // the spike again. A data position, as the step is, so whether the
            // checkpoint arrives or not: only with it, a failed fetch fed the
            // retired windows again (review, 2026-11-08).
            println!("  skipping {} steps' windows after a rollback", a.skip_steps);
            cmd.arg("--skip-steps").arg(a.skip_steps.to_string());
        }
        match c.fetch_adapter(&a.job_id, &resume, "adapter", Some(a.resume_step)) {
            Ok(bytes) => {
                println!("  resuming from step {} ({bytes} bytes)", a.resume_step);
                cmd.arg("--adapter-in").arg(&resume);
                // Best effort, and a 404 is ordinary: a job checkpointed before
                // moments were kept has none. Resuming without them is correct,
                // just slower to settle.
                let optim = home().join("adapters").join(format!("{}-resume.optim.safetensors", a.job_id));
                match c.fetch_adapter(&a.job_id, &optim, "optimizer", Some(a.resume_step)) {
                    Ok(n) => {
                        println!("  optimiser state restored ({n} bytes)");
                        cmd.arg("--optimizer-in").arg(&optim);
                    }
                    Err(e) => println!("  no optimiser state; Adam restarts from zero ({e})"),
                }
            }
            // Starting from scratch is a worse outcome than resuming and a much
            // better one than not running, so this is a warning, not a failure.
            Err(e) => warn!("  could not fetch the checkpoint, starting fresh: {e}"),
        }
    }

    println!("  launching {}", py.display());
    // stdout is captured so it can be forwarded; stderr is not, because the
    // trainer writes human notes there and they belong on the operator's
    // terminal unchanged.
    cmd.stdout(Stdio::piped());
    // One left by a trainer that had to be ended would stop this one at once.
    let _ = std::fs::remove_file(stop_file(&a.job_id));
    cmd.env("DSCP_STOP_FILE", stop_file(&a.job_id));
    Ok((cmd, inbox))
}

/// Say that this machine could not start its stage, where it is acted on (W6).
///
/// Only this machine knows: the trainer that would have reported it never ran.
/// Logged and nothing else, the same assignment came back every few seconds
/// and failed the same way, the page showed nothing, and the job waited out its
/// start budget to fail as "no stage reported". Reported as the stage's error,
/// the dispatcher plans the job without this machine, and the reason is on the
/// page; and on this machine's own, with what to do about it.
pub(crate) fn not_started(a: &assignment::Assignment, base: &str, node_id: &str, tier: u8, why: &str) {
    status::raise(problems::say("job-start-failed", &[("job", &a.job_id), ("why", why)]));
    let event = serde_json::json!({
        "event": "error", "job_id": a.job_id, "stage": a.stage_index,
        "error": format!("could not start on {node_id}: {why}"),
    });
    let said =
        client::Client::new(base, node_id, tier, data_port()).and_then(|c| c.report_progress(&a.job_id, &[event]));
    if let Err(e) = said {
        warn!("  could not tell the pool this job did not start: {e}");
    }
}

pub(crate) fn launch_trainer(
    a: &assignment::Assignment,
    base: &str,
    node_id: &str,
    tier: u8,
    guards: Option<&Arc<guard::Guard>>,
) -> Result<(), String> {
    let started = trainer_command(a, base, node_id, tier).and_then(|(mut cmd, inbox)| {
        // The fetch before this can be minutes; a stop asked meanwhile is
        // not a trainer to start and then stop.
        if shutting_down() {
            return Err("the agent is stopping".to_string());
        }
        Ok((cmd.spawn().map_err(|e| format!("could not start the trainer: {e}"))?, inbox))
    });
    let (mut child, inbox) = match started {
        Ok(started) => started,
        Err(e) => {
            not_started(a, base, node_id, tier, &e);
            return Err(e);
        }
    };
    status::clear("job-start-failed");
    let stdout = child.stdout.take().ok_or("the trainer has no stdout")?;

    let (tx, rx) = mpsc::channel::<serde_json::Value>();
    let gone = Arc::new(AtomicBool::new(false));
    // Set when the orchestrator says the job is cancelled or failed: what it
    // left on this machine goes nowhere after that.
    let ended = Arc::new(AtomicBool::new(false));
    // The corpus this machine was told to build for the pool, until it has one.
    let claimed: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
    let reporter = spawn_reporter(
        rx,
        base,
        node_id,
        tier,
        &a.job_id,
        Running { pid: child.id(), gone: Arc::clone(&gone), ended: Arc::clone(&ended), inbox: inbox.clone() },
    );
    // Two things the guard thread needs this for: to know that the load on the
    // card is ours rather than somebody else's, and to be able to stop it. A
    // yield that reports itself and then keeps holding the GPU is the cosmetic
    // version of D18.
    if let Some(g) = guards {
        if g.hold(child.id(), &a.job_id, Arc::clone(&gone)) {
            stop_yielded(child.id(), &a.job_id, &gone);
        }
    }
    // Captured while reading, uploaded after the child exits. Sending 20 MB
    // from inside the read loop would stop draining the pipe, and a pipe that
    // is not drained blocks the trainer inside `print`.
    let mut saved: Option<serde_json::Value> = None;
    let mut delivered = false;
    // Checkpoints, uploaded off this thread and behind the sync they come just
    // before (see `Checkpoints`).
    let mut checkpoints = Checkpoints::new(base, node_id, tier, &a.job_id, Arc::clone(&ended));
    // `gone` is set once the trainer's stdout closes, which is the first moment
    // we know it is really going.
    let mut watchdog_armed = false;
    // The corpus this stage holds whole, and where the pool was when it was
    // last offered: a coordinator the pool moves to may never have had it.
    let mut held_corpus: Option<(serde_json::Value, u64)> = None;

    // Read on this thread, and do nothing slow here. A pipe that is not drained
    // fills, and a full pipe blocks the trainer inside `print`, which would turn
    // a stalled orchestrator into a stalled training run. The reporting thread
    // is where the network is allowed to be slow.
    let mut echo = Echo::default();
    for line in trainer_lines(stdout) {
        if echo.wants(&line, Instant::now()) {
            println!("{line}");
        }
        if let Some((corpus, at)) = held_corpus.as_mut() {
            if *at != client::moves() {
                *at = client::moves();
                let (b, n, val) = (base.to_string(), node_id.to_string(), corpus.clone());
                thread::spawn(move || share_corpus(&b, &n, tier, &val));
            }
        }
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&line) {
            if v.is_object() {
                if v["event"] == "adapter" {
                    // Uploaded as it happens, not only at the end. A checkpoint
                    // that never left the machine that wrote it is no use to
                    // the job that has to recover without that machine.
                    if v["checkpoint"].as_bool().unwrap_or(false) {
                        checkpoints.hold(&v);
                    } else {
                        // The finished weights go last, after every checkpoint
                        // still queued: one landing after them would replace
                        // the job's result with an older step.
                        checkpoints.finish();
                        delivered = upload(base, node_id, tier, &a.job_id, &v, &ended);
                    }
                    saved = Some(v.clone());
                }
                if releases_checkpoints(v["event"].as_str().unwrap_or_default()) {
                    checkpoints.release();
                }
                if v["event"] == "step" {
                    status::stepped();
                }
                if v["event"] == "sync" {
                    // On a thread: the trainer is blocked waiting for the file
                    // this produces, and doing it here would stop draining its
                    // stdout - which is how a slow orchestrator becomes a
                    // deadlocked run.
                    let (b, n, j, val) = (base.to_string(), node_id.to_string(), a.job_id.clone(), v.clone());
                    thread::spawn(move || carry_sync(&b, &n, tier, &j, &val));
                }
                if v["event"] == "corpus_want" {
                    // On a thread for the same reason: the trainer is waiting
                    // on the answer, and the answer can be a long download.
                    let (b, n, val, g, c) =
                        (base.to_string(), node_id.to_string(), v.clone(), Arc::clone(&gone), Arc::clone(&claimed));
                    thread::spawn(move || carry_corpus(&b, &n, tier, &val, &g, &c));
                }
                if v["event"] == "span_want" {
                    let (b, n, val) = (base.to_string(), node_id.to_string(), v.clone());
                    thread::spawn(move || carry_span(&b, &n, tier, &val));
                }
                if v["event"] == "corpus" && v["path"].is_string() {
                    // Built, or found: storing it is what ends the claim.
                    claimed.lock().unwrap_or_else(|e| e.into_inner()).take();
                    held_corpus = Some((v.clone(), client::moves()));
                    let (b, n, val) = (base.to_string(), node_id.to_string(), v.clone());
                    thread::spawn(move || share_corpus(&b, &n, tier, &val));
                }
                if v["event"] == "serve_want" {
                    // The trainer is free to answer. Fetched on a thread, as
                    // above, and not forwarded: it is a question to this
                    // supervisor, and the fetch itself is what the coordinator
                    // hears.
                    if let Some(dir) = &inbox {
                        let (b, n, j, d, g) =
                            (base.to_string(), node_id.to_string(), a.job_id.clone(), dir.clone(), Arc::clone(&gone));
                        thread::spawn(move || carry_request(&b, &n, tier, &j, &d, &g));
                    }
                    continue;
                }
                if v["event"] == "adapter_want" {
                    // A request named an adapter this stage has not got. On a
                    // thread, and not forwarded, as a request is.
                    let (b, n, j, val) = (base.to_string(), node_id.to_string(), a.job_id.clone(), v.clone());
                    thread::spawn(move || carry_adapter(&b, &n, tier, &j, &val));
                    continue;
                }
                if v["event"] == "error" && !watchdog_armed {
                    watchdog_armed = true;
                    arm_watchdog(child.id(), a.job_id.clone(), Arc::clone(&gone));
                }
                // The trainer found this machine's card unusable. Stepping
                // aside is what stops the same assignment coming straight back
                // (95 times on node-c, 2026-11-05); the error itself still goes
                // on below, so the job is planned around this machine.
                if v["event"] == "error" && v["fault"] == "machine" {
                    if let Some(g) = guards {
                        g.mark_gpu_fault(v["error"].as_str().unwrap_or("the trainer found no usable GPU"));
                    }
                }
                if tx.send(v).is_err() {
                    break;
                }
            }
        }
    }
    gone.store(true, Ordering::Relaxed);
    if let Some(g) = guards {
        g.release();
    }
    // A trainer that died between a checkpoint and its sync still leaves that
    // checkpoint for the recovery that follows.
    checkpoints.finish();
    drop(tx);
    if let Some(r) = reporter {
        let _ = r.join();
    }

    let status = child.wait().map_err(|e| format!("waiting for the trainer: {e}"))?;
    // A job the orchestrator ended is as over as one delivered: nothing resumes
    // a cancelled or failed job, nor collects its global weights (W15b).
    clear_stage_files(&home().join("adapters"), &a.job_id, a.stage_index, delivered || ended.load(Ordering::Relaxed));
    let _ = std::fs::remove_file(generate_file(&a.job_id));
    // A served model's inbox goes with it: the adapters it fetched are copies
    // of what the coordinator holds, and a folder a job is left for every
    // model ever served is a disk filling by megabytes nobody will look for.
    if let Some(dir) = &inbox {
        let _ = std::fs::remove_dir_all(dir);
    }
    // A trainer that stopped while it was the pool's builder: say so, or every
    // other machine in the job waits out the claim.
    if let Some(name) = claimed.lock().unwrap_or_else(|e| e.into_inner()).take() {
        release_corpus(base, node_id, tier, &name);
    }
    if !status.success() {
        return Err(format!("trainer exited with {status}"));
    }

    // A generation job's artefact is the text it reported, not weights.
    if saved.is_none() && a.mode != "generate" {
        error!("  the trainer saved no adapter; this job produced no weights");
    }
    Ok(())
}
