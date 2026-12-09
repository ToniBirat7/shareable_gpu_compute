//! What a supervisor carries for its trainer: corpora, spans, outer syncs,
//! peer links and checkpoint uploads (split out of `main.rs`, W25).

use crate::*;

/// Answer a trainer that asked for a built corpus: fetch it, or say build it.
///
/// The trainer is watching for `want` or for a `.build` marker beside it, and
/// this always ends in one of them. Anything that goes wrong - no route, an
/// orchestrator that has never heard of shared corpora, a damaged transfer -
/// ends in the marker, because building here is what every stage did before
/// corpora were shared and a job must never wait on a convenience.
/// Fetch the next request for a served model and leave it for the trainer.
///
/// The trainer asked because it is idle, and waits for `next.json`. Written
/// beside and renamed, so it never reads half a request. Asking again after an
/// empty answer is the whole loop: the coordinator holds each ask open, and the
/// asking is what tells it an idle model is still there.
pub(crate) fn carry_request(base: &str, node_id: &str, tier: u8, job_id: &str, inbox: &Path, gone: &AtomicBool) {
    let c = match client::Client::new(base, node_id, tier, data_port()) {
        Ok(c) => c,
        Err(e) => return error!("  serve: {e}"),
    };
    carry_with(
        || c.next_request(job_id),
        |said| c.report_progress(job_id, said).map(|_| ()),
        job_id,
        inbox,
        || gone.load(Ordering::Relaxed) || shutting_down(),
        Duration::from_secs(5),
    );
}

/// Ask for requests until one is in the trainer's inbox.
///
/// A request the coordinator handed over is this stage's: one that cannot be
/// written to the inbox is answered as refused at once and the next asked for.
/// Returning on the failure left the trainer waiting for a file that never
/// came, so the stage asked for nothing again, and the client waited out its
/// timeout (serving review, 2026-11-08). `pause` keeps a stage whose disk is
/// failing from taking the queue from a group that can answer it.
pub(crate) fn carry_with(
    mut next: impl FnMut() -> Result<(Option<serde_json::Value>, String), String>,
    mut tell: impl FnMut(&[serde_json::Value]) -> Result<(), String>,
    job_id: &str,
    inbox: &Path,
    stop: impl Fn() -> bool,
    pause: Duration,
) {
    while !stop() {
        match next() {
            Ok((Some(req), _)) => {
                let part = inbox.join("next.json.part");
                let placed = std::fs::write(&part, req.to_string())
                    .and_then(|_| std::fs::rename(&part, inbox.join("next.json")));
                let Err(e) = placed else { return };
                error!("  serve: cannot hand the trainer a request: {e}");
                let said = serde_json::json!({
                    "event": "answered", "job_id": job_id, "request": req["id"], "status": 503,
                    "error": "the machine answering this model could not take the request; ask again",
                });
                if let Err(e) = tell(&[said]) {
                    warn!("  serve: {e}");
                }
                thread::sleep(pause);
            }
            // Cancelled or failed: the reporter's next keepalive stops the
            // trainer, and there is nothing more to ask for.
            Ok((None, state)) if state == "cancelled" || state == "failed" => return,
            Ok((None, _)) => {}
            Err(e) => {
                warn!("  serve: {e}");
                thread::sleep(Duration::from_secs(2));
            }
        }
    }
}

/// Fetch an adapter a served request named, and leave it where the trainer waits.
///
/// The trainer holds a pass until the file is there, so a failure is said
/// rather than left to its deadline: a `.failed` beside where the file would
/// have been, carrying why.
pub(crate) fn carry_adapter(base: &str, node_id: &str, tier: u8, job_id: &str, v: &serde_json::Value) {
    let name = v["adapter"].as_str().unwrap_or_default();
    let into = PathBuf::from(v["into"].as_str().unwrap_or_default());
    let plain =
        !name.is_empty() && name.len() <= 64 && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_');
    if !plain || into.as_os_str().is_empty() {
        return error!("  adapter: the trainer named nothing fetchable");
    }
    let got =
        client::Client::new(base, node_id, tier, data_port()).and_then(|c| c.fetch_served_adapter(job_id, name, &into));
    match got {
        Ok(n) => println!("  adapter {name}: {n} bytes from the pool"),
        Err(e) => {
            error!("  adapter {name}: {e}");
            let _ = std::fs::write(into.with_extension("failed"), e);
        }
    }
}

/// Whether a trainer event belongs to a request somebody is waiting on.
pub(crate) fn spoken(v: &serde_json::Value) -> bool {
    v["event"] == "token" || v["event"] == "answered"
}

/// Tell the trainer its client has gone, for each request the coordinator names.
///
/// A name becomes a file name, so it is checked: the coordinator made it, and
/// a path is still not something to take on trust.
pub(crate) fn mark_dropped(inbox: &Path, dropped: &[String]) {
    for id in dropped {
        let plain = !id.is_empty() && id.len() <= 80 && id.chars().all(|c| c.is_ascii_alphanumeric() || c == '-');
        if plain {
            let _ = std::fs::write(inbox.join(format!("{id}.drop")), b"");
        }
    }
}

pub(crate) fn carry_corpus(
    base: &str,
    node_id: &str,
    tier: u8,
    v: &serde_json::Value,
    gone: &AtomicBool,
    claimed: &Mutex<Option<String>>,
) {
    let name = v["corpus"].as_str().unwrap_or_default();
    let want = PathBuf::from(v["want"].as_str().unwrap_or_default());
    if name.is_empty() || want.as_os_str().is_empty() {
        error!("  corpus: the trainer named no file");
        return;
    }
    let build = |why: &str| {
        println!("  corpus {name}: {why}");
        // What it is built from, if that is an upload the pool holds.
        if let (Some(id), Some(dir)) = (
            // A name, never a path: it is joined to this machine's folder.
            v["source"].as_str().and_then(|s| s.strip_prefix("file:")).filter(|id| assignment::one_part(id)),
            v["dataset_dir"].as_str(),
        ) {
            match client::Client::new(base, node_id, tier, data_port())
                .and_then(|c| c.showing_progress().fetch_dataset(id, &PathBuf::from(dir).join(id)))
            {
                Ok(n) => println!("  dataset {id}: {n} bytes"),
                Err(e) => error!("  dataset {id}: could not be fetched to build from: {e}"),
            }
        }
        if let Err(e) = std::fs::write(want.with_extension("build"), b"") {
            error!("  corpus {name}: cannot tell the trainer to build: {e}");
        }
    };
    let c = match client::Client::new(base, node_id, tier, data_port()) {
        Ok(c) => c.showing_progress(),
        Err(e) => return build(&format!("{e}; building it here")),
    };
    // The windows this stage is leased, where the pool can cut them out: a
    // lease is hundreds of windows and a corpus can be tens of gigabytes
    // (D25). Asked for on every turn of the wait, because the corpus another
    // machine is building is one this stage will have a lease on.
    let span = v["span"].as_str().map(PathBuf::from);
    let leased = |c: &client::Client| -> bool {
        let Some(into) = &span else { return false };
        let mut query = span_query(v);
        query.push(("job_id", v["job_id"].as_str().unwrap_or_default().to_string()));
        if let Some(l) = v["lease"].as_array() {
            for (key, at) in [("start", 0), ("end", 1), ("epoch", 2)] {
                query.push((key, l.get(at).and_then(|x| x.as_i64()).unwrap_or(-1).to_string()));
            }
        }
        match c.fetch_span(name, &query, into) {
            Ok(Some(n)) => {
                println!("  corpus {name}: {n} bytes of leased windows from the pool");
                true
            }
            Ok(None) => false,
            Err(e) => {
                warn!("  corpus {name}: no span ({e}); asking for the corpus");
                false
            }
        }
    };
    let mut told = false;
    while !gone.load(Ordering::Relaxed) {
        if leased(&c) {
            return;
        }
        match c.fetch_corpus(name, &want) {
            Ok(client::Shared::Got(n)) => {
                println!("  corpus {name}: {n} bytes from the pool");
                return;
            }
            Ok(client::Shared::Build) => {
                *claimed.lock().unwrap_or_else(|e| e.into_inner()) = Some(name.to_string());
                return build("nobody has it; building it for the pool");
            }
            Ok(client::Shared::Wait) => {
                if !told {
                    println!("  corpus {name}: another machine is building it; waiting");
                    told = true;
                }
                thread::sleep(Duration::from_secs(5));
            }
            Err(e) => return build(&format!("{e}; building it here")),
        }
    }
}

/// What a trainer's request for a span says about which windows: the same
/// words the orchestrator's route takes.
pub(crate) fn span_query(v: &serde_json::Value) -> Vec<(&'static str, String)> {
    ["width", "seed", "start", "end", "epoch", "wrap", "held", "holdout"]
        .into_iter()
        .filter(|key| v[*key].is_number())
        .map(|key| (key, v[key].to_string()))
        .collect()
}

/// Fetch the span a trainer asked for and is waiting on.
///
/// Tried a few times, since a span is what the stage trains on next; then a
/// `.none` beside where it would have been, so the trainer stops waiting.
pub(crate) fn carry_span(base: &str, node_id: &str, tier: u8, v: &serde_json::Value) {
    let name = v["corpus"].as_str().unwrap_or_default();
    let into = PathBuf::from(v["want"].as_str().unwrap_or_default());
    if name.is_empty() || into.as_os_str().is_empty() {
        error!("  span: the trainer named no file");
        return;
    }
    // Asked again until shortly before the trainer stops waiting: the pool
    // may be choosing another coordinator (D37), and one started from a copy
    // has no corpus until a machine holding it shares it there.
    let deadline = Instant::now() + SPAN_TRY;
    let moved = client::moves();
    let (mut why, mut failing) = (String::new(), false);
    while !shutting_down() {
        let got = client::Client::new(base, node_id, tier, data_port())
            .and_then(|c| c.showing_progress().fetch_span(name, &span_query(v), &into));
        match got {
            Ok(Some(_)) => {
                if failing {
                    println!("  span {}: the pool sends it again", into.display());
                }
                return;
            }
            // Not here is an answer from the coordinator this machine knew
            // all along; from one it has followed since, the corpus may yet come.
            Ok(None) if client::moves() == moved => {
                why = "the pool has no span of it to send".to_string();
                break;
            }
            Ok(None) => why = "the pool's new coordinator has no span of it yet".to_string(),
            Err(e) => why = e,
        }
        if !failing {
            warn!("  span {}: {why}; asking again until the trainer stops waiting", into.display());
            failing = true;
        }
        if Instant::now() + SPAN_RETRY >= deadline {
            break;
        }
        thread::sleep(SPAN_RETRY);
    }
    error!("  span {}: {why}", into.display());
    let _ = std::fs::write(into.with_extension("none"), b"");
}

/// Give the pool the corpus this stage is training on, if it has none.
///
/// A warning when it fails, never an error: the job has its corpus and runs.
/// What is lost is the next machine's shortcut.
pub(crate) fn share_corpus(base: &str, node_id: &str, tier: u8, v: &serde_json::Value) {
    // The pool takes a corpus from a Tier 1 machine only: nothing can check
    // the bytes against the name, and every group trains on what it stores.
    if shutting_down() || tier != 1 {
        return;
    }
    let name = v["corpus"].as_str().unwrap_or_default();
    let job_id = v["job_id"].as_str().unwrap_or_default();
    let path = PathBuf::from(v["path"].as_str().unwrap_or_default());
    match client::Client::new(base, node_id, tier, data_port()).and_then(|c| c.share_corpus(name, job_id, &path)) {
        Ok(Some(n)) => println!("  corpus {name}: shared with the pool ({n} bytes)"),
        Ok(None) => {}
        Err(e) => {
            warn!("  corpus {name}: not shared: {e}");
            release_corpus(base, node_id, tier, name);
        }
    }
}

/// Tell the pool this machine will not be handing over the corpus it claimed.
pub(crate) fn release_corpus(base: &str, node_id: &str, tier: u8, name: &str) {
    match client::Client::new(base, node_id, tier, data_port()).and_then(|c| c.release_corpus(name)) {
        Ok(true) => println!("  corpus {name}: gave up the claim to build it"),
        Ok(false) => {}
        Err(e) => warn!("  corpus {name}: {e}"),
    }
}

/// Carry one outer step for the trainer: upload, wait, write the answer down.
///
/// The trainer is blocked polling for `want` while this runs, so this is the
/// one place the supervisor is deliberately slow. It runs on its own thread
/// anyway: the caller is the loop draining the trainer's stdout, and a pipe
/// that is not drained fills, which would turn a slow orchestrator into a
/// deadlocked training run.
///
/// Never writes `want` on failure. The trainer times out and carries on with
/// its own group's weights, which is worse than syncing and far better than
/// loading something that is not an average.
pub(crate) fn carry_sync(base: &str, node_id: &str, tier: u8, job_id: &str, v: &serde_json::Value) {
    if shutting_down() {
        return;
    }
    let outer_step = v["outer_step"].as_u64().unwrap_or(0) as u32;
    let mine = PathBuf::from(v["path"].as_str().unwrap_or_default());
    let want = PathBuf::from(v["want"].as_str().unwrap_or_default());
    if want.as_os_str().is_empty() {
        error!("  sync {outer_step}: the trainer named no destination");
        return;
    }

    let c = match client::Client::new(base, node_id, tier, data_port()) {
        Ok(c) => c,
        Err(e) => {
            error!("  sync {outer_step} not sent: {e}");
            return;
        }
    };
    // Among the island's peers when the orchestrator allows it; any doubt,
    // and any failure, is the hub below, with this stage's file untouched.
    if carry_peer(&c, job_id, outer_step, &mine, &want) {
        return;
    }

    // Poll rather than hold a request open. D9 has workers poll, and a request
    // held open for the length of another group's training interval is a
    // request that any proxy or NAT between here and the orchestrator will drop
    // without telling either end.
    //
    // An error is not the end of the step: the coordinator may have gone, and
    // the machines take a couple of minutes to choose another (U5b), which
    // every client of this process then follows. So it keeps trying until
    // the deadline, and sends this stage's file again wherever the pool went,
    // since a coordinator that took it over started from a copy.
    let deadline = Instant::now() + SYNC_WAIT;
    let mut sent_to: Option<u64> = None;
    let mut failing: Option<String> = None;
    loop {
        let moves = client::moves();
        if sent_to != Some(moves) {
            match c.upload_sync(job_id, outer_step, &mine) {
                Ok(_) => {
                    sent_to = Some(moves);
                }
                Err(client::Failed::Refused(e)) => {
                    // The orchestrator's answer, not an outage: sent again it
                    // was hashed and uploaded every 500 ms for the step's eight
                    // minutes, over the uplink the other groups needed (W14).
                    error!("  sync {outer_step} refused: {e}");
                    return;
                }
                Err(client::Failed::Cut(e)) => {
                    if failing.is_none() {
                        warn!("  sync {outer_step}: {e}; trying until the step's deadline");
                    }
                    if Instant::now() >= deadline || shutting_down() {
                        error!("  sync {outer_step} not carried: {e}");
                        return;
                    }
                    failing = Some(e);
                    thread::sleep(Duration::from_millis(500));
                    continue;
                }
            }
        }
        match c.fetch_sync(job_id, outer_step, &want) {
            Ok(client::SyncStatus::Done(bytes)) => {
                println!("  outer sync {outer_step} applied ({bytes} bytes)");
                return;
            }
            Ok(client::SyncStatus::NeedUpload) => {
                sent_to = None;
            }
            Ok(client::SyncStatus::Pending) => {
                if failing.take().is_some() {
                    println!("  sync {outer_step}: the pool answers again");
                }
            }
            Err(e) => {
                if failing.is_none() {
                    warn!("  sync {outer_step}: {e}; trying until the step's deadline");
                }
                failing = Some(e);
            }
        }
        if Instant::now() >= deadline || shutting_down() {
            match failing {
                Some(e) => error!("  sync {outer_step} not carried: {e}"),
                None => error!(
                    "  sync {outer_step} never closed; the trainer will carry on \
                     with this group's own weights"
                ),
            }
            return;
        }
        thread::sleep(if failing.is_some() { SYNC_RETRY } else { SYNC_POLL });
    }
}

/// The orchestrator, as a peer exchange sees it while it runs.
pub(crate) struct PeerHub<'a> {
    c: &'a client::Client,
    job_id: &'a str,
    step: u32,
    /// The last answer to "did the step go to the hub?", and when: asked at
    /// most every two seconds, however many threads are waiting.
    asked: std::sync::Mutex<Option<(Instant, bool)>>,
}

impl peer::Hub for PeerHub<'_> {
    fn record(&self, share: &Path) -> Result<(), String> {
        self.c.peer_share(self.job_id, self.step, share)
    }

    fn abandoned(&self) -> bool {
        let mut last = self.asked.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((at, gone)) = *last {
            if gone || at.elapsed() < Duration::from_secs(2) {
                return gone;
            }
        }
        let gone = matches!(
            self.c.peer_poll(self.job_id, self.step, "plan"),
            Ok(Some(v)) if v["path"] == "hub"
        );
        *last = Some((Instant::now(), gone));
        gone
    }
}

/// One outer step among peers (`docs/design/PEER_SYNC.md`). True when `want`
/// was written; false sends the caller down the hub path, and every false after
/// the manifest has told the orchestrator so, or found it already knew.
pub(crate) fn carry_peer(c: &client::Client, job_id: &str, step: u32, mine: &Path, want: &Path) -> bool {
    carry_peer_with(c, job_id, step, mine, want, shutting_down)
}

pub(crate) fn carry_peer_with<F: Fn() -> bool>(
    c: &client::Client,
    job_id: &str,
    step: u32,
    mine: &Path,
    want: &Path,
    is_shutting_down: F,
) -> bool {
    if is_shutting_down() {
        return false;
    }
    let Ok(tensors) = peer::manifest(mine) else { return false };
    if !c.peer_manifest(job_id, step, &tensors) {
        return false;
    }
    let deadline = Instant::now() + SYNC_WAIT;
    let asked = Instant::now();
    let give_up = |why: &str| {
        warn!("  sync {step} among peers failed ({why}); using the hub");
        c.peer_fallback(job_id, step, why);
        false
    };
    let plan: peer::Plan = loop {
        match c.peer_poll(job_id, step, "plan") {
            Ok(Some(v)) if v["path"] == "peer" => match serde_json::from_value(v) {
                Ok(p) => break p,
                Err(e) => return give_up(&format!("unreadable plan: {e}")),
            },
            Ok(Some(_)) => return false,
            Ok(None) => {}
            Err(e) => return give_up(&e),
        }
        if Instant::now() >= deadline || is_shutting_down() {
            return give_up(if is_shutting_down() { "shutting down" } else { "no plan in time" });
        }
        thread::sleep(SYNC_POLL);
    };

    println!("  peer sync {step}: planned after {:.1}s", asked.elapsed().as_secs_f64());
    let work = want.parent().unwrap_or(Path::new(".")).join(format!("peer-{step}"));
    let clean = || {
        let _ = std::fs::remove_dir_all(&work);
    };
    let began = Instant::now();
    let hub = PeerHub { c, job_id, step, asked: std::sync::Mutex::new(None) };
    let stage = match peer::exchange(
        &plan,
        job_id,
        step,
        mine,
        &work,
        &peer::Python { exe: &python_path(), repo: &repo_root() },
        &hub,
    ) {
        Ok(p) => p,
        Err(e) => {
            clean();
            return give_up(&e);
        }
    };
    loop {
        match c.peer_poll(job_id, step, "served") {
            Ok(Some(v)) if v["path"] == "peer" => {
                let served = v["outer_step"].as_u64().unwrap_or(step as u64 + 1) as u32;
                let span = v["span"]
                    .as_array()
                    .and_then(|s| Some((s.first()?.as_i64()?, s.get(1)?.as_i64()?, s.get(2)?.as_u64()?)));
                client::write_served(want, served, v["reseed"].as_bool().unwrap_or(false), v["rate"].as_f64(), span);
                let moved = std::fs::rename(&stage, want);
                clean();
                if moved.is_err() {
                    return give_up("could not move the result into place");
                }
                println!(
                    "  outer sync {step} applied among {} peers in {:.1}s ({:.1}s from the manifest)",
                    plan.members.len(),
                    began.elapsed().as_secs_f64(),
                    asked.elapsed().as_secs_f64()
                );
                return true;
            }
            // The step fell back: upload as always.
            Ok(Some(_)) => {
                clean();
                return false;
            }
            Ok(None) => {}
            Err(e) => {
                clean();
                return give_up(&e);
            }
        }
        if Instant::now() >= deadline {
            clean();
            return give_up("the step did not close in time");
        }
        thread::sleep(SYNC_POLL);
    }
}

/// Checkpoint uploads, off the thread that drains the trainer's stdout.
///
/// They were sent inline, and the sync a checkpoint comes just before was not
/// even read until the checkpoint had gone: on node-a's Wi-Fi a 135M pre-train
/// uploaded 540 MB of weights and Adam moments ahead of every 143 MB sync, so
/// int8 syncs saved 5% of a run where they halve the sync (2026-09-29).
///
/// So a checkpoint is renamed aside at once - the trainer rewrites the same
/// file in place at its next checkpoint - and held until the sync it precedes
/// has finished, or the next step shows there was none; then a thread uploads
/// it and deletes the copy once it is sent. A newer one replaces one still
/// waiting (`Pending`).
pub(crate) struct Checkpoints {
    base: String,
    node_id: String,
    tier: u8,
    job_id: String,
    pub(crate) held: Vec<serde_json::Value>,
    queue: Option<(Arc<Pending>, thread::JoinHandle<()>)>,
    ended: Arc<AtomicBool>,
}

/// The one checkpoint waiting for the uploader, if any, and whether more may come.
///
/// One and not a queue: a recovery reads only the newest, and on Wi-Fi a
/// 135M pre-train's checkpoint takes longer to send than an interval takes to
/// train, so a queue would only grow and hold every later sync up behind it.
#[derive(Default)]
pub(crate) struct Pending {
    slot: std::sync::Mutex<(Option<serde_json::Value>, bool)>,
    ready: std::sync::Condvar,
}

impl Pending {
    /// Offer a checkpoint. An older one not yet started is dropped, and its copy
    /// with it.
    pub(crate) fn offer(&self, v: serde_json::Value) {
        let mut slot = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(old) = slot.0.replace(v) {
            println!("  checkpoint at step {} superseded before it was sent", old["step"].as_i64().unwrap_or(-1));
            remove_checkpoint(&old);
        }
        self.ready.notify_one();
    }

    /// The next checkpoint to send, or None once closed and drained.
    pub(crate) fn take(&self) -> Option<serde_json::Value> {
        let mut slot = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(v) = slot.0.take() {
                return Some(v);
            }
            if slot.1 {
                return None;
            }
            slot = self.ready.wait(slot).unwrap_or_else(|e| e.into_inner());
        }
    }

    pub(crate) fn close(&self) {
        self.slot.lock().unwrap_or_else(|e| e.into_inner()).1 = true;
        self.ready.notify_one();
    }
}

impl Checkpoints {
    pub(crate) fn new(base: &str, node_id: &str, tier: u8, job_id: &str, ended: Arc<AtomicBool>) -> Self {
        Checkpoints {
            base: base.to_string(),
            node_id: node_id.to_string(),
            tier,
            job_id: job_id.to_string(),
            held: Vec::new(),
            queue: None,
            ended,
        }
    }

    pub(crate) fn hold(&mut self, v: &serde_json::Value) {
        self.held.push(snapshot_checkpoint(v));
    }

    pub(crate) fn release(&mut self) {
        if self.held.is_empty() {
            return;
        }
        let (pending, _) = self.queue.get_or_insert_with(|| {
            let pending = Arc::new(Pending::default());
            let p = Arc::clone(&pending);
            let (b, n, t, j) = (self.base.clone(), self.node_id.clone(), self.tier, self.job_id.clone());
            let ended = Arc::clone(&self.ended);
            let handle = thread::spawn(move || {
                while let Some(v) = p.take() {
                    if !keep_sending(&ended) || upload(&b, &n, t, &j, &v, &ended) {
                        remove_checkpoint(&v);
                    }
                }
            });
            (pending, handle)
        });
        for v in self.held.drain(..) {
            pending.offer(v);
        }
    }

    /// Send whatever is held and wait until every checkpoint has gone.
    ///
    /// Not for a job that is over, nor for longer than `UPLOAD_GRACE` once the
    /// machine is going: on 2026-10-30 a cancelled job's last two checkpoints
    /// and their Adam moments went on uploading over Tailscale for two minutes
    /// after the cancel, through the unit's stop, until systemd killed the
    /// agent at 90 s without its goodbye. An upload already started is left to
    /// its thread; nothing new starts (`keep_sending`).
    pub(crate) fn finish(&mut self) {
        if self.ended.load(Ordering::Relaxed) {
            self.held.drain(..).for_each(|v| remove_checkpoint(&v));
        }
        self.release();
        let Some((pending, handle)) = self.queue.take() else { return };
        pending.close();
        let mut going_since: Option<Instant> = None;
        while !handle.is_finished() {
            if shutting_down() {
                going_since.get_or_insert_with(Instant::now);
            }
            if self.ended.load(Ordering::Relaxed) || going_since.is_some_and(|t| t.elapsed() >= UPLOAD_GRACE) {
                println!("  {}: not waiting for a checkpoint still being sent", self.job_id);
                return;
            }
            thread::sleep(Duration::from_millis(200));
        }
        let _ = handle.join();
    }
}

/// How long a machine that is going waits for a checkpoint already being sent.
/// systemd's stop allows 90 s, and the trainer's own stop may take 30 of them.
pub(crate) const UPLOAD_GRACE: Duration = Duration::from_secs(20);

/// Whether a checkpoint may still start going: not for a job that is over, and
/// not from a machine that is going.
pub(crate) fn keep_sending(ended: &AtomicBool) -> bool {
    !ended.load(Ordering::Relaxed) && !shutting_down()
}

/// The events after which a held checkpoint may go: its sync has finished, one
/// way or the other, or training went on with no sync at all.
pub(crate) fn releases_checkpoints(event: &str) -> bool {
    matches!(event, "synced" | "sync_failed" | "step" | "done" | "error")
}

/// Move a checkpoint's files aside and return the event naming them there.
///
/// The optimiser file is found by name beside the adapter, so both move under
/// the same stem. If the move fails the event is returned as it was, and the
/// upload reads the live file, as it always did.
pub(crate) fn snapshot_checkpoint(v: &serde_json::Value) -> serde_json::Value {
    let path = PathBuf::from(v["path"].as_str().unwrap_or_default());
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("adapter");
    let step = v["step"].as_i64().unwrap_or(-1);
    let aside = path.with_file_name(format!("{stem}.ckpt-{step}.safetensors"));
    if let Err(e) = std::fs::rename(&path, &aside) {
        warn!("  checkpoint at step {step} not moved aside, sending it in place: {e}");
        return v.clone();
    }
    let optim = path.with_file_name(format!("{stem}.optim.safetensors"));
    if optim.exists() {
        let _ = std::fs::rename(&optim, path.with_file_name(format!("{stem}.ckpt-{step}.optim.safetensors")));
    }
    let mut out = v.clone();
    out["path"] = serde_json::Value::from(aside.to_string_lossy().into_owned());
    out
}

/// Delete a sent checkpoint's copy. The orchestrator holds it now, and a
/// recovery fetches it from there.
pub(crate) fn remove_checkpoint(v: &serde_json::Value) {
    let path = PathBuf::from(v["path"].as_str().unwrap_or_default());
    if !path.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.contains(".ckpt-")) {
        return;
    }
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or_default().to_string();
    let _ = std::fs::remove_file(path.with_file_name(format!("{stem}.optim.safetensors")));
    let _ = std::fs::remove_file(&path);
}

/// Send one adapter, whether it is a checkpoint or the finished thing.
/// Returns whether the weights themselves arrived.
///
/// The point of the whole job, so a failure is reported loudly even though the
/// training itself succeeded: a run that produced nothing a student can take
/// away has still spent everyone's GPUs.
pub(crate) fn upload(
    base: &str,
    node_id: &str,
    tier: u8,
    job_id: &str,
    v: &serde_json::Value,
    ended: &AtomicBool,
) -> bool {
    let path = PathBuf::from(v["path"].as_str().unwrap_or_default());
    let targets = v["targets"]
        .as_array()
        .map(|a| a.iter().filter_map(|x| x.as_str()).collect::<Vec<_>>().join(","))
        .unwrap_or_else(|| "q_proj,v_proj".to_string());
    let step = v["step"].as_i64().unwrap_or(-1);
    let shard = |kind| assignment::Shard {
        rank: v["rank"].as_u64().unwrap_or(8) as u32,
        alpha: v["alpha"].as_u64().unwrap_or(16) as u32,
        targets: targets.clone(),
        step,
        kind,
    };
    // A checkpoint is no use once the job is over; the finished weights are
    // its point, and are sent again until the agent itself stops.
    let checkpoint = v["checkpoint"].as_bool().unwrap_or(false);
    let go_on = || if checkpoint { keep_sending(ended) } else { !shutting_down() };
    let deadline = Instant::now() + SYNC_WAIT;
    let sent = match client::Client::new(base, node_id, tier, data_port()).and_then(|c| {
        c.upload_adapter_until(job_id, &path, &shard("adapter"), deadline, &go_on).map_err(|e| e.to_string())
    }) {
        Ok(what) => {
            println!("  adapter uploaded at step {step} ({what})");
            true
        }
        Err(e) => {
            error!("  ADAPTER NOT UPLOADED: {e}");
            false
        }
    };

    // Adam's moments, beside the adapter and never inside it. A warning rather
    // than an error: without them a recovery still resumes from the right
    // weights and the right data position, it just restarts the optimiser at
    // zero - which is what every recovery did until now.
    if v["optimizer_tensors"].as_u64().unwrap_or(0) > 0 && keep_sending(ended) {
        // The name the trainer writes: the adapter's stem plus `.optim`.
        let optim = path.with_file_name(format!(
            "{}.optim.safetensors",
            path.file_stem().and_then(|s| s.to_str()).unwrap_or("adapter")
        ));
        match client::Client::new(base, node_id, tier, data_port()).and_then(|c| {
            c.upload_adapter_until(job_id, &optim, &shard("optimizer"), deadline, &go_on).map_err(|e| e.to_string())
        }) {
            Ok(_) => println!("  optimiser state uploaded at step {step}"),
            Err(e) => warn!("  optimiser state not uploaded, a resume will restart Adam: {e}"),
        }
    }
    sent
}
