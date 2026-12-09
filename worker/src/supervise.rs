//! Supervising a running trainer: its reporter, the batches of events it sends,
//! and stopping it (split out of `main.rs`, W25).

use crate::*;

/// How long a trainer that has reported an error gets to leave on its own.
///
/// It reports the error and re-raises, so it should exit; one did not. It sat
/// holding 7 GB of VRAM with its peer already dead, and because the supervisor
/// reads the trainer's stdout to EOF before it ever calls `wait`, a trainer
/// that does not exit means a supervisor that never notices. The orchestrator
/// meanwhile re-planned the job onto that same machine, whose card was still
/// full, and the replacement got as far as `ready` and no further.
///
/// Long enough for a clean CUDA teardown, short enough that a recovery arriving
/// on the same machine finds the card free.
pub(crate) const TRAINER_GRACE: Duration = Duration::from_secs(30);

/// How long SIGTERM gets before SIGKILL. Long enough for PyTorch to unwind and
/// release the CUDA context, which is the whole reason for asking first.
pub(crate) const TRAINER_TERM_GRACE: Duration = Duration::from_secs(15);

/// How long a trainer has to be gone after SIGKILL before the machine is taken
/// to be unusable (W30). A killed process is gone within a second unless the
/// kernel cannot let it go: one hung in the driver after an Xid 154 was still
/// there 75 s later on the pilot, and only a reboot ended it.
pub(crate) const TRAINER_KILL_GRACE: Duration = Duration::from_secs(30);

/// How long the supervisor waits at an outer step before giving up on it.
///
/// Longer than the orchestrator's own deadline for the slowest group, so a step
/// that does close late is not abandoned here moments before its answer lands -
/// and shorter than the trainer's own timeout, so the supervisor is the one
/// that reports the failure rather than the trainer simply finding no file.
pub(crate) const SYNC_WAIT: Duration = Duration::from_secs(480);
/// How often a stage that reached the barrier first asks whether it closed.
///
/// Every group but the last to arrive learns of the close up to this late, so
/// it is paid at every outer step by all of them: at 2 s it was most of the
/// 1.5 s each group waited per sync on node-a with no speed gap at all, and
/// more than a tenth of a 20-step interval on node-c (D35). A poll is answered
/// from metadata alone (`test_polling_an_open_barrier_never_reads_the_weights`),
/// so twice a second per waiting stage costs the orchestrator little.
pub(crate) const SYNC_POLL: Duration = Duration::from_millis(500);
/// How often a stage asks again while the pool does not answer its sync.
pub(crate) const SYNC_RETRY: Duration = Duration::from_secs(5);
/// How long a span is asked for, under the trainer's own `SPAN_WAIT_S` (900)
/// so the trainer hears why rather than timing out on its own.
pub(crate) const SPAN_TRY: Duration = Duration::from_secs(840);
pub(crate) const SPAN_RETRY: Duration = Duration::from_secs(10);

/// How many events to carry in one POST, and how long to wait to fill it.
///
/// A step is tens to hundreds of milliseconds, so two seconds is a handful of
/// events and a dashboard that is never more than that far behind.
pub(crate) const PROGRESS_BATCH: usize = 64;
pub(crate) const PROGRESS_FLUSH: Duration = Duration::from_secs(2);
/// How long a silent trainer goes before its supervisor reports anyway, with
/// nothing to say. The reply is the only way a stop reaches a running stage,
/// and the stages that most need one are silent: waiting at an outer sync for
/// a group that is gone, the survivor of a failed job held its card for eight
/// minutes and then trained on alone (2026-09-29).
pub(crate) const PROGRESS_KEEPALIVE: Duration = Duration::from_secs(30);
/// What a failed POST may hold on to for the next attempt. Bounded, because a
/// long outage must not grow the supervisor without limit, and bounded well
/// under the orchestrator's own per-request cap so a carried-over batch is
/// never refused for being too big.
pub(crate) const PROGRESS_CARRY: usize = 256;
/// The least time between two reports sent for a piece of an answer. A first
/// stage on a fast card makes a pass in under 10 ms, and a report a pass
/// passed the 6,000 a minute a machine may send; the rest of that minute was
/// refused, and the tokens with it (I15). Twenty is 50 a second at most, half
/// the ceiling, for 20 ms more before a client sees a piece.
pub(crate) const SPOKEN_GAP: Duration = Duration::from_millis(20);

/// The trainer a reporter speaks for: how to stop it, whether it has gone, and
/// where a served one is told its client hung up.
pub(crate) struct Running {
    pub(crate) pid: u32,
    pub(crate) gone: Arc<AtomicBool>,
    pub(crate) ended: Arc<AtomicBool>,
    pub(crate) inbox: Option<PathBuf>,
}

/// Batch trainer events and POST them, on a thread of its own.
///
/// Returns None when there is no orchestrator to report to, which is the normal
/// case for a manual run: the trainer still prints, nothing is forwarded.
pub(crate) fn spawn_reporter(
    rx: mpsc::Receiver<serde_json::Value>,
    base: &str,
    node_id: &str,
    tier: u8,
    job_id: &str,
    trainer: Running,
) -> Option<thread::JoinHandle<()>> {
    let Running { pid, gone, ended, inbox } = trainer;
    let c = match client::Client::new(base, node_id, tier, data_port()) {
        Ok(c) => c,
        Err(e) => {
            warn!("  not reporting progress: {e}");
            return None;
        }
    };
    let job_id = job_id.to_string();
    Some(thread::spawn(move || {
        let mut batch: Vec<serde_json::Value> = Vec::new();
        let mut sent_at = Instant::now();
        let mut stopping = false;
        // How many progress replies running said this machine holds no stage (W27).
        let mut released = 0u32;
        loop {
            // A piece of an answer somebody is reading goes now. Whatever else
            // arrived while the last report was in flight goes with it, so a
            // fast model sends several tokens a report rather than queueing
            // reports behind each other.
            let mut urgent = false;
            match rx.recv_timeout(PROGRESS_FLUSH) {
                Ok(v) => {
                    urgent = spoken(&v);
                    batch.push(v);
                    while batch.len() < PROGRESS_BATCH {
                        match rx.try_recv() {
                            Ok(v) => {
                                urgent |= spoken(&v);
                                batch.push(v);
                            }
                            Err(_) => break,
                        }
                    }
                    if urgent {
                        gather_until(&rx, &mut batch, sent_at + SPOKEN_GAP);
                    }
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                // The trainer's stdout closed. Send what is left and stop.
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    send_last(
                        &mut batch,
                        |b| {
                            let _ = flush(&c, &job_id, b);
                        },
                        SYNC_WAIT,
                        Duration::from_secs(1),
                        shutting_down,
                    );
                    return;
                }
            }
            // The machine is going down. This thread is the only one that can
            // act on it while a trainer is running: the agent loop is blocked
            // reading the trainer's stdout, and stopping the trainer is what
            // unblocks it. Checked before the flush, so a shutdown does not
            // wait on a reply that may not come.
            if shutting_down() && !stopping {
                stopping = true;
                stop_trainer(pid, &job_id, &gone, "the machine is shutting down");
            }
            if urgent || should_flush(batch.len(), sent_at.elapsed()) {
                let reply = flush(&c, &job_id, &mut batch);
                if let Some(dir) = &inbox {
                    mark_dropped(dir, &reply.dropped);
                }
                // The reply is where a cancel arrives: nothing is pushed to a
                // stage that is training, because its supervisor is blocked
                // reading stdout and polls for nothing.
                // Failed as well as cancelled: a job fails when one of its
                // stages does, and every other stage is then working for
                // nothing on a card somebody else could use.
                // Dropped from the job while it trained (W27): a group that
                // missed its syncs through an outage, a re-plan without it.
                // Nothing it computes counts, and a trainer left to it ran on
                // until something else stopped it (netns_pilot's week). Twice
                // running, so one answer from a coordinator mid-restart is not
                // enough; the agent loop then asks for work, and the pool
                // assigns it again if it has a place for it.
                if went_on_without(&reply, &mut released) && !stopping {
                    stopping = true;
                    status::told("released");
                    ended.store(true, Ordering::Relaxed);
                    stop_trainer(pid, &job_id, &gone, "the pool went on without this machine");
                }
                // Asleep or rejected, the job has no stage running anywhere:
                // what this trainer computes is for a plan that is gone. Only
                // a trainer nobody else could stop is still here, one hung in
                // the driver that says nothing (BACKLOG D28).
                if put_away(&reply.state) && !stopping {
                    stopping = true;
                    status::told("released");
                    ended.store(true, Ordering::Relaxed);
                    stop_trainer(pid, &job_id, &gone, &format!("the job is {} at the orchestrator", reply.state));
                }
                if (reply.state == "cancelled" || reply.state == "failed") && !stopping {
                    stopping = true;
                    status::told(&reply.state);
                    ended.store(true, Ordering::Relaxed);
                    stop_trainer(pid, &job_id, &gone, &format!("the job is {} at the orchestrator", reply.state));
                }
                // And where a loss-spike rollback arrives, for the same reason.
                // Stopping is the whole action: the agent loop then asks for an
                // assignment, which carries the rewound resume step and the
                // windows to skip. Nothing here decides either.
                if reply.restart_at > assignment::NO_RESTART && !stopping {
                    stopping = true;
                    status::told("rewound");
                    stop_trainer(
                        pid,
                        &job_id,
                        &gone,
                        &format!("rewinding to step {} after a loss spike", reply.restart_at),
                    );
                }
                sent_at = Instant::now();
            }
        }
    }))
}

/// Send what a trainer said last, once, or until it lands when it holds the
/// trainer's `done` or `error` (W9). A stage is done at the orchestrator only
/// through that event, so one lost to a blip at the end of a job left the job
/// running for good: on a shaped 5 Mbit uplink the last POST went out while the
/// final checkpoint filled the link (2026-11-03). Tries for `wait` at most,
/// further apart each time, and not past a shutdown.
pub(crate) fn send_last(
    batch: &mut Vec<serde_json::Value>,
    mut send: impl FnMut(&mut Vec<serde_json::Value>),
    wait: Duration,
    first_pause: Duration,
    stopping: impl Fn() -> bool,
) {
    let last_words = |b: &[serde_json::Value]| {
        b.iter().any(|v| matches!(v.get("event").and_then(|e| e.as_str()), Some("done" | "error")))
    };
    let until = Instant::now() + wait;
    let mut pause = first_pause;
    while !batch.is_empty() {
        send(batch);
        if batch.is_empty() || !last_words(batch) || stopping() || Instant::now() + pause > until {
            return;
        }
        thread::sleep(pause);
        pause = (pause * 2).min(Duration::from_secs(30));
    }
}

/// Whether to send now.
///
/// The deadline runs from the last *send*, not from the last event received. A
/// receive timeout looks like it does the same job and does not: a step every
/// half second resets it forever, so a run reported nothing at all until it
/// filled a batch of 64, which is half a minute of a dashboard showing a job
/// that had been training the whole time.
pub(crate) fn should_flush(pending: usize, since_sent: Duration) -> bool {
    (pending > 0 && (pending >= PROGRESS_BATCH || since_sent >= PROGRESS_FLUSH)) || since_sent >= PROGRESS_KEEPALIVE
}

/// Kill a trainer that reported an error and then would not leave.
///
/// A dead peer is the ordinary way a stage fails, and the stage that notices
/// re-raises after reporting it. When that does not actually end the process,
/// nothing else will: the supervisor is blocked reading a pipe that stays open
/// because the process is still there, so it never reaches `wait`, and the card
/// stays occupied by a run the orchestrator has already given up on and
/// re-planned - possibly onto this very machine.
pub(crate) fn arm_watchdog(pid: u32, job_id: String, gone: Arc<AtomicBool>) {
    thread::spawn(move || {
        let deadline = Instant::now() + TRAINER_GRACE;
        while Instant::now() < deadline {
            if gone.load(Ordering::Relaxed) {
                return;
            }
            thread::sleep(Duration::from_millis(500));
        }
        if gone.load(Ordering::Relaxed) {
            return;
        }
        stop_trainer(
            pid,
            &job_id,
            &gone,
            &format!("trainer reported an error {}s ago and has not exited", TRAINER_GRACE.as_secs()),
        );
    });
}

/// Add to `batch` whatever arrives before `until`, up to a full batch.
pub(crate) fn gather_until(rx: &mpsc::Receiver<serde_json::Value>, batch: &mut Vec<serde_json::Value>, until: Instant) {
    while batch.len() < PROGRESS_BATCH {
        let left = until.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return;
        }
        match rx.recv_timeout(left) {
            Ok(v) => batch.push(v),
            Err(_) => return,
        }
    }
}

/// Send a batch, or keep it for the next attempt if the orchestrator is not
/// answering. Dropping the oldest costs resolution on a chart: the `done` event
/// carries the whole curve, so the end result is complete either way.
/// Whether the pool has said, twice running, that this machine holds no stage
/// of the job (W27). `seen` counts those answers; any other answer resets it,
/// and a report that did not arrive says nothing either way.
/// Whether the job a trainer reports on is put away: asleep or rejected, with
/// no stage running anywhere, so nothing the trainer computes counts.
pub(crate) fn put_away(state: &str) -> bool {
    matches!(state, "hibernating" | "rejected")
}

pub(crate) fn went_on_without(reply: &assignment::Reply, seen: &mut u32) -> bool {
    if reply.state == assignment::PLACED_AGAIN {
        return true;
    }
    if reply.state == assignment::NOT_A_STAGE {
        *seen += 1;
    } else if !reply.state.is_empty() {
        *seen = 0;
    }
    *seen >= 2
}

pub(crate) fn flush(c: &client::Client, job_id: &str, batch: &mut Vec<serde_json::Value>) -> assignment::Reply {
    match c.report_progress(job_id, batch) {
        Ok(reply) => {
            batch.clear();
            reply
        }
        Err(e) => {
            warn!("  progress: {e}");
            trim_kept(batch, PROGRESS_CARRY);
            assignment::Reply::default()
        }
    }
}

/// Keep `keep` of a batch that could not be sent: the oldest steps go first,
/// and a piece of an answer only when nothing else is left to drop, since a
/// lost one is a gap in the text somebody is reading, not a point on a chart.
pub(crate) fn trim_kept(batch: &mut Vec<serde_json::Value>, keep: usize) {
    let mut over = batch.len().saturating_sub(keep);
    batch.retain(|v| {
        if over > 0 && !spoken(v) {
            over -= 1;
            return false;
        }
        true
    });
    if batch.len() > keep {
        batch.drain(..batch.len() - keep);
    }
}

/// Wait for `child`, killing it when `asked` says the agent is stopping: a
/// download is minutes, and a stop asked meanwhile must be one (W17).
pub(crate) fn wait_unless(child: &mut Child, asked: impl Fn() -> bool) -> Result<std::process::ExitStatus, String> {
    loop {
        if let Some(status) = child.try_wait().map_err(|e| e.to_string())? {
            return Ok(status);
        }
        if asked() {
            let _ = child.kill();
            let _ = child.wait();
            return Err("interrupted by shutdown".into());
        }
        thread::sleep(Duration::from_millis(200));
    }
}

/// Stop `pid` as a trainer is stopped once `asked` says the agent is
/// stopping, or once `until` passes, unless `gone` says it ended first. For a
/// child that holds the card and is waited on elsewhere: an eval, a
/// verifier, which nothing stopped before but their own end (W17, W18).
pub(crate) fn stop_when(
    pid: u32,
    job_id: &str,
    gone: &Arc<AtomicBool>,
    until: Option<Instant>,
    asked: impl Fn() -> bool + Send + 'static,
) {
    let (job_id, gone) = (job_id.to_string(), Arc::clone(gone));
    thread::spawn(move || {
        while !gone.load(Ordering::Relaxed) {
            let late = until.is_some_and(|u| Instant::now() >= u);
            if late || asked() {
                stop_trainer(pid, &job_id, &gone, if late { "past its deadline" } else { "the agent is stopping" });
                return;
            }
            thread::sleep(Duration::from_millis(200));
        }
    });
}

/// Stop a trainer that started after this machine had yielded (W4), from a
/// thread of its own as the guard's watch does: this one goes on to read the
/// trainer's output, which is what lets it leave.
pub(crate) fn stop_yielded(pid: u32, job_id: &str, gone: &Arc<AtomicBool>) {
    let (job_id, gone) = (job_id.to_string(), Arc::clone(gone));
    thread::spawn(move || stop_trainer(pid, &job_id, &gone, "D18 yield (before it started)"));
}

/// Ask the trainer to stop, and insist if it will not.
///
/// TERM first, always. SIGKILL on a process holding a CUDA context can leave
/// the card needing a reset - `nvidia-smi -q` then says "GPU requires reset",
/// `torch.cuda.is_available()` goes false while the device is still listed, and
/// nothing short of root fixes it. That happened to this pool.
///
/// Where there is no TERM to send (Windows) the trainer is asked by a file it
/// watches for (`daemon/utils/stop.py`), which it takes as that signal.
pub(crate) fn stop_trainer(pid: u32, job_id: &str, gone: &Arc<AtomicBool>, why: &str) {
    stop_trainer_within(pid, job_id, gone, why, TRAINER_TERM_GRACE, TRAINER_KILL_GRACE, |why| {
        if let Some(g) = GUARDS.get() {
            g.mark_gpu_fault(why);
        }
    });
}

/// `stop_trainer`, with its two waits and what to do about a trainer that
/// outlives SIGKILL passed in, so a test can see the whole of it in a second.
pub(crate) fn stop_trainer_within(
    pid: u32,
    job_id: &str,
    gone: &Arc<AtomicBool>,
    why: &str,
    term_grace: Duration,
    kill_grace: Duration,
    unkillable: impl FnOnce(&str),
) {
    warn!("  {job_id}: {why}; asking {pid} to stop");
    #[cfg(unix)]
    let _ = Command::new("kill").args(["-TERM", &pid.to_string()]).status();
    #[cfg(not(unix))]
    let _ = std::fs::write(stop_file(job_id), b"");
    if gone_within(gone, term_grace) {
        return;
    }
    error!("  {job_id}: {pid} ignored SIGTERM; killing it, the card may need a reset");
    #[cfg(unix)]
    let _ = Command::new("kill").args(["-9", &pid.to_string()]).status();
    #[cfg(not(unix))]
    let _ = Command::new("taskkill").args(["/F", "/PID", &pid.to_string()]).status();
    // W30. A process the kernel will not let go of holds its output open, so
    // the agent waiting on it is blocked for good while its heartbeats go on,
    // and the pool goes on offering it work. Only the card's own state can do
    // that to a trainer; the machine steps aside and says it needs a reboot.
    if gone_within(gone, kill_grace) || !still_running(pid) {
        return;
    }
    let why = format!("trainer {pid} outlived SIGKILL for {}s", kill_grace.as_secs());
    error!("  {job_id}: {why}; this machine needs a reboot");
    unkillable(&why);
}

/// Whether `gone` says the trainer ended within `wait`.
pub(crate) fn gone_within(gone: &AtomicBool, wait: Duration) -> bool {
    let until = Instant::now() + wait;
    while Instant::now() < until {
        if gone.load(Ordering::Relaxed) {
            return true;
        }
        thread::sleep(Duration::from_millis(100.min(wait.as_millis() as u64).max(1)));
    }
    gone.load(Ordering::Relaxed)
}

/// Whether `pid` is still a live process: present and not a zombie. Only Linux
/// is asked; elsewhere a trainer that will not go is not judged.
pub(crate) fn still_running(pid: u32) -> bool {
    #[cfg(target_os = "linux")]
    {
        let Ok(stat) = std::fs::read_to_string(format!("/proc/{pid}/stat")) else {
            return false;
        };
        // `pid (comm) S ...`: the state follows the last `)`, as comm may hold one.
        stat.rsplit_once(')').and_then(|(_, rest)| rest.split_whitespace().next()).is_some_and(|s| s != "Z" && s != "X")
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = pid;
        false
    }
}

/// The file whose appearing asks a job's trainer on this machine to stop.
/// Named to every trainer and made only where there is no signal to send.
pub(crate) fn stop_file(job_id: &str) -> PathBuf {
    home().join(format!("stop-{job_id}"))
}

/// Where a generate job's spec is left for its trainer, which reads it at start.
pub(crate) fn generate_file(job_id: &str) -> PathBuf {
    home().join(format!("generate-{job_id}.json"))
}

/// Translate one link into the trainer's flags. A link that is neither answered
/// nor dialled is a planning bug, and saying so here beats a stage that quietly
/// waits forever.
pub(crate) fn add_link(cmd: &mut Command, side: &str, link: Option<&assignment::Link>) -> Result<(), String> {
    let Some(link) = link else { return Ok(()) };
    match (&link.listen_port, &link.dial) {
        (Some(port), None) => {
            cmd.arg(format!("--{side}-listen")).arg(port.to_string());
        }
        (None, Some(addr)) => {
            // Every candidate, cable first, with this machine's zones on the
            // link-local ones. Falls back to the single address when there are
            // no candidates (an older orchestrator) or none dialable from here.
            let locals = netif::locals();
            let zones = netif::zones_from(&locals);
            let list = netif::dial_list(&link.candidates, &zones, |ip| netif::egress_kind(ip, &locals))
                .unwrap_or_else(|| addr.clone());
            println!("  {side} candidates : {list}");
            cmd.arg(format!("--{side}-dial")).arg(list);
        }
        _ => return Err(format!("{side} link is neither answered nor dialled")),
    }
    Ok(())
}

/// Checks this machine could not complete, and when each may be tried again
/// (D20). One was asked again on every idle poll, and each try fetched the
/// claim's weights and loaded the model: eleven tries of one claim in seven
/// minutes of `netns_chaos.py` 9, for an argument the verifier never got.
#[derive(Default)]
pub(crate) struct Unfinished {
    tries: std::collections::HashMap<String, (Instant, u32)>,
}

/// The first wait after a check could not be completed; it doubles to the cap.
pub(crate) const UNFINISHED_FIRST: Duration = Duration::from_secs(5 * 60);
pub(crate) const UNFINISHED_CAP: Duration = Duration::from_secs(60 * 60);

impl Unfinished {
    fn key(ch: &client::Challenge) -> String {
        format!("{}/{}/{}/{}", ch.job_id, ch.node_id, ch.step, ch.microbatch)
    }

    /// Whether `ch` may be tried at `now`: never tried, or its wait is over.
    pub(crate) fn due(&self, ch: &client::Challenge, now: Instant) -> bool {
        self.tries.get(&Self::key(ch)).is_none_or(|(after, _)| now >= *after)
    }

    /// `ch` could not be completed at `now`. How long until it is tried again.
    pub(crate) fn failed(&mut self, ch: &client::Challenge, now: Instant) -> Duration {
        let tries = self.tries.get(&Self::key(ch)).map_or(0, |(_, n)| *n);
        let wait = UNFINISHED_FIRST.saturating_mul(1 << tries.min(4)).min(UNFINISHED_CAP);
        self.tries.insert(Self::key(ch), (now + wait, tries + 1));
        wait
    }

    pub(crate) fn done(&mut self, ch: &client::Challenge) {
        self.tries.remove(&Self::key(ch));
    }
}

/// Which trainer lines this agent's own output repeats.
///
/// Under the desktop app that output is `agent.log`, emptied only when the
/// agent starts, and every line was repeated: one per step and one per token
/// served, which fills a disk in a week-long job (W21). Every event is
/// forwarded to the pool whether repeated or not; this is only the log.
#[derive(Default)]
pub(crate) struct Echo {
    step_at: Option<Instant>,
}

/// Steps repeated in the log at most this often.
pub(crate) const ECHO_STEP_EVERY: Duration = Duration::from_secs(30);

impl Echo {
    pub(crate) fn wants(&mut self, line: &str, now: Instant) -> bool {
        #[derive(serde::Deserialize)]
        struct Said<'a> {
            event: Option<&'a str>,
        }
        match serde_json::from_str::<Said>(line).ok().and_then(|s| s.event) {
            Some("token") => false,
            Some("step") => {
                let due = self.step_at.is_none_or(|at| now.duration_since(at) >= ECHO_STEP_EVERY);
                if due {
                    self.step_at = Some(now);
                }
                due
            }
            _ => true,
        }
    }
}

/// The trainer's stdout as lines, decoded so that a byte that is not UTF-8
/// costs one replacement character and not the run.
///
/// `lines()` fails on such a byte, and the `?` on it returned from
/// `launch_trainer` before the trainer was stopped, the card released or the
/// child waited: the trainer kept the GPU and blocked once its pipe filled,
/// and the guard took this machine for one still training for the rest of
/// the agent's life (W11). Python's piped stdout is cp1252 on Windows. A read
/// that fails ends the lines, and the caller goes on to wait the child.
pub(crate) fn trainer_lines(out: impl Read) -> impl Iterator<Item = String> {
    BufReader::new(out).split(b'\n').map_while(|chunk| match chunk {
        Ok(mut bytes) => {
            if bytes.last() == Some(&b'\r') {
                bytes.pop();
            }
            Some(String::from_utf8_lossy(&bytes).into_owned())
        }
        Err(e) => {
            eprintln!("  reading trainer output: {e}");
            None
        }
    })
}

#[cfg(test)]
mod unfinished_tests {
    use super::*;

    #[test]
    fn a_stage_is_let_go_only_when_the_pool_says_so_twice_running() {
        let said = |state: &str| assignment::Reply { state: state.into(), ..Default::default() };
        let mut seen = 0;
        assert!(!went_on_without(&said(assignment::NOT_A_STAGE), &mut seen));
        // A report that did not arrive says nothing either way.
        assert!(!went_on_without(&said(""), &mut seen));
        assert!(went_on_without(&said(assignment::NOT_A_STAGE), &mut seen));
        let mut seen = 0;
        went_on_without(&said(assignment::NOT_A_STAGE), &mut seen);
        assert!(!went_on_without(&said("running"), &mut seen), "the pool knows it again");
        assert!(!went_on_without(&said(assignment::NOT_A_STAGE), &mut seen));
        // Placed again (D102) is said only by a coordinator that holds the new
        // plan, never by one mid-restart: once is enough (D104).
        let mut seen = 0;
        assert!(went_on_without(&said(assignment::PLACED_AGAIN), &mut seen));
    }

    /// BACKLOG D28: a job put to sleep or rejected has no stage running, so a
    /// trainer still reporting on it is one nothing else stopped; a job
    /// planned, running or draining is the trainer's to go on with.
    #[test]
    fn a_trainer_of_a_job_put_away_is_stopped() {
        assert!(put_away("hibernating"));
        assert!(put_away("rejected"));
        for live in ["planned", "running", "draining", "", assignment::NOT_A_STAGE] {
            assert!(!put_away(live), "{live}");
        }
    }

    fn challenge(step: u32) -> client::Challenge {
        serde_json::from_value(serde_json::json!({
            "job_id": "j", "node_id": "lab-a", "step": step, "microbatch": 0,
            "layers": [0, 2], "indices": [1], "weights_at": 20, "count": 8,
            "model_name": "m", "microbatches": 1, "batch": 1, "seq_len": 8,
        }))
        .unwrap()
    }

    #[test]
    fn a_check_that_could_not_be_completed_waits_longer_each_time() {
        let mut u = Unfinished::default();
        let (ch, other, t0) = (challenge(40), challenge(80), Instant::now());
        assert!(u.due(&ch, t0));
        assert_eq!(u.failed(&ch, t0), UNFINISHED_FIRST);
        // Not on the next poll, five seconds on, and not for another claim.
        assert!(!u.due(&ch, t0 + Duration::from_secs(5)));
        assert!(u.due(&other, t0 + Duration::from_secs(5)));
        assert!(u.due(&ch, t0 + UNFINISHED_FIRST));
        assert_eq!(u.failed(&ch, t0), UNFINISHED_FIRST * 2);
        for _ in 0..8 {
            u.failed(&ch, t0);
        }
        assert_eq!(u.failed(&ch, t0), UNFINISHED_CAP);
        u.done(&ch);
        assert!(u.due(&ch, t0));
    }
}
