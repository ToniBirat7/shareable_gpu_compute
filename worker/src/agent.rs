//! The agent: finding the pool, the loop that registers, polls and runs what
//! it is given, and what it answers between jobs (split out of `main.rs`, W25).

use crate::*;

/// Where this machine's pool is, waited for.
///
/// A pool that does not answer may have lost its coordinator, and then the
/// machines that are up choose one of themselves. A machine that starts in
/// the middle of that takes part, as one that was already running does, and
/// goes where the pool went.
pub(crate) fn find_pool(joined: &pool::Joined) -> String {
    let mut watch = vote::Watch::new(&home());
    let mut said = false;
    loop {
        match pool::reachable(&home(), joined) {
            Ok(base) => return base,
            Err(why) if !said => {
                said = true;
                warn!(
                    "{why}\nWaiting for it, and for the machines of the pool to choose a coordinator if it has none."
                );
                status::raise(problems::say("pool-unreachable", &[]));
            }
            Err(_) => {}
        }
        watch.beat(false);
        thread::sleep(client::HEARTBEAT_INTERVAL);
    }
}

/// Whether anything listens at `base`'s host and port. Not whether it is a
/// pool: the first request says that, as it always did.
pub(crate) fn answers(base: &str) -> bool {
    use std::net::{SocketAddr, TcpStream};
    let Ok(url) = reqwest::Url::parse(base) else { return true };
    let (Some(host), Some(port)) = (url.host_str(), url.port_or_known_default()) else {
        return true;
    };
    let host = host.trim_start_matches('[').trim_end_matches(']');
    if let Some(at) = discovery::scoped(host, port) {
        return TcpStream::connect_timeout(&at, Duration::from_secs(3)).is_ok();
    }
    // Through hickory, never std: the static release core-dumped here on the
    // first pool named by hostname (`Cargo.toml`, the reqwest line).
    client::resolve_all(host)
        .into_iter()
        .any(|ip| TcpStream::connect_timeout(&SocketAddr::new(ip, port), Duration::from_secs(3)).is_ok())
}

/// The pool an administrator named (`DSCP_ORCHESTRATOR`), waited for.
///
/// It used to be asked once and the agent exit when it did not answer, so a
/// lab machine that booted before its coordinator, or a laptop taken home,
/// was restarted by its service every 30 s for as long as that lasted
/// (node-a at home, 2026-10-08: 18 restarts in 9 minutes). A machine that
/// joined by a link already waited (`find_pool`). False when the machine was
/// asked to stop while waiting.
pub(crate) fn wait_for(base: &str) -> bool {
    let mut said = false;
    while !answers(base) {
        if !said {
            said = true;
            warn!("{base} does not answer. Waiting for it.");
            status::raise(problems::say("pool-unreachable", &[]));
        }
        for _ in 0..client::HEARTBEAT_INTERVAL.as_secs() {
            if shutting_down() {
                return false;
            }
            thread::sleep(Duration::from_secs(1));
        }
    }
    if said {
        status::clear("pool-unreachable");
    }
    true
}

/// Whether this binary replaces itself with the pool's release: always, as a
/// release (D36: a machine on another version cannot take work at all), and
/// never as a build of one's own, which a pool's release would overwrite.
/// `DSCP_ALIGN=0|1` says otherwise.
pub(crate) fn aligns() -> bool {
    match std::env::var("DSCP_ALIGN").as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        _ => !cfg!(debug_assertions),
    }
}

/// Become the release the pool runs (4.7): fetched from its coordinator,
/// checked against the key compiled in, put in place of this binary and
/// started in place of this process with the same arguments. Returns only
/// when it did not, saying why.
pub(crate) fn align_to(base: &str, version: &str) -> String {
    if !aligns() {
        return format!("not aligning to {version} by itself: this is a build of its own (DSCP_ALIGN=1 to)");
    }
    // Once per version: a release that, started, still is not what the pool
    // runs is not fetched again and again.
    if std::env::var("DSCP_ALIGNED_TO").ok().as_deref() == Some(version) {
        return format!("aligned to the pool's release once already and still not {version}");
    }
    println!("  the pool runs {version}; aligning this machine to it");
    let exe = match release::align(base, version) {
        Ok(exe) => exe,
        Err(e) => return format!("could not align to {version}: {e}"),
    };
    println!("  aligned to {version}; starting again as it");
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        let e = Command::new(&exe)
            .args(std::env::args_os().skip(1))
            .env("DSCP_ALIGNED_TO", version)
            .env("DSCP_ALIGNED_FROM", env!("CARGO_PKG_VERSION"))
            .exec();
        format!("aligned to {version}, and could not start it ({e}); start the agent again")
    }
    #[cfg(not(unix))]
    {
        // No exec here: the release starts beside this one, outside its job,
        // and this one ends. Aligning happens before work or while idle, so
        // nothing it runs is stopped by that. It answers to the pid this one
        // was started as (`started_as`), which the app that started it asks.
        let mut cmd = Command::new(&exe);
        cmd.args(std::env::args_os().skip(1))
            .env("DSCP_ALIGNED_TO", version)
            .env("DSCP_ALIGNED_FROM", env!("CARGO_PKG_VERSION"))
            .env("DSCP_STARTED_AS", started_as().to_string());
        // Only outside the job: inside it, this one ending would end it too.
        match lifetime::outside_job(&mut cmd) {
            Ok(_) => {
                println!("  started again as {version}");
                std::process::exit(0)
            }
            Err(e) => format!("aligned to {version}, and could not start it ({e}); start the agent again"),
        }
    }
}

/// Registers, heartbeats on a background thread, then polls for an assignment
/// and launches the trainer against it. Polling rather than being pushed to: a
/// worker knows when it is ready to ask, and the orchestrator does not have to
/// hold a connection open to every laptop on campus.
pub(crate) fn agent() -> Result<(), String> {
    // Where the pool is (D36). What an administrator set in the environment
    // first, which is how an imaged lab fleet is told; then the pool this
    // machine joined, at whichever of its addresses proves to be that pool.
    let joined = pool::load(&home());
    // The same folders on every machine, before anything is put in one (D37).
    storage::ensure(&home())?;
    // On Windows, whatever this agent starts ends with it (`lifetime.rs`).
    lifetime::hold_children();
    if let Some(why) = host::card_missing() {
        return Err(why);
    }
    // A Mac has no NVIDIA card to lend (D40): it holds a pool or chats, and an
    // agent there would register a machine no job can use.
    if cfg!(target_os = "macos") {
        return Err(problems::say("no-nvidia-here", &[]).lines());
    }
    // A machine that took its pool over runs the pool's coordinator from its
    // agent, so after a reboot it is this that starts it again.
    if let (Err(_), Some(j)) = (std::env::var("DSCP_ORCHESTRATOR"), &joined) {
        vote::resume(&home(), j);
    }
    let named = std::env::var("DSCP_ORCHESTRATOR").is_ok();
    let base = match (std::env::var("DSCP_ORCHESTRATOR"), &joined) {
        (Ok(base), _) => base,
        (Err(_), Some(j)) => find_pool(j),
        (Err(_), None) => return Err(pool::not_joined("there is no pool for this machine to lend its card to")),
    };
    let node_id = std::env::var("DSCP_NODE_ID")
        .ok()
        .or_else(|| joined.as_ref().map(|j| j.node_id.clone()))
        .unwrap_or_else(pool::hostname);
    // Tier is declared, not detected. Whether a machine is departmental
    // infrastructure or somebody's laptop is an administrative fact (D16), and
    // guessing it from hardware would put a student's laptop in the anchor set.
    // For a machine that joined by invitation the pool's owner declared it.
    let tier: u8 = std::env::var("DSCP_TIER")
        .ok()
        .and_then(|t| t.parse().ok())
        .or_else(|| joined.as_ref().map(|j| j.tier))
        .unwrap_or(2);

    let facts = host::probe_host();
    println!("=== dscp-worker agent ===");
    println!("  orchestrator     : {base}");
    println!("  node_id          : {node_id}");
    println!("  tier             : {tier}");
    println!("  gpu              : {} {}", facts.gpu_name, facts.compute_capability);
    println!("  vram free        : {:.2} GB of {:.2}", facts.vram_free_gb, facts.vram_total_gb);
    println!("  reachable at     : {}", client::local_address_towards(&base));
    for e in netif::endpoints() {
        let speed = if e.mbps > 0 { format!(" {} Mb/s", e.mbps) } else { String::new() };
        println!("  interface        : {:<8} {} ({}){speed}", e.kind, e.addr, e.iface);
    }
    let mut published = status::Status::new(&node_id, &base, tier);
    published.gpu_name = facts.gpu_name.clone();
    published.vram_total_gb = facts.vram_total_gb;
    published.vram_free_gb = facts.vram_free_gb;
    published.interfaces = netif::endpoints();
    status::start(&home(), published);
    println!("  status           : {}", status::file(&home()).display());

    watch_for_shutdown();
    // On first need (4.4): a machine with no runtime installs one before it
    // joins, rather than joining and failing at its first job. Said where the
    // app and `status` look, since it is minutes of downloading.
    // `DSCP_PROVISION=0` is a home whose runtime is somebody else's to place:
    // the tests, whose agents never train.
    let stale = if python_path().exists() { runtime_stale(&python_path()) } else { None };
    if let Some(why) = &stale {
        println!("  runtime          : {why}; building the pinned one beside it");
    }
    let mut failures = 0;
    while (!python_path().exists() || stale.is_some()) && std::env::var("DSCP_PROVISION").as_deref() != Ok("0") {
        status::raise(problems::say("runtime-building", &[]));
        // pip writes nothing to the status for minutes, and the app takes an
        // agent that has not written for 75 s for a dead one.
        let done = AtomicBool::new(false);
        let built = thread::scope(|scope| {
            scope.spawn(|| {
                while !done.load(Ordering::Relaxed) {
                    for _ in 0..20 {
                        if done.load(Ordering::Relaxed) {
                            return;
                        }
                        thread::sleep(Duration::from_secs(1));
                    }
                    status::touch();
                }
            });
            let built = provision_from(Some(&base));
            done.store(true, Ordering::Relaxed);
            built
        });
        status::built();
        status::clear("runtime-building");
        if let Err(e) = built {
            // Asked to stop part-way is not a build that failed; the next start
            // builds again from the cache.
            if shutting_down() {
                status::update(|s| s.stopped = true);
                return Ok(());
            }
            // A runtime that only lags the pins still trains: dropping out of
            // the pool over a rebuild that could not finish, a full disk or a
            // dropped download, would be worse than training on it (S13).
            if let Some(have) = &stale {
                status::raise(problems::say("runtime-behind", &[("have", have), ("why", &e)]));
                break;
            }
            failures += 1;
            let wait = build_backoff(failures);
            error!("  runtime build failed ({e}); trying again in {} min", wait.as_secs() / 60);
            match runtime_room(disk_free_gb(&home().join("runtime")).map(|(free, _)| free)) {
                Some(short) => {
                    status::clear("runtime-failed");
                    status::raise(short);
                }
                None => {
                    let why = format!("{e}; it tries again in {} min", wait.as_secs() / 60);
                    status::clear("runtime-no-room");
                    status::raise(problems::say("runtime-failed", &[("why", &why)]));
                }
            }
            for second in 1..=wait.as_secs() {
                if shutting_down() {
                    status::update(|s| s.stopped = true);
                    return Ok(());
                }
                thread::sleep(Duration::from_secs(1));
                if second % 20 == 0 {
                    status::touch();
                }
            }
            continue;
        }
        status::clear("runtime-failed");
        status::clear("runtime-no-room");
        status::clear("runtime-behind");
        break;
    }
    if named && !wait_for(&base) {
        return Ok(());
    }
    let mut c = client::Client::new(&base, &node_id, tier, data_port())?;

    // D24. The key first, then registration, because the registration carries
    // the `device_id` and a session that opens without one belongs to a label
    // rather than to this laptop.
    //
    // **Best effort, and it has to be.** An orchestrator too old for the route,
    // or a pool that has not turned identity on, leaves this empty and
    // everything downstream behaves exactly as it did. A worker that refused to
    // start because it could not enrol would be a worker that stops a running
    // fleet on upgrade, which is the opposite of what device identity is for.
    let mut device_id = String::new();
    match identity::Identity::load_or_create(&home()) {
        Ok(me) => {
            // Resume first, enrol second. A machine that has been here before
            // proves its key rather than presenting the pool's shared secret,
            // which is the difference between "this laptop is back" and "some
            // machine that knows the password has appeared". Enrolment is the
            // fallback, and on first run it is the only path.
            let signer = |msg: &[u8]| me.sign_hex(msg);
            match c.resume_device(&me.device_id, signer) {
                Ok(_) => {
                    println!("  device           : {} (resumed)", me.device_id);
                    device_id = me.device_id.clone();
                }
                Err(_) => {
                    let hw = identity::probe_hardware(facts.gpu_uuid.clone());
                    let print = identity::fingerprint(&hw);
                    match c.enrol_device(
                        &me.public_key_hex(),
                        &print,
                        facts.gpu_name.clone(),
                        (facts.vram_total_gb * 1000.0) as u64,
                    ) {
                        Ok(got) => {
                            println!(
                                "  device           : {} ({})",
                                got.device_id,
                                if got.new { "enrolled" } else { "known" },
                            );
                            device_id = got.device_id.clone();
                        }
                        Err(why) => println!("  device           : not enrolled ({why})"),
                    }
                }
            }
        }
        Err(why) => println!("  device           : no key ({why})"),
    }

    status::update(|s| s.device_id = device_id.clone());
    c.register()
        .map_err(|e| match client::pool_runs() {
            // Before any work, so nothing is running that a restart would stop.
            Some(v) => format!("{e}\n  {}", align_to(&c.base(), &v)),
            None => e,
        })
        .map_err(|e| {
            // `register` has said what is wrong where the owner looks, not only
            // in a service's log: a machine the pool will not take is otherwise
            // just "not connected".
            if status::problems().iter().any(|p| p.code == "device-refused") {
                // Said already, and it is not that the pool forgot.
                e
            } else if joined.is_some() && device_id.is_empty() {
                // Its key was refused and it holds nothing else to present.
                let p = problems::say("pool-forgot", &[]);
                let said = format!("{e}\n{}", p.lines());
                status::clear("register-refused");
                status::raise(p);
                said
            } else {
                e
            }
        })?;
    println!("  registered");
    status::update(|s| {
        s.connected = true;
        s.last_contact = status::now();
    });
    // Before the first assignment, so no stage of this machine is running.
    for job in sweep_ended(&home().join("adapters"), |job| c.job_state(job)) {
        println!("  cleared          : what {job} left here (it ended while this machine was off)");
    }
    // Always on while the worker is: a peer probes whenever *it* is idle, which
    // is not a moment this machine chooses.
    let listening = match probe::serve(probe_port(), node_id.clone()) {
        Ok(()) => {
            println!("  link probes      : answered on {}", probe_port());
            true
        }
        Err(e) => {
            warn!("  link probes      : cannot listen on {} ({e}); peers will not measure us", probe_port());
            false
        }
    };
    let probing = Arc::new(AtomicBool::new(false));
    let mut last_probe: Option<Instant> = None;
    let mut unfinished = Unfinished::default();

    let poller = client::Client::new(&base, &node_id, tier, data_port())?.with_device(&device_id);
    // D18's guards (#35). Started before the first assignment poll, so a
    // machine that is already on battery or already running a game never takes
    // a job it would have to abandon four seconds later.
    // The owner's pause is one more guard signal (D31), so it stops a trainer,
    // tells the orchestrator and shows on the dashboard exactly as a battery
    // yield does.
    watch_storage();
    watch_seal();
    let guards = Arc::new(guard::Guard::from_env(tier).with_pause_file(status::pause_file(&home())));
    let _ = GUARDS.set(Arc::clone(&guards));
    watch_reach(base.clone(), node_id.clone(), tier, listening, Arc::clone(&guards));
    // A machine that joined a pool takes part in choosing who coordinates it
    // when its coordinator falls silent (D37).
    let watch = joined.as_ref().map(|_| vote::Watch::new(&home()));
    let _beat = c.spawn_heartbeat(Arc::clone(&guards), home().join("data").join("replica"), watch);
    println!("  heartbeating every {}s", client::HEARTBEAT_INTERVAL.as_secs());
    if guards.enabled() {
        let on = guards.active();
        println!("  guards           : {}", if on.is_empty() { "none enabled".to_string() } else { on.join(", ") },);
        let announcer = client::Client::new(&base, &node_id, tier, data_port())?;
        let _watch = Arc::clone(&guards).watch(
            // On the edge, not on the next 30 s beat. A yield is only worth
            // more than a silent departure if it arrives before the departure.
            move |v| {
                // Say which signal, and say it here. The verdict used to reach
                // the orchestrator over the heartbeat and be logged nowhere, so
                // a machine that yielded read as `yielded` on the dashboard and
                // as nothing at all in its own log - and a job dropped for it
                // was unattributable after the fact. Cost an afternoon.
                if v.yielded {
                    warn!("  guard yielded: {}", v.reason);
                } else {
                    println!("  guard released: back in the pool");
                }
                status::update(|s| {
                    s.yielded = v.yielded;
                    s.yield_reason = v.reason.clone();
                });
                if let Err(e) = announcer.heartbeat(Some(v)) {
                    warn!("  could not report the yield: {e}");
                }
            },
            stop_trainer,
        );
    } else {
        println!("  guards           : off (DSCP_GUARD=0)");
    }
    let requests = client::Client::new(&base, &node_id, tier, data_port())?;
    thread::spawn(move || answer_requests(&requests, &device_id));

    loop {
        // Asked to stop. Say so before going, because the alternative is the
        // orchestrator inferring it from silence - two missed heartbeats and a
        // stall clock, against one request. This is checked at the top rather
        // than only around the poll so it also catches the moment a trainer
        // this machine just stopped hands control back.
        if shutting_down() {
            println!("\n  shutting down; telling the orchestrator");
            status::update(|s| s.stopped = true);
            match poller.detach("shutdown") {
                Ok(()) => println!("  detached"),
                // Not an error worth exiting differently for. The pool finds
                // out the slow way, which is how it always found out.
                Err(e) => warn!("  could not say goodbye: {e}"),
            }
            return Ok(());
        }
        // The app asked to free the disk (F22). Here, between jobs, so no job
        // starts on a folder while it is being emptied; and before the guard,
        // so a paused machine can free its disk.
        if let Some(done) = storage::answer_clear(&home()) {
            let cleared = match done {
                Ok(bytes) => {
                    println!("  cleared {} of downloads for the desktop app", storage::human(bytes));
                    status::Cleared { bytes, error: String::new(), at: status::now() }
                }
                Err(e) => {
                    warn!("  the desktop app asked to free the disk: {e}");
                    status::Cleared { bytes: 0, error: e, at: status::now() }
                }
            };
            status::update(|s| s.cleared = Some(cleared));
            measure_storage();
        }
        // Stepped aside. Not polling at all is the point: the orchestrator has
        // been told, and asking for work we would immediately abandon would
        // churn a plan for nothing.
        // A card found unusable counts at once, not on the guard thread's next
        // sample: by then this loop has asked again and been handed the job.
        if guards.yielded() || guards.gpu_faulted() {
            std::thread::sleep(Duration::from_secs(5));
            continue;
        }
        match poller.assignment() {
            Ok(Some(assignment::WorkAssignment::Stage(a))) => {
                println!(
                    "\n  assigned {} layers [{}:{}] of {} ({}) as stage {} of {}",
                    a.job_id, a.layer_start, a.layer_end, a.model_name, a.dtype, a.stage_index, a.total_stages
                );
                let job = a.job_id.clone();
                // Stay in the loop. Returning here meant a machine served one
                // job and exited, so a department pool went idle after one job
                // per machine and somebody had to walk round restarting them.
                // A failed job is this job's problem, not the agent's: the
                // orchestrator has already been told by the forwarded error,
                // and the next job is a different question.
                // From here until this attempt is over, the load on this card
                // is ours - including the minute of provisioning and cold model
                // load before a trainer process exists. Without it a second
                // worker on the same machine reads our own start-up as foreign
                // GPU load and steps aside from a job it is half way into.
                guards.commit();
                status::update(|s| {
                    s.job = Some(status::Job {
                        job_id: a.job_id.clone(),
                        model: a.model_name.clone(),
                        mode: a.mode.clone(),
                        group: a.group_id,
                        stage: a.stage_index,
                        total_stages: a.total_stages,
                        layers: [a.layer_start, a.layer_end],
                        started_at: status::now(),
                    })
                });
                let outcome = launch_trainer(&a, &base, &node_id, tier, Some(&guards));
                status::ended(outcome.is_ok(), guards.yielded(), shutting_down());
                guards.uncommit();
                match outcome {
                    Ok(()) => println!("\n  {job} finished; waiting for the next"),
                    // A trainer this machine stopped on purpose exits on a
                    // signal, which is indistinguishable from a crash at this
                    // point. Reading "job failed" in journald for a laptop that
                    // was unplugged is how a working guard gets debugged as a
                    // bug.
                    Err(e) if guards.yielded() => println!(
                        "\n  {job} stopped: this machine yielded ({})\n                           waiting until the guards clear ({e})",
                        guards.verdict().map(|v| v.reason).unwrap_or_default(),
                    ),
                    // Stopped with the agent, as an evaluation is: the trainer
                    // exits on the signal it was sent, and the pool resumes
                    // the stage elsewhere (netns_pilot 2026-11-08 logged each
                    // planned shutdown as "failed").
                    Err(e) if shutting_down() => println!("\n  {job} stopped with the agent ({e})"),
                    Err(e) => {
                        error!("\n  {job} failed: {e}\n  waiting for the next");
                        if e.contains("No space left on device") || e.contains("os error 28") {
                            let free = disk_free_gb(&home()).map(|(f, _)| (f * 1e9) as u64).unwrap_or(0);
                            status::raise(problems::say("disk-low", &[("free", &storage::human(free))]));
                        }
                    }
                }
                // A job can outlast the orchestrator's memory of us, and the
                // heartbeat thread only reports - it does not re-register.
                if !shutting_down() {
                    if let Err(e) = poller.register() {
                        error!("  could not re-register after {job}: {e}");
                    }
                }
            }
            Ok(Some(assignment::WorkAssignment::Eval(e))) => {
                println!("\n  assigned evaluation of {} ({})", e.job_id, e.model_name);
                let job = e.job_id.clone();
                guards.commit();
                status::update(|s| {
                    s.job = Some(status::Job {
                        job_id: e.job_id.clone(),
                        model: e.model_name.clone(),
                        mode: "eval".into(),
                        group: 0,
                        stage: 0,
                        total_stages: 1,
                        layers: [0, 0],
                        started_at: status::now(),
                    })
                });
                let outcome = launch_eval(&e, &base, &node_id, tier, Some(&guards));
                status::ended(outcome.is_ok(), guards.yielded(), shutting_down());
                guards.uncommit();
                match outcome {
                    Ok(()) => println!("\n  {job} evaluation finished; waiting for the next"),
                    Err(e) if guards.yielded() => println!(
                        "\n  {job} eval stopped: this machine yielded ({})\n                           waiting until the guards clear ({e})",
                        guards.verdict().map(|v| v.reason).unwrap_or_default(),
                    ),
                    // Stopped with the agent: not a failure of the evaluation,
                    // which the pool gives to whoever asks next.
                    Err(e) if shutting_down() => println!("\n  {job} eval stopped with the agent ({e})"),
                    Err(e) => {
                        error!("\n  {job} evaluation failed: {e}\n  waiting for the next");
                        if let Err(post_err) = poller.post_job_eval_failed(&job, &e) {
                            error!("  could not report eval failure to coordinator: {post_err}");
                        }
                    }
                }
                if !shutting_down() {
                    if let Err(e) = poller.register() {
                        error!("  could not re-register after eval: {e}");
                    }
                }
            }
            Ok(None) => {
                // The coordinator came back on another version while this
                // machine was in the pool (its heartbeat registered again and
                // was turned away). Idle, so nothing is stopped by aligning.
                if let Some(v) = client::pool_runs() {
                    error!("  {}", align_to(&poller.base(), &v));
                }
                // Idle, so measure links. On its own thread: a round is a few
                // seconds per peer, and an assignment must not wait behind it.
                if last_probe.is_none_or(|t| t.elapsed() >= PROBE_EVERY) && !probing.swap(true, Ordering::SeqCst) {
                    last_probe = Some(Instant::now());
                    let (b, n, flag) = (base.clone(), node_id.clone(), Arc::clone(&probing));
                    thread::spawn(move || {
                        probe_round(&b, &n, tier);
                        flag.store(false, Ordering::SeqCst);
                    });
                }
                // Idle. Ask whether there is somebody's arithmetic to check
                // (#33). Tier 2 gets a 403 and `verification_work` reports it
                // as nothing to do, so a laptop does not log a refusal every
                // five seconds for doing exactly what D16 says it should.
                match poller.verification_work() {
                    Ok(Some(ch)) if !unfinished.due(&ch, Instant::now()) => {}
                    Ok(Some(ch)) => {
                        println!(
                            "\n  spot-checking {} step {} micro-batch {} of {}",
                            ch.node_id, ch.step, ch.microbatch, ch.job_id
                        );
                        // The check is GPU work of this agent's own: committed,
                        // or the guard reads it as somebody else's load and the
                        // machine yields to itself (W18).
                        guards.commit();
                        let checked = answer_challenge(&ch, &base, &node_id, tier, Some(&guards));
                        guards.uncommit();
                        if let Err(e) = checked {
                            // A check this machine could not run is not a
                            // finding about the node being checked. Saying so
                            // quietly beats leaving somebody to read "could not
                            // verify" as "did not verify".
                            let wait = unfinished.failed(&ch, Instant::now());
                            warn!("  spot-check not completed: {e}; asked again in {} min", wait.as_secs() / 60);
                        } else {
                            unfinished.done(&ch);
                        }
                    }
                    Ok(None) => {}
                    Err(e) => warn!("  could not ask for verification work: {e}"),
                }
            }
            Err(e) if e == "unregistered" => {
                warn!("  orchestrator forgot us; registering again");
                // Turned away for its version here, before the heartbeat was:
                // this poll is the more frequent of the two. Idle, as below.
                if let Err(e) = poller.register() {
                    let refused = status::problems().iter().any(|p| p.code == "device-refused");
                    let runs = client::pool_runs();
                    if register_ends_agent(runs.is_some(), refused) {
                        return Err(match runs {
                            Some(v) => format!("{e}\n  {}", align_to(&poller.base(), &v)),
                            None => e,
                        });
                    }
                    warn!("  could not register again ({e}); asking again at the next poll");
                }
            }
            Err(e) => warn!("  {e}"),
        }
        std::thread::sleep(Duration::from_secs(5));
    }
}

/// What ends the agent when registering again after "unregistered" failed:
/// only what another try cannot mend, another version or the owner refusing
/// this machine. Anything failing ended it (W16), and the commonest cause is a
/// coordinator restarting, unreachable or busy for a while; systemd starts the
/// agent again, the desktop app does not, and the laptop left the pool silently.
pub(crate) fn register_ends_agent(other_version: bool, refused: bool) -> bool {
    other_version || refused
}

/// How often the agent looks for a request from the desktop app.
pub(crate) const REQUEST_POLL: Duration = Duration::from_secs(1);

/// Answer what the desktop app asks through files in `DSCP_HOME` (D31).
///
/// Its own thread, because the main loop is inside `launch_trainer` for the
/// whole of a job, and "connect this browser" must work while the machine is
/// busy - that is exactly when somebody wants to watch it.
pub(crate) fn answer_requests(c: &client::Client, device_id: &str) {
    let request = status::pair_request(&home());
    loop {
        thread::sleep(REQUEST_POLL);
        if !request.exists() {
            continue;
        }
        let _ = std::fs::remove_file(&request);
        let got = if device_id.is_empty() {
            Err("this machine has no device identity yet, so it cannot be paired".to_string())
        } else {
            c.pairing_code(device_id)
        };
        match got {
            Ok((code, ttl)) => {
                println!("  pairing code {code} minted for the desktop app");
                status::update(|s| {
                    s.pairing = Some(status::Pairing { code, expires_at: status::now() + ttl });
                });
                status::clear("pairing-refused");
            }
            Err(e) => {
                warn!("  pairing: {e}");
                status::update(|s| s.pairing = None);
                status::raise(problems::say("pairing-refused", &[("why", &e)]));
            }
        }
    }
}

/// `dscp-worker pause` / `resume`: the owner's say, as the guard reads it.
pub(crate) fn set_paused(paused: bool) -> Result<(), String> {
    let file = status::pause_file(&home());
    if paused {
        std::fs::write(&file, b"").map_err(|e| format!("cannot write {}: {e}", file.display()))?;
        println!("sharing paused; a running job stops within a few seconds");
    } else {
        match std::fs::remove_file(&file) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(format!("cannot remove {}: {e}", file.display())),
        }
        println!("sharing resumed");
    }
    Ok(())
}

/// `dscp-worker status`: what the running agent last published.
pub(crate) fn show_status(json: bool) -> Result<(), String> {
    let path = status::file(&home());
    // A Mac never runs an agent (D40): what it is, and its pool if it holds one.
    if cfg!(target_os = "macos") && !path.exists() {
        let p = problems::say("no-nvidia-here", &[]);
        if json {
            println!("{}", serde_json::json!({ "problems": [p] }));
            return Ok(());
        }
        println!("{}", p.lines());
        if coordinator::answers_within(&home(), std::time::Duration::ZERO) {
            println!("\nA coordinator answers here: `dscp coordinator link` signs a browser in as its owner.");
        } else {
            println!("\nNo coordinator runs here.");
        }
        return Ok(());
    }
    let body = std::fs::read_to_string(&path)
        .map_err(|_| format!("no agent has run here ({} does not exist)", path.display()))?;
    if json {
        println!("{body}");
        return Ok(());
    }
    let v: serde_json::Value = serde_json::from_str(&body).map_err(|e| format!("{e}"))?;
    print!("{}", status_summary(&v, status::now()));
    // The same sentences the app and the page show, where a person reads them.
    for p in v["problems"].as_array().map(Vec::as_slice).unwrap_or_default() {
        let (sentence, remedy) = (p["sentence"].as_str().unwrap_or(""), p["remedy"].as_str().unwrap_or(""));
        println!("\n{sentence}");
        if !remedy.is_empty() {
            println!("  -> {remedy}");
        }
    }
    // Where this machine stands if the pool's coordinator were gone (D37).
    let roster = home().join("data").join("replica").join("roster.json");
    let pool_id = pool::load(&home()).map(|j| j.pool_id).unwrap_or_default();
    let node = v["node_id"].as_str().unwrap_or_default();
    match succession::place(&roster, node, &pool_id, status::now()) {
        Some(succession::Place { place: Some(n), of, word_until }) => {
            let nth = if n == 1 { "first".to_string() } else { format!("number {n}") };
            println!("\nIf the coordinator went, this machine would be {nth} of {of} to stand in.");
            match word_until {
                Some(until) => println!(
                    "The pool has said it may, for {} more day(s).",
                    until.saturating_sub(status::now()) / 86_400
                ),
                None => println!("It holds no word from the pool that it may, so it would not be followed."),
            }
        }
        Some(succession::Place { place: None, .. }) => println!(
            "\nThis machine could not stand in for the coordinator: it needs a port the pool \
             can open, a copy of the pool's state, and 5 GB free."
        ),
        None => {}
    }
    let age = status::now().saturating_sub(v["updated_at"].as_u64().unwrap_or(0));
    if v["state"] != "stopped" && age > 2 * client::HEARTBEAT_INTERVAL.as_secs() + 15 {
        println!("\n(last written {age}s ago; the agent is probably not running)");
    }
    Ok(())
}

/// What `status` prints of the agent's `status.json`: what it is doing, for whom
/// and on what, a line each. `status --json` is the document itself.
pub(crate) fn status_summary(v: &serde_json::Value, now: u64) -> String {
    let text = |k: &str| v[k].as_str().unwrap_or_default();
    let ago = |t: u64| if t == 0 { "never".to_string() } else { format!("{}s ago", now.saturating_sub(t)) };
    let mut out = String::from("=== dscp status ===\n");
    let mut line = |label: &str, value: String| out.push_str(&format!("  {label:<17}: {value}\n"));
    let state = match text("state") {
        "yielded" => format!("yielded ({})", text("yield_reason")),
        state => state.to_string(),
    };
    line("state", state);
    line("machine", format!("{} (tier {}), worker {}", text("node_id"), v["tier"], text("version")));
    let heard = ago(v["last_contact"].as_u64().unwrap_or(0));
    line(
        "pool",
        format!(
            "{}, {} {heard}",
            text("orchestrator"),
            if v["connected"] == true { "heard" } else { "lost, last heard" }
        ),
    );
    line(
        "gpu",
        format!(
            "{}, {:.1} of {:.1} GB free at start",
            text("gpu_name"),
            v["vram_free_gb"].as_f64().unwrap_or(0.0),
            v["vram_total_gb"].as_f64().unwrap_or(0.0)
        ),
    );
    let job = &v["job"];
    if job.is_object() {
        line(
            "job",
            format!(
                "{} {} {}, group {}, stage {} of {}, layers {}-{}",
                job["job_id"].as_str().unwrap_or_default(),
                job["model"].as_str().unwrap_or_default(),
                job["mode"].as_str().unwrap_or_default(),
                job["group"],
                job["stage"].as_u64().unwrap_or(0) + 1,
                job["total_stages"],
                job["layers"][0],
                job["layers"][1]
            ),
        );
    }
    let build = &v["runtime_build"];
    if build.is_object() {
        line(
            "runtime",
            format!(
                "building, step {} of {}: {}",
                build["step"],
                build["steps"],
                build["phase"].as_str().unwrap_or_default()
            ),
        );
    }
    out
}

/// Measure the link to every peer the orchestrator says is due, and report each.
///
/// Silent unless something was measured: a pool with nothing due asks every
/// minute, and a log line per empty answer would bury the ones that matter.
pub(crate) fn probe_round(base: &str, node_id: &str, tier: u8) {
    let Ok(c) = client::Client::new(base, node_id, tier, data_port()) else { return };
    let targets = match c.probe_targets() {
        Ok(t) => t,
        Err(e) => {
            warn!("  link probes: {e}");
            return;
        }
    };
    if targets.is_empty() {
        return;
    }
    let locals = netif::locals();
    let zones = netif::zones_from(&locals);
    for t in &targets {
        match probe::measure(node_id, t, &zones, |ip| netif::egress_kind(ip, &locals)) {
            Some(m) => {
                println!("  link to {:<12} {:>8.1} MB/s over {} ({})", m.dst, m.mb_s, m.via_kind, m.via_addr);
                if let Err(e) = c.record_link(&m) {
                    warn!("  {e}");
                }
            }
            None => {
                println!("  link to {:<12} no path answered as that peer; told the pool", t.node_id);
                if let Err(e) = c.record_unreached(&t.node_id) {
                    warn!("  {e}");
                }
            }
        }
    }
}

/// What this machine would advertise, and why. The first thing to run when a
/// cable is plugged in and the pool does not seem to use it.
pub(crate) fn show_network() -> Result<(), String> {
    let locals = netif::locals();
    println!("=== network interfaces ===");
    for l in &locals {
        println!(
            "  {:<18} {:<9} {:<8} {:>6} Mb/s  {}",
            l.name,
            format!("{:?}", l.kind).to_lowercase(),
            if l.usable { "up" } else { "no link" },
            l.mbps,
            l.addrs.iter().map(|a| a.to_string()).collect::<Vec<_>>().join(" "),
        );
    }
    println!("\n=== advertised to the pool ===");
    let eps = netif::endpoints_from(&locals);
    if eps.is_empty() {
        println!("  nothing: no usable interface");
    }
    for e in &eps {
        println!("  {:<8} {} ({})", e.kind, e.addr, e.iface);
    }
    let zones = netif::zones_from(&locals);
    println!("\n=== cables a link-local peer can be reached through ===");
    if zones.is_empty() {
        println!("  none. Plug a cable into both machines; no address setup is needed.");
    }
    for (idx, name) in zones {
        println!("  {name} (zone {idx})");
    }
    Ok(())
}

/// How long one spot-check may run: a model loaded and one micro-batch
/// recomputed, which is minutes on the slowest disk, never an hour.
pub(crate) const VERIFY_FOR: Duration = Duration::from_secs(30 * 60);

/// Answer one spot-check: recompute the micro-batch and report what it came to.
///
/// Run only when this machine has no assignment. A verifier is doing a full
/// forward over a stage's layers, which is real GPU work, and a machine that
/// stopped training to audit somebody else would be trading the pool's
/// throughput for its own honesty check.
///
/// Everything the trainer needs comes from the challenge rather than from this
/// machine's own idea of the job: the same shard, the same batch shape, the
/// same layer range, and the adapter as it was at the challenged step. A
/// verifier that used its own defaults would recompute a different micro-batch
/// and condemn a stage that did its work.
pub(crate) fn answer_challenge(
    ch: &client::Challenge,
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
        return Err(format!("no trainer at {}", script.display()));
    }

    let model_dir = local_model_dir(&ch.model_name);
    if !model_dir.exists() {
        // Not an error worth shouting about: a machine that has never held this
        // model has nothing to verify with, and fetching several gigabytes to
        // check one micro-batch is a worse trade than skipping it.
        return Err(format!("no local copy of {}; skipping this check", ch.model_name));
    }

    let c = client::Client::new(base, node_id, tier, data_port())?;
    // The weights that produced the claim. Named by the challenge rather than
    // taken from whatever is current, because the adapter moves every step.
    let adapter = home().join("adapters").join(format!("{}-verify-{}.safetensors", ch.job_id, ch.weights_at));
    // Gone however the check ends: removed only on success, every failed
    // check left a copy of the weights behind (W15).
    let _discard = Discard(adapter.clone());
    // And what a fetch of them that gave up kept.
    let _discard_part = Discard(adapter.with_extension("part"));
    c.fetch_adapter_at(&ch.job_id, &adapter, ch.weights_at)?;
    // The windows the claim names, from the pool (D20): a leased stage
    // trained what it was handed, which a stream rebuilt from the step is not.
    let windows = home().join("adapters").join(format!("{}-verify-{}-{}.span", ch.job_id, ch.step, ch.microbatch));
    let _discard_windows = Discard(windows.clone());
    let named = match ch.windows_query() {
        Some(query) => match c.fetch_span(&ch.corpus, &query, &windows)? {
            Some(_) => true,
            None => {
                return Err(format!("the pool does not hold {}, which the claim names; skipping this check", ch.corpus))
            }
        },
        None => false,
    };

    let mut cmd = Command::new(&py);
    dies_with_us(&mut cmd);
    cmd.arg(&script)
        .arg("--job-id")
        .arg(&ch.job_id)
        .arg("--model-dir")
        .arg(&model_dir)
        .arg("--layer-start")
        .arg(ch.layers.0.to_string())
        .arg("--layer-end")
        .arg(ch.layers.1.to_string())
        .arg("--verify-node")
        .arg(&ch.node_id)
        .arg("--step")
        .arg(ch.step.to_string())
        .arg("--microbatch")
        .arg(ch.microbatch.to_string())
        .arg("--microbatches")
        .arg(ch.microbatches.to_string())
        .arg("--batch")
        .arg(ch.batch.to_string())
        .arg("--group-id")
        .arg(ch.group_id.to_string())
        .arg("--groups")
        .arg(ch.groups.to_string())
        .arg("--adapter-in")
        .arg(&adapter)
        .args(if named {
            vec![std::ffi::OsString::from("--windows-file"), windows.clone().into_os_string()]
        } else {
            vec![]
        })
        .env("PYTHONPATH", repo_root())
        .current_dir(repo_root());
    if ch.seq_len > 0 {
        cmd.arg("--seq").arg(ch.seq_len.to_string());
    }
    if ch.lora_rank > 0 {
        cmd.arg("--lora-rank").arg(ch.lora_rank.to_string());
    }
    if ch.lora_alpha > 0 {
        cmd.arg("--lora-alpha").arg(ch.lora_alpha.to_string());
    }
    if !ch.indices.is_empty() {
        cmd.arg("--indices");
        for i in &ch.indices {
            cmd.arg(i.to_string());
        }
    }
    // An object or nothing. `null` means the job trained on the smoke corpus,
    // and passing `--dataset` for it would have the verifier parse an empty
    // spec instead of rebuilding the batches the claimant actually used.
    if let Some(spec) = ch.dataset.as_ref().filter(|s| s.is_object()) {
        cmd.arg("--dataset").arg(spec.to_string()).arg("--dataset-dir").arg(home().join("datasets"));
    }

    if shutting_down() {
        return Err("the agent is stopping".into());
    }
    let child = cmd
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("could not start the verifier: {e}"))?;
    let gone = Arc::new(AtomicBool::new(false));
    let pid = child.id();
    if let Some(g) = guards {
        if g.hold(pid, &ch.job_id, Arc::clone(&gone)) {
            stop_yielded(pid, &ch.job_id, &gone);
        }
    }
    let until = Instant::now() + VERIFY_FOR;
    stop_when(pid, &ch.job_id, &gone, Some(until), shutting_down);
    let out = child.wait_with_output();
    gone.store(true, Ordering::Relaxed);
    if let Some(g) = guards {
        g.release();
    }
    let out = out.map_err(|e| format!("waiting for the verifier: {e}"))?;
    if Instant::now() >= until {
        return Err(format!("the verifier ran past {} minutes and was stopped", VERIFY_FOR.as_secs() / 60));
    }
    if guards.is_some_and(|g| g.yielded()) {
        return Err("this machine yielded during the check".into());
    }
    if !out.status.success() {
        return Err(format!(
            "the verifier exited {}: {}",
            out.status,
            String::from_utf8_lossy(&out.stderr).lines().last().unwrap_or_default()
        ));
    }

    // The `verdict` line, and nothing else the trainer printed.
    let mut evidence: Option<serde_json::Value> = None;
    for line in String::from_utf8_lossy(&out.stdout).lines() {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(line) {
            if v["event"] == "verdict" {
                evidence = Some(v);
            }
        }
    }
    let mut body = evidence.ok_or("the verifier produced no verdict")?;
    if let Some(map) = body.as_object_mut() {
        map.remove("event");
    }

    match c.submit_verdict(&ch.job_id, &body) {
        Ok(true) => println!("  spot-check: {} step {} micro-batch {} agrees", ch.node_id, ch.step, ch.microbatch),
        Ok(false) => error!(
            "  spot-check FAILED: {} step {} micro-batch {} does not match what \
             it committed to; the orchestrator has refused its credit",
            ch.node_id, ch.step, ch.microbatch
        ),
        Err(e) => return Err(e),
    }
    Ok(())
}

/// A file removed when this goes out of scope, on every path out.
pub(crate) struct Discard(PathBuf);

impl Drop for Discard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Remove what one stage's run left in `adapters/` and nothing reads again.
///
/// The resume copies were loaded at the start; a later resume fetches its own
/// step. A checkpoint copy still here is one that was not sent, and the pool
/// recovers from what it holds, never from it. A `.sync-N` is an upload a
/// timed-out sync left. Once the finished weights were delivered the job is
/// over for this stage, and its weights, moments, randomness and the global
/// weights it was last served go too. Before that they stay: the randomness is
/// what a resume on this machine restores, and the newest global weights are
/// what a coordinator that takes over collects (D39). Nothing removed any of
/// these, and a 1B pre-train's are gigabytes a stage (W15). `over` is either:
/// delivered, or ended at the orchestrator (cancelled or failed, W15b).
pub(crate) fn clear_stage_files(dir: &Path, job_id: &str, stage: u32, over: bool) {
    let stem = format!("{job_id}-stage{stage}");
    // With what a resume fetch that gave up kept (`fetch_kept`, `.part`).
    let mut gone = ["resume.safetensors", "resume.optim.safetensors", "resume.part", "resume.optim.part"]
        .iter()
        .map(|end| dir.join(format!("{job_id}-{end}")))
        .collect::<Vec<_>>();
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            let Some(rest) = name.strip_prefix(&stem).and_then(|r| r.strip_prefix('.')) else { continue };
            let stale = rest.starts_with("ckpt-") || rest.starts_with("sync-");
            let finished =
                ["safetensors", "optim.safetensors", "rng.json"].contains(&rest) || rest.starts_with("global-");
            if stale || (over && finished) {
                gone.push(entry.path());
            }
        }
    }
    for path in gone {
        let _ = std::fs::remove_file(path);
    }
}

/// The jobs with files in `dir` that `clear_stage_files` would take, each with
/// the stages it has files of. A job with only a resume copy has none.
pub(crate) fn jobs_with_files(dir: &Path) -> std::collections::BTreeMap<String, std::collections::BTreeSet<u32>> {
    let mut held: std::collections::BTreeMap<String, std::collections::BTreeSet<u32>> = Default::default();
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if let Some((job, rest)) = name.split_once("-stage") {
            let digits = rest.chars().take_while(char::is_ascii_digit).count();
            if let (Ok(stage), true) = (rest[..digits].parse(), rest[digits..].starts_with('.')) {
                held.entry(job.to_string()).or_default().insert(stage);
            }
        } else if let Some((job, _)) = name.split_once("-resume.") {
            held.entry(job.to_string()).or_default();
        }
    }
    held
}

/// Clear what jobs that have ended left in `dir`, and say which (W15b).
///
/// A stage hears that its job is over in the reply to its progress, so a
/// cancel that lands while the machine is off is never heard, and that job's
/// weights, moments and newest global weights stayed for good: gigabytes a
/// stage at 1-2B. `state_of` is the pool's word; a job it does not answer
/// for, or does not know, keeps its files, since they may be another pool's.
pub(crate) fn sweep_ended(dir: &Path, state_of: impl Fn(&str) -> Option<String>) -> Vec<String> {
    let mut swept = Vec::new();
    for (job, stages) in jobs_with_files(dir) {
        let over = state_of(&job).is_some_and(|s| ["done", "failed", "cancelled", "rejected"].contains(&s.as_str()));
        if !over {
            continue;
        }
        // Stage 0 for a job with only a resume copy: the call takes those too.
        for stage in stages.iter().copied().chain(stages.is_empty().then_some(0)) {
            clear_stage_files(dir, &job, stage, true);
        }
        swept.push(job);
    }
    swept
}
