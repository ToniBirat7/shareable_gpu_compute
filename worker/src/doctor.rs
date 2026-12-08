//! `dscp doctor`: everything that can stop this machine from taking part,
//! checked up front and said in the catalogue's words (split out of
//! `main.rs`, W25).

use crate::*;

/// Everything that can stop this machine from participating, checked up front
/// and reported in one place rather than failing later in the middle of a job.
pub(crate) struct Diagnosis {
    pub(crate) ok: bool,
    /// The runtime is absent or cannot run a job: what `provision` rebuilds.
    pub(crate) runtime: bool,
    /// It has an NVIDIA card a pool can use. Without one it lends nothing
    /// (D40), whatever else is ready.
    pub(crate) lends: bool,
}

/// What this machine is, and what it hashed to get there (D24, O5).
///
/// Prints the canonical block in full rather than only the digest. A
/// fingerprint that moved between two runs is useless on its own - the question
/// is always *which field* moved, and a digest cannot answer it.
///
/// **The key is read, never created here.** `identity` is a diagnostic, and one
/// that minted a keypair as a side effect would give a machine an identity
/// because somebody looked at it.
pub(crate) fn show_identity() -> Result<(), String> {
    let h = home();
    let facts = host::probe_host();
    let hw = identity::probe_hardware(facts.gpu_uuid.clone());

    println!("=== dscp identity ===");
    println!("  home             : {}", h.display());
    let key = identity::key_path(&h);
    if key.exists() {
        match identity::Identity::load_or_create(&h) {
            Ok(me) => {
                println!("  device_id        : {}", me.device_id);
                println!("  public key       : {}", me.public_key_hex());
            }
            Err(why) => println!("  device_id        : unreadable ({why})"),
        }
    } else {
        println!("  device_id        : no key yet ({} does not exist)", key.display());
    }

    println!("  fingerprint      : {}", identity::fingerprint(&hw));
    println!("\n  canonical block, as hashed:");
    for line in identity::hwid_block(&hw).lines() {
        println!("    {line}");
    }
    // Named explicitly, because an empty field is a real answer and the point of
    // O5 is to find out which ones are empty on which platform.
    let empty: Vec<&str> = [
        ("machine_id", &hw.machine_id),
        ("chassis_uuid", &hw.chassis_uuid),
        ("gpu_uuid", &hw.gpu_uuid),
        ("cpu", &hw.cpu),
    ]
    .iter()
    .filter(|(_, v)| v.is_empty() || v.as_str() == "/0")
    .map(|(k, _)| *k)
    .collect();
    if empty.is_empty() {
        println!("\n  every component was readable");
    } else {
        println!("\n  unreadable here  : {}", empty.join(", "));
        println!("  (empty is a value, not a failure: it hashes as the empty string");
        println!("   so the same machine reads the same before and after a fix)");
    }
    Ok(())
}

/// Which of this card's block of ports (the probe's through the last a stage
/// may listen on) something already holds.
pub(crate) fn ports_in_use() -> Vec<u16> {
    (probe_port()..probe_port() + 22).filter(|p| std::net::TcpListener::bind(("0.0.0.0", *p)).is_err()).collect()
}

/// What a Mac command printed, when it ran and said something.
pub(crate) fn mac_said(program: &str, args: &[&str]) -> Option<String> {
    if !cfg!(target_os = "macos") {
        return None;
    }
    Command::new(program)
        .args(args)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).to_string())
}

/// `sysctl -n kern.boottime` (`{ sec = 1792286024, usec = 270429 } ...`).
pub(crate) fn mac_boot_second(said: &str) -> Option<u64> {
    said.split("sec =").nth(1)?.split(',').next()?.trim().parse().ok()
}

/// `pmset -g`'s `sleep` line: minutes before the whole machine sleeps, 0 never.
pub(crate) fn mac_sleeps(said: &str) -> Option<bool> {
    said.lines()
        .find_map(|l| l.trim().strip_prefix("sleep").filter(|rest| rest.starts_with(char::is_whitespace)))
        .and_then(|rest| rest.split_whitespace().next()?.parse::<u32>().ok())
        .map(|minutes| minutes > 0)
}

// On Windows the first block of each of these answers (W41): with none, a
// Windows machine's doctor said "unknown" for all four, its storage report
// had no free space, and `disk-low` never fired there.
#[cfg_attr(windows, allow(unreachable_code))]
pub(crate) fn uptime_seconds() -> Option<u64> {
    #[cfg(windows)]
    {
        // SAFETY: no arguments; milliseconds since the machine started.
        return Some(unsafe { windows_sys::Win32::System::SystemInformation::GetTickCount64() } / 1000);
    }
    if let Some(boot) = mac_said("sysctl", &["-n", "kern.boottime"]).as_deref().and_then(mac_boot_second) {
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).ok()?.as_secs();
        return now.checked_sub(boot);
    }
    std::fs::read_to_string("/proc/uptime").ok()?.split_whitespace().next()?.parse::<f64>().ok().map(|s| s as u64)
}

#[cfg_attr(windows, allow(unreachable_code))]
pub(crate) fn ram_total_gb() -> Option<f64> {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
        // SAFETY: zero is a valid MEMORYSTATUSEX; its length is set before the
        // one call that fills it.
        let mut st: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
        st.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
        // SAFETY: one call filling a structure this function owns.
        return (unsafe { GlobalMemoryStatusEx(&mut st) } != 0).then(|| st.ullTotalPhys as f64 / 1e9);
    }
    if let Some(bytes) = mac_said("sysctl", &["-n", "hw.memsize"]).and_then(|s| s.trim().parse::<u64>().ok()) {
        return Some(bytes as f64 / 1e9);
    }
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let kb = text.lines().find_map(|line| {
        let (key, value) = line.split_once(':')?;
        (key == "MemTotal").then(|| value.split_whitespace().next()?.parse::<u64>().ok()).flatten()
    })?;
    Some(kb as f64 / 1_000_000.0)
}

/// `SYSTEM_POWER_STATUS.BatteryFlag`: 128 is "no system battery", 255 "cannot
/// tell".
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn windows_battery(flag: u8) -> Option<bool> {
    match flag {
        255 => None,
        f => Some(f & 128 == 0),
    }
}

pub(crate) fn has_battery() -> Option<bool> {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Power::{GetSystemPowerStatus, SYSTEM_POWER_STATUS};
        // SAFETY: zero is a valid SYSTEM_POWER_STATUS.
        let mut st: SYSTEM_POWER_STATUS = unsafe { std::mem::zeroed() };
        // SAFETY: one call filling a structure this function owns.
        return (unsafe { GetSystemPowerStatus(&mut st) } != 0).then_some(st.BatteryFlag).and_then(windows_battery);
    }
    #[cfg(target_os = "linux")]
    {
        let supplies = std::fs::read_dir("/sys/class/power_supply").ok()?;
        return Some(supplies.flatten().any(|entry| {
            std::fs::read_to_string(entry.path().join("type")).is_ok_and(|kind| kind.trim() == "Battery")
        }));
    }
    // `pmset -g batt` names an `InternalBattery` on a MacBook, none on a Mac mini.
    #[allow(unreachable_code)]
    mac_said("pmset", &["-g", "batt"]).map(|s| s.contains("InternalBattery"))
}

pub(crate) fn sleeps_on_idle() -> Option<bool> {
    #[cfg(target_os = "linux")]
    {
        let output = Command::new("loginctl").args(["show-logind", "-p", "IdleAction"]).output().ok()?;
        if !output.status.success() {
            return None;
        }
        let action = String::from_utf8_lossy(&output.stdout).trim().strip_prefix("IdleAction=")?.to_ascii_lowercase();
        return match action.as_str() {
            "suspend" | "hibernate" | "hybrid-sleep" | "suspend-then-hibernate" => Some(true),
            "ignore" | "lock" | "poweroff" | "reboot" => Some(false),
            _ => None,
        };
    }
    #[allow(unreachable_code)]
    mac_said("pmset", &["-g"]).as_deref().and_then(mac_sleeps)
}

pub(crate) fn peer_reached_port() -> Option<bool> {
    peer_reached_port_in(&home())
}

pub(crate) fn peer_reached_port_in(home: &Path) -> Option<bool> {
    let value: serde_json::Value = serde_json::from_slice(&std::fs::read(status::file(home)).ok()?).ok()?;
    let problems = value["problems"].as_array()?;
    if problems
        .iter()
        .any(|p| matches!(p["code"].as_str(), Some("port-closed" | "port-closed-on" | "behind-nat" | "wsl-nat")))
    {
        return Some(false);
    }
    value["reach_checked"].as_bool().filter(|checked| *checked)
}

pub(crate) fn report_role_facts() {
    let has_battery = has_battery();
    let battery = match has_battery {
        Some(true) => "yes",
        Some(false) => "no",
        None => "unknown",
    };
    let wired = netif::locals().iter().any(|l| l.usable && l.kind == netif::Kind::Wired);
    let uptime = uptime_seconds();
    let sleep = sleeps_on_idle().map_or("unknown", |v| if v { "yes" } else { "no" });
    let mut disk_path = home();
    while !disk_path.exists() && disk_path.pop() {}
    let disk = disk_free_gb(&disk_path).map(|(free, total)| format!("{free:.1} GB free of {total:.1} GB"));
    let ram = ram_total_gb().map(|total| format!("{total:.1} GB total"));
    let reached = match peer_reached_port() {
        Some(true) => "yes",
        Some(false) => "no",
        None => "unknown",
    };
    println!(
        "  role facts       : battery {battery}; wired {}; uptime {}; sleeps on idle {sleep}",
        if wired { "yes" } else { "no" },
        uptime.map_or_else(|| "unknown".to_string(), |s| format!("{} days", s / 86_400))
    );
    println!(
        "  role resources   : disk {}; RAM {}",
        disk.as_deref().unwrap_or("unknown"),
        ram.as_deref().unwrap_or("unknown")
    );
    println!("  peer reached port: {reached}");

    match pool::load(&home()) {
        None => {
            println!("  role proposal   : Start a pool here. This computer coordinates and should stay on.");
            if battery == "yes" || !wired {
                println!("  role warning    : a pool on battery or Wi-Fi only may not stay available.");
            }
        }
        Some(joined) if joined.tier == 2 && anchor_candidate(has_battery, wired, uptime) => {
            println!("  role proposal   : ask the pool owner to review this machine as an always-on anchor on Fleet.");
        }
        Some(_) => {}
    }
}

pub(crate) fn anchor_uptime_s() -> u64 {
    let rules: serde_json::Value =
        serde_json::from_str(include_str!("../../daemon/roles.json")).expect("valid roles.json");
    rules["anchor_uptime_s"].as_u64().expect("anchor_uptime_s")
}

pub(crate) fn anchor_candidate(has_battery: Option<bool>, wired: bool, uptime: Option<u64>) -> bool {
    has_battery == Some(false) && wired && uptime.is_some_and(|seconds| seconds >= anchor_uptime_s())
}

pub(crate) fn doctor() -> Diagnosis {
    println!("=== dscp doctor ===");
    let h = home();
    println!("  DSCP_HOME        : {}", h.display());
    // Which release key this binary trusts. Two workers that disagree here
    // cannot both be upgraded from the same release page, and finding that out
    // from `doctor` beats finding it out from one machine's `upgrade` failing.
    println!("  release key      : {}", release::key_fingerprint());
    println!("  version          : {}", env!("CARGO_PKG_VERSION"));
    report_role_facts();
    // Not a failure: an agent already running on this card holds them. But a
    // second one started beside it fights it for the card and the ports.
    let taken = ports_in_use();
    if taken.is_empty() {
        println!("  ports            : {}-{} free", probe_port(), probe_port() + 21);
    } else {
        println!(
            "  ports            : in use: {} (an agent already on this card? a second one would fight it)",
            taken.iter().map(u16::to_string).collect::<Vec<_>>().join(", ")
        );
    }

    let mut ok = true;
    let mut runtime = false;
    // A Mac trains nothing (D40): the runtime, the weights and the guards are
    // about work it is never given, and READY after them read as "ready to
    // lend" on a MacBook (2026-11-07).
    let mac = cfg!(target_os = "macos");
    let mut lends = !mac;

    // 1. storage present and writable
    match std::fs::create_dir_all(&h).and_then(|_| {
        let probe = h.join(".write_probe");
        std::fs::write(&probe, b"x")?;
        std::fs::remove_file(&probe)
    }) {
        Ok(_) => println!("  storage writable : yes"),
        Err(e) => {
            println!("  storage writable : NO ({e})");
            ok = false;
        }
    }

    // 2. symlink support. Standard venvs and uv both require it, so a runtime
    //    cannot be built in place here. We ship a relocatable interpreter
    //    instead, which is why this is a warning and not a failure.
    let link = h.join(".link_probe");
    let _ = std::fs::remove_file(&link);
    #[cfg(unix)]
    let made = std::os::unix::fs::symlink("/tmp", &link);
    // A file link, which `remove_file` takes away on Windows as well.
    #[cfg(windows)]
    let made = std::os::windows::fs::symlink_file("link_probe_target", &link);
    match made {
        Ok(_) => {
            println!("  symlinks         : yes");
            let _ = std::fs::remove_file(&link);
        }
        Err(_) => println!(
            "  symlinks         : NO (filesystem limitation)\n\
             \x20                     -> standard venv and `uv venv` cannot be used here.\n\
             \x20                     -> relocatable interpreter is used instead. This is handled."
        ),
    }

    // 3. embedded runtime
    let py = python_path();
    if mac {
        println!("  python runtime   : not needed here (a Mac holds a pool and trains nothing)");
    } else if py.exists() {
        match Command::new(&py).arg("--version").output() {
            Ok(o) => println!("  python runtime   : {}", String::from_utf8_lossy(&o.stdout).trim()),
            Err(e) => {
                println!("  python runtime   : present but not executable ({e})");
                ok = false;
                runtime = true;
            }
        }
        let has_torch = Command::new(&py)
            .args(["-c", "import torch;print(torch.__version__)"])
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string());
        match has_torch {
            Some(v) => {
                println!("  torch            : {v}");
                // A CPU wheel on a CUDA machine imports cleanly and then
                // silently trains on the CPU, so ask torch directly.
                let cuda = Command::new(&py)
                    .args([
                        "-c",
                        "import torch;print(torch.cuda.is_available(), \
                         torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')",
                    ])
                    .output()
                    .ok()
                    .filter(|o| o.status.success())
                    .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
                    .unwrap_or_else(|| "False".into());
                // Triton JIT-compiles a small C file the first time a CUDA
                // kernel path needs it, and that needs Python.h. A runtime
                // built on the *system* interpreter does not have those headers
                // unless somebody installed python3-dev, which on a student's
                // laptop nobody has. The whole point of shipping our own
                // interpreter is not needing system packages, so a runtime that
                // cannot find its own headers is misbuilt rather than unlucky.
                //
                // Caught on the third machine to join the pool, where every
                // CUDA backend failed with "compilation terminated" pointing at
                // a missing Python.h.
                let headers = Command::new(&py)
                    .args([
                        "-c",
                        "import sysconfig,os;p=sysconfig.get_paths()['include'];\
                         print(os.path.exists(os.path.join(p,'Python.h')))",
                    ])
                    .output()
                    .ok()
                    .filter(|o| o.status.success())
                    .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
                    .unwrap_or_default();
                if headers != "True" {
                    println!(
                        "  python headers   : MISSING -> triton cannot build its CUDA helper.\n\
                         \x20                     -> the runtime was built on a system interpreter;\n\
                         \x20                        re-run `dscp provision`, or install python3-dev."
                    );
                    ok = false;
                    runtime = true;
                }

                // Reported explicitly because `nf4` is the precision a job is
                // submitted with unless someone changes it. Without this the
                // first sign is a run that plans, gets assigned, loads a model
                // for a cold minute and then dies on an import.
                let quant = Command::new(&py)
                    .args(["-c", "import bitsandbytes;print(bitsandbytes.__version__)"])
                    .output()
                    .ok()
                    .filter(|o| o.status.success())
                    .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string());
                match quant {
                    Some(v) => println!("  quantisation     : bitsandbytes {v} (nf4, int8)"),
                    None => {
                        println!(
                            "  quantisation     : NO -> nf4 and int8 jobs cannot run here.\n\
                             \x20                     -> `dscp provision` installs bitsandbytes."
                        );
                        ok = false;
                        runtime = true;
                    }
                }

                if cuda.starts_with("True") {
                    println!("  torch cuda       : yes {}", cuda.trim_start_matches("True"));
                } else {
                    println!(
                        "  torch cuda       : NO -> this build trains on the CPU.\n\
                         \x20                     -> reinstall with `dscp provision` if a GPU is present."
                    );
                    ok = false;
                    runtime = true;
                }
            }
            None => {
                println!("  torch            : NOT INSTALLED (run `dscp provision`)");
                runtime = true;
            }
        }
    } else {
        println!("  python runtime   : NOT PROVISIONED (run `dscp provision`)");
        runtime = true;
    }
    // What a job runs. Carried in this binary unless DSCP_REPO points elsewhere,
    // which is how a machine set up by `deploy.sh` or a development checkout runs.
    let trainer = repo_root().join("worker/trainer.py");
    match std::env::var("DSCP_REPO") {
        Ok(r) => println!("  trainer          : {} (DSCP_REPO={r})", trainer.display()),
        Err(_) => println!(
            "  trainer          : carried in this binary ({} files, {}), unpacked at {}",
            embedded::file_count(),
            embedded::digest(),
            trainer.display()
        ),
    }
    if !trainer.is_file() {
        println!("                     MISSING: no job can run");
        ok = false;
    }

    // 4. GPU. Absence is not fatal: CPU is a valid, if slow, contribution, and
    //    per D4 the kernel driver cannot be auto-installed by anyone.
    match host::smi().args(["--query-gpu=name,memory.total,memory.free", "--format=csv,noheader"]).output() {
        Ok(o) if o.status.success() => {
            let s = String::from_utf8_lossy(&o.stdout);
            println!("  gpu              : {}", s.trim());
            if let Some(v) = driver_version() {
                println!("  nvidia driver    : {}", host::driver_words(v));
            }
            let (idx, why) = torch_index();
            println!("  wheel index      : {idx}\n\x20                     ({why})");
        }
        _ => match host::card_missing() {
            Some(why) => {
                println!("  gpu              : BLOCKED: {why}");
                ok = false;
            }
            None => {
                lends = false;
                match host::why_no_card() {
                    Some(p) => {
                        println!("  gpu              : none a pool can use");
                        for line in p.lines().lines() {
                            println!("                     {line}");
                        }
                    }
                    None => println!(
                        "  gpu              : none (only NVIDIA cards train, D40; this machine can still hold a pool)"
                    ),
                }
            }
        },
    }

    // 5. Disk and the model cache (D15, #30). A machine that passes every
    //    check above and has no room for weights is not ready - it is a machine
    //    that will download 6.3 GB of 8.06 and stop, which is what node-b did.
    let models = models_dir();
    match disk_free_gb(&h) {
        Some((free, total)) => {
            let pct = 100.0 * free / total;
            println!("  disk free        : {free:.1} GB of {total:.1} ({pct:.0}%)");
            if pct < 10.0 {
                println!(
                    "  disk free        : LOW -> under the 10% floor the cache keeps clear.\n\
                     \x20                     -> a fetch will evict, or refuse rather than fill it."
                );
            }
            // `provision` refuses below this, so a machine without a runtime
            // and without the room to build one is not ready, whatever else
            // passes. Found on a student laptop: READY here, then `provision`
            // refused with 4.7 GB free.
            if lends && !python_path().exists() && free < PROVISION_MIN_GB {
                println!(
                    "  disk free        : TOO LITTLE TO PROVISION -> `dscp provision` needs about \
                     {PROVISION_MIN_GB:.0} GB free\n\
                     \x20                     -> free space, or set DSCP_HOME to a larger disk."
                );
                ok = false;
            }
        }
        None => println!("  disk free        : unknown"),
    }
    if let Some(cap) = std::env::var("DSCP_MAX_CACHE_GB").ok().filter(|v| !v.is_empty()) {
        println!("  model cache cap  : {cap} GB (DSCP_MAX_CACHE_GB)");
    } else {
        println!("  model cache cap  : none set -> DSCP_MAX_CACHE_GB caps it (D15)");
    }

    // 6. The weights themselves, against the manifest written when they were
    //    fetched. Declaring READY with a truncated shard means the failure
    //    surfaces minutes into a run, after every peer has already loaded.
    match if lends { verify_models(&models) } else { Ok(Vec::new()) } {
        Ok(report) if report.is_empty() => println!("  model weights    : none cached"),
        Ok(report) => {
            for (name, checked, problems) in &report {
                if !checked {
                    // Every model on this pool arrived by hand, before there
                    // was a fetcher to write a manifest. Saying "verified"
                    // about a check that did not run is the false confidence
                    // this whole probe exists to replace.
                    println!("  model {name:<11}: present, unverified (no manifest)");
                } else if problems.is_empty() {
                    println!("  model {name:<11}: verified");
                } else {
                    println!("  model {name:<11}: DAMAGED -> {}", problems.join("; "));
                    println!(
                        "\x20                     -> re-fetch it; a truncated shard loads as \n\
                         \x20                        the wrong model rather than failing."
                    );
                    ok = false;
                }
            }
        }
        Err(e) => println!("  model weights    : could not be checked ({e})"),
    }

    // 7. D18's guards (#35). Never a failure - a machine that cannot see its
    //    own foreground window still trains perfectly well - but the operator
    //    installing this on a student's laptop is the one person who can do
    //    anything about it, and this is the only moment they are looking.
    // Tier is declared, not detected (D16), and the doctor may run before a
    // machine has been told which it is - so this reports what an agent started
    // right now would do, and DSCP_TIER changes it in both places at once.
    if lends {
        report_guards(
            std::env::var("DSCP_TIER")
                .ok()
                .and_then(|t| t.parse().ok())
                .or_else(|| pool::load(&home()).map(|j| j.tier))
                .unwrap_or(2),
        );
    }

    let verdict = match (ok, lends) {
        (false, _) => "BLOCKED",
        (true, true) => "READY",
        (true, false) => "LENDS NO GPU (it can hold a pool, chat with the pool's models and submit jobs)",
    };
    println!("  verdict          : {verdict}");
    Diagnosis { ok, runtime, lends }
}

/// `doctor --fix`: every remedy that needs nobody's judgement, then what is left.
///
/// Three things qualify. A directory an interrupted build left behind is
/// nobody's; a runtime that cannot run a job is rebuilt beside the old one and
/// swapped in whole, so trying costs nothing; and a unit whose binary is gone
/// can start nothing as it stands. Registering again is not here because the
/// agent does it at every start and after every job. What takes a person - a
/// port, a full disk, a pool that will not have this machine - is said with its
/// remedy and left alone.
pub(crate) fn doctor_fix() -> Result<(), String> {
    let before = doctor();
    println!("\n=== repairs ===");
    let mut done = release::sweep_stale(&home().join("runtime"));
    if before.runtime {
        match provision() {
            Ok(()) => done += 1,
            Err(e) => println!("  runtime          : not rebuilt: {e}"),
        }
    }
    done += service::repair();
    if done == 0 {
        println!("  nothing here could be repaired without you");
    }
    let after = if done > 0 {
        println!();
        doctor()
    } else {
        before
    };
    // What the agent has found and cannot mend: the sentences `status` prints.
    let said = std::fs::read_to_string(status::file(&home())).unwrap_or_default();
    let said: serde_json::Value = serde_json::from_str(&said).unwrap_or_default();
    let left = said["problems"].as_array().map(Vec::as_slice).unwrap_or_default();
    if !left.is_empty() {
        println!("\n=== left to you ===");
    }
    for p in left {
        println!("  {}", p["sentence"].as_str().unwrap_or(""));
        if let Some(remedy) = p["remedy"].as_str().filter(|r| !r.is_empty()) {
            println!("    -> {remedy}");
        }
    }
    if after.ok {
        Ok(())
    } else {
        Err("this machine cannot run a job yet; see the verdict above".to_string())
    }
}

/// What D18's guards can actually see on this machine, right now.
pub(crate) fn report_guards(tier: u8) {
    let cfg = guard::Config::from_env(tier);
    if !cfg.enabled {
        println!("  yield guards     : off (DSCP_GUARD=0)");
        return;
    }
    match guard::on_battery() {
        None => println!("  battery guard    : n/a (no mains supply; this is a desktop)"),
        Some(true) => println!("  battery guard    : on, and this machine is on battery now"),
        Some(false) => println!("  battery guard    : on, mains connected"),
    }
    if !cfg.fullscreen {
        println!("  fullscreen guard : off for tier 1 - departmental infrastructure does not step");
        println!("\x20                    aside for a video. DSCP_GUARD_FULLSCREEN=1 enables it");
    } else {
        match guard::fullscreen() {
            Some(true) => println!("  fullscreen guard : on, and something is fullscreen now"),
            Some(false) => println!("  fullscreen guard : on, nothing fullscreen"),
            // The one guard that can be silently absent, so it is said out
            // loud. A Wayland compositor we have no IPC for will never fire
            // D18's primary signal, and the alternative to saying so is a
            // student wondering why their game stutters.
            None => {
                println!("  fullscreen guard : UNAVAILABLE - this session will not say what is focused");
                println!("\x20                    so only battery, thermal and GPU load can yield here");
            }
        }
    }
    println!("  thermal guard    : on above {} C, or on the card's own throttle", cfg.temp_c);
    println!("  gpu-load guard   : on above {}% while idle", cfg.gpu_pct);
}
