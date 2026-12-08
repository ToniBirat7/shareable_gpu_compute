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

mod assignment;
mod client;
mod coordinator;
mod discovery;
mod dns;
mod election;
mod embedded;
mod guard;
mod hashid;
mod host;
mod identity;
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

// ───────────────────────── doctor ─────────────────────────

/// Everything that can stop this machine from participating, checked up front
/// and reported in one place rather than failing later in the middle of a job.
struct Diagnosis {
    ok: bool,
    /// The runtime is absent or cannot run a job: what `provision` rebuilds.
    runtime: bool,
    /// It has an NVIDIA card a pool can use. Without one it lends nothing
    /// (D40), whatever else is ready.
    lends: bool,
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
fn show_identity() -> Result<(), String> {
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
fn ports_in_use() -> Vec<u16> {
    (probe_port()..probe_port() + 22).filter(|p| std::net::TcpListener::bind(("0.0.0.0", *p)).is_err()).collect()
}

/// What a Mac command printed, when it ran and said something.
fn mac_said(program: &str, args: &[&str]) -> Option<String> {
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
fn mac_boot_second(said: &str) -> Option<u64> {
    said.split("sec =").nth(1)?.split(',').next()?.trim().parse().ok()
}

/// `pmset -g`'s `sleep` line: minutes before the whole machine sleeps, 0 never.
fn mac_sleeps(said: &str) -> Option<bool> {
    said.lines()
        .find_map(|l| l.trim().strip_prefix("sleep").filter(|rest| rest.starts_with(char::is_whitespace)))
        .and_then(|rest| rest.split_whitespace().next()?.parse::<u32>().ok())
        .map(|minutes| minutes > 0)
}

// On Windows the first block of each of these answers (W41): with none, a
// Windows machine's doctor said "unknown" for all four, its storage report
// had no free space, and `disk-low` never fired there.
#[cfg_attr(windows, allow(unreachable_code))]
fn uptime_seconds() -> Option<u64> {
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
fn ram_total_gb() -> Option<f64> {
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
fn windows_battery(flag: u8) -> Option<bool> {
    match flag {
        255 => None,
        f => Some(f & 128 == 0),
    }
}

fn has_battery() -> Option<bool> {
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

fn sleeps_on_idle() -> Option<bool> {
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

fn peer_reached_port() -> Option<bool> {
    peer_reached_port_in(&home())
}

fn peer_reached_port_in(home: &Path) -> Option<bool> {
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

fn report_role_facts() {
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

fn anchor_uptime_s() -> u64 {
    let rules: serde_json::Value =
        serde_json::from_str(include_str!("../../daemon/roles.json")).expect("valid roles.json");
    rules["anchor_uptime_s"].as_u64().expect("anchor_uptime_s")
}

fn anchor_candidate(has_battery: Option<bool>, wired: bool, uptime: Option<u64>) -> bool {
    has_battery == Some(false) && wired && uptime.is_some_and(|seconds| seconds >= anchor_uptime_s())
}

fn doctor() -> Diagnosis {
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
fn doctor_fix() -> Result<(), String> {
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
fn report_guards(tier: u8) {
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

// ─────────────────────── provisioning ───────────────────────

/// Where a freshly built runtime is moved to. `python_path()` finds a runtime by
/// scanning, not by this name, so one built earlier under a different name keeps
/// working; this is only where a new one lands.
const RUNTIME_NAME: &str = "py312";

/// How many times a pip install is retried before provisioning gives up.
///
/// The number that motivates this: LTX-Desktop's release counts show roughly a
/// quarter of users who begin a runtime download never fetch its second part,
/// and llama.cpp loses about a third at its separately-linked cudart zip. Our
/// own node-b download stalled twice and stopped at 6.3 GB of 8.06. A multi-
/// gigabyte fetch over campus Wi-Fi does not usually fail, it usually stalls,
/// and the person watching it has no way to tell those apart.
const PIP_ATTEMPTS: u32 = 4;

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
fn runtime_ready(py: &Path, want_gpu: bool) -> bool {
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
fn runtime_stale(py: &Path) -> Option<String> {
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

fn stale_against_pins(installed: &str) -> Option<String> {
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
fn can_seal(py: &Path) -> bool {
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
fn add_locked(py: &Path, spec: &str, tmp: &Path) -> Result<(), String> {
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
fn align_runtime(py: &Path) {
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
fn add_cipher(py: &Path) -> Result<(), String> {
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
fn add_datasets(py: &Path) {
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
fn watch_seal() {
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
const CPYTHON_RELEASE: &str = "20261003";
const CPYTHON_VERSION: &str = "3.12.15";
/// Each platform this binary is built for, by Rust's name for its OS and CPU,
/// with python-build-standalone's name for it and the digest its release's
/// `SHA256SUMS` gives. A Mac and a Windows on Arm machine train nothing (no
/// NVIDIA card), and still need a Python to coordinate a pool.
const CPYTHONS: [(&str, &str, &str, &str); 6] = [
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
fn cpython_for(os: &str, arch: &str) -> Option<(String, String, &'static str)> {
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
fn standalone_python(staged: &Path, pool: Option<&str>) -> Result<(), String> {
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
fn fetch_python(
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
const PYTHON_TRIES: u32 = 3;
const PYTHON_AGAIN: Duration = Duration::from_secs(10);

/// Whether `python --version` said a Python the locked packages install on.
fn supported_python(said: &str) -> bool {
    let version = said.trim().strip_prefix("Python ").unwrap_or_default();
    let mut parts = version.split('.').map(|p| p.parse::<u32>().ok());
    matches!((parts.next(), parts.next()), (Some(Some(3)), Some(Some(minor))) if (10..=14).contains(&minor))
}

/// A Python at `staged` to build on: the pinned standalone one, or a venv
/// over this machine's own when that cannot be had (no network to GitHub, a
/// platform it is not built for). Says which.
fn python_at(staged: &Path, pool: Option<&str>) -> Result<String, String> {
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
fn base_interpreter() -> Option<PathBuf> {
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
fn dies_with_us(cmd: &mut Command) {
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
fn pip_install(py: &Path, args: &[&str], tmp: &Path) -> Result<(), String> {
    pip_install_with(py, args, tmp, shutting_down)
}

/// Whether this interpreter has pip.
fn has_pip(py: &Path) -> bool {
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
fn ensure_pip(py: &Path, tmp: &Path) -> Result<(), String> {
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

fn pip_install_with<F: Fn() -> bool>(py: &Path, args: &[&str], tmp: &Path, is_shutting_down: F) -> Result<(), String> {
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

fn pip_log() -> PathBuf {
    home().join("logs/pip.log")
}

/// Copy pip's stderr to the terminal and to `log`, and return its last lines.
fn drain_pip(err: impl Read, log: &Path) -> Vec<String> {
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

const PIP_TAIL: usize = 40;

/// What pip's last lines say went wrong, in words, and whether another
/// attempt could go differently (S12). A full disk or a platform with no
/// wheel fails the same way every time, and an attempt is minutes.
fn pip_cause(tail: &[String]) -> (String, bool) {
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
fn build_backoff(failures: u32) -> Duration {
    Duration::from_secs((600u64 << failures.saturating_sub(1).min(6)).min(6 * 3600))
}

/// Build a complete runtime at `staged`. Nothing outside `staged` and the pip
/// cache is touched, so a failure here costs a directory and no more.
fn build_runtime(staged: &Path, index: &str, want_gpu: bool, pool: Option<&str>) -> Result<(), String> {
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
fn walk_files(root: &Path) -> Vec<PathBuf> {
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
fn provision() -> Result<(), String> {
    provision_from(None)
}

/// `provision`, fetching what the pool at `pool` can hand on from there.
fn provision_from(pool: Option<&str>) -> Result<(), String> {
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

/// Registers, heartbeats on a background thread, then polls for an assignment
/// and launches the trainer against it. Polling rather than being pushed to: a
/// worker knows when it is ready to ask, and the orchestrator does not have to
/// hold a connection open to every laptop on campus.
/// Where this machine's pool is, waited for.
///
/// A pool that does not answer may have lost its coordinator, and then the
/// machines that are up choose one of themselves. A machine that starts in
/// the middle of that takes part, as one that was already running does, and
/// goes where the pool went.
fn find_pool(joined: &pool::Joined) -> String {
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
fn answers(base: &str) -> bool {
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
fn wait_for(base: &str) -> bool {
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
fn aligns() -> bool {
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
fn align_to(base: &str, version: &str) -> String {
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

fn agent() -> Result<(), String> {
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
fn register_ends_agent(other_version: bool, refused: bool) -> bool {
    other_version || refused
}

/// How often the agent looks for a request from the desktop app.
const REQUEST_POLL: Duration = Duration::from_secs(1);

/// Answer what the desktop app asks through files in `DSCP_HOME` (D31).
///
/// Its own thread, because the main loop is inside `launch_trainer` for the
/// whole of a job, and "connect this browser" must work while the machine is
/// busy - that is exactly when somebody wants to watch it.
fn answer_requests(c: &client::Client, device_id: &str) {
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
fn set_paused(paused: bool) -> Result<(), String> {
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
fn show_status(json: bool) -> Result<(), String> {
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
fn status_summary(v: &serde_json::Value, now: u64) -> String {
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
fn probe_round(base: &str, node_id: &str, tier: u8) {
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
fn show_network() -> Result<(), String> {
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
const VERIFY_FOR: Duration = Duration::from_secs(30 * 60);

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
fn answer_challenge(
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
struct Discard(PathBuf);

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
fn clear_stage_files(dir: &Path, job_id: &str, stage: u32, over: bool) {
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
fn jobs_with_files(dir: &Path) -> std::collections::BTreeMap<String, std::collections::BTreeSet<u32>> {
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
fn sweep_ended(dir: &Path, state_of: impl Fn(&str) -> Option<String>) -> Vec<String> {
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

/// Run post-training evaluation on a finished model.
///
/// Fetches the assembled adapter from the coordinator via the device-authenticated
/// route, launches `trainer.py --eval`, and posts the resulting metrics.
fn launch_eval(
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
fn hand_link_keys(cmd: &mut Command, up: &str, down: &str) {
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
fn trainer_command(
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
fn not_started(a: &assignment::Assignment, base: &str, node_id: &str, tier: u8, why: &str) {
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

fn launch_trainer(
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
fn carry_request(base: &str, node_id: &str, tier: u8, job_id: &str, inbox: &Path, gone: &AtomicBool) {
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
fn carry_with(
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
fn carry_adapter(base: &str, node_id: &str, tier: u8, job_id: &str, v: &serde_json::Value) {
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
fn spoken(v: &serde_json::Value) -> bool {
    v["event"] == "token" || v["event"] == "answered"
}

/// Tell the trainer its client has gone, for each request the coordinator names.
///
/// A name becomes a file name, so it is checked: the coordinator made it, and
/// a path is still not something to take on trust.
fn mark_dropped(inbox: &Path, dropped: &[String]) {
    for id in dropped {
        let plain = !id.is_empty() && id.len() <= 80 && id.chars().all(|c| c.is_ascii_alphanumeric() || c == '-');
        if plain {
            let _ = std::fs::write(inbox.join(format!("{id}.drop")), b"");
        }
    }
}

fn carry_corpus(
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
fn span_query(v: &serde_json::Value) -> Vec<(&'static str, String)> {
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
fn carry_span(base: &str, node_id: &str, tier: u8, v: &serde_json::Value) {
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
fn share_corpus(base: &str, node_id: &str, tier: u8, v: &serde_json::Value) {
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
fn release_corpus(base: &str, node_id: &str, tier: u8, name: &str) {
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
fn carry_sync(base: &str, node_id: &str, tier: u8, job_id: &str, v: &serde_json::Value) {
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
struct PeerHub<'a> {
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
fn carry_peer(c: &client::Client, job_id: &str, step: u32, mine: &Path, want: &Path) -> bool {
    carry_peer_with(c, job_id, step, mine, want, shutting_down)
}

fn carry_peer_with<F: Fn() -> bool>(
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
struct Checkpoints {
    base: String,
    node_id: String,
    tier: u8,
    job_id: String,
    held: Vec<serde_json::Value>,
    queue: Option<(Arc<Pending>, thread::JoinHandle<()>)>,
    ended: Arc<AtomicBool>,
}

/// The one checkpoint waiting for the uploader, if any, and whether more may come.
///
/// One and not a queue: a recovery reads only the newest, and on Wi-Fi a
/// 135M pre-train's checkpoint takes longer to send than an interval takes to
/// train, so a queue would only grow and hold every later sync up behind it.
#[derive(Default)]
struct Pending {
    slot: std::sync::Mutex<(Option<serde_json::Value>, bool)>,
    ready: std::sync::Condvar,
}

impl Pending {
    /// Offer a checkpoint. An older one not yet started is dropped, and its copy
    /// with it.
    fn offer(&self, v: serde_json::Value) {
        let mut slot = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(old) = slot.0.replace(v) {
            println!("  checkpoint at step {} superseded before it was sent", old["step"].as_i64().unwrap_or(-1));
            remove_checkpoint(&old);
        }
        self.ready.notify_one();
    }

    /// The next checkpoint to send, or None once closed and drained.
    fn take(&self) -> Option<serde_json::Value> {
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

    fn close(&self) {
        self.slot.lock().unwrap_or_else(|e| e.into_inner()).1 = true;
        self.ready.notify_one();
    }
}

impl Checkpoints {
    fn new(base: &str, node_id: &str, tier: u8, job_id: &str, ended: Arc<AtomicBool>) -> Self {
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

    fn hold(&mut self, v: &serde_json::Value) {
        self.held.push(snapshot_checkpoint(v));
    }

    fn release(&mut self) {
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
    fn finish(&mut self) {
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
const UPLOAD_GRACE: Duration = Duration::from_secs(20);

/// Whether a checkpoint may still start going: not for a job that is over, and
/// not from a machine that is going.
fn keep_sending(ended: &AtomicBool) -> bool {
    !ended.load(Ordering::Relaxed) && !shutting_down()
}

/// The events after which a held checkpoint may go: its sync has finished, one
/// way or the other, or training went on with no sync at all.
fn releases_checkpoints(event: &str) -> bool {
    matches!(event, "synced" | "sync_failed" | "step" | "done" | "error")
}

/// Move a checkpoint's files aside and return the event naming them there.
///
/// The optimiser file is found by name beside the adapter, so both move under
/// the same stem. If the move fails the event is returned as it was, and the
/// upload reads the live file, as it always did.
fn snapshot_checkpoint(v: &serde_json::Value) -> serde_json::Value {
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
fn remove_checkpoint(v: &serde_json::Value) {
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
fn upload(base: &str, node_id: &str, tier: u8, job_id: &str, v: &serde_json::Value, ended: &AtomicBool) -> bool {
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

/// How many events to carry in one POST, and how long to wait to fill it.
///
/// A step is tens to hundreds of milliseconds, so two seconds is a handful of
/// events and a dashboard that is never more than that far behind.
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

const TRAINER_GRACE: Duration = Duration::from_secs(30);

/// How long SIGTERM gets before SIGKILL. Long enough for PyTorch to unwind and
/// release the CUDA context, which is the whole reason for asking first.
const TRAINER_TERM_GRACE: Duration = Duration::from_secs(15);

/// How long a trainer has to be gone after SIGKILL before the machine is taken
/// to be unusable (W30). A killed process is gone within a second unless the
/// kernel cannot let it go: one hung in the driver after an Xid 154 was still
/// there 75 s later on the pilot, and only a reboot ended it.
const TRAINER_KILL_GRACE: Duration = Duration::from_secs(30);

/// How long the supervisor waits at an outer step before giving up on it.
///
/// Longer than the orchestrator's own deadline for the slowest group, so a step
/// that does close late is not abandoned here moments before its answer lands -
/// and shorter than the trainer's own timeout, so the supervisor is the one
/// that reports the failure rather than the trainer simply finding no file.
const SYNC_WAIT: Duration = Duration::from_secs(480);
/// How often a stage that reached the barrier first asks whether it closed.
///
/// Every group but the last to arrive learns of the close up to this late, so
/// it is paid at every outer step by all of them: at 2 s it was most of the
/// 1.5 s each group waited per sync on node-a with no speed gap at all, and
/// more than a tenth of a 20-step interval on node-c (D35). A poll is answered
/// from metadata alone (`test_polling_an_open_barrier_never_reads_the_weights`),
/// so twice a second per waiting stage costs the orchestrator little.
const SYNC_POLL: Duration = Duration::from_millis(500);
/// How often a stage asks again while the pool does not answer its sync.
const SYNC_RETRY: Duration = Duration::from_secs(5);
/// How long a span is asked for, under the trainer's own `SPAN_WAIT_S` (900)
/// so the trainer hears why rather than timing out on its own.
const SPAN_TRY: Duration = Duration::from_secs(840);
const SPAN_RETRY: Duration = Duration::from_secs(10);

const PROGRESS_BATCH: usize = 64;
const PROGRESS_FLUSH: Duration = Duration::from_secs(2);
/// How long a silent trainer goes before its supervisor reports anyway, with
/// nothing to say. The reply is the only way a stop reaches a running stage,
/// and the stages that most need one are silent: waiting at an outer sync for
/// a group that is gone, the survivor of a failed job held its card for eight
/// minutes and then trained on alone (2026-09-29).
const PROGRESS_KEEPALIVE: Duration = Duration::from_secs(30);
/// What a failed POST may hold on to for the next attempt. Bounded, because a
/// long outage must not grow the supervisor without limit, and bounded well
/// under the orchestrator's own per-request cap so a carried-over batch is
/// never refused for being too big.
const PROGRESS_CARRY: usize = 256;
/// The least time between two reports sent for a piece of an answer. A first
/// stage on a fast card makes a pass in under 10 ms, and a report a pass
/// passed the 6,000 a minute a machine may send; the rest of that minute was
/// refused, and the tokens with it (I15). Twenty is 50 a second at most, half
/// the ceiling, for 20 ms more before a client sees a piece.
const SPOKEN_GAP: Duration = Duration::from_millis(20);

/// The trainer a reporter speaks for: how to stop it, whether it has gone, and
/// where a served one is told its client hung up.
struct Running {
    pid: u32,
    gone: Arc<AtomicBool>,
    ended: Arc<AtomicBool>,
    inbox: Option<PathBuf>,
}

/// Batch trainer events and POST them, on a thread of its own.
///
/// Returns None when there is no orchestrator to report to, which is the normal
/// case for a manual run: the trainer still prints, nothing is forwarded.
fn spawn_reporter(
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
fn send_last(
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
fn should_flush(pending: usize, since_sent: Duration) -> bool {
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
fn arm_watchdog(pid: u32, job_id: String, gone: Arc<AtomicBool>) {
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
fn gather_until(rx: &mpsc::Receiver<serde_json::Value>, batch: &mut Vec<serde_json::Value>, until: Instant) {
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
fn put_away(state: &str) -> bool {
    matches!(state, "hibernating" | "rejected")
}

fn went_on_without(reply: &assignment::Reply, seen: &mut u32) -> bool {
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

fn flush(c: &client::Client, job_id: &str, batch: &mut Vec<serde_json::Value>) -> assignment::Reply {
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
fn trim_kept(batch: &mut Vec<serde_json::Value>, keep: usize) {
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
fn wait_unless(child: &mut Child, asked: impl Fn() -> bool) -> Result<std::process::ExitStatus, String> {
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
fn stop_when(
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
fn stop_yielded(pid: u32, job_id: &str, gone: &Arc<AtomicBool>) {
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
fn stop_trainer(pid: u32, job_id: &str, gone: &Arc<AtomicBool>, why: &str) {
    stop_trainer_within(pid, job_id, gone, why, TRAINER_TERM_GRACE, TRAINER_KILL_GRACE, |why| {
        if let Some(g) = GUARDS.get() {
            g.mark_gpu_fault(why);
        }
    });
}

/// `stop_trainer`, with its two waits and what to do about a trainer that
/// outlives SIGKILL passed in, so a test can see the whole of it in a second.
fn stop_trainer_within(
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
fn gone_within(gone: &AtomicBool, wait: Duration) -> bool {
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
fn still_running(pid: u32) -> bool {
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
fn stop_file(job_id: &str) -> PathBuf {
    home().join(format!("stop-{job_id}"))
}

/// Where a generate job's spec is left for its trainer, which reads it at start.
fn generate_file(job_id: &str) -> PathBuf {
    home().join(format!("generate-{job_id}.json"))
}

/// Translate one link into the trainer's flags. A link that is neither answered
/// nor dialled is a planning bug, and saying so here beats a stage that quietly
/// waits forever.
fn add_link(cmd: &mut Command, side: &str, link: Option<&assignment::Link>) -> Result<(), String> {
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

/// Checks this machine could not complete, and when each may be tried again
/// (D20). One was asked again on every idle poll, and each try fetched the
/// claim's weights and loaded the model: eleven tries of one claim in seven
/// minutes of `netns_chaos.py` 9, for an argument the verifier never got.
#[derive(Default)]
struct Unfinished {
    tries: std::collections::HashMap<String, (Instant, u32)>,
}

/// The first wait after a check could not be completed; it doubles to the cap.
const UNFINISHED_FIRST: Duration = Duration::from_secs(5 * 60);
const UNFINISHED_CAP: Duration = Duration::from_secs(60 * 60);

impl Unfinished {
    fn key(ch: &client::Challenge) -> String {
        format!("{}/{}/{}/{}", ch.job_id, ch.node_id, ch.step, ch.microbatch)
    }

    /// Whether `ch` may be tried at `now`: never tried, or its wait is over.
    fn due(&self, ch: &client::Challenge, now: Instant) -> bool {
        self.tries.get(&Self::key(ch)).is_none_or(|(after, _)| now >= *after)
    }

    /// `ch` could not be completed at `now`. How long until it is tried again.
    fn failed(&mut self, ch: &client::Challenge, now: Instant) -> Duration {
        let tries = self.tries.get(&Self::key(ch)).map_or(0, |(_, n)| *n);
        let wait = UNFINISHED_FIRST.saturating_mul(1 << tries.min(4)).min(UNFINISHED_CAP);
        self.tries.insert(Self::key(ch), (now + wait, tries + 1));
        wait
    }

    fn done(&mut self, ch: &client::Challenge) {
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
struct Echo {
    step_at: Option<Instant>,
}

/// Steps repeated in the log at most this often.
const ECHO_STEP_EVERY: Duration = Duration::from_secs(30);

impl Echo {
    fn wants(&mut self, line: &str, now: Instant) -> bool {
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
fn trainer_lines(out: impl Read) -> impl Iterator<Item = String> {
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
