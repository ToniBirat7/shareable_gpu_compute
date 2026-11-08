//! D18's yield guards: the producer for a data path that had none (#35).
//!
//! `HeartbeatBody.yielded` has always flowed to `PhiDetector.YIELDED` and onto
//! the dashboard. Nothing ever set it. This is what sets it.
//!
//! ## What a yield is
//!
//! A yield is **a departure the pool gets warning of**. That is the whole
//! value. Enterprise desktop-grid availability intervals are under three hours
//! on a weekday, so at twenty nodes somebody leaves roughly every nine minutes,
//! and the difference between draining a stage cleanly and noticing two minutes
//! later that a stage stopped answering is exactly this signal. D13 is explicit
//! that a yield is told, never inferred from silence: a node that goes quiet is
//! suspected, a node that yields is *known* to have stepped aside.
//!
//! ## The four signals
//!
//! **Battery** (`/sys/class/power_supply`). Two sysfs reads, no dependency, and
//! decisive: a machine with no `Mains` supply is a desktop and can never be on
//! battery, so a lab machine needs no configuration to opt out of this.
//!
//! **Thermal** (`nvidia-smi`). A threshold *and* the card's own throttle
//! reasons. The threshold alone is a magic number; the throttle reason alone
//! fires only once the damage to throughput is already done. Together they say
//! "hot" before and during.
//!
//! **Fullscreen** - D18's primary signal. Hyprland and sway over their IPC,
//! X11 through `xprop`. A machine with no graphical session is not "unknown",
//! it is a machine with nothing to yield to; a session we cannot ask *is*
//! unknown, and unknown never fires a guard.
//!
//! **Foreign GPU load** - D18's secondary, and the one with a real limit.
//! D18's own implementation correction records that
//! `nvmlDeviceGetProcessUtilization` returns `NVML_VALUE_NOT_AVAILABLE` under
//! WDDM. It is worse than that: `nvidia-smi pmon` on Linux reports `-` for the
//! `sm` column of every *graphics* process too, so per-process attribution is
//! unavailable on the platform D18 assumed was fine. So this fires only while
//! **our own trainer is not running**, where attribution needs no per-process
//! data at all: nothing of ours is on the card, so the load is somebody's. That
//! is the case that matters most anyway - it is what stops the orchestrator
//! placing a job on a machine whose GPU is already busy. While we *are*
//! training, the primary signal and the battery and thermal guards still run,
//! and the secondary is honestly unavailable rather than guessed at.
//!
//! ## Why it debounces in both directions, asymmetrically
//!
//! Firing takes 4 seconds (D18 asks for "more than 3 consecutive seconds", and
//! two samples at 2 s is the cheapest thing above that). Releasing takes a
//! minute of continuous quiet.
//!
//! Every probe is a subprocess, so a machine left running all day spends about
//! 43,000 `nvidia-smi` invocations on this. That is the price of D18's
//! three-second rule and it is visible in `ps`; it is not a leak.
//!
//! A probe that cannot answer never fires a guard. No `nvidia-smi` means no
//! thermal and no GPU-load signal, not a reading of zero, so this module is
//! silent on a machine it cannot measure rather than wrong about it.
//!
//! The asymmetry is the point. Yielding costs the pool one node for a while;
//! un-yielding costs a model load, and a game that is alt-tabbed for five
//! seconds is not a game that has finished. Symmetric hysteresis here would
//! thrash a laptop between loading a 4 GB model and dropping it.

use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

/// How often the guards are sampled.
///
/// Every probe is a subprocess, so this is a real cost on an idle laptop: 1 s
/// would spawn two processes a second forever to satisfy a rule about three
/// seconds. Two samples at 2 s is 4 s, which is "more than 3 consecutive
/// seconds" with one process per second instead of two.
const SAMPLE: Duration = Duration::from_secs(2);

/// Consecutive samples with a signal before the guard fires. 2 x 2 s = 4 s.
const FIRE_SAMPLES: u32 = 2;

/// How long every signal must stay clear before the node rejoins the pool.
///
/// Not symmetric with `FIRE_SAMPLES`, deliberately. See the module note.
const RELEASE_HOLD: Duration = Duration::from_secs(60);

/// Where a GPU is hot enough to step aside before the driver has to.
///
/// 85 C, which is under the 90-95 C at which consumer NVIDIA parts begin
/// thermal slowdown. Yielding at the slowdown point would mean yielding only
/// after throughput had already collapsed.
const DEFAULT_TEMP_C: f64 = 85.0;

/// How far below `temp_c` a reported throttle is still believed.
///
/// A driver saying it is thermally slowing a card that is 30 C below the yield
/// threshold is not reporting heat. Measured on a laptop RTX 3060 idling at
/// 55 C and 13 W: `sw_thermal_slowdown` flickers Active on roughly one sample
/// in three, in lockstep with `sw_power_cap` - it is a software clock decision
/// filed under the thermal field, not a temperature. Two of those land in a row
/// often enough to clear `FIRE_SAMPLES`, and that machine then yielded within
/// twenty seconds of every job it was given and never trained at all.
///
/// So a *reported* throttle has to be corroborated by the thermometer. The
/// margin is wide - 15 C - because the point is only to reject a reading that
/// cannot be about heat, not to second-guess a card that really is close.
const THROTTLE_MARGIN_C: f64 = 15.0;

/// D18's "non-DSCP GPU utilisation above ~75%".
const DEFAULT_GPU_PCT: f64 = 75.0;

/// How many samples between asks of the driver whether the card needs a reset.
///
/// 15 x 2 s is 30 s. A card does not fall over and recover inside that, and a
/// fault the trainer finds first is marked at once without waiting for this.
const FAULT_PROBE_EVERY: u32 = 15;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Signal {
    /// The person at the machine said so (D31): `dscp-worker pause`, or the
    /// desktop app's switch. Not a sensor, so it is neither debounced nor held.
    Paused,
    Battery,
    Thermal,
    Fullscreen,
    ForeignGpu,
    /// The card cannot run CUDA: its trainer said so, or the driver asks for a
    /// reset (`gpu_recovery_action`). A fact about the machine, not a sensor,
    /// so like a pause it fires at once and is said with the guards off.
    GpuFault,
}

impl Signal {
    /// What the dashboard shows. Short, because it goes in a chip beside the
    /// health, and the point of it is that a machine that yielded reads
    /// differently from one that died.
    pub fn label(self) -> &'static str {
        match self {
            Signal::Paused => "paused",
            Signal::Battery => "battery",
            Signal::Thermal => "thermal",
            Signal::Fullscreen => "fullscreen",
            Signal::ForeignGpu => "gpu-busy",
            Signal::GpuFault => "gpu-fault",
        }
    }
}

/// What the guards currently say, in the form a heartbeat carries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Verdict {
    pub yielded: bool,
    /// Empty when not yielded. Several signals can fire at once - a laptop
    /// unplugged to play a game fires two - and reporting only the first would
    /// make the release look premature when one of them clears.
    pub reason: String,
}

#[derive(Debug, Clone)]
pub struct Config {
    pub enabled: bool,
    pub battery: bool,
    pub thermal: bool,
    pub fullscreen: bool,
    pub foreign_gpu: bool,
    pub temp_c: f64,
    pub gpu_pct: f64,
    /// A file whose existence means the owner has paused sharing. Checked
    /// whether or not the sensor guards are on: `DSCP_GUARD=0` turns off this
    /// machine's opinions about batteries and games, not its owner's say.
    pub pause_file: Option<std::path::PathBuf>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            enabled: true,
            battery: true,
            thermal: true,
            fullscreen: true,
            foreign_gpu: true,
            temp_c: DEFAULT_TEMP_C,
            gpu_pct: DEFAULT_GPU_PCT,
            pause_file: None,
        }
    }
}

impl Config {
    /// Defaults for one tier, then whatever the environment overrides.
    ///
    /// **Only the fullscreen guard differs by tier, and it is the one that
    /// should.** D18 is written about Tier 2, and battery and thermal clearly
    /// belong on both - a lab machine at 92 C should step aside whoever owns
    /// it, and a desktop has no mains-less state to detect, so the battery
    /// guard turns itself off there without being configured.
    ///
    /// Fullscreen is different. A Tier 1 machine is departmental infrastructure
    /// that D16 leans on as an anchor and a verifier, and a student watching a
    /// video on it would take it out of the anchor set for as long as the video
    /// ran. The department has already decided that machine contributes; a
    /// person sitting at it has not overruled them. `DSCP_GUARD_FULLSCREEN=1`
    /// turns it on for a Tier 1 machine that shares a desk with somebody.
    pub fn from_env(tier: u8) -> Self {
        let flag = |name: &str, default: bool| {
            std::env::var(name).ok().map(|v| !matches!(v.trim(), "0" | "false" | "no" | "")).unwrap_or(default)
        };
        let num =
            |name: &str, default: f64| std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default);
        Self {
            enabled: flag("DSCP_GUARD", true),
            // D18: "battery guard (pause on battery by default)".
            battery: flag("DSCP_GUARD_BATTERY", true),
            thermal: flag("DSCP_GUARD_THERMAL", true),
            fullscreen: flag("DSCP_GUARD_FULLSCREEN", tier != 1),
            foreign_gpu: flag("DSCP_GUARD_GPU", true),
            temp_c: num("DSCP_GUARD_TEMP_C", DEFAULT_TEMP_C),
            gpu_pct: num("DSCP_GUARD_GPU_PCT", DEFAULT_GPU_PCT),
            pause_file: None,
        }
    }
}

/// The trainer this supervisor is currently running, if any.
///
/// The guard thread needs it for two different reasons, and both matter: to
/// know that GPU load is ours rather than foreign, and to be able to stop it
/// when a guard fires. Yielding without stopping the trainer would report a
/// yield to the orchestrator while continuing to hold the card, which is the
/// cosmetic version of this feature.
struct Running {
    pid: u32,
    job_id: String,
    gone: Arc<AtomicBool>,
}

#[derive(Default)]
struct State {
    firing: u32,
    clear_since: Option<Instant>,
    yielded: bool,
    reason: String,
}

/// How a guard ends a trainer. `stop_trainer` in `main.rs`, in every build
/// except the tests - passed in rather than called, so the debouncing above can
/// be tested without a process to kill.
type StopFn = dyn Fn(u32, &str, &Arc<AtomicBool>, &str);

pub struct Guard {
    cfg: Config,
    state: Mutex<State>,
    running: Mutex<Option<Running>>,
    /// Set from the moment this worker accepts an assignment, cleared when it
    /// is finished with it. See `committed`.
    committed: AtomicBool,
    /// Logged once, not every two seconds: a session we cannot ask about is a
    /// standing fact about this machine, and repeating it forever in journald
    /// would bury the events that are not.
    warned_blind: AtomicBool,
    /// Why this machine's card cannot run CUDA, once its trainer found that.
    /// Kept until the agent restarts: a card that needs a reset is not fixed
    /// by watching it, and the reboot that fixes it restarts the agent.
    gpu_fault: Mutex<Option<String>>,
    /// What the driver last said about the card's recovery action.
    driver_fault: AtomicBool,
    samples: AtomicU32,
}

impl Guard {
    pub fn new(cfg: Config) -> Self {
        Self {
            cfg,
            state: Mutex::new(State::default()),
            running: Mutex::new(None),
            committed: AtomicBool::new(false),
            warned_blind: AtomicBool::new(false),
            gpu_fault: Mutex::new(None),
            driver_fault: AtomicBool::new(false),
            samples: AtomicU32::new(0),
        }
    }

    /// This machine's card cannot run CUDA: a trainer found it unusable.
    ///
    /// Found on the pilot, 2026-11-05: node-c's card had needed a reset for a
    /// day, `nvidia-smi` still answered, and the agent took the same assignment
    /// 95 times in ten minutes, each trainer dying in a second, until the job
    /// was failed. Marked here, the machine steps aside on the next sample and
    /// the person at it is told what to do.
    pub fn mark_gpu_fault(&self, why: &str) {
        let first = match self.gpu_fault.lock() {
            Ok(mut slot) => slot.replace(why.to_string()).is_none(),
            Err(_) => false,
        };
        if first {
            warn!("  this machine's GPU cannot run CUDA; stepping aside until the card is reset");
            crate::status::raise(crate::problems::say("gpu-unusable", &[("why", short(why))]));
        }
    }

    /// Whether this machine's card is known not to run CUDA.
    pub fn gpu_faulted(&self) -> bool {
        self.gpu_fault.lock().map(|s| s.is_some()).unwrap_or(false) || self.driver_fault.load(Ordering::Relaxed)
    }

    /// Ask the driver, every `FAULT_PROBE_EVERY` samples, whether the card
    /// needs a reset. An answer of "not supported" changes nothing.
    fn probe_driver(&self) {
        if !self.samples.fetch_add(1, Ordering::Relaxed).is_multiple_of(FAULT_PROBE_EVERY) {
            return;
        }
        let Some(needs) = recovery_needed() else {
            return;
        };
        let was = self.driver_fault.swap(needs, Ordering::Relaxed);
        if needs && !was {
            warn!("  the driver says this machine's GPU needs a reset; stepping aside");
            crate::status::raise(crate::problems::say("gpu-unusable", &[("why", "the driver asks for a reset")]));
        } else if was && !needs && self.gpu_fault.lock().map(|s| s.is_none()).unwrap_or(false) {
            crate::status::clear("gpu-unusable");
        }
    }

    pub fn from_env(tier: u8) -> Self {
        Self::new(Config::from_env(tier))
    }

    /// Honour an owner's pause, signalled by `file` existing.
    pub fn with_pause_file(mut self, file: std::path::PathBuf) -> Self {
        self.cfg.pause_file = Some(file);
        self
    }

    /// Whether anything can make this machine yield: a sensor guard, or its
    /// owner.
    pub fn enabled(&self) -> bool {
        self.cfg.enabled || self.cfg.pause_file.is_some()
    }

    /// Which guards are actually live, for the banner an operator reads.
    ///
    /// Listed rather than assumed: a machine started with `DSCP_GUARD_GPU=0`
    /// that still prints "foreign GPU load" is one somebody will later debug as
    /// a broken guard.
    pub fn active(&self) -> Vec<&'static str> {
        let mut on = Vec::new();
        if self.cfg.pause_file.is_some() {
            on.push("owner pause");
        }
        if !self.cfg.enabled {
            return on;
        }
        if self.cfg.battery {
            on.push("battery");
        }
        if self.cfg.thermal {
            on.push("thermal");
        }
        if self.cfg.fullscreen {
            on.push("fullscreen");
        }
        if self.cfg.foreign_gpu {
            on.push("foreign GPU load");
        }
        on
    }

    /// What to put on a heartbeat.
    ///
    /// `None` when the guards are off, which leaves the wire exactly as it was
    /// before this existed: the orchestrator is told nothing rather than told
    /// "not yielded", because a machine with the guards disabled has no opinion
    /// to report.
    pub fn verdict(&self) -> Option<Verdict> {
        if !self.enabled() {
            return None;
        }
        let s = self.state.lock().ok()?;
        Some(Verdict { yielded: s.yielded, reason: s.reason.clone() })
    }

    pub fn yielded(&self) -> bool {
        self.enabled() && self.state.lock().map(|s| s.yielded).unwrap_or(false)
    }

    /// Register the trainer that is now running on this machine.
    ///
    /// True when the machine had already yielded, in which case it is not
    /// registered and the caller stops it (W4). A yield that fires while the
    /// model is still being fetched finds nothing to stop, and every later
    /// sample carries the same reason, so nothing else ever would: the trainer
    /// trained on battery after telling the pool it had stopped. Registered
    /// first and checked after, so whichever of this and the watch thread
    /// comes second sees the other, and exactly one of them stops it.
    pub fn hold(&self, pid: u32, job_id: &str, gone: Arc<AtomicBool>) -> bool {
        if let Ok(mut slot) = self.running.lock() {
            *slot = Some(Running { pid, job_id: job_id.to_string(), gone });
        }
        if !self.yielded() {
            return false;
        }
        match self.running.lock() {
            Ok(mut slot) if slot.as_ref().is_some_and(|r| r.pid == pid) => {
                *slot = None;
                true
            }
            _ => false,
        }
    }

    pub fn release(&self) {
        if let Ok(mut slot) = self.running.lock() {
            *slot = None;
        }
    }

    /// This worker has taken an assignment and is not finished with it.
    ///
    /// **A minute passes between accepting an assignment and the trainer
    /// existing** - provisioning, then a cold model load - and for that minute
    /// `running` is empty while the card is being filled on our behalf. If
    /// another DSCP worker shares the machine, its perfectly legitimate load is
    /// what this one sees, and `ForeignGpu` fires on it.
    ///
    /// That is not hypothetical. Two workers on one laptop, both groups of one
    /// job: each yielded during the other's step, the orchestrator excused the
    /// yielded group from four of ten outer steps, and the run went on
    /// reporting as data-parallel while half its barriers averaged one group.
    ///
    /// The window it opens is small and honest: between accepting a job and
    /// having a trainer, this machine will not step aside for foreign GPU load.
    /// The battery, thermal and fullscreen guards are unaffected, and they are
    /// the ones D18 is actually about - a person sitting down at the machine is
    /// detected by the primary signal, not by the card being busy.
    pub fn commit(&self) {
        self.committed.store(true, Ordering::Relaxed);
    }

    pub fn uncommit(&self) {
        self.committed.store(false, Ordering::Relaxed);
    }

    /// Whether this machine holds an assignment, from accepting it until its
    /// trainer is gone.
    pub fn training(&self) -> bool {
        self.committed.load(Ordering::Relaxed) || self.running.lock().map(|s| s.is_some()).unwrap_or(false)
    }

    /// Which guards are firing right now, before any debouncing.
    fn sample(&self) -> Vec<Signal> {
        let mut hit = Vec::new();
        if self.cfg.pause_file.as_ref().is_some_and(|f| owner_paused(f, crate::status::now())) {
            hit.push(Signal::Paused);
        }
        // Before the sensor switch, like the pause: a fact, not an opinion.
        self.probe_driver();
        if self.gpu_faulted() {
            hit.push(Signal::GpuFault);
        }
        if !self.cfg.enabled {
            return hit;
        }
        if self.cfg.battery && on_battery().unwrap_or(false) {
            hit.push(Signal::Battery);
        }
        if self.cfg.fullscreen {
            match fullscreen() {
                Some(seen) => {
                    if seen {
                        hit.push(Signal::Fullscreen);
                    }
                    if self.warned_blind.swap(false, Ordering::Relaxed) {
                        crate::status::clear("fullscreen-blind");
                    }
                }
                // A session that will not answer is not a session with nothing
                // in it. Never fires the guard, and says so once: in the log,
                // and to the person, whose window promised otherwise (U34).
                None => {
                    if !self.warned_blind.swap(true, Ordering::Relaxed) {
                        warn!(
                            "  guard: there is a graphical session here that this worker \
                             cannot query, so D18's fullscreen signal is off on this machine"
                        );
                        crate::status::raise(crate::problems::say("fullscreen-blind", &[]));
                    }
                }
            }
        }
        if self.cfg.thermal || self.cfg.foreign_gpu {
            if let Some(g) = gpu() {
                if self.cfg.thermal && g.is_hot(self.cfg.temp_c) {
                    hit.push(Signal::Thermal);
                }
                // Only meaningful when nothing of ours is on the card. See the
                // module note: per-process attribution is not available.
                if self.cfg.foreign_gpu && !self.training() && g.util_pct >= self.cfg.gpu_pct {
                    hit.push(Signal::ForeignGpu);
                }
            }
        }
        hit
    }

    /// One debounced step. Returns the verdict if it changed, and nothing if it
    /// did not - so a caller can send a heartbeat on the edge without sending
    /// one every two seconds.
    fn step(&self, hit: &[Signal], now: Instant) -> Option<Verdict> {
        let mut s = self.state.lock().ok()?;
        if hit.is_empty() {
            s.firing = 0;
            let since = *s.clear_since.get_or_insert(now);
            // The hold is there because sensors flap. An owner who pressed
            // resume meant it, and a minute of "still paused" reads as broken.
            let owner_only = s.reason == Signal::Paused.label();
            if s.yielded && (owner_only || now.duration_since(since) >= RELEASE_HOLD) {
                s.yielded = false;
                s.reason.clear();
                return Some(Verdict { yielded: false, reason: String::new() });
            }
            return None;
        }
        s.clear_since = None;
        s.firing = s.firing.saturating_add(1);
        if s.firing < FIRE_SAMPLES && !hit.contains(&Signal::Paused) && !hit.contains(&Signal::GpuFault) {
            return None;
        }
        let reason = hit.iter().map(|g| g.label()).collect::<Vec<_>>().join(",");
        // A yielded node whose reasons changed - unplugged, then a game - is
        // still yielded, but the dashboard should say which. Reported as a
        // change so the reason on the orchestrator does not go stale.
        if s.yielded && s.reason == reason {
            return None;
        }
        s.yielded = true;
        s.reason = reason.clone();
        Some(Verdict { yielded: true, reason })
    }

    /// Stop the trainer, if one is running, because a guard fired.
    ///
    /// D18: yielding is never treated as failure. The orchestrator has already
    /// been told `yielded`, so the stage that goes quiet a moment later is a
    /// known departure rather than a suspected one - which is the difference
    /// between #32 replanning the group and D13 waiting out a phi threshold.
    fn stand_down(&self, reason: &str, stop: &StopFn) {
        let taken = match self.running.lock() {
            Ok(mut slot) => slot.take(),
            Err(_) => None,
        };
        if let Some(r) = taken {
            stop(r.pid, &r.job_id, &r.gone, &format!("D18 yield ({reason})"));
        }
    }

    /// Sample forever. `announce` sends the edge to the orchestrator; `stop`
    /// ends a running trainer.
    ///
    /// Both are passed in rather than called directly so this module knows
    /// nothing about HTTP or about how a trainer is killed, which is what makes
    /// the debouncing testable without either.
    pub fn watch(
        self: Arc<Self>,
        announce: impl Fn(&Verdict) + Send + 'static,
        stop: impl Fn(u32, &str, &Arc<AtomicBool>, &str) + Send + 'static,
    ) -> thread::JoinHandle<()> {
        thread::spawn(move || loop {
            thread::sleep(SAMPLE);
            let hit = self.sample();
            if let Some(v) = self.step(&hit, Instant::now()) {
                if v.yielded {
                    warn!("  yielding: {}", v.reason);
                    // Told first, then acted on. A stage that disappears before
                    // the orchestrator has heard why is a failure to it.
                    announce(&v);
                    self.stand_down(&v.reason, &stop);
                } else {
                    println!("  guards clear; taking work again");
                    announce(&v);
                }
            }
        })
    }
}

// ───────────────────────── battery ─────────────────────────

/// Whether this machine is running off its battery.
///
/// `None` means there is nothing to decide from - no `Mains` supply exists, so
/// this is a desktop and the guard does not apply. A desktop therefore needs no
/// configuration to opt out of a laptop's guard.
pub fn on_battery() -> Option<bool> {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Power::{GetSystemPowerStatus, SYSTEM_POWER_STATUS};
        let mut st = SYSTEM_POWER_STATUS {
            ACLineStatus: 255,
            BatteryFlag: 255,
            BatteryLifePercent: 255,
            SystemStatusFlag: 0,
            BatteryLifeTime: 0,
            BatteryFullLifeTime: 0,
        };
        // SAFETY: one call filling a structure this function owns.
        if unsafe { GetSystemPowerStatus(&mut st) } == 0 {
            return None;
        }
        return on_battery_windows(st.ACLineStatus, st.BatteryFlag);
    }
    #[allow(unreachable_code)]
    let mut supplies = Vec::new();
    if let Ok(dir) = std::fs::read_dir("/sys/class/power_supply") {
        for entry in dir.flatten() {
            let p = entry.path();
            let kind = std::fs::read_to_string(p.join("type")).unwrap_or_default();
            let online = std::fs::read_to_string(p.join("online")).unwrap_or_default();
            supplies.push((kind.trim().to_string(), online.trim().to_string()));
        }
    }
    match on_battery_from(&supplies) {
        None if crate::on_wsl() => on_battery_wsl(),
        said => said,
    }
}

/// How long Windows' answer stands under WSL: asking starts PowerShell,
/// about a second, and the guard samples every two.
const WSL_POWER_FRESH: Duration = Duration::from_secs(30);
const WSL_POWER_TIMEOUT: Duration = Duration::from_secs(10);

/// Whether a WSL machine is off the mains, from Windows (S9).
///
/// WSL's kernel shows no power supply, so the battery guard never fired there
/// and a laptop on battery trained on. Windows knows: WMI's `BatteryStatus`
/// says `PowerOnline` per battery, and a desktop has none. Through WSL's
/// interop, cached for `WSL_POWER_FRESH`; anything that fails is "not known",
/// which is what it was before.
fn on_battery_wsl() -> Option<bool> {
    static SEEN: Mutex<Option<(Instant, Option<bool>)>> = Mutex::new(None);
    if let Some((at, said)) = *SEEN.lock().unwrap_or_else(|e| e.into_inner()) {
        if at.elapsed() < WSL_POWER_FRESH {
            return said;
        }
    }
    // Asked with the lock let go: the heartbeat reads this too, and a
    // PowerShell that takes its full timeout must not hold that up. Two
    // callers at once ask twice, which costs a second and nothing else.
    let said = ask_windows_power();
    *SEEN.lock().unwrap_or_else(|e| e.into_inner()) = Some((Instant::now(), said));
    said
}

fn ask_windows_power() -> Option<bool> {
    let script =
        "(Get-CimInstance -Namespace root/wmi -ClassName BatteryStatus -ErrorAction SilentlyContinue).PowerOnline";
    // On PATH when WSL appends Windows' (its default); a service's PATH may
    // not have it, and the system copy is always at the same place.
    for exe in ["powershell.exe", "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"] {
        let Ok(mut child) = Command::new(exe)
            .args(["-NoProfile", "-NonInteractive", "-Command", script])
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null())
            .spawn()
        else {
            continue;
        };
        let began = Instant::now();
        loop {
            match child.try_wait() {
                Ok(Some(_)) => break,
                Ok(None) if began.elapsed() < WSL_POWER_TIMEOUT => thread::sleep(Duration::from_millis(100)),
                _ => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return None;
                }
            }
        }
        let mut out = String::new();
        use std::io::Read;
        child.stdout.take()?.read_to_string(&mut out).ok()?;
        return on_battery_power_online(&out);
    }
    None
}

/// WMI's `PowerOnline`, one line per battery: `True` on the mains. No line is
/// a machine with no battery, which the guard does not apply to.
pub fn on_battery_power_online(out: &str) -> Option<bool> {
    let said: Vec<&str> = out.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
    if said.is_empty() {
        return None;
    }
    if said.iter().any(|l| l.eq_ignore_ascii_case("true")) {
        return Some(false);
    }
    said.iter().all(|l| l.eq_ignore_ascii_case("false")).then_some(true)
}

/// The decision, split from the sysfs read so it can be tested against a
/// desktop, a plugged-in laptop and an unplugged one without any of the three.
pub fn on_battery_from(supplies: &[(String, String)]) -> Option<bool> {
    let mains: Vec<&(String, String)> = supplies.iter().filter(|(kind, _)| kind == "Mains").collect();
    if mains.is_empty() {
        return None;
    }
    // Any live mains supply is enough. A dock and a barrel charger are two
    // supplies and only one of them is usually plugged in.
    Some(!mains.iter().any(|(_, online)| online == "1"))
}

/// Windows' answer (`GetSystemPowerStatus`): `ac` is 0 off the mains, 1 on
/// them, 255 unknown; `flag` 128 is "no system battery", a desktop, which
/// the guard does not apply to, as a Linux machine with no `Mains` supply.
#[cfg_attr(not(windows), allow(dead_code))] // read on Windows, tested everywhere
pub fn on_battery_windows(ac: u8, flag: u8) -> Option<bool> {
    if flag != 255 && flag & 128 != 0 {
        return None;
    }
    match ac {
        0 => Some(true),
        1 => Some(false),
        _ => None,
    }
}

// ───────────────────────── the card ─────────────────────────

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Gpu {
    pub temp_c: f64,
    pub util_pct: f64,
    pub thermal_throttled: bool,
}

impl Gpu {
    /// Whether this card is hot enough to step aside, at a yield threshold of
    /// `temp_c`.
    ///
    /// Either the thermometer says so outright, or the driver says it is
    /// throttling *and* the thermometer is close enough for that to be about
    /// heat. See `THROTTLE_MARGIN_C` for why the second half needs the first.
    pub fn is_hot(&self, temp_c: f64) -> bool {
        self.temp_c >= temp_c || (self.thermal_throttled && self.temp_c >= temp_c - THROTTLE_MARGIN_C)
    }
}

fn gpu() -> Option<Gpu> {
    // This worker's card only: another worker's training on the card beside
    // it is not load this one should step aside for.
    let mut cmd = crate::client::smi();
    cmd.args([
        "--query-gpu=temperature.gpu,utilization.gpu,\
         clocks_throttle_reasons.sw_thermal_slowdown,\
         clocks_throttle_reasons.hw_thermal_slowdown,\
         clocks_throttle_reasons.sw_power_cap",
        "--format=csv,noheader,nounits",
    ]);
    let out = crate::client::output_within(cmd, crate::client::PROBE_TIMEOUT).ok()?;
    if !out.status.success() {
        return None;
    }
    gpu_from(&String::from_utf8_lossy(&out.stdout))
}

/// Whether the driver asks for this machine's card to be reset or rebooted.
///
/// `None` when it cannot say: no `nvidia-smi`, a driver older than the field
/// (it refuses the whole query), or a card that does not support it.
fn recovery_needed() -> Option<bool> {
    let mut cmd = crate::client::smi();
    cmd.args(["--query-gpu=gpu_recovery_action", "--format=csv,noheader"]);
    let out = crate::client::output_within(cmd, crate::client::PROBE_TIMEOUT).ok()?;
    if !out.status.success() {
        return None;
    }
    recovery_from(&String::from_utf8_lossy(&out.stdout))
}

/// Read `gpu_recovery_action`, one row a card: `None` is a healthy card, and
/// every action (`Reset`, `Reboot`, `Drain_and_Reset`, ...) or a bracketed
/// complaint about one is a card that cannot be trusted with work. `N/A` and
/// `Not Supported` are no answer.
pub fn recovery_from(text: &str) -> Option<bool> {
    let mut seen = None;
    for line in text.lines().map(str::trim).filter(|l| !l.is_empty()) {
        let bare = line.trim_start_matches('[').trim_end_matches(']');
        if bare.eq_ignore_ascii_case("N/A") || bare.eq_ignore_ascii_case("Not Supported") {
            continue;
        }
        if bare.eq_ignore_ascii_case("None") {
            seen = Some(seen.unwrap_or(false));
        } else {
            return Some(true);
        }
    }
    seen
}

/// The first line of a trainer's refusal, which is the part a person reads.
fn short(why: &str) -> &str {
    let line = why.lines().next().unwrap_or(why);
    line.split(". ").next().unwrap_or(line)
}

/// Parse one `nvidia-smi` row. Split out because the interesting cases -
/// `[N/A]` for a throttle reason the driver does not expose, several GPUs -
/// are all about the text and none of them about having a GPU.
pub fn gpu_from(text: &str) -> Option<Gpu> {
    // The hottest and busiest of however many cards are here. A second GPU at
    // 92 C is still this machine overheating.
    let mut best: Option<Gpu> = None;
    for line in text.lines() {
        let f: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
        if f.len() < 4 {
            continue;
        }
        let (Ok(temp), Ok(util)) = (f[0].parse::<f64>(), f[1].parse::<f64>()) else {
            continue;
        };
        // "Active" / "Not Active" / "[N/A]". Only the first is a fact; the
        // other two are both "the card is not telling us it is throttling",
        // which must not be read as "it is".
        let active = |i: usize| f.get(i).is_some_and(|v| v.eq_ignore_ascii_case("Active"));
        // Only the *hardware* thermal slowdown counts as a reported throttle.
        //
        // This is the third attempt at filtering `sw_thermal_slowdown`, and the
        // first two are why it is now ignored outright rather than filtered:
        //
        //   1. `THROTTLE_MARGIN_C` rejects it on a *cold* card. That covers
        //      node-b, which reports it at 55 C and 13 W idle. It does not cover
        //      node-a, which reports it at 73 C under ordinary sustained load -
        //      inside the 15 C margin of an 85 C threshold - so the guard stopped
        //      a healthy multi-group run twelve degrees below its own limit.
        //   2. Discounting it when `sw_power_cap` is simultaneously active. The
        //      cumulative counters say they are the same event (49,889,011 us
        //      each on node-a, against 0 for hardware thermal), but the instants
        //      do not always coincide, and node-a yielded again on the next run.
        //
        // Across two laptop RTX 3060s it has fired repeatedly and has never once
        // coincided with a card that was actually hot. It is a driver clock
        // policy filed under a thermal name. The thermometer is right there and
        // is the honest measure of heat: `is_hot` still yields at `temp_c`, and a
        // hardware thermal slowdown - the card protecting itself - is still
        // believed immediately.
        let throttled = active(3);
        let g = Gpu { temp_c: temp, util_pct: util, thermal_throttled: throttled };
        best = Some(match best {
            None => g,
            Some(b) => Gpu {
                temp_c: b.temp_c.max(g.temp_c),
                util_pct: b.util_pct.max(g.util_pct),
                thermal_throttled: b.thermal_throttled || g.thermal_throttled,
            },
        });
    }
    best
}

// ───────────────────────── fullscreen ─────────────────────────

/// Is a fullscreen application in the foreground?
///
/// `Some(false)` and `None` are different answers and the difference is the
/// whole design. `Some(false)` is "asked, nothing is fullscreen" - which
/// includes a headless lab machine, where there is no session and so nothing to
/// yield to. `None` is "there is a session and it will not tell us", which is a
/// missing signal, not a negative one, and never fires the guard.
// On Windows the first block answers, and what follows is the rest's.
#[cfg_attr(windows, allow(unreachable_code))]
pub fn fullscreen() -> Option<bool> {
    // Windows says it in one call, for the session the agent runs in (it
    // starts at login, in that person's session).
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::{RemoteDesktop::ProcessIdToSessionId, Threading::GetCurrentProcessId};
        let mut session = u32::MAX;
        // SAFETY: one call writing one integer this function owns.
        unsafe { ProcessIdToSessionId(GetCurrentProcessId(), &mut session) };
        if no_desktop(session) {
            return Some(false);
        }
        let mut state = 0;
        // SAFETY: one call writing one integer this function owns.
        let hr = unsafe { windows_sys::Win32::UI::Shell::SHQueryUserNotificationState(&mut state) };
        return (hr >= 0).then(|| fullscreen_windows(state));
    }
    // Hyprland first: if its instance signature is set, its IPC is the answer,
    // and falling through to xprop under XWayland would ask a root window that
    // no window manager owns.
    if std::env::var_os("HYPRLAND_INSTANCE_SIGNATURE").is_some() {
        return run("hyprctl", &["activewindow", "-j"]).and_then(|o| hypr_fullscreen(&o));
    }
    if std::env::var_os("SWAYSOCK").is_some() {
        return run("swaymsg", &["-t", "get_tree"]).and_then(|o| sway_fullscreen(&o));
    }
    if std::env::var_os("DISPLAY").is_some() {
        let root = run("xprop", &["-root", "_NET_ACTIVE_WINDOW"])?;
        let id = x11_active_window(&root)?;
        // 0x0 means no window is active, which `x11_active_window` reports as
        // no window rather than as an id to go and ask about.
        let state = run("xprop", &["-id", &id, "_NET_WM_STATE"])?;
        return Some(x11_fullscreen(&state));
    }
    if std::env::var_os("WAYLAND_DISPLAY").is_some() {
        // A Wayland session under a compositor with no IPC we speak. Not a gap
        // to paper over: Wayland deliberately does not let a client ask what is
        // focused, and guessing would be worse than saying so.
        return None;
    }
    // No session at all. A headless Tier 1 lab machine, where nobody can be
    // playing anything.
    Some(false)
}

/// Session 0 is the services' and OpenSSH's, with no desktop: Windows answers
/// "busy" there, as for a fullscreen game, so an agent run as a service or
/// over SSH stood aside for good. Nobody is there to yield to (W40; measured
/// on node-b, 2026-11-09: state 2 in session 0, 5 in the desktop's session 1).
#[cfg_attr(not(windows), allow(dead_code))] // read on Windows, tested everywhere
pub fn no_desktop(session: u32) -> bool {
    session == 0
}

/// Windows' state (`QUERY_USER_NOTIFICATION_STATE`): a full-screen program
/// (2), a full-screen Direct3D game (3) or a presentation (4) is somebody
/// using the screen; the rest (locked, no one there, an ordinary desktop,
/// quiet hours, a store app) are not.
#[cfg_attr(not(windows), allow(dead_code))] // read on Windows, tested everywhere
pub fn fullscreen_windows(state: i32) -> bool {
    matches!(state, 2..=4)
}

fn run(bin: &str, args: &[&str]) -> Option<String> {
    let mut cmd = Command::new(bin);
    cmd.args(args);
    let out = crate::client::output_within(cmd, crate::client::PROBE_TIMEOUT).ok()?;
    if !out.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&out.stdout).into_owned())
}

/// `hyprctl activewindow -j`.
///
/// `fullscreen` is an integer in Hyprland 0.42 and later and was a boolean
/// before that. Both are accepted, because a worker cannot choose which
/// Hyprland a student runs.
///
/// The integer is `eFullscreenMode`, read from Hyprland 0.56.2's own header
/// (`managers/fullscreen/FullscreenController.hpp`): `FSMODE_NONE = 0`,
/// `FSMODE_MAXIMIZED`, `FSMODE_FULLSCREEN`. So fullscreen is 2, and
/// **maximized is not fullscreen**: a maximized editor is somebody working,
/// and yielding for it would take a lab machine out of the pool for the whole
/// working day.
pub fn hypr_fullscreen(json: &str) -> Option<bool> {
    let v: serde_json::Value = serde_json::from_str(json).ok()?;
    match v.get("fullscreen")? {
        serde_json::Value::Bool(b) => Some(*b),
        serde_json::Value::Number(n) => Some(n.as_i64().unwrap_or(0) >= 2),
        _ => None,
    }
}

/// `swaymsg -t get_tree`: the focused node's `fullscreen_mode`, where 0 is
/// none, 1 is fullscreen on its output and 2 is global.
pub fn sway_fullscreen(json: &str) -> Option<bool> {
    let v: serde_json::Value = serde_json::from_str(json).ok()?;
    fn focused(v: &serde_json::Value) -> Option<&serde_json::Value> {
        if v.get("focused") == Some(&serde_json::Value::Bool(true)) {
            return Some(v);
        }
        for key in ["nodes", "floating_nodes"] {
            for child in v.get(key).and_then(|n| n.as_array()).into_iter().flatten() {
                if let Some(f) = focused(child) {
                    return Some(f);
                }
            }
        }
        None
    }
    // A tree with nothing focused is a session with nothing in the foreground,
    // which is an answer.
    let Some(node) = focused(&v) else { return Some(false) };
    Some(node.get("fullscreen_mode").and_then(|m| m.as_i64()).unwrap_or(0) >= 1)
}

/// `xprop -root _NET_ACTIVE_WINDOW` -> `_NET_ACTIVE_WINDOW(WINDOW): window id # 0x2400003`.
pub fn x11_active_window(out: &str) -> Option<String> {
    let id = out.rsplit('#').next()?.trim().split(',').next()?.trim();
    // 0x0 is what a root window reports when no window is active - and what
    // XWayland reports always, because no window manager owns that root.
    if !id.starts_with("0x") || id == "0x0" {
        return None;
    }
    Some(id.to_string())
}

/// D18's primary signal on X11, verbatim: `_NET_WM_STATE_FULLSCREEN`.
pub fn x11_fullscreen(state: &str) -> bool {
    state.contains("_NET_WM_STATE_FULLSCREEN")
}

/// When an owner's pause ends by itself (F17): `{"until": <unix seconds>}` in
/// the pause file. None for a pause that lasts until it is lifted, which is
/// an empty file, as every writer before this left it, and any body this
/// cannot read: the owner asked for a pause, and that is the safe reading.
fn pause_until(body: &[u8]) -> Option<u64> {
    serde_json::from_slice::<serde_json::Value>(body).ok()?.get("until")?.as_u64()
}

/// Whether the owner's pause holds at `now`. A pause whose time has come is
/// lifted here, its file removed as resuming removes it, so the app, the
/// tray and `dscp-worker status` read it as over too.
fn owner_paused(file: &std::path::Path, now: u64) -> bool {
    let Ok(body) = std::fs::read(file) else { return false };
    match pause_until(&body) {
        Some(until) if now >= until => {
            let _ = std::fs::remove_file(file);
            false
        }
        _ => true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(a: &str, b: &str) -> (String, String) {
        (a.to_string(), b.to_string())
    }

    #[test]
    fn a_lab_machine_does_not_yield_because_somebody_is_watching_a_video_on_it() {
        // D16 leans on Tier 1 as an anchor and a verifier. A student playing a
        // video on a lab machine would otherwise take it out of the anchor set
        // for as long as the video ran, and the department has already decided
        // that machine contributes.
        assert!(!Config::from_env(1).fullscreen);
        assert!(Config::from_env(2).fullscreen);
        // The guards that are about the hardware apply to both.
        for tier in [1, 2] {
            assert!(Config::from_env(tier).battery);
            assert!(Config::from_env(tier).thermal);
            assert!(Config::from_env(tier).foreign_gpu);
        }
    }

    fn paused_guard(dir: &std::path::Path) -> (Guard, std::path::PathBuf) {
        let file = dir.join("paused");
        let cfg = Config { enabled: false, ..Config::default() };
        (Guard::new(cfg).with_pause_file(file.clone()), file)
    }

    #[test]
    fn an_owner_pause_yields_at_once_and_resumes_at_once() {
        let dir = std::env::temp_dir().join(format!("dscp-pause-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // Sensor guards off: the owner's say does not depend on them.
        let (g, file) = paused_guard(&dir);
        assert!(g.enabled());
        assert_eq!(g.active(), vec!["owner pause"]);
        let t = Instant::now();
        assert_eq!(g.step(&g.sample(), t), None);

        std::fs::write(&file, b"").unwrap();
        // One sample, not FIRE_SAMPLES: a sensor is debounced, a person is not.
        let v = g.step(&g.sample(), t).expect("the first sample fires");
        assert_eq!(v, Verdict { yielded: true, reason: "paused".into() });
        assert!(g.yielded());

        std::fs::remove_file(&file).unwrap();
        // And no RELEASE_HOLD on the way back.
        let v = g.step(&g.sample(), t + Duration::from_millis(1)).expect("released");
        assert!(!v.yielded);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_pause_until_a_time_ends_by_itself_and_one_without_does_not() {
        let dir = std::env::temp_dir().join(format!("dscp-pause-until-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("paused");
        assert!(!owner_paused(&file, 1000), "no file, no pause");

        // Until lifted: empty, as before F17, or unreadable.
        for body in [&b""[..], b"{}", b"not json", b"{\"until\": \"soon\"}"] {
            std::fs::write(&file, body).unwrap();
            assert!(owner_paused(&file, u64::MAX), "{body:?}");
            assert!(file.exists());
        }

        std::fs::write(&file, br#"{"until": 5000}"#).unwrap();
        assert_eq!(pause_until(&std::fs::read(&file).unwrap()), Some(5000));
        assert!(owner_paused(&file, 4999));
        assert!(file.exists());
        // Its time come: lifted, and the file gone as a resume removes it.
        assert!(!owner_paused(&file, 5000));
        assert!(!file.exists());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_trainer_that_starts_after_the_machine_yielded_is_stopped() {
        let (g, _) = paused_guard(&std::env::temp_dir());
        let gone = Arc::new(AtomicBool::new(false));
        assert!(!g.hold(41, "j", Arc::clone(&gone)), "not yielded: it runs");
        g.release();

        // Paused while the model was being fetched: nothing to stop then, and
        // the next sample says the same, so the trainer would never be stopped.
        g.step(&[Signal::Paused], Instant::now()).expect("fires");
        assert_eq!(g.step(&[Signal::Paused], Instant::now()), None);
        assert!(g.hold(42, "j", Arc::clone(&gone)), "yielded: the caller stops it");
        assert!(g.running.lock().unwrap().is_none());
    }

    #[test]
    fn a_pause_that_overlapped_a_sensor_keeps_the_sensor_hold() {
        let (g, _) = paused_guard(&std::env::temp_dir());
        let t = Instant::now();
        g.step(&[Signal::Paused, Signal::Battery], t).expect("fires");
        // Everything clear, but the battery was part of it: that one flaps.
        assert_eq!(g.step(&[], t + Duration::from_secs(1)), None);
        assert!(g.step(&[], t + RELEASE_HOLD + Duration::from_secs(1)).is_some());
    }

    #[test]
    fn a_desktop_has_no_battery_guard_to_configure() {
        // No Mains supply at all: this is not "on battery", it is a machine the
        // question does not apply to.
        assert_eq!(on_battery_from(&[]), None);
        assert_eq!(on_battery_from(&[s("Battery", "")]), None);
    }

    #[test]
    fn a_laptop_is_on_battery_only_when_every_mains_supply_is_offline() {
        assert_eq!(on_battery_from(&[s("Mains", "1"), s("Battery", "")]), Some(false));
        assert_eq!(on_battery_from(&[s("Mains", "0"), s("Battery", "")]), Some(true));
        // A dock and a charger: one plugged in is plugged in.
        assert_eq!(on_battery_from(&[s("Mains", "0"), s("Mains", "1")]), Some(false));
        assert_eq!(on_battery_from(&[s("Mains", "0"), s("Mains", "0")]), Some(true));
    }

    #[test]
    fn a_throttle_reason_the_driver_will_not_report_is_not_a_throttle() {
        // Verified against a real RTX 3060: `temperature.gpu.tlimit` is [N/A]
        // on this driver, and a reason that reads [N/A] must not be taken as
        // Active or every card without the counter yields permanently.
        let g = gpu_from("52, 8, [N/A], [N/A]").unwrap();
        assert!(!g.thermal_throttled);
        assert_eq!(g.temp_c, 52.0);
        assert_eq!(g.util_pct, 8.0);
        let g = gpu_from("52, 8, Not Active, Not Active").unwrap();
        assert!(!g.thermal_throttled);
        let g = gpu_from("91, 99, Not Active, Active").unwrap();
        assert!(g.thermal_throttled, "hardware thermal slowdown is heat");
        let g = gpu_from("91, 99, Active, Not Active").unwrap();
        assert!(!g.thermal_throttled, "the software field is a clock policy");
    }

    #[test]
    fn a_throttle_on_a_cold_card_is_not_heat() {
        // Measured on node-b, a laptop RTX 3060 idling at 55 C and 13 W:
        // `sw_thermal_slowdown` reads Active on about one sample in three, in
        // lockstep with `sw_power_cap`. Two in a row clears FIRE_SAMPLES, so
        // that machine yielded within twenty seconds of every job it was
        // handed and never completed one.
        let cold = gpu_from("55, 0, Active, Not Active").unwrap();
        assert!(!cold.thermal_throttled, "a software thermal report is not heat");
        assert!(!cold.is_hot(DEFAULT_TEMP_C), "55 C is not a thermal yield");

        // And not near the threshold either. This assertion used to be the
        // opposite, which is what stopped node-a at 73 C on a card whose limit
        // is 85 - see `gpu_from` for why the software field is no longer read.
        assert!(!gpu_from("78, 99, Active, Not Active").unwrap().is_hot(DEFAULT_TEMP_C));
        // And the thermometer alone is always enough, throttle reported or not.
        assert!(gpu_from("86, 99, Not Active, Not Active").unwrap().is_hot(DEFAULT_TEMP_C));
        assert!(!gpu_from("70, 99, Not Active, Not Active").unwrap().is_hot(DEFAULT_TEMP_C));
    }

    #[test]
    fn a_power_cap_filed_under_the_thermal_field_is_not_heat() {
        // What `a_throttle_on_a_cold_card_is_not_heat` above could not catch.
        // That test rejects a throttle reported *far* below the threshold;
        // node-a reports one at 73 C under ordinary sustained load, which is
        // inside `THROTTLE_MARGIN_C` of an 85 C threshold, so the guard stopped
        // a healthy multi-group run twelve degrees below its own limit and the
        // job re-planned down to one group.
        //
        // The evidence it is not heat: on node-a the driver's own counters read
        // `SW Thermal Slowdown: 49,889,011 us` and `SW Power Capping:
        // 49,889,011 us` - the same number, because they are the same event -
        // while `HW Thermal Slowdown` is 0.
        let capped = gpu_from("73, 99, Active, Not Active, Active").unwrap();
        assert!(!capped.thermal_throttled, "a power cap is not a temperature");
        assert!(!capped.is_hot(DEFAULT_TEMP_C));

        // Nor is it, with the power cap absent. Filtering on the coincidence was
        // the second attempt and node-a yielded again the very next run: the
        // cumulative counters match but the instants do not always.
        let thermal = gpu_from("73, 99, Active, Not Active, Not Active").unwrap();
        assert!(!thermal.thermal_throttled);
        assert!(!thermal.is_hot(DEFAULT_TEMP_C), "73 C is 12 C below the limit");

        // What still stops a run: the thermometer, and the card's own hardware
        // protection. Neither is a driver clock policy.
        assert!(gpu_from("85, 99, Not Active, Not Active, Active").unwrap().is_hot(DEFAULT_TEMP_C));
        assert!(gpu_from("72, 99, Not Active, Active, Not Active").unwrap().thermal_throttled);

        // A *hardware* thermal slowdown is heat whatever else is active, and the
        // thermometer alone is always enough.
        assert!(gpu_from("73, 99, Active, Active, Active").unwrap().is_hot(DEFAULT_TEMP_C));
        assert!(gpu_from("86, 99, Not Active, Not Active, Active").unwrap().is_hot(DEFAULT_TEMP_C));
    }

    #[test]
    fn two_cards_report_the_hotter_and_the_busier() {
        let g = gpu_from("40, 3, Not Active, Not Active\n88, 97, Not Active, Not Active").unwrap();
        assert_eq!(g.temp_c, 88.0);
        assert_eq!(g.util_pct, 97.0);
    }

    #[test]
    fn nvidia_smi_saying_nothing_is_not_a_reading_of_zero() {
        assert_eq!(gpu_from(""), None);
        assert_eq!(gpu_from("no devices were found"), None);
    }

    #[test]
    fn a_wsl_machine_reads_its_power_from_windows() {
        // S9. PowerShell's output for WMI's `BatteryStatus.PowerOnline`.
        assert_eq!(on_battery_power_online("True\r\n"), Some(false), "on the mains");
        assert_eq!(on_battery_power_online("False\r\n"), Some(true), "on battery");
        // Two batteries: one charging means the mains are there.
        assert_eq!(on_battery_power_online("False\r\nTrue\r\n"), Some(false));
        // A desktop has no battery, and anything else is not an answer.
        assert_eq!(on_battery_power_online(""), None);
        assert_eq!(on_battery_power_online("\r\n"), None);
        assert_eq!(on_battery_power_online("Get-CimInstance : Access denied"), None);
    }

    #[test]
    fn windows_power_and_screen_read_as_linux_ones_do() {
        // A laptop off the mains, on them, and a desktop with no battery.
        assert_eq!(on_battery_windows(0, 0), Some(true));
        assert_eq!(on_battery_windows(1, 8), Some(false));
        assert_eq!(on_battery_windows(1, 128), None);
        assert_eq!(on_battery_windows(255, 255), None);
        // A game or a slide show, against a desktop, a lock screen, a store app.
        assert!(fullscreen_windows(2) && fullscreen_windows(3) && fullscreen_windows(4));
        assert!(!fullscreen_windows(5) && !fullscreen_windows(1) && !fullscreen_windows(7));
        // Session 0 has no desktop: nothing there is fullscreen (W40).
        assert!(no_desktop(0) && !no_desktop(1) && !no_desktop(u32::MAX));
    }

    #[test]
    fn maximized_is_not_fullscreen() {
        // A maximized editor is somebody working. Yielding for it would take a
        // lab machine out of the pool for the whole working day.
        assert_eq!(hypr_fullscreen(r#"{"fullscreen": 1}"#), Some(false));
        assert_eq!(hypr_fullscreen(r#"{"fullscreen": 2}"#), Some(true));
        assert_eq!(hypr_fullscreen(r#"{"fullscreen": 0}"#), Some(false));
        // Hyprland before 0.42.
        assert_eq!(hypr_fullscreen(r#"{"fullscreen": true}"#), Some(true));
        assert_eq!(hypr_fullscreen(r#"{"fullscreen": false}"#), Some(false));
        // Captured from Hyprland 0.56.2 on the development laptop.
        let real = r#"{"address":"0x5640627634c0","mapped":true,"class":"code",
            "title":"Visual Studio Code","pid":46672,"xwayland":false,
            "pinFullscreened":false,"fullscreen":0,"fullscreenClient":0}"#;
        assert_eq!(hypr_fullscreen(real), Some(false));
    }

    #[test]
    fn an_unanswerable_compositor_is_not_an_empty_desktop() {
        // No `fullscreen` key at all, so nothing was learned. `None`, which
        // never fires the guard - as opposed to `Some(false)`, which asserts
        // that nothing is fullscreen.
        assert_eq!(hypr_fullscreen(r#"{"class":"code"}"#), None);
        assert_eq!(hypr_fullscreen("not json"), None);
    }

    #[test]
    fn sway_reports_the_focused_node_however_deep_it_is() {
        let tree = r#"{"focused": false, "nodes": [
            {"focused": false, "nodes": [
                {"focused": true, "fullscreen_mode": 1, "nodes": []}
            ]}
        ]}"#;
        assert_eq!(sway_fullscreen(tree), Some(true));
        let tree = r#"{"focused": false, "nodes": [
            {"focused": true, "fullscreen_mode": 0, "nodes": []}
        ]}"#;
        assert_eq!(sway_fullscreen(tree), Some(false));
        // Nothing focused is an answer: nothing is in the foreground.
        assert_eq!(sway_fullscreen(r#"{"focused": false, "nodes": []}"#), Some(false));
    }

    #[test]
    fn xwaylands_root_window_is_never_a_window_to_ask_about() {
        // Captured on the development laptop: under Hyprland, XWayland's root
        // reports 0x0 forever because no window manager owns it. Treating that
        // as an id makes `xprop -id 0x0` fail on every single sample.
        assert_eq!(x11_active_window("_NET_ACTIVE_WINDOW(WINDOW): window id # 0x0"), None);
        assert_eq!(
            x11_active_window("_NET_ACTIVE_WINDOW(WINDOW): window id # 0x2400003").as_deref(),
            Some("0x2400003"),
        );
        // Some window managers list two.
        assert_eq!(
            x11_active_window("_NET_ACTIVE_WINDOW(WINDOW): window id # 0x2400003, 0x0").as_deref(),
            Some("0x2400003"),
        );
        assert_eq!(x11_active_window("_NET_ACTIVE_WINDOW:  not found."), None);
    }

    #[test]
    fn x11_fullscreen_is_the_atom_d18_names() {
        assert!(x11_fullscreen("_NET_WM_STATE(ATOM) = _NET_WM_STATE_FOCUSED, _NET_WM_STATE_FULLSCREEN"));
        assert!(!x11_fullscreen("_NET_WM_STATE(ATOM) = _NET_WM_STATE_MAXIMIZED_VERT"));
        assert!(!x11_fullscreen("_NET_WM_STATE:  not found."));
    }

    // ───────── a card that needs a reset ─────────

    #[test]
    fn the_recovery_action_a_faulted_card_reports_is_read_as_a_fault() {
        // node-c, 2026-11-05: `nvidia-smi -q` said "GPU Recovery Action : Reset"
        // for a day while every other field it was asked for still answered.
        assert_eq!(recovery_from("None\n"), Some(false));
        assert_eq!(recovery_from("Reset\n"), Some(true));
        assert_eq!(recovery_from("Drain_and_Reset\n"), Some(true));
        assert_eq!(recovery_from("Reboot\n"), Some(true));
        assert_eq!(recovery_from("[GPU requires reset]\n"), Some(true));
        // Two cards, one of them faulted: the machine is.
        assert_eq!(recovery_from("None\nReset\n"), Some(true));
        // Not supported by this card or driver is no answer, never a fault.
        assert_eq!(recovery_from("[N/A]\n"), None);
        assert_eq!(recovery_from("N/A\n"), None);
        assert_eq!(recovery_from(""), None);
        assert_eq!(recovery_from("[Not Supported]\n"), None);
    }

    #[test]
    fn a_card_cuda_cannot_use_yields_at_once_and_stays_yielded() {
        // Not a sensor that flaps: the trainer found the card unusable, and
        // waiting four seconds would hand the same assignment out again.
        let g = guard();
        assert!(!g.gpu_faulted());
        g.mark_gpu_fault("no usable CUDA device");
        assert!(g.gpu_faulted());
        assert!(g.sample().contains(&Signal::GpuFault));
        let t = Instant::now();
        let v = g.step(&[Signal::GpuFault], t).expect("fires on the first sample");
        assert!(v.yielded && v.reason == "gpu-fault", "{v:?}");
        // A card that needs a reset is not fixed by the agent watching it.
        assert!(g.sample().contains(&Signal::GpuFault));
    }

    #[test]
    fn a_card_fault_is_said_with_the_sensor_guards_off() {
        // DSCP_GUARD=0 turns off this machine's opinions about batteries and
        // games. A card that cannot run CUDA is not an opinion.
        let g = Guard::new(Config { enabled: false, ..Config::default() });
        g.mark_gpu_fault("no usable CUDA device");
        assert!(g.sample().contains(&Signal::GpuFault));
    }

    #[test]
    fn every_reason_a_machine_steps_aside_has_words_on_the_page_and_in_the_tray() {
        // The page and the desktop's tray both say these from one file, and a
        // code missing from it reaches a person as `gpu-fault`.
        let words: serde_json::Value =
            serde_json::from_str(include_str!("../../dashboard/lib/aside.json")).expect("aside.json parses");
        for s in
            [Signal::Paused, Signal::Battery, Signal::Thermal, Signal::Fullscreen, Signal::ForeignGpu, Signal::GpuFault]
        {
            assert!(words[s.label()].is_string(), "{} has no words in aside.json", s.label());
        }
    }

    // ───────── debouncing ─────────

    fn guard() -> Guard {
        Guard::new(Config::default())
    }

    #[test]
    fn one_sample_is_never_enough_to_yield() {
        // D18 asks for more than three consecutive seconds. A single spike -
        // a compile that pegs the GPU for a second, a window that goes
        // fullscreen while somebody scrubs a video - is not a departure.
        let g = guard();
        let t = Instant::now();
        assert_eq!(g.step(&[Signal::ForeignGpu], t), None);
        assert!(!g.yielded());
        assert!(g.step(&[Signal::ForeignGpu], t + Duration::from_secs(2)).is_some());
        assert!(g.yielded());
    }

    #[test]
    fn a_signal_that_clears_before_it_fires_resets_the_count() {
        let g = guard();
        let t = Instant::now();
        assert_eq!(g.step(&[Signal::Fullscreen], t), None);
        assert_eq!(g.step(&[], t + Duration::from_secs(2)), None);
        // Back to zero, so this is the first sample again and not the second.
        assert_eq!(g.step(&[Signal::Fullscreen], t + Duration::from_secs(4)), None);
        assert!(!g.yielded());
    }

    #[test]
    fn rejoining_waits_a_minute_and_yielding_does_not() {
        // The asymmetry is the design: yielding costs the pool a node, and
        // un-yielding costs a model load. A game alt-tabbed for five seconds
        // is not a game that has finished.
        let g = guard();
        let t = Instant::now();
        g.step(&[Signal::Fullscreen], t);
        g.step(&[Signal::Fullscreen], t + Duration::from_secs(2));
        assert!(g.yielded());
        assert_eq!(g.step(&[], t + Duration::from_secs(4)), None);
        assert_eq!(g.step(&[], t + Duration::from_secs(40)), None);
        assert!(g.yielded());
        let v = g.step(&[], t + Duration::from_secs(64)).expect("released after a clear minute");
        assert!(!v.yielded);
        assert_eq!(v.reason, "");
    }

    #[test]
    fn a_flicker_during_the_release_hold_restarts_it() {
        let g = guard();
        let t = Instant::now();
        g.step(&[Signal::Fullscreen], t);
        g.step(&[Signal::Fullscreen], t + Duration::from_secs(2));
        assert_eq!(g.step(&[], t + Duration::from_secs(4)), None);
        // Alt-tabbed back in at 50 s. The minute starts again from there, so
        // 64 s - which would have released - must not.
        assert_eq!(g.step(&[Signal::Fullscreen], t + Duration::from_secs(50)), None);
        assert_eq!(g.step(&[], t + Duration::from_secs(52)), None);
        assert_eq!(g.step(&[], t + Duration::from_secs(64)), None);
        assert!(g.yielded());
        assert!(g.step(&[], t + Duration::from_secs(113)).is_some());
    }

    #[test]
    fn a_yield_reports_every_signal_that_fired() {
        // A laptop unplugged to play a game fires two. Reporting only the first
        // makes the release look premature when one of them clears.
        let g = guard();
        let t = Instant::now();
        g.step(&[Signal::Battery, Signal::Fullscreen], t);
        let v = g.step(&[Signal::Battery, Signal::Fullscreen], t + Duration::from_secs(2)).unwrap();
        assert_eq!(v.reason, "battery,fullscreen");
    }

    #[test]
    fn a_changed_reason_is_reported_and_an_unchanged_one_is_not() {
        let g = guard();
        let t = Instant::now();
        g.step(&[Signal::Battery], t);
        assert!(g.step(&[Signal::Battery], t + Duration::from_secs(2)).is_some());
        // Still yielded for the same reason: nothing to say.
        assert_eq!(g.step(&[Signal::Battery], t + Duration::from_secs(4)), None);
        // Still yielded, different reason: the dashboard would otherwise show
        // "battery" for a machine that is now plugged in and running a game.
        let v = g.step(&[Signal::Fullscreen], t + Duration::from_secs(6)).unwrap();
        assert!(v.yielded);
        assert_eq!(v.reason, "fullscreen");
    }

    #[test]
    fn guards_switched_off_report_nothing_rather_than_not_yielded() {
        // The wire is left exactly as it was before this existed. A machine
        // with the guards disabled has no opinion, and `yielded: false` is an
        // opinion.
        let g = Guard::new(Config { enabled: false, ..Config::default() });
        assert_eq!(g.verdict(), None);
        assert!(!g.yielded());
        let g = guard();
        assert_eq!(g.verdict(), Some(Verdict { yielded: false, reason: String::new() }));
    }

    #[test]
    fn foreign_gpu_load_is_only_read_while_nothing_of_ours_is_on_the_card() {
        // Per-process attribution is not available - NVML returns
        // NVML_VALUE_NOT_AVAILABLE under WDDM, and `nvidia-smi pmon` reports
        // `-` for a graphics process's sm% on Linux - so the only honest
        // reading of device utilisation is one taken when we are not using it.
        let g = guard();
        assert!(!g.training());
        g.hold(4242, "job-1", Arc::new(AtomicBool::new(false)));
        assert!(g.training());
        g.release();
        assert!(!g.training());
    }

    #[test]
    fn the_load_is_ours_from_the_moment_an_assignment_is_accepted() {
        // A minute passes between accepting a job and a trainer existing -
        // provisioning, then a cold model load - and the card is being filled on
        // our behalf for all of it. Reading device utilisation as foreign in
        // that window is what made two workers on one laptop yield to each
        // other: each excused the other's group from outer steps while the run
        // reported as data-parallel.
        let g = guard();
        assert!(!g.training());
        g.commit();
        assert!(g.training(), "an accepted assignment is our own load");
        // And the trainer arriving does not un-commit it, nor does the trainer
        // exiting end it: the attempt is over when the agent says so.
        g.hold(4242, "job-1", Arc::new(AtomicBool::new(false)));
        g.release();
        assert!(g.training());
        g.uncommit();
        assert!(!g.training());
    }

    #[test]
    fn standing_down_stops_the_trainer_exactly_once() {
        let g = guard();
        let gone = Arc::new(AtomicBool::new(false));
        let stopped = Arc::new(Mutex::new(Vec::<(u32, String)>::new()));
        let seen = Arc::clone(&stopped);
        let stop = move |pid: u32, job: &str, _g: &Arc<AtomicBool>, why: &str| {
            seen.lock().unwrap().push((pid, format!("{job}: {why}")));
        };
        g.hold(99, "job-7", gone);
        g.stand_down("battery", &stop);
        // A second guard firing while the first stop is still in flight must
        // not send a second SIGTERM to a pid that may already have been reused.
        g.stand_down("battery", &stop);
        let seen = stopped.lock().unwrap();
        assert_eq!(seen.len(), 1);
        assert_eq!(seen[0].0, 99);
        assert_eq!(seen[0].1, "job-7: D18 yield (battery)");
    }
}
