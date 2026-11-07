//! The worker agent, as the desktop app sees it (D31).
//!
//! The agent is the same `dscp-worker agent` a lab machine runs as a service,
//! and it stays the only thing that talks to the pool as this machine. The app
//! reads what it publishes (`status.json`), leaves it the files it watches
//! (`paused`, `pair.request`, `clear.request`, `agent-stop-<pid>`), and - when nothing else is running it - starts
//! it and stops it. `worker/src/status.rs` is the other half of this.

use std::fs::File;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Said where something needs a pool and this machine is in none.
pub const NO_POOL: &str = "This machine is in no pool yet. Join one in Settings.";

/// A status older than this was written by an agent that is no longer running.
/// The agent rewrites it at least every heartbeat (30 s).
const FRESH_S: u64 = 75;

pub fn home() -> PathBuf {
    if let Some(h) = std::env::var_os("DSCP_HOME") {
        return PathBuf::from(h);
    }
    let base = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE"));
    base.map(PathBuf::from).unwrap_or_else(|| PathBuf::from(".")).join(".dscp")
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// What the owner sets in the app. Kept beside the agent's own files, so the
/// whole of this machine's DSCP state is one folder.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct Settings {
    pub orchestrator: String,
    pub web_url: String,
    pub node_name: String,
    pub enrolment_secret: String,
    pub vram_limit_gb: Option<f64>,
    pub manage_agent: bool,
}

impl Default for Settings {
    fn default() -> Self {
        // No coordinator until one is joined or set (S10): a guessed address
        // started an agent that built gigabytes of runtime for no pool.
        let orchestrator = std::env::var("DSCP_ORCHESTRATOR").unwrap_or_default();
        Self {
            web_url: default_web(&orchestrator),
            orchestrator,
            node_name: std::env::var("DSCP_NODE_ID").unwrap_or_default(),
            enrolment_secret: String::new(),
            vram_limit_gb: None,
            manage_agent: true,
        }
    }
}

/// The dashboard: the coordinator serves its own pages (D36). Anything else,
/// the compose file's port 3000 among them, is set by hand.
fn default_web(orchestrator: &str) -> String {
    orchestrator.trim_end_matches('/').to_string()
}

/// Whether this machine has a pool to work for: one joined by link, or a
/// coordinator set by hand. No agent is started without one (S10).
pub fn has_pool(s: &Settings) -> bool {
    has_pool_from(pool(), s)
}

fn has_pool_from(pool: Option<Value>, s: &Settings) -> bool {
    pool.is_some() || !s.orchestrator.trim().is_empty()
}

fn settings_file() -> PathBuf {
    home().join("desktop.json")
}

pub fn load_settings() -> Settings {
    std::fs::read(settings_file()).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default()
}

/// Readable by this user only: it holds the enrolment secret, and written with
/// the default mode any other user of a lab machine could read it (S20).
pub fn save_settings(s: &Settings) -> Result<(), String> {
    save_settings_at(&settings_file(), s)
}

fn save_settings_at(path: &Path, s: &Settings) -> Result<(), String> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    let tmp = path.with_extension("json.tmp");
    let body = serde_json::to_vec_pretty(s).map_err(|e| e.to_string())?;
    let _ = std::fs::remove_file(&tmp);
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut f = opts.open(&tmp).map_err(|e| e.to_string())?;
    std::io::Write::write_all(&mut f, &body).map_err(|e| e.to_string())?;
    drop(f);
    std::fs::rename(&tmp, path).map_err(|e| e.to_string())
}

/// Whether `pid` runs, as the worker's `release::alive` asks it.
#[cfg(unix)]
fn alive(pid: u32) -> bool {
    // A pid past i32 is no process; 0 or a negative number would name a
    // process group, which always "exists".
    let Ok(pid) = libc::pid_t::try_from(pid) else { return false };
    if pid <= 0 {
        return false;
    }
    // Signal 0 checks without sending. EPERM means it exists and is not ours,
    // which for an agent run as a service is exactly the case to allow.
    let r = unsafe { libc::kill(pid, 0) };
    r == 0 || std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
}

/// On Windows the process's exit code, where every agent used to read as
/// running: a crashed one showed as sharing for 75 s (U41).
#[cfg(windows)]
fn alive(pid: u32) -> bool {
    use windows_sys::Win32::Foundation::{CloseHandle, GetLastError, ERROR_ACCESS_DENIED, STILL_ACTIVE};
    use windows_sys::Win32::System::Threading::{GetExitCodeProcess, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION};
    // SAFETY: the handle is checked before use and closed once; `code` is a
    // local the call writes one u32 to.
    unsafe {
        let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
        if handle.is_null() {
            // Denied: it runs, as somebody else. Anything else: no such process.
            return GetLastError() == ERROR_ACCESS_DENIED;
        }
        let mut code = 0u32;
        let asked = GetExitCodeProcess(handle, &mut code) != 0;
        CloseHandle(handle);
        !asked || code == STILL_ACTIVE as u32
    }
}

#[cfg(not(any(unix, windows)))]
fn alive(_pid: u32) -> bool {
    true
}

/// Whether a published status is a live agent's.
pub fn fresh(v: &Value) -> bool {
    let updated = v["updated_at"].as_u64().unwrap_or(0);
    let pid = v["pid"].as_u64().unwrap_or(0) as u32;
    !v["stopped"].as_bool().unwrap_or(false) && now().saturating_sub(updated) < FRESH_S && alive(pid)
}

/// The agent's status, with when the owner's pause ends, which is the app's
/// own file and not the agent's to publish.
pub fn read_status() -> Option<Value> {
    let mut v = status_from(&std::fs::read(home().join("status.json")).ok()?)?;
    if let Some(until) = paused_until().filter(|_| paused()) {
        v["paused_until"] = Value::from(until);
    }
    Some(v)
}

/// A published status, marked with whether it is a live agent's. Nothing for
/// anything but a JSON object: setting a field on an array or a number panics,
/// and this app aborts on a panic, at every launch while the file stays.
fn status_from(raw: &[u8]) -> Option<Value> {
    let mut v: Value = serde_json::from_slice(raw).ok()?;
    let f = fresh(&v);
    v.as_object_mut()?.insert("fresh".into(), Value::Bool(f));
    Some(v)
}

/// The owner's pause: empty for one that lasts until resumed, or
/// `{"until": <unix seconds>}` for one that ends by itself, which the agent's
/// guard lifts when its time comes (F17, `guard::pause_until` in the worker).
fn pause_file() -> PathBuf {
    home().join("paused")
}

/// When a pause ends by itself; None for one until resumed, or none at all.
pub fn until_in(body: &[u8]) -> Option<u64> {
    serde_json::from_slice::<Value>(body).ok()?.get("until")?.as_u64()
}

pub fn paused_until() -> Option<u64> {
    until_in(&std::fs::read(pause_file()).ok()?)
}

/// Paused at `now`. A pause past its time is over even before an agent has
/// lifted it: none may be running to.
fn paused_at(file: &Path, now: u64) -> bool {
    std::fs::read(file).is_ok_and(|body| until_in(&body).is_none_or(|until| until > now))
}

pub fn paused() -> bool {
    paused_at(&pause_file(), now())
}

fn write_pause(file: &Path, on: bool, until: Option<u64>) -> Result<(), String> {
    if on {
        let body = until.map(|u| serde_json::json!({ "until": u }).to_string()).unwrap_or_default();
        write_file(file, body.as_bytes())
    } else {
        match std::fs::remove_file(file) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(unwritable(file, e)),
            _ => Ok(()),
        }
    }
}

/// A file this app leaves the agent, written; failing, a sentence that says
/// which file. The bare error read "Permission denied (os error 13)", with
/// nothing to say it was this machine's DSCP folder (U16).
fn write_file(file: &Path, body: &[u8]) -> Result<(), String> {
    std::fs::write(file, body).map_err(|e| unwritable(file, e))
}

fn unwritable(file: &Path, e: std::io::Error) -> String {
    format!("{} could not be written: {e}", file.display())
}

/// Pause sharing, until `until` or until resumed; or resume.
pub fn set_paused(on: bool, until: Option<u64>) -> Result<(), String> {
    write_pause(&pause_file(), on, until)
}

/// When a pause chosen as `span` ends, from `now` on this machine's clock:
/// `hour` an hour on, `tomorrow` at the next eight in the morning here.
/// Anything else lasts until it is lifted.
pub fn pause_end<Tz: chrono::TimeZone>(span: &str, now: chrono::DateTime<Tz>) -> Option<u64> {
    let at = match span {
        "hour" => now + chrono::Duration::hours(1),
        "tomorrow" => {
            let eight = |day: chrono::NaiveDate| {
                day.and_hms_opt(8, 0, 0).and_then(|t| t.and_local_timezone(now.timezone()).earliest())
            };
            let today = eight(now.date_naive())?;
            if today > now {
                today
            } else {
                eight(now.date_naive().succ_opt()?)?
            }
        }
        _ => return None,
    };
    u64::try_from(at.timestamp()).ok()
}

/// A time on this machine's clock.
pub fn local(unix: u64) -> chrono::DateTime<chrono::Local> {
    use chrono::TimeZone;
    chrono::Local.timestamp_opt(unix as i64, 0).single().unwrap_or_else(chrono::Local::now)
}

/// When a pause ends, as the tray says it: the time today, else the day.
pub fn until_words<Tz: chrono::TimeZone>(until: chrono::DateTime<Tz>, now: chrono::DateTime<Tz>) -> String
where
    Tz::Offset: std::fmt::Display,
{
    let (day, today) = (until.date_naive(), now.date_naive());
    if day == today {
        until.format("%H:%M").to_string()
    } else if today.succ_opt() == Some(day) {
        until.format("tomorrow %H:%M").to_string()
    } else {
        until.format("%a %H:%M").to_string()
    }
}

pub fn request_pairing() -> Result<(), String> {
    write_file(&home().join("pair.request"), b"")
}

/// Ask the agent to empty its downloads (`storage::answer_clear` in the worker).
pub fn request_clear() -> Result<(), String> {
    write_file(&home().join("clear.request"), b"")
}

/// The lines of its own output this app shows of the agent it runs (F21).
pub const LOG_LINES: usize = 200;

/// The last `lines` lines of `text`, read from its last 64 KiB only: a log
/// is the agent's output since it last started, and can be long.
pub fn tail(text: &[u8], lines: usize) -> String {
    let from = text.len().saturating_sub(64 * 1024);
    let text = String::from_utf8_lossy(&text[from..]);
    let all: Vec<&str> = text.lines().collect();
    // Cut mid-line at 64 KiB: the first line is a piece, not a line.
    let skip = usize::from(from > 0 && all.len() > 1);
    let kept = &all[skip..];
    kept[kept.len().saturating_sub(lines)..].join("\n")
}

/// The end of `agent.log`, which `Agent::start` writes; empty when there is none.
pub fn agent_log() -> String {
    std::fs::read(home().join("agent.log")).map(|t| tail(&t, LOG_LINES)).unwrap_or_default()
}

/// Whether this machine was told, once, that closing the window does not
/// stop the app (F21). A file, as the rest of what this app keeps.
pub fn told_closing() -> bool {
    let file = home().join("told-closing");
    if file.exists() {
        return true;
    }
    let _ = std::fs::write(file, b"");
    false
}

/// The pool this machine joined (`dscp join`, D36), as the worker recorded it:
/// its id and name, its addresses, and this machine's name and tier. Nothing
/// secret is in it.
pub fn pool() -> Option<Value> {
    serde_json::from_slice(&std::fs::read(home().join("pool.json")).ok()?).ok()
}

/// Forget the pool. The machine's key stays, so joining the same pool again
/// is the same machine with its hours and credits.
pub fn leave_pool() -> Result<(), String> {
    match std::fs::remove_file(home().join("pool.json")) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e.to_string()),
        _ => Ok(()),
    }
}

/// What a person pasted, as the arguments `dscp join` takes: a link by itself,
/// or a code and where its coordinator is. `None` when it is neither, so the
/// page can say so before a process is started for it.
pub fn join_args(given: &str, at: &str) -> Option<Vec<String>> {
    let given = given.trim();
    // A link is one word of the characters `daemon/models/pool.py` writes.
    let word = |s: &str| !s.is_empty() && s.chars().all(|c| c.is_ascii_alphanumeric() || ":/#,=+.-[]".contains(c));
    if given.contains("dscp1,") {
        return word(given).then(|| vec![given.to_string()]);
    }
    let code: String = given.chars().filter(|c| c.is_ascii_alphanumeric()).collect();
    let at = at.trim();
    let plain = |s: &str| word(s) && !s.starts_with('-');
    ((8..=11).contains(&code.len()) && plain(given) && plain(at))
        .then(|| vec![given.to_string(), "--at".to_string(), at.to_string()])
}

/// A code and the pool a person said yes to in this app, as `dscp join`
/// arguments (S4): the pool `dscp discover` found and showed them by its words.
pub fn confirmed_args(given: &str, pool_id: &str) -> Option<Vec<String>> {
    let given = given.trim();
    let code = given.chars().filter(|c| c.is_ascii_alphanumeric()).count();
    let plain = !given.starts_with('-') && given.chars().all(|c| c.is_ascii_alphanumeric() || c == '-');
    let id = pool_id.len() == 32 && pool_id.chars().all(|c| c.is_ascii_hexdigit());
    ((8..=11).contains(&code) && plain && id).then(|| vec![given.into(), "--pool".into(), pool_id.into()])
}

/// The worker, run as `bin`, with no console window on Windows (U41): this
/// app has none, so each `dscp-worker.exe` it started opened one, and closing
/// that window stopped the agent in it.
fn worker(bin: &Path) -> Command {
    #[allow(unused_mut)]
    let mut cmd = Command::new(bin);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    cmd.stdin(Stdio::null());
    cmd
}

/// Why this machine lends no GPU, when it cannot (D40): the catalogue's
/// `no-nvidia-here`. A Mac is known before any agent runs; any other machine
/// by what its running agent says.
pub fn cannot_lend() -> Option<Value> {
    if cfg!(target_os = "macos") {
        let all: Value = serde_json::from_str(include_str!("../../../daemon/problems.json")).ok()?;
        let mut p = all.get("no-nvidia-here")?.clone();
        p["code"] = Value::from("no-nvidia-here");
        return Some(p);
    }
    // A live agent's word only, as the tray's `state_key` takes it, so the
    // window and the tray never disagree.
    let said = read_status().filter(|v| v["fresh"].as_bool() == Some(true))?;
    said["problems"].as_array()?.iter().find(|p| p["code"] == "no-nvidia-here").cloned()
}

/// What `dscp discover` says this network leads to (S4): `found`, and then the
/// pool's `name`, `words`, `pool_id` and the rung that found it, or `why` not.
/// It sends nothing that carries authority, so asking costs a second or two.
pub fn discover() -> Result<Value, String> {
    let bin = worker_binary().ok_or("the dscp-worker program was not found beside this app")?;
    let home = home();
    std::fs::create_dir_all(&home).map_err(|e| e.to_string())?;
    let out = worker(&bin)
        .args(["discover", "--json"])
        .env("DSCP_HOME", &home)
        .output()
        .map_err(|e| format!("could not start {}: {e}", bin.display()))?;
    discovered(&String::from_utf8_lossy(&out.stdout)).ok_or_else(|| {
        let mut text = String::from_utf8_lossy(&out.stdout).into_owned();
        text.push_str(&String::from_utf8_lossy(&out.stderr));
        join_failure(&text)
    })
}

/// The answer in what `dscp discover --json` printed: its last JSON object.
fn discovered(stdout: &str) -> Option<Value> {
    stdout.lines().rev().find_map(|l| serde_json::from_str::<Value>(l).ok().filter(Value::is_object))
}

/// The line of the worker's output a person should read when joining failed.
fn join_failure(output: &str) -> String {
    let said = output.split("FAIL: ").nth(1).map(str::trim).filter(|s| !s.is_empty()).unwrap_or_else(|| output.trim());
    if said.is_empty() {
        "joining did not finish, and the worker said nothing".into()
    } else {
        said.to_string()
    }
}

/// Run `dscp join` for this home. The pool as recorded, on success. A code
/// with no address goes to the pool the person said yes to (`said_yes`).
pub fn join(given: &str, at: &str, said_yes: &str) -> Result<Value, String> {
    let args = if at.trim().is_empty() && !said_yes.is_empty() {
        confirmed_args(given, said_yes)
    } else {
        join_args(given, at)
    };
    let args = args.ok_or(
        "That is not a join link or a code. Paste the whole link, or type the code and the \
         coordinator's address.",
    )?;
    let bin = worker_binary().ok_or("the dscp-worker program was not found beside this app")?;
    let home = home();
    std::fs::create_dir_all(&home).map_err(|e| e.to_string())?;
    let out = worker(&bin)
        .arg("join")
        .args(&args)
        .env("DSCP_HOME", &home)
        .output()
        .map_err(|e| format!("could not start {}: {e}", bin.display()))?;
    if !out.status.success() {
        let mut text = String::from_utf8_lossy(&out.stdout).into_owned();
        text.push_str(&String::from_utf8_lossy(&out.stderr));
        return Err(join_failure(&text));
    }
    pool().ok_or_else(|| "joined, and no record of the pool was left".to_string())
}

/// Where the worker binary is: the environment's, else this user's own copy
/// when it is a newer release than the one beside this app or on PATH.
///
/// The one beside this app is where the installers put it, and where `tauri
/// dev` copies the sidecar; a package puts it where only an administrator
/// writes, so a worker aligning to its pool's release puts that in
/// `$DSCP_HOME/bin` instead (S8), and it is started from there.
fn worker_binary() -> Option<PathBuf> {
    let name = if cfg!(windows) { "dscp-worker.exe" } else { "dscp-worker" };
    if let Some(p) = std::env::var_os("DSCP_WORKER_BIN").map(PathBuf::from) {
        return Some(p);
    }
    let beside = std::env::current_exe().ok().and_then(|e| e.parent().map(|d| d.join(name))).filter(|p| p.exists());
    let carried = beside.or_else(|| {
        std::env::var_os("PATH")
            .and_then(|paths| std::env::split_paths(&paths).map(|d| d.join(name)).find(|p| p.exists()))
    });
    let own = Some(home().join("bin").join(name)).filter(|p| p.is_file());
    match (own, carried) {
        (Some(own), Some(carried)) if newer(release_of(&own).as_deref(), release_of(&carried).as_deref()) => Some(own),
        (own, None) => own,
        (_, carried) => carried,
    }
}

/// What a worker binary says it is: `0.12.10` from `dscp-worker 0.12.10`.
fn release_of(bin: &Path) -> Option<String> {
    let out = worker(bin).arg("version").output().ok()?;
    let said = String::from_utf8_lossy(&out.stdout);
    (out.status.success()).then(|| said.trim().strip_prefix("dscp-worker ").map(str::to_string)).flatten()
}

/// Whether release `a` is later than `b`; one that does not say is neither.
fn newer(a: Option<&str>, b: Option<&str>) -> bool {
    let number = |v: &str| -> Vec<u64> {
        v.trim().trim_start_matches('v').split(['.', '-', '+']).take(3).map(|p| p.parse().unwrap_or(0)).collect()
    };
    match (a, b) {
        (Some(a), Some(b)) => number(a) > number(b),
        (Some(_), None) => true,
        _ => false,
    }
}

/// The agent this app started, if it started one.
#[derive(Default)]
pub struct Agent {
    child: Mutex<Option<Child>>,
    /// The pid of the last agent this app started. On Windows an agent that
    /// aligns to its pool's release goes on as a new process, which says it
    /// was started as this one (`started_as`), and is still this app's.
    started: Mutex<Option<u32>>,
}

/// The pid of the agent running now if it is the one started as `started`
/// and went on as another process (Windows has no exec).
fn successor(started: u32, status: Option<&Value>) -> Option<u32> {
    let v = status.filter(|v| v["fresh"].as_bool() == Some(true))?;
    let pid = v["pid"].as_u64()? as u32;
    (v["started_as"].as_u64() == Some(u64::from(started)) && pid != started).then_some(pid)
}

impl Agent {
    /// Whether the agent running now is ours. An agent some service started is
    /// watched, never stopped.
    pub fn managed(&self) -> bool {
        let Ok(mut slot) = self.child.lock() else { return false };
        match slot.as_mut().map(|c| c.try_wait()) {
            Some(Ok(None)) => true,
            Some(_) => {
                *slot = None;
                self.adopted().is_some()
            }
            None => self.adopted().is_some(),
        }
    }

    /// The agent this app started, gone on as another process, if it did.
    fn adopted(&self) -> Option<u32> {
        let started = (*self.started.lock().ok()?)?;
        successor(started, read_status().as_ref())
    }

    pub fn start(&self, s: &Settings) -> Result<(), String> {
        if self.managed() {
            return Ok(());
        }
        if read_status().is_some_and(|v| v["fresh"].as_bool() == Some(true)) {
            // Somebody else's agent - a service - is already sharing this GPU.
            // Two would take turns yielding to each other's load.
            return Ok(());
        }
        if let Some(p) = cannot_lend().filter(|_| cfg!(target_os = "macos")) {
            return Err(p["sentence"].as_str().unwrap_or_default().to_string());
        }
        if !has_pool(s) {
            return Err(NO_POOL.into());
        }
        let bin = worker_binary().ok_or("the dscp-worker program was not found beside this app")?;
        let home = home();
        std::fs::create_dir_all(&home).map_err(|e| e.to_string())?;
        // Truncated on each start: the agent's own output, for when something
        // goes wrong, not an archive.
        let log = File::create(home.join("agent.log")).map_err(|e| e.to_string())?;
        let mut cmd = worker(&bin);
        cmd.arg("agent").env("DSCP_HOME", &home).stdout(log.try_clone().map_err(|e| e.to_string())?).stderr(log);
        if pool().is_some() {
            // Joined by link (D36): the agent reads the pool, its own name and
            // its tier from `pool.json` and registers with its key. Anything
            // set here would win over that, and a name other than the one its
            // key enrolled under is a registration the pool refuses.
            for stale in ["DSCP_ORCHESTRATOR", "DSCP_TIER", "DSCP_NODE_ID", "DSCP_ENROLMENT_SECRET"] {
                cmd.env_remove(stale);
            }
        } else {
            cmd.env("DSCP_ORCHESTRATOR", &s.orchestrator).env("DSCP_TIER", "2");
            if !s.node_name.trim().is_empty() {
                cmd.env("DSCP_NODE_ID", s.node_name.trim());
            }
            if !s.enrolment_secret.is_empty() {
                cmd.env("DSCP_ENROLMENT_SECRET", &s.enrolment_secret);
            }
        }
        if let Some(gb) = s.vram_limit_gb.filter(|g| *g > 0.0) {
            cmd.env("DSCP_VRAM_LIMIT_GB", gb.to_string());
        }
        let child = cmd.spawn().map_err(|e| format!("could not start {}: {e}", bin.display()))?;
        if let Ok(mut started) = self.started.lock() {
            *started = Some(child.id());
        }
        if let Ok(mut slot) = self.child.lock() {
            *slot = Some(child);
        }
        Ok(())
    }

    /// Stop the agent this app started. SIGTERM on Unix or a file on Windows
    /// lets it stop its trainer and tell the orchestrator it is going.
    /// On Windows, kill only if it has not exited after 20 seconds.
    ///
    /// Taken out of its slot and the lock let go before the wait: held through
    /// it, every status poll's `managed` waited too, on the main thread, and the
    /// window and the tray froze for as long as the agent took to go (U15).
    pub fn stop(&self) {
        let Some(mut child) = self.child.lock().ok().and_then(|mut slot| slot.take()) else {
            self.stop_successor();
            return;
        };
        #[cfg(unix)]
        unsafe {
            libc::kill(child.id() as libc::pid_t, libc::SIGTERM);
        }
        // Windows has no SIGTERM for a console-less child. Named by its pid,
        // so only this child reads it (`stop_request` in the worker).
        #[cfg(not(unix))]
        let request = home().join(format!("agent-stop-{}", child.id()));
        #[cfg(not(unix))]
        let _ = std::fs::write(&request, b"");
        let deadline = Instant::now() + Duration::from_secs(20);
        while Instant::now() < deadline {
            if let Ok(Some(_)) = child.try_wait() {
                return;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        #[cfg(not(unix))]
        {
            if !matches!(child.try_wait(), Ok(Some(_))) {
                let _ = child.kill();
            }
            // An agent that read it deleted it; one ended here did not.
            let _ = std::fs::remove_file(&request);
        }
    }

    /// Stop the agent this app started after it went on as another process:
    /// asked by the pid it was started as, which it watches (Windows only;
    /// on Unix the release replaced it in place, the same pid).
    fn stop_successor(&self) {
        let Some(started) = self.started.lock().ok().and_then(|mut s| s.take()) else { return };
        let Some(pid) = successor(started, read_status().as_ref()) else { return };
        let request = home().join(format!("agent-stop-{started}"));
        let _ = std::fs::write(&request, b"");
        let deadline = Instant::now() + Duration::from_secs(20);
        while Instant::now() < deadline && alive(pid) {
            std::thread::sleep(Duration::from_millis(100));
        }
        let _ = std::fs::remove_file(&request);
    }

    pub fn restart(&self, s: &Settings) -> Result<(), String> {
        self.stop();
        self.start(s)
    }
}

/// Where to ask the pool, and the id of the key it answers TLS on when the
/// address is sealed (`worker/src/pin.rs`).
#[derive(Debug, Clone, PartialEq)]
pub struct Endpoint {
    pub url: String,
    pub pin: Option<String>,
}

/// The orchestrator to ask: the one the running agent is attached to, which is
/// the pool this machine is actually in, on the key the agent pinned (a
/// stand-in's own, D37); else the pool it joined, sealed where it was seen to
/// answer sealed and on the pool's key; else the configured one.
pub fn endpoint(s: &Settings) -> Endpoint {
    endpoint_from(read_status().filter(|v| v["fresh"].as_bool() == Some(true)), pool(), s)
}

fn endpoint_from(status: Option<Value>, pool: Option<Value>, s: &Settings) -> Endpoint {
    let text = |v: &Value| v.as_str().filter(|t| !t.is_empty()).map(str::to_string);
    let pool_id = pool.as_ref().and_then(|p| text(&p["pool_id"]));
    let (url, pin) = if let Some(url) = status.as_ref().and_then(|v| text(&v["orchestrator"])) {
        // An agent from before `pin` was published pinned the pool's own key.
        let pin = status.as_ref().and_then(|v| text(&v["pin"])).or(pool_id);
        (url, pin)
    } else if let Some(url) = pool.as_ref().and_then(|p| text(&p["sealed"][0])) {
        (url, pool_id)
    } else if let Some(url) = pool.as_ref().and_then(|p| text(&p["bases"][0])) {
        (url, None)
    } else {
        (s.orchestrator.clone(), None)
    };
    // A pin means nothing to a plain address, and a sealed one with none
    // cannot be checked: it is asked anyway and refused by the CA check.
    let pin = pin.filter(|_| url.starts_with("https://"));
    Endpoint { url: url.trim_end_matches('/').to_string(), pin }
}

/// A client for `pin`: on a sealed pool, one that takes that pool's key and no
/// other's, as the worker does; else an ordinary one.
pub fn client(pin: Option<&str>, timeout: Option<Duration>, read: Option<Duration>) -> Result<reqwest::Client, String> {
    let mut b = reqwest::Client::builder().connect_timeout(Duration::from_secs(8));
    if let Some(t) = timeout {
        b = b.timeout(t);
    }
    if let Some(t) = read {
        b = b.read_timeout(t);
    }
    if let Some(id) = pin {
        b = b.use_preconfigured_tls(crate::pin::config(id)?);
    }
    b.build().map_err(|e| format!("an HTTP client: {e}"))
}

/// A path under `/api/v1`, or an error. The page names what it wants and this
/// decides whether it may: only characters a route and its query use, never a
/// scheme, a host or a way out of the prefix.
pub fn api_path(path: &str) -> Result<&str, String> {
    let ok = !path.is_empty()
        && path.len() < 256
        && !path.contains("..")
        && !path.starts_with('/')
        && path.chars().all(|c| c.is_ascii_alphanumeric() || "/-_.?=&".contains(c));
    if ok {
        Ok(path)
    } else {
        Err(format!("not an API path: {path:?}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_log_shown_is_its_last_lines_and_never_a_piece_of_one() {
        assert_eq!(tail(b"", 3), "");
        assert_eq!(tail(b"a\nb\nc\nd\n", 2), "c\nd");
        assert_eq!(tail(b"a\nb", 5), "a\nb");
        // Longer than what is read: the line cut at the start is dropped.
        let mut big = vec![b'x'; 70 * 1024];
        big.extend_from_slice(b"\nlast one\n");
        assert_eq!(tail(&big, 5), "last one");
    }

    #[test]
    fn a_pause_for_an_hour_or_until_tomorrow_ends_on_this_machines_clock() {
        use chrono::{FixedOffset, TimeZone};
        let here = FixedOffset::east_opt(5 * 3600 + 45 * 60).unwrap();
        let evening = here.with_ymd_and_hms(2026, 11, 4, 20, 15, 0).unwrap();
        let ts = |d: chrono::DateTime<FixedOffset>| d.timestamp() as u64;
        assert_eq!(pause_end("hour", evening), Some(ts(evening) + 3600));
        // The next morning at eight, here: not a day on, and not UTC's eight.
        assert_eq!(pause_end("tomorrow", evening), Some(ts(here.with_ymd_and_hms(2026, 11, 5, 8, 0, 0).unwrap())));
        // After midnight, "tomorrow" is this morning.
        let night = here.with_ymd_and_hms(2026, 11, 5, 1, 30, 0).unwrap();
        assert_eq!(pause_end("tomorrow", night), Some(ts(here.with_ymd_and_hms(2026, 11, 5, 8, 0, 0).unwrap())));
        let eight = here.with_ymd_and_hms(2026, 11, 5, 8, 0, 0).unwrap();
        assert_eq!(pause_end("tomorrow", eight), Some(ts(eight) + 86400));
        // Anything else lasts until it is lifted.
        assert_eq!(pause_end("", evening), None);
        assert_eq!(pause_end("forever", evening), None);
    }

    #[test]
    fn a_timed_pause_is_written_for_the_guard_and_read_as_over_once_its_time_comes() {
        let dir = std::env::temp_dir().join(format!("dscp-desktop-pause-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("paused");
        assert!(!paused_at(&file, 100));

        write_pause(&file, true, Some(5000)).unwrap();
        // What the worker's guard reads (`guard::pause_until`).
        assert_eq!(serde_json::from_slice::<Value>(&std::fs::read(&file).unwrap()).unwrap(), json!({"until": 5000}));
        assert_eq!(until_in(&std::fs::read(&file).unwrap()), Some(5000));
        assert!(paused_at(&file, 4999));
        // Past it with no agent running to lift it: the tray offers Pause again.
        assert!(!paused_at(&file, 5000));

        // Until resumed: the empty file every writer before this left.
        write_pause(&file, true, None).unwrap();
        assert_eq!(std::fs::read(&file).unwrap(), b"");
        assert!(paused_at(&file, u64::MAX));
        assert_eq!(until_in(b""), None);

        write_pause(&file, false, None).unwrap();
        assert!(!file.exists());
        write_pause(&file, false, None).unwrap();
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_pause_says_when_it_ends_as_this_machines_clock_says_it() {
        use chrono::{FixedOffset, TimeZone};
        let here = FixedOffset::east_opt(3600).unwrap();
        let now = here.with_ymd_and_hms(2026, 11, 4, 17, 5, 0).unwrap();
        assert_eq!(until_words(here.with_ymd_and_hms(2026, 11, 4, 18, 5, 0).unwrap(), now), "18:05");
        assert_eq!(until_words(here.with_ymd_and_hms(2026, 11, 5, 8, 0, 0).unwrap(), now), "tomorrow 08:00");
        assert_eq!(until_words(here.with_ymd_and_hms(2026, 11, 9, 8, 0, 0).unwrap(), now), "Mon 08:00");
    }

    #[cfg(unix)]
    #[test]
    fn the_settings_holding_the_secret_are_this_users_alone() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("dscp-desktop-mode-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("desktop.json");
        save_settings_at(&path, &Settings { enrolment_secret: "s3cret".into(), ..Settings::default() }).unwrap();
        // And again, over the file the first one left.
        save_settings_at(&path, &Settings { enrolment_secret: "s3cret".into(), ..Settings::default() }).unwrap();
        let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "{mode:o}");
        let back: Settings = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        assert_eq!(back.enrolment_secret, "s3cret");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn asking_about_the_agent_while_it_stops_does_not_wait_for_it() {
        // `stop` held the child's lock through its 20 s wait, and every status
        // poll asks `managed`, from the main thread: Save or Leave while the
        // agent was slow to go froze the window and the tray (U15).
        let child = Command::new("sh").args(["-c", "trap '' TERM; sleep 30"]).spawn().unwrap();
        let pid = child.id();
        let agent = std::sync::Arc::new(Agent { child: Mutex::new(Some(child)), ..Default::default() });
        std::thread::sleep(Duration::from_millis(200));
        let stopping = {
            let agent = std::sync::Arc::clone(&agent);
            std::thread::spawn(move || agent.stop())
        };
        std::thread::sleep(Duration::from_millis(300));
        let asked = Instant::now();
        let managed = agent.managed();
        let waited = asked.elapsed();
        unsafe {
            libc::kill(pid as libc::pid_t, libc::SIGKILL);
        }
        stopping.join().unwrap();
        assert!(waited < Duration::from_secs(1), "waited {waited:?} for the stop");
        assert!(!managed, "an agent being stopped is not one to start beside");
    }

    #[test]
    fn a_status_that_is_not_an_object_is_no_status() {
        for raw in [&b"[]"[..], b"3", b"\"x\"", b"true", b"null"] {
            assert!(status_from(raw).is_none(), "{}", String::from_utf8_lossy(raw));
        }
        assert_eq!(status_from(br#"{"pid": 0}"#).unwrap()["fresh"], Value::Bool(false));
    }

    #[test]
    fn a_sealed_pool_is_asked_sealed_on_the_key_it_answers_on() {
        let s = Settings { orchestrator: "http://configured:8000".into(), ..Default::default() };
        let joined = json!({
            "pool_id": "p1", "bases": ["http://10.0.0.5:47615"], "sealed": ["https://10.0.0.5:47616/"],
        });
        let at = |status, pool| endpoint_from(status, pool, &s);
        let ep = |url: &str, pin: Option<&str>| Endpoint { url: url.into(), pin: pin.map(Into::into) };

        // A running agent's address and the key it pinned: a stand-in's own.
        let agent = json!({ "orchestrator": "https://10.0.0.9:47616", "pin": "standin" });
        assert_eq!(at(Some(agent), Some(joined.clone())), ep("https://10.0.0.9:47616", Some("standin")));
        // An agent from before `pin` was published pinned the pool's key.
        let older = json!({ "orchestrator": "https://10.0.0.5:47616" });
        assert_eq!(at(Some(older), Some(joined.clone())), ep("https://10.0.0.5:47616", Some("p1")));
        // A plain address is never pinned.
        let plain = json!({ "orchestrator": "http://10.0.0.5:47615", "pin": "" });
        assert_eq!(at(Some(plain), Some(joined.clone())), ep("http://10.0.0.5:47615", None));
        // No agent: sealed where the pool was seen to answer sealed, never in the clear.
        assert_eq!(at(None, Some(joined)), ep("https://10.0.0.5:47616", Some("p1")));
        let unsealed = json!({ "pool_id": "p1", "bases": ["http://10.0.0.5:47615"] });
        assert_eq!(at(None, Some(unsealed)), ep("http://10.0.0.5:47615", None));
        assert_eq!(at(None, None), ep("http://configured:8000", None));
    }

    /// A TLS server on the certificate `Pool(bytes(range(32))).certificate()`
    /// made, answering one request with `{"ok": true}`.
    fn a_sealed_pool() -> String {
        use std::io::{Read, Write};
        use std::sync::Arc;
        let cert = hex::decode(include_str!("../../../worker/pin.selftest.hex").trim()).unwrap();
        // PKCS#8 for an Ed25519 seed, the seed being the pool's key: 0..32.
        let mut key = hex::decode("302e020100300506032b657004220420").unwrap();
        key.extend(0u8..32);
        let config = rustls::ServerConfig::builder_with_provider(Arc::new(rustls::crypto::ring::default_provider()))
            .with_safe_default_protocol_versions()
            .unwrap()
            .with_no_client_auth()
            .with_single_cert(vec![cert.into()], rustls::pki_types::PrivateKeyDer::Pkcs8(key.into()))
            .unwrap();
        let config = Arc::new(config);
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("https://{}", listener.local_addr().unwrap());
        std::thread::spawn(move || {
            for tcp in listener.incoming().flatten() {
                let conn = rustls::ServerConnection::new(config.clone()).unwrap();
                let mut tls = rustls::StreamOwned::new(conn, tcp);
                let mut req = [0u8; 2048];
                if tls.read(&mut req).is_ok() {
                    let body = r#"{"ok": true}"#;
                    let head = format!(
                        "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                        body.len()
                    );
                    let _ = tls.write_all(head.as_bytes());
                    let _ = tls.write_all(body.as_bytes());
                    let _ = tls.flush();
                    tls.conn.send_close_notify();
                    let _ = tls.flush();
                }
            }
        });
        url
    }

    #[test]
    fn the_pools_key_is_answered_and_no_other_is() {
        let url = a_sealed_pool();
        let pool_id = include_str!("../../../worker/pin.selftest.id").trim();
        let rt = tauri::async_runtime::block_on(async {
            let ask = |pin: Option<&str>| {
                let c = client(pin, Some(Duration::from_secs(5)), None).unwrap();
                let url = url.clone();
                async move { c.get(format!("{url}/api/v1/workers")).send().await }
            };
            let pinned = ask(Some(pool_id)).await.unwrap().json::<Value>().await.unwrap();
            let other = ask(Some("0123456789abcdef0123456789abcdef")).await;
            let unpinned = ask(None).await;
            (pinned, other.is_err(), unpinned.is_err())
        });
        assert_eq!(rt, (json!({"ok": true}), true, true));
    }

    /// By hand, against a machine that joined a sealed pool (`dscp join` from a
    /// coordinator started with `--tls-port`):
    /// `DSCP_HOME=<its home> cargo test -- --ignored reads_its_sealed_pool`.
    #[test]
    #[ignore]
    fn a_joined_machine_reads_its_sealed_pool() {
        let at = endpoint(&load_settings());
        assert!(at.url.starts_with("https://") && at.pin.is_some(), "{at:?}");
        let (got, stream) = tauri::async_runtime::block_on(async {
            let c = client(at.pin.as_deref(), None, Some(Duration::from_secs(40))).unwrap();
            let got = c.get(format!("{}/api/v1/workers", at.url)).send().await.unwrap();
            let mut events = c.get(format!("{}/api/v1/events", at.url)).send().await.unwrap();
            let first = events.chunk().await.unwrap().unwrap_or_default();
            (got.json::<Value>().await.unwrap(), String::from_utf8_lossy(&first).into_owned())
        });
        assert!(got["workers"].is_array(), "{got}");
        // What `live.rs` holds, on the same client.
        assert!(stream.starts_with("event: "), "{stream}");
    }

    #[test]
    fn the_page_can_ask_for_routes_and_nothing_else() {
        for good in ["workers", "jobs/abc123", "devices/34d7/sessions", "workers/links?x=1"] {
            assert!(api_path(good).is_ok(), "{good}");
        }
        for bad in ["", "/etc/passwd", "../admin", "http://evil/x", "jobs/a b", "a@b", "x#y"] {
            assert!(api_path(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn what_was_pasted_becomes_arguments_or_nothing() {
        let link = "http://192.168.10.5:47615/join#dscp1,p=40bca4eaf9d2b097ff8dbaa4d61767ed,o=47615,a=192.168.10.5+2001:db8::7,t=inv1.4600.2.89913c18";
        assert_eq!(join_args(&format!("  {link}\n"), ""), Some(vec![link.to_string()]));
        assert_eq!(
            join_args("gpu-7x2k-m4qp", " 192.168.10.5 "),
            Some(vec!["gpu-7x2k-m4qp".into(), "--at".into(), "192.168.10.5".into()]),
        );
        // A code with nowhere to take it, and things that are neither.
        assert_eq!(join_args("GPU-7X2K-M4QP", ""), None);
        assert_eq!(join_args("", ""), None);
        assert_eq!(join_args("GPU-7X2K", "192.168.10.5"), None);
        // Never an option, and never a second word, in either place.
        assert_eq!(join_args("GPU-7X2K-M4QP", "--name x"), None);
        assert_eq!(join_args("GPU-7X2K-M4QP", "-x"), None);
        assert_eq!(join_args(&format!("{link} --name x"), ""), None);
    }

    #[test]
    fn the_users_own_copy_runs_only_when_it_is_a_later_release() {
        assert!(newer(Some("0.12.10"), Some("0.12.9")));
        assert!(newer(Some("v1.0.0"), Some("0.99.99")));
        assert!(!newer(Some("0.12.9"), Some("0.12.10")));
        assert!(!newer(Some("0.12.10"), Some("0.12.10")));
        // A copy that does not start is never chosen over one that does.
        assert!(!newer(None, Some("0.12.9")));
        assert!(newer(Some("0.12.9"), None));
    }

    #[test]
    fn a_yes_given_in_the_app_is_a_code_and_a_pool_id_or_nothing() {
        let id = "40bca4eaf9d2b097ff8dbaa4d61767ed";
        assert_eq!(
            confirmed_args(" GPU-7X2K-M4QP ", id),
            Some(vec!["GPU-7X2K-M4QP".into(), "--pool".into(), id.into()])
        );
        assert_eq!(confirmed_args("GPU-7X2K-M4QP", "40bca4"), None);
        assert_eq!(confirmed_args("GPU-7X2K-M4QP", &format!("{id} --at x")), None);
        assert_eq!(confirmed_args("--at x", id), None);
        assert_eq!(confirmed_args("GPU-7X2K-M4QP x", id), None);
        assert_eq!(confirmed_args("GPU-7X2K", id), None);
    }

    #[test]
    fn what_discover_said_is_its_last_object() {
        let said = "the cable found it\n{\"found\": true, \"name\": \"Physics Lab\"}\n";
        assert_eq!(discovered(said).unwrap()["name"], "Physics Lab");
        assert!(discovered("FAIL: something\n").is_none());
        assert!(discovered("[1, 2]\n").is_none());
    }

    #[test]
    fn a_failed_join_says_what_the_worker_said() {
        // The whole of what follows `FAIL:`, every address and its reason with
        // it: the lines above it are what a person never sees (U40).
        let out = "=== joining a pool ===\n  http://10.0.0.1:47615: unreachable\n<3>\nFAIL: None of the \
                   link's addresses answered as its pool:\n  http://10.0.0.1:47615: unreachable\nIs this \
                   machine on the same network as the coordinator?\n";
        assert_eq!(
            join_failure(out),
            "None of the link's addresses answered as its pool:\n  http://10.0.0.1:47615: unreachable\n\
             Is this machine on the same network as the coordinator?"
        );
        assert_eq!(join_failure("usage: dscp join <link>"), "usage: dscp join <link>");
        assert!(join_failure("").contains("said nothing"));
    }

    #[test]
    fn a_status_from_a_stopped_or_silent_agent_is_not_fresh() {
        let me = std::process::id() as u64;
        let live = serde_json::json!({"updated_at": now(), "pid": me, "stopped": false});
        assert!(fresh(&live));
        let old = serde_json::json!({"updated_at": now() - FRESH_S - 1, "pid": me, "stopped": false});
        assert!(!fresh(&old));
        let stopped = serde_json::json!({"updated_at": now(), "pid": me, "stopped": true});
        assert!(!fresh(&stopped));
    }

    #[test]
    fn an_agent_that_went_on_as_its_release_is_still_the_one_this_app_started() {
        let live = |pid: u32, started_as: u32| serde_json::json!({"fresh": true, "pid": pid, "started_as": started_as});
        assert_eq!(successor(100, Some(&live(200, 100))), Some(200));
        // Still itself, somebody else's, or not running: none of them.
        assert_eq!(successor(100, Some(&live(100, 100))), None);
        assert_eq!(successor(100, Some(&live(300, 300))), None);
        let stale = serde_json::json!({"fresh": false, "pid": 200, "started_as": 100});
        assert_eq!(successor(100, Some(&stale)), None);
        assert_eq!(successor(100, None), None);
    }

    #[test]
    fn a_status_from_an_agent_that_crashed_a_moment_ago_is_not_fresh() {
        // On Windows every pid read as running, so a crash showed as sharing
        // for 75 s (U41); pid 0 named the process group on Unix.
        let mut gone = if cfg!(windows) {
            std::process::Command::new("cmd").args(["/C", "exit"]).spawn().unwrap()
        } else {
            std::process::Command::new("true").spawn().unwrap()
        };
        let pid = gone.id() as u64;
        gone.wait().unwrap();
        for pid in [pid, 0] {
            assert!(!fresh(&serde_json::json!({"updated_at": now(), "pid": pid, "stopped": false})), "{pid}");
        }
    }

    #[test]
    fn settings_written_by_an_older_app_still_load() {
        let s: Settings = serde_json::from_str(r#"{"orchestrator": "http://pool:8000"}"#).unwrap();
        assert_eq!(s.orchestrator, "http://pool:8000");
        assert!(s.manage_agent);
        assert_eq!(default_web("http://pool:47615/"), "http://pool:47615");
    }

    #[cfg(unix)]
    #[test]
    fn a_pause_that_cannot_be_written_says_which_file() {
        // A read-only or vanished DSCP folder read "Permission denied (os
        // error 13)", or nothing at all (U16).
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("dscp-desktop-ro-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o555)).unwrap();
        let file = dir.join("paused");
        let said = write_pause(&file, true, None).unwrap_err();
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o755)).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        assert!(said.starts_with(&format!("{} could not be written: ", file.display())), "{said}");
    }

    #[test]
    fn a_machine_in_no_pool_has_nothing_to_start_an_agent_for() {
        // The first launch started one against 127.0.0.1:8000, which built
        // gigabytes of runtime before any pool existed (S10).
        let none = Settings { orchestrator: " ".into(), ..Default::default() };
        assert!(!has_pool_from(None, &none));
        assert!(has_pool_from(Some(json!({"pool_id": "p"})), &none));
        let by_hand = Settings { orchestrator: "http://10.0.0.5:47615".into(), ..Default::default() };
        assert!(has_pool_from(None, &by_hand));
    }
}
