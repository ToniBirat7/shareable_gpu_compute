//! The worker agent, as the desktop app sees it (D31).
//!
//! The agent is the same `dscp-worker agent` a lab machine runs as a service,
//! and it stays the only thing that talks to the pool as this machine. The app
//! reads what it publishes (`status.json`), leaves it the two files it watches
//! (`paused`, `pair.request`), and - when nothing else is running it - starts
//! it and stops it. `worker/src/status.rs` is the other half of this.

use std::fs::File;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::Value;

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
        let orchestrator = std::env::var("DSCP_ORCHESTRATOR")
            .unwrap_or_else(|_| "http://127.0.0.1:8000".to_string());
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

/// The dashboard, guessed from the orchestrator: the repository's compose file
/// serves them on 3000 and 8000 of one host. Anything else is set by hand.
fn default_web(orchestrator: &str) -> String {
    orchestrator.trim_end_matches('/').replace(":8000", ":3000")
}

fn settings_file() -> PathBuf {
    home().join("desktop.json")
}

pub fn load_settings() -> Settings {
    std::fs::read(settings_file())
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or_default()
}

pub fn save_settings(s: &Settings) -> Result<(), String> {
    let path = settings_file();
    std::fs::create_dir_all(home()).map_err(|e| e.to_string())?;
    let tmp = path.with_extension("json.tmp");
    let body = serde_json::to_vec_pretty(s).map_err(|e| e.to_string())?;
    std::fs::write(&tmp, body).map_err(|e| e.to_string())?;
    std::fs::rename(&tmp, &path).map_err(|e| e.to_string())
}

#[cfg(unix)]
fn alive(pid: u32) -> bool {
    // Signal 0 checks without sending. EPERM means it exists and is not ours,
    // which for an agent run as a service is exactly the case to allow.
    let r = unsafe { libc::kill(pid as libc::pid_t, 0) };
    r == 0 || std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
}

#[cfg(not(unix))]
fn alive(_pid: u32) -> bool {
    true
}

/// Whether a published status is a live agent's.
pub fn fresh(v: &Value) -> bool {
    let updated = v["updated_at"].as_u64().unwrap_or(0);
    let pid = v["pid"].as_u64().unwrap_or(0) as u32;
    !v["stopped"].as_bool().unwrap_or(false) && now().saturating_sub(updated) < FRESH_S && alive(pid)
}

pub fn read_status() -> Option<Value> {
    let raw = std::fs::read(home().join("status.json")).ok()?;
    let mut v: Value = serde_json::from_slice(&raw).ok()?;
    let f = fresh(&v);
    v["fresh"] = Value::Bool(f);
    Some(v)
}

pub fn paused() -> bool {
    home().join("paused").exists()
}

pub fn set_paused(on: bool) -> Result<(), String> {
    let f = home().join("paused");
    if on {
        std::fs::write(&f, b"").map_err(|e| e.to_string())
    } else {
        match std::fs::remove_file(&f) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e.to_string()),
            _ => Ok(()),
        }
    }
}

pub fn request_pairing() -> Result<(), String> {
    std::fs::write(home().join("pair.request"), b"").map_err(|e| e.to_string())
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

/// The line of the worker's output a person should read when joining failed.
fn join_failure(output: &str) -> String {
    let said = output
        .split("FAIL: ")
        .nth(1)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| output.trim());
    if said.is_empty() { "joining did not finish, and the worker said nothing".into() } else { said.to_string() }
}

/// Run `dscp join` for this home. The pool as recorded, on success.
pub fn join(given: &str, at: &str) -> Result<Value, String> {
    let args = join_args(given, at).ok_or(
        "That is not a join link or a code. Paste the whole link, or type the code and the \
         coordinator's address.",
    )?;
    let bin = worker_binary().ok_or("the dscp-worker program was not found beside this app")?;
    let home = home();
    std::fs::create_dir_all(&home).map_err(|e| e.to_string())?;
    let out = Command::new(&bin)
        .arg("join")
        .args(&args)
        .env("DSCP_HOME", &home)
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("could not start {}: {e}", bin.display()))?;
    if !out.status.success() {
        let mut text = String::from_utf8_lossy(&out.stdout).into_owned();
        text.push_str(&String::from_utf8_lossy(&out.stderr));
        return Err(join_failure(&text));
    }
    pool().ok_or_else(|| "joined, and no record of the pool was left".to_string())
}

/// Where the worker binary is: next to this app (where the installers put it,
/// and where `tauri dev` copies the sidecar), then the environment, then PATH.
fn worker_binary() -> Option<PathBuf> {
    let name = if cfg!(windows) { "dscp-worker.exe" } else { "dscp-worker" };
    if let Some(p) = std::env::var_os("DSCP_WORKER_BIN").map(PathBuf::from) {
        return Some(p);
    }
    if let Some(dir) = std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf)) {
        let p = dir.join(name);
        if p.exists() {
            return Some(p);
        }
    }
    std::env::var_os("PATH").and_then(|paths| {
        std::env::split_paths(&paths).map(|d| d.join(name)).find(|p| p.exists())
    })
}

/// The agent this app started, if it started one.
#[derive(Default)]
pub struct Agent {
    child: Mutex<Option<Child>>,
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
                false
            }
            None => false,
        }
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
        let bin = worker_binary().ok_or("the dscp-worker program was not found beside this app")?;
        let home = home();
        std::fs::create_dir_all(&home).map_err(|e| e.to_string())?;
        // Truncated on each start: the agent's own output, for when something
        // goes wrong, not an archive.
        let log = File::create(home.join("agent.log")).map_err(|e| e.to_string())?;
        let mut cmd = Command::new(&bin);
        cmd.arg("agent")
            .env("DSCP_HOME", &home)
            .stdin(Stdio::null())
            .stdout(log.try_clone().map_err(|e| e.to_string())?)
            .stderr(log);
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
        if let Ok(mut slot) = self.child.lock() {
            *slot = Some(child);
        }
        Ok(())
    }

    /// Stop the agent this app started. SIGTERM, which the agent answers by
    /// stopping its trainer and telling the orchestrator it is going; never
    /// SIGKILL, which would leave the trainer holding the GPU.
    pub fn stop(&self) {
        let Ok(mut slot) = self.child.lock() else { return };
        let Some(mut child) = slot.take() else { return };
        #[cfg(unix)]
        unsafe {
            libc::kill(child.id() as libc::pid_t, libc::SIGTERM);
        }
        // Windows has no SIGTERM for a console-less child. Unverified there:
        // there is no Windows worker build yet (docs/design/DESKTOP_APP.md).
        #[cfg(not(unix))]
        let _ = child.kill();
        let deadline = Instant::now() + Duration::from_secs(20);
        while Instant::now() < deadline {
            if let Ok(Some(_)) = child.try_wait() {
                return;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }

    pub fn restart(&self, s: &Settings) -> Result<(), String> {
        self.stop();
        self.start(s)
    }
}

/// The orchestrator to ask: the one the running agent is attached to, which is
/// the pool this machine is actually in; else the pool it joined, at the
/// address that worked when it did; else the configured one.
pub fn orchestrator(s: &Settings) -> String {
    read_status()
        .filter(|v| v["fresh"].as_bool() == Some(true))
        .and_then(|v| v["orchestrator"].as_str().map(str::to_string))
        .or_else(|| pool().and_then(|p| p["bases"][0].as_str().map(str::to_string)))
        .unwrap_or_else(|| s.orchestrator.clone())
        .trim_end_matches('/')
        .to_string()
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
    fn a_failed_join_says_what_the_worker_said() {
        let out = "=== joining a pool ===\n  http://10.0.0.1:47615: no answer\n\nFAIL: none of the link's addresses answered as its pool.\n";
        assert_eq!(join_failure(out), "none of the link's addresses answered as its pool.");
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
    fn settings_written_by_an_older_app_still_load() {
        let s: Settings = serde_json::from_str(r#"{"orchestrator": "http://pool:8000"}"#).unwrap();
        assert_eq!(s.orchestrator, "http://pool:8000");
        assert!(s.manage_agent);
        assert_eq!(default_web("http://pool:8000/"), "http://pool:3000");
    }
}
