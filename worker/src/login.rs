//! `service` on macOS and Windows: start at login, as this user, with no
//! administrator (D40). `service.rs` is the Linux half, with systemd.
//!
//! - **macOS** keeps a pool (`--coordinator`): a LaunchAgent for the
//!   coordinator, and two for its nightly copy and hourly snapshot, loaded
//!   with `launchctl bootstrap gui/<uid>`. A Mac lends no GPU, so there is no
//!   worker to keep.
//! - **Windows** keeps a worker: a value under the user's own
//!   `HKCU\...\CurrentVersion\Run`, which needs no administrator where a logon
//!   task may. It starts `dscp agent --detach`, which starts the agent again
//!   with no console window and returns.

use std::path::{Path, PathBuf};
use std::process::Command;

/// Each LaunchAgent's label, and what it runs.
const LABELS: [(&str, &[&str]); 3] = [
    ("com.dscp.coordinator", &["coordinator"]),
    ("com.dscp.coordinator-backup", &["coordinator", "backup"]),
    ("com.dscp.coordinator-snapshot", &["coordinator", "snapshot"]),
];
/// How a file written here is told from one a person wrote.
const MARK: &str = "Written by `dscp service install`; it is rewritten by the next one.";
/// The Run value's name.
const RUN_NAME: &str = "DSCP worker";
const RUN_KEY: &str = r"HKCU\Software\Microsoft\Windows\CurrentVersion\Run";

fn xml(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
}

/// One LaunchAgent's plist: `label` running `exe args` with `home`.
fn plist(label: &str, exe: &Path, args: &[&str], home: &Path) -> String {
    let argv: String = std::iter::once(exe.to_string_lossy().to_string())
        .chain(args.iter().map(|a| a.to_string()))
        .map(|a| format!("    <string>{}</string>\n", xml(&a)))
        .collect();
    // The log is the program's to open (`DSCP_LOG_TO`), not launchd's: launchd
    // opens a `StandardOutPath` as itself, and macOS keeps it off an external
    // drive whatever the program may do there (exit 78 with Full Disk Access
    // granted to the program, a MacBook Air, 2026-11-07).
    let logs = home.join("logs");
    // The coordinator is kept up; the copy and the snapshot run at their hour,
    // and a Mac that was asleep then runs them when it wakes.
    let when = match args.get(1).copied() {
        Some("backup") => "  <key>StartCalendarInterval</key>\n  <dict><key>Hour</key><integer>3</integer>\
                           <key>Minute</key><integer>0</integer></dict>\n"
            .to_string(),
        Some(_) => "  <key>StartInterval</key>\n  <integer>3600</integer>\n".to_string(),
        None => "  <key>RunAtLoad</key>\n  <true/>\n  <key>KeepAlive</key>\n  <dict><key>SuccessfulExit</key>\
                 <false/></dict>\n  <key>ThrottleInterval</key>\n  <integer>10</integer>\n"
            .to_string(),
    };
    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
         <!-- {MARK} -->\n\
         <!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n\
         <plist version=\"1.0\">\n<dict>\n\
         \x20 <key>Label</key>\n  <string>{label}</string>\n\
         \x20 <key>ProgramArguments</key>\n  <array>\n{argv}  </array>\n\
         \x20 <key>EnvironmentVariables</key>\n  <dict><key>DSCP_HOME</key><string>{home}</string>\
         <key>DSCP_MOVED_ON_EXIT</key><string>0</string><key>DSCP_LOG_TO</key><string>{out}</string></dict>\n\
         {when}\
         \x20 <key>ProcessType</key>\n  <string>Background</string>\n\
         </dict>\n</plist>\n",
        home = xml(&home.to_string_lossy()),
        out = xml(&logs.join(format!("{label}.log")).to_string_lossy()),
    )
}

fn agents_dir() -> Result<PathBuf, String> {
    crate::user_home()
        .map(|h| h.join("Library/LaunchAgents"))
        .ok_or_else(|| "no HOME, so no place for a LaunchAgent".to_string())
}

fn launchctl(args: &[&str]) -> Result<(), String> {
    let out = Command::new("launchctl").args(args).output().map_err(|e| format!("cannot run launchctl: {e}"))?;
    if out.status.success() {
        Ok(())
    } else {
        Err(format!("launchctl {}: {}", args.join(" "), String::from_utf8_lossy(&out.stderr).trim()))
    }
}

/// `gui/<uid>`: this user's login session, where a LaunchAgent runs.
fn session() -> Result<String, String> {
    let out = Command::new("id").arg("-u").output().map_err(|e| format!("cannot run id: {e}"))?;
    Ok(format!("gui/{}", String::from_utf8_lossy(&out.stdout).trim()))
}

/// The exit code launchd gave a job, from `launchctl print`.
fn last_exit(printed: &str) -> Option<i32> {
    printed
        .lines()
        .find_map(|l| l.trim().strip_prefix("last exit code =")?.trim().split(':').next()?.trim().parse().ok())
}

/// Whether a job launchd starts may run this binary and write its log in `home`.
///
/// macOS keeps background jobs out of an external drive unless the program
/// has Full Disk Access: a MacBook Air with its home on a USB disk
/// (2026-11-07) restarted the coordinator every ten seconds, 35 times, and
/// nothing said why. Asked once of a throwaway job set up as the agents are
/// (`--version`, its log in `home/logs`), before any agent is written. `None`
/// when launchd could not be asked.
fn background_may_write(exe: &Path, home: &Path, gui: &str) -> Option<bool> {
    const PROBE: &str = "com.dscp.probe";
    let logs = home.join("logs");
    let job = logs.join(".launchd-probe.plist");
    std::fs::write(&job, plist(PROBE, exe, &["--version"], home)).ok()?;
    let target = format!("{gui}/{PROBE}");
    let _ = launchctl(&["bootout", &target]);
    let mut code = None;
    if launchctl(&["bootstrap", gui, &job.to_string_lossy()]).is_ok() {
        for _ in 0..20 {
            std::thread::sleep(std::time::Duration::from_millis(500));
            let out = Command::new("launchctl").args(["print", &target]).output().ok()?;
            code = last_exit(&String::from_utf8_lossy(&out.stdout));
            if code.is_some() {
                break;
            }
        }
    }
    let _ = launchctl(&["bootout", &target]);
    let _ = std::fs::remove_file(&job);
    let _ = std::fs::remove_file(logs.join(format!("{PROBE}.log")));
    code.map(|c| c == 0)
}

fn mac_install(start: bool) -> Result<(), String> {
    let exe = std::env::current_exe().map_err(|e| format!("cannot find this binary: {e}"))?;
    let home = crate::home();
    std::fs::create_dir_all(home.join("logs")).map_err(|e| format!("cannot create its logs: {e}"))?;
    if start && background_may_write(&exe, &home, &session()?) == Some(false) {
        let (home_s, exe_s) = (home.display().to_string(), exe.display().to_string());
        return Err(crate::problems::say("mac-background-denied", &[("home", &home_s), ("exe", &exe_s)]).lines());
    }
    let dir = agents_dir()?;
    std::fs::create_dir_all(&dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    for (label, args) in LABELS {
        let path = dir.join(format!("{label}.plist"));
        std::fs::write(&path, plist(label, &exe, args, &home)).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    println!("  wrote {} LaunchAgents to {}", LABELS.len(), dir.display());
    println!("  they run {} with DSCP_HOME={}", exe.display(), home.display());
    if !start {
        println!("  not started (--no-start); they start at your next login");
        return Ok(());
    }
    let gui = session()?;
    for (label, _) in LABELS {
        let path = dir.join(format!("{label}.plist"));
        // Loaded already from an earlier install: out first, then in again.
        let _ = launchctl(&["bootout", &gui, &path.to_string_lossy()]);
        // bootout returns before the job is gone, and a bootstrap that comes
        // too soon fails ("5: Input/output error"): a reinstall waits for it.
        let mut tries = 0;
        while let Err(e) = launchctl(&["bootstrap", &gui, &path.to_string_lossy()]) {
            tries += 1;
            if tries == 10 {
                return Err(e);
            }
            std::thread::sleep(std::time::Duration::from_secs(1));
        }
    }
    println!("  started, and started again at every login");
    println!("  waiting for it to answer (a first start builds its runtime: a minute or two)");
    if !crate::coordinator::answers_within(&home, std::time::Duration::from_secs(300)) {
        println!("  it has not answered in 5 minutes; what it is doing: {}", home.join("logs").display());
        return Ok(());
    }
    println!("  it answers");
    println!("  the web page's owner link: `dscp coordinator link`");
    println!("  to let a machine join: `dscp coordinator invite`");
    Ok(())
}

fn mac_uninstall() -> Result<(), String> {
    let dir = agents_dir()?;
    let gui = session()?;
    let mut removed = 0;
    for (label, _) in LABELS {
        let path = dir.join(format!("{label}.plist"));
        match std::fs::read_to_string(&path) {
            Ok(text) if !text.contains(MARK) => {
                println!("  {} was written by hand; it is left alone", path.display());
                continue;
            }
            Err(_) => continue,
            Ok(_) => {}
        }
        let _ = launchctl(&["bootout", &gui, &path.to_string_lossy()]);
        if std::fs::remove_file(&path).is_ok() {
            removed += 1;
        }
    }
    println!("  stopped, and removed {removed} LaunchAgents from {}", dir.display());
    println!("  the pool's database, secrets and backups are untouched in {}", crate::home().display());
    Ok(())
}

/// The Run value: the binary, started detached, so a login opens no window,
/// with the home it was installed for (a Run value carries no environment).
fn run_value(exe: &Path, what: &[&str], home: &Path) -> String {
    format!("\"{}\" {} --detach --home \"{}\"", exe.to_string_lossy(), what.join(" "), home.to_string_lossy())
}

/// The Run value's name for the agent, and for the coordinator's keeper.
const COORDINATOR_RUN_NAME: &str = "DSCP coordinator";
/// The keeper's pid, so `service uninstall --coordinator` stops it.
const KEEPER_PID: &str = "coordinator-keeper.pid";

fn reg(args: &[&str]) -> Result<String, String> {
    let out = Command::new("reg").args(args).output().map_err(|e| format!("cannot run reg: {e}"))?;
    if out.status.success() {
        Ok(String::from_utf8_lossy(&out.stdout).to_string())
    } else {
        Err(String::from_utf8_lossy(&out.stderr).trim().to_string())
    }
}

fn set_run_value(name: &str, value: &str) -> Result<(), String> {
    reg(&["add", RUN_KEY, "/v", name, "/t", "REG_SZ", "/d", value, "/f"])
        .map(|_| ())
        .map_err(|e| format!("cannot write {RUN_KEY}\\{name}: {e}"))
}

fn windows_install(start: bool) -> Result<(), String> {
    let exe = std::env::current_exe().map_err(|e| format!("cannot find this binary: {e}"))?;
    let home = crate::home();
    if crate::pool::load(&home).is_none() {
        return Err("this machine has not joined a pool. Ask whoever runs one for a join link, \
                    then: dscp join <link>"
            .into());
    }
    set_run_value(RUN_NAME, &run_value(&exe, &["agent"], &home))?;
    println!("  it starts at every login: {RUN_KEY}\\{RUN_NAME}");
    println!("  it runs {} agent with DSCP_HOME={}", exe.display(), home.display());
    // One agent to a home: an install run again (after a reinstall, say)
    // leaves the one already running, as systemd would.
    let running = std::fs::read(home.join("status.json"))
        .ok()
        .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
        .filter(|v| v["stopped"].as_bool() != Some(true))
        .and_then(|v| v["pid"].as_u64())
        .map(|p| p as u32)
        .filter(|p| is_ours(*p));
    match (start, running) {
        (true, Some(pid)) => println!("  an agent already runs here (pid {pid}); it was left running"),
        (true, None) => {
            detach(&exe, &["agent"], &home, "agent.log")?;
            println!("  started");
        }
        (false, _) => {}
    }
    println!("  what it is doing: dscp status");
    Ok(())
}

fn windows_uninstall() -> Result<(), String> {
    match reg(&["query", RUN_KEY, "/v", RUN_NAME]) {
        Ok(_) => {
            reg(&["delete", RUN_KEY, "/v", RUN_NAME, "/f"]).map_err(|e| format!("cannot remove it: {e}"))?;
            println!("  it no longer starts at login; a running agent stops with `dscp agent` closed or at logout");
        }
        Err(_) => println!("  nothing starts at login here"),
    }
    Ok(())
}

/// The coordinator kept on Windows: its keeper (`keep`) at every login, as
/// systemd and launchd keep it elsewhere.
fn windows_install_coordinator(start: bool) -> Result<(), String> {
    let exe = std::env::current_exe().map_err(|e| format!("cannot find this binary: {e}"))?;
    let home = crate::home();
    set_run_value(COORDINATOR_RUN_NAME, &run_value(&exe, &["coordinator", "keep"], &home))?;
    println!("  it starts at every login: {RUN_KEY}\\{COORDINATOR_RUN_NAME}");
    println!("  it runs {} coordinator with DSCP_HOME={}", exe.display(), home.display());
    println!("  a snapshot of every unfinished job each hour, and a copy of its database each day");
    if !start {
        println!("  not started (--no-start); it starts at your next login");
        return Ok(());
    }
    stop_keeper(&home);
    detach(&exe, &["coordinator", "keep"], &home, "coordinator.log")?;
    println!("  waiting for it to answer (a first start builds its runtime: a minute or two)");
    if !crate::coordinator::answers_within(&home, std::time::Duration::from_secs(300)) {
        println!("  it has not answered in 5 minutes; what it is doing: {}", home.join("logs").display());
        return Ok(());
    }
    println!("  it answers");
    println!("  other machines reach it only through Windows Firewall: when Windows asks, allow");
    println!("  dscp-worker on private networks (it needs an administrator's yes once)");
    println!("  the web page's owner link: `dscp coordinator link`");
    println!("  to let a machine join: `dscp coordinator invite`");
    Ok(())
}

fn windows_uninstall_coordinator() -> Result<(), String> {
    let home = crate::home();
    if reg(&["query", RUN_KEY, "/v", COORDINATOR_RUN_NAME]).is_ok() {
        reg(&["delete", RUN_KEY, "/v", COORDINATOR_RUN_NAME, "/f"]).map_err(|e| format!("cannot remove it: {e}"))?;
    }
    stop_keeper(&home);
    println!("  stopped, and it no longer starts at login");
    println!("  the pool's database, secrets and backups are untouched in {}", home.display());
    Ok(())
}

/// Stop a keeper this home recorded, and with it its coordinator (it is in
/// the keeper's job, `lifetime.rs`).
fn stop_keeper(home: &Path) {
    let file = home.join(KEEPER_PID);
    let pid = std::fs::read_to_string(&file).ok().and_then(|p| p.trim().parse::<u32>().ok());
    // A pid outlives its process: the keeper may have ended without removing
    // the file (a logout), and Windows hands its number to the next program.
    if let Some(pid) = pid.filter(|p| is_ours(*p)) {
        let _ = Command::new("taskkill").args(["/PID", &pid.to_string(), "/T", "/F"]).output();
        println!("  stopped the coordinator that was running (pid {pid})");
    }
    let _ = std::fs::remove_file(file);
}

/// Whether `pid` runs and is this program, so a stale pid file never names
/// somebody else's process to end.
fn is_ours(pid: u32) -> bool {
    if !crate::release::alive(pid) {
        return false;
    }
    if !cfg!(windows) {
        return true;
    }
    let Some(name) =
        std::env::current_exe().ok().and_then(|e| e.file_name().map(|n| n.to_string_lossy().to_lowercase()))
    else {
        return false;
    };
    let filter = format!("PID eq {pid}");
    Command::new("tasklist")
        .args(["/FI", &filter, "/FO", "CSV", "/NH"])
        .output()
        .is_ok_and(|o| String::from_utf8_lossy(&o.stdout).to_lowercase().contains(&format!("\"{name}\"")))
}

/// The keeper's pid file, removed when the keeper returns however it does.
struct Recorded(PathBuf);

impl Drop for Recorded {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// `coordinator keep`: what a service manager does for the coordinator, on a
/// machine with none a person can use without an administrator (Windows).
/// Runs `coordinator`, starts it again 10 s after it stops unless it stood
/// aside for another (exit 3, as `RestartPreventExitStatus=3`), takes a
/// snapshot every hour and a copy of the database every day, the first of
/// each an hour after it starts.
pub fn keep() -> Result<(), String> {
    use std::time::{Duration, Instant};
    let exe = std::env::current_exe().map_err(|e| format!("cannot find this binary: {e}"))?;
    let home = crate::home();
    // What this starts ends with it; `stop_keeper` ends both by ending this.
    crate::lifetime::hold_children();
    std::fs::write(home.join(KEEPER_PID), std::process::id().to_string())
        .map_err(|e| format!("cannot record this keeper: {e}"))?;
    let _recorded = Recorded(home.join(KEEPER_PID));
    let hour = Duration::from_secs(3600);
    let (mut snapshot_at, mut backup_at) = (Instant::now() + hour, Instant::now() + hour);
    let chore = |what: &str| match Command::new(&exe).args(["coordinator", what]).status() {
        Ok(s) if s.success() => println!("keeper: {what} done"),
        Ok(s) => println!("keeper: {what} exited with {s}"),
        Err(e) => println!("keeper: {what} could not start: {e}"),
    };
    loop {
        let mut coordinator = Command::new(&exe)
            .arg("coordinator")
            .stdin(std::process::Stdio::null())
            .spawn()
            .map_err(|e| format!("cannot start the coordinator: {e}"))?;
        let ended = loop {
            if let Some(status) = coordinator.try_wait().map_err(|e| e.to_string())? {
                break status;
            }
            if Instant::now() >= snapshot_at {
                chore("snapshot");
                snapshot_at = Instant::now() + hour;
            }
            if Instant::now() >= backup_at {
                chore("backup");
                backup_at = Instant::now() + 24 * hour;
            }
            std::thread::sleep(Duration::from_secs(5));
        };
        if ended.code() == Some(3) {
            println!("keeper: the coordinator stood aside for another; not started again");
            return Ok(());
        }
        println!("keeper: the coordinator stopped ({ended}); starting it again in 10 s");
        std::thread::sleep(Duration::from_secs(10));
    }
}

/// `<what> --detach [--home <dir>]`: start `exe what` for `home` with no
/// console window, its output appended to `logs/<log>`, and return. What a
/// Run value starts: a program run at login with a console opens one, and
/// whatever ran in it would stop when a person closed it.
pub fn detach(exe: &Path, what: &[&str], home: &Path, log: &str) -> Result<(), String> {
    let mut cmd = Command::new(exe);
    cmd.args(what).env("DSCP_HOME", home).stdin(std::process::Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        // CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP: a console no one sees,
        // which every python and nvidia-smi the agent starts shares. Not
        // DETACHED_PROCESS, which Windows lets win over CREATE_NO_WINDOW: an
        // agent with no console at all opens a new window for each of those.
        cmd.creation_flags(0x0800_0000 | 0x0000_0200);
    }
    let logs = home.join("logs");
    std::fs::create_dir_all(&logs).map_err(|e| format!("cannot create {}: {e}", logs.display()))?;
    let out = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(logs.join(log))
        .map_err(|e| format!("cannot open its log: {e}"))?;
    let err = out.try_clone().map_err(|e| e.to_string())?;
    cmd.stdout(out).stderr(err);
    // Or it holds open whatever this one's output is read through.
    crate::lifetime::keep_our_handles();
    cmd.spawn().map(|_| ()).map_err(|e| format!("cannot start {}: {e}", exe.display()))
}

/// `dscp <what> --detach [--home <dir>]`, from the arguments after `what`.
pub fn detach_from(what: &[&str], rest: &[String], log: &str) -> Result<(), String> {
    let exe = std::env::current_exe().map_err(|e| format!("cannot find this binary: {e}"))?;
    let home = match rest.iter().position(|a| a == "--home") {
        Some(i) => PathBuf::from(rest.get(i + 1).ok_or("--home names no folder")?),
        None => crate::home(),
    };
    detach(&exe, what, &home, log)
}

/// `service` off Linux, or None on Linux, where `service.rs` answers.
pub fn run(args: &[String]) -> Option<Result<(), String>> {
    let has = |flag: &str| args.iter().any(|a| a == flag);
    let verb = args.first().map(String::as_str);
    let start = !has("--no-start");
    if cfg!(target_os = "macos") {
        return Some(match (verb, has("--coordinator")) {
            (Some("install"), true) => mac_install(start),
            (Some("uninstall"), true) => mac_uninstall(),
            (Some("install" | "uninstall"), false) => Err(crate::problems::say("no-nvidia-here", &[]).lines()),
            _ => Err("usage: service <install|uninstall> --coordinator".into()),
        });
    }
    if cfg!(windows) {
        return Some(match (verb, has("--coordinator")) {
            (Some("install"), false) => windows_install(start),
            (Some("uninstall"), false) => windows_uninstall(),
            (Some("install"), true) => windows_install_coordinator(start),
            (Some("uninstall"), true) => windows_uninstall_coordinator(),
            _ => Err("usage: service <install|uninstall> [--coordinator] [--no-start]".into()),
        });
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_mac_keeps_its_coordinator_and_its_copies_with_launch_agents() {
        let exe = Path::new("/Users/a b/.local/bin/dscp-worker");
        let home = Path::new("/Users/a b/.dscp");
        let kept = plist("com.dscp.coordinator", exe, &["coordinator"], home);
        assert!(kept.contains("<string>/Users/a b/.local/bin/dscp-worker</string>\n    <string>coordinator</string>"));
        assert!(kept.contains("<key>DSCP_HOME</key><string>/Users/a b/.dscp</string>"));
        // launchd can only spare a clean exit, so standing aside is one.
        assert!(kept.contains("<key>DSCP_MOVED_ON_EXIT</key><string>0</string>"));
        assert!(kept.contains("<key>RunAtLoad</key>") && kept.contains("<key>KeepAlive</key>"));
        let log = home.join("logs").join("com.dscp.coordinator.log");
        assert!(kept.contains(MARK) && kept.contains(&*log.to_string_lossy()));
        // The program opens its log, not launchd, which macOS keeps off an external drive.
        assert!(kept.contains("<key>DSCP_LOG_TO</key>") && !kept.contains("StandardOutPath"));
        let nightly = plist("com.dscp.coordinator-backup", exe, &["coordinator", "backup"], home);
        assert!(nightly.contains("<key>Hour</key><integer>3</integer>") && !nightly.contains("KeepAlive"));
        let hourly = plist("com.dscp.coordinator-snapshot", exe, &["coordinator", "snapshot"], home);
        assert!(hourly.contains("<integer>3600</integer>"));
        // What XML would read as markup is written as text.
        assert!(plist("x", Path::new("/a&b/<c>"), &[], home).contains("/a&amp;b/&lt;c&gt;"));
    }

    #[test]
    fn windows_starts_the_agent_and_the_coordinator_detached_at_login() {
        let exe = Path::new(r"C:\Users\a b\AppData\Local\Programs\dscp\dscp-worker.exe");
        let home = Path::new(r"C:\Users\a b\.dscp");
        assert_eq!(
            run_value(exe, &["agent"], home),
            r#""C:\Users\a b\AppData\Local\Programs\dscp\dscp-worker.exe" agent --detach --home "C:\Users\a b\.dscp""#
        );
        assert!(run_value(exe, &["coordinator", "keep"], home).contains(" coordinator keep --detach --home "));
    }

    #[test]
    fn launchds_last_exit_is_read_from_what_it_prints() {
        // A MacBook Air's coordinator, its home on a USB disk (2026-11-07).
        let printed = "\tstate = spawn scheduled\n\truns = 35\n\tlast exit code = 78: EX_CONFIG\n";
        assert_eq!(last_exit(printed), Some(78));
        assert_eq!(last_exit("\tlast exit code = 0\n"), Some(0));
        assert_eq!(last_exit("\tstate = running\n"), None, "not ended yet");
    }

    #[test]
    fn linux_is_left_to_systemd() {
        if cfg!(target_os = "linux") {
            assert!(run(&["install".into()]).is_none());
        }
    }
}
