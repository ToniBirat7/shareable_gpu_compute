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
         \x20 <key>EnvironmentVariables</key>\n  <dict><key>DSCP_HOME</key><string>{home}</string></dict>\n\
         {when}\
         \x20 <key>ProcessType</key>\n  <string>Background</string>\n\
         \x20 <key>StandardOutPath</key>\n  <string>{out}</string>\n\
         \x20 <key>StandardErrorPath</key>\n  <string>{out}</string>\n\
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

fn mac_install(start: bool) -> Result<(), String> {
    let exe = std::env::current_exe().map_err(|e| format!("cannot find this binary: {e}"))?;
    let home = crate::home();
    let dir = agents_dir()?;
    std::fs::create_dir_all(&dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    std::fs::create_dir_all(home.join("logs")).map_err(|e| format!("cannot create its logs: {e}"))?;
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
        launchctl(&["bootstrap", &gui, &path.to_string_lossy()])?;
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

/// The Run value: the binary, started detached, so a login opens no window.
fn run_value(exe: &Path) -> String {
    format!("\"{}\" agent --detach", exe.to_string_lossy())
}

fn reg(args: &[&str]) -> Result<String, String> {
    let out = Command::new("reg").args(args).output().map_err(|e| format!("cannot run reg: {e}"))?;
    if out.status.success() {
        Ok(String::from_utf8_lossy(&out.stdout).to_string())
    } else {
        Err(String::from_utf8_lossy(&out.stderr).trim().to_string())
    }
}

fn windows_install(start: bool) -> Result<(), String> {
    let exe = std::env::current_exe().map_err(|e| format!("cannot find this binary: {e}"))?;
    let home = crate::home();
    if crate::pool::load(&home).is_none() {
        return Err("this machine has not joined a pool. Ask whoever runs one for a join link, \
                    then: dscp join <link>"
            .into());
    }
    reg(&["add", RUN_KEY, "/v", RUN_NAME, "/t", "REG_SZ", "/d", &run_value(&exe), "/f"])
        .map_err(|e| format!("cannot write {RUN_KEY}\\{RUN_NAME}: {e}"))?;
    println!("  it starts at every login: {RUN_KEY}\\{RUN_NAME}");
    println!("  it runs {} agent with DSCP_HOME={}", exe.display(), home.display());
    if start {
        detach(&exe)?;
        println!("  started");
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

/// Start `exe agent` with no console window, and return. What the Run value
/// starts: a program run at login with a console opens one, and an agent in
/// it would stop when a person closed it.
pub fn detach(exe: &Path) -> Result<(), String> {
    let mut cmd = Command::new(exe);
    cmd.arg("agent").stdin(std::process::Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        // CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP: a console no one sees,
        // which every python and nvidia-smi the agent starts shares. Not
        // DETACHED_PROCESS, which Windows lets win over CREATE_NO_WINDOW: an
        // agent with no console at all opens a new window for each of those.
        cmd.creation_flags(0x0800_0000 | 0x0000_0200);
    }
    let logs = crate::home().join("logs");
    std::fs::create_dir_all(&logs).map_err(|e| format!("cannot create {}: {e}", logs.display()))?;
    let log = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(logs.join("agent.log"))
        .map_err(|e| format!("cannot open its log: {e}"))?;
    let err = log.try_clone().map_err(|e| e.to_string())?;
    cmd.stdout(log).stderr(err);
    cmd.spawn().map(|_| ()).map_err(|e| format!("cannot start {}: {e}", exe.display()))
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
            (_, true) => Err("keeping a coordinator running is not built for Windows yet; \
                              `dscp coordinator` runs it while its terminal is open"
                .into()),
            _ => Err("usage: service <install|uninstall>".into()),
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
        assert!(kept.contains("<key>RunAtLoad</key>") && kept.contains("<key>KeepAlive</key>"));
        let log = home.join("logs").join("com.dscp.coordinator.log");
        assert!(kept.contains(MARK) && kept.contains(&*log.to_string_lossy()));
        let nightly = plist("com.dscp.coordinator-backup", exe, &["coordinator", "backup"], home);
        assert!(nightly.contains("<key>Hour</key><integer>3</integer>") && !nightly.contains("KeepAlive"));
        let hourly = plist("com.dscp.coordinator-snapshot", exe, &["coordinator", "snapshot"], home);
        assert!(hourly.contains("<integer>3600</integer>"));
        // What XML would read as markup is written as text.
        assert!(plist("x", Path::new("/a&b/<c>"), &[], home).contains("/a&amp;b/&lt;c&gt;"));
    }

    #[test]
    fn windows_starts_the_agent_detached_at_login() {
        let exe = Path::new(r"C:\Users\a b\AppData\Local\Programs\dscp\dscp-worker.exe");
        assert_eq!(run_value(exe), r#""C:\Users\a b\AppData\Local\Programs\dscp\dscp-worker.exe" agent --detach"#);
    }

    #[test]
    fn linux_is_left_to_systemd() {
        if cfg!(target_os = "linux") {
            assert!(run(&["install".into()]).is_none());
        }
    }
}
