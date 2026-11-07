//! `service`: keep this machine's coordinator, or its worker, running without
//! anybody writing a unit file (D36).
//!
//! `service install --coordinator` is the pool's own machine. Plain
//! `service install` is a contributing one, after `dscp join`: the unit carries
//! no address and no secret, because `pool.json` and this machine's key are
//! all the agent reads.
//!
//! On node-c the orchestrator, its nightly backup and its hourly snapshot were
//! five hand-edited units with a checkout's paths in them. These are the same
//! five, written from where this binary and its home actually are, and every
//! one calls the binary rather than a path inside it, so an upgrade changes
//! nothing here.
//!
//! User units, because nothing here needs root: the coordinator binds a high
//! port and writes under its own home. Lingering is what keeps a user's units
//! running after logout, and it is asked for, not assumed.

use std::path::{Path, PathBuf};
use std::process::Command;

const COORDINATOR: &str = "dscp-coordinator.service";
const UNITS: [&str; 5] = [
    COORDINATOR,
    "dscp-coordinator-backup.service",
    "dscp-coordinator-backup.timer",
    "dscp-coordinator-snapshot.service",
    "dscp-coordinator-snapshot.timer",
];
/// What the pilot's machine was set up with by hand. It serves the same
/// database, and two orchestrators on one database is the one arrangement that
/// must not be reached by accident.
const BY_HAND: &str = "dscp-orchestrator.service";
/// The contributing machine's unit. The same name `packaging/systemd/` uses, so
/// there is one worker per login whichever way it was set up.
const WORKER: &str = "dscp-worker.service";
/// How a unit written here is told from one a person edited.
const MARK: &str = "# Written by `dscp service install`; it is rewritten by the next one.";

/// The worker's unit, for a binary at `exe` and a home at `home`.
///
/// A user unit, and without lingering unless the pool made this machine an
/// anchor: a laptop's worker should stop when its owner logs out, because the
/// pool should not be promised a machine that went home.
fn worker_unit(exe: &Path, home: &Path) -> String {
    let exe = quoted(&exe.to_string_lossy());
    let env = quoted(&format!("DSCP_HOME={}", home.to_string_lossy()));
    format!(
        "{MARK}\n[Unit]\nDescription=DSCP worker (lends this machine's idle GPU to its pool)\n\
         After=network-online.target\nWants=network-online.target\n\n\
         [Service]\nType=simple\nEnvironment={env}\nExecStart={exe} agent\n\
         Restart=always\nRestartSec=30\nNice=10\nIOSchedulingClass=idle\nCPUWeight=20\n\n\
         [Install]\nWantedBy=default.target\n"
    )
}

/// Write the worker's unit into `dir`, unless one a person made is there.
fn write_worker(dir: &Path, exe: &Path, home: &Path) -> Result<(), String> {
    let path = dir.join(WORKER);
    if let Ok(existing) = std::fs::read_to_string(&path) {
        if !existing.starts_with(MARK) {
            return Err(format!(
                "{} is already here and was set up by hand. To replace it with one that needs \
                 no address typed into it:\n  systemctl --user disable --now {WORKER} && rm {}\n\
                 then run this again.",
                path.display(),
                quoted(&path.to_string_lossy()),
            ));
        }
    }
    std::fs::create_dir_all(dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    std::fs::write(&path, worker_unit(exe, home)).map_err(|e| format!("{}: {e}", path.display()))
}

/// A value as systemd reads it inside double quotes. `%` is a specifier there,
/// and this project's own data partition has a space in its path.
fn quoted(s: &str) -> String {
    format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\"").replace('%', "%%"))
}

/// Each unit's name and text, for a binary at `exe` and a home at `home`.
fn units(exe: &Path, home: &Path) -> Vec<(&'static str, String)> {
    let exe = quoted(&exe.to_string_lossy());
    let env = quoted(&format!("DSCP_HOME={}", home.to_string_lossy()));
    let oneshot = |what: &str, verb: &str| {
        format!(
            "[Unit]\nDescription=DSCP coordinator: {what}\nAfter={COORDINATOR}\n\n\
             [Service]\nType=oneshot\nEnvironment={env}\nExecStart={exe} coordinator {verb}\n"
        )
    };
    let timer = |what: &str, when: &str| {
        // Persistent: a machine that was off at the hour runs it at boot.
        format!(
            "[Unit]\nDescription=DSCP coordinator: {what}\n\n\
             [Timer]\nOnCalendar={when}\nPersistent=true\n\n\
             [Install]\nWantedBy=timers.target\n"
        )
    };
    vec![
        (
            UNITS[0],
            format!(
                "[Unit]\nDescription=DSCP coordinator (the pool's orchestrator and its web page)\n\
                 After=network-online.target\nWants=network-online.target\n\n\
                 [Service]\nType=simple\nEnvironment={env}\nExecStart={exe} coordinator\n\
                 Restart=always\nRestartSec=10\nRestartPreventExitStatus=3\n\n\
                 [Install]\nWantedBy=default.target\n"
            ),
        ),
        (UNITS[1], oneshot("a copy of its database", "backup")),
        (UNITS[2], timer("nightly database copy", "*-*-* 03:00:00")),
        (UNITS[3], oneshot("a snapshot of every unfinished job", "snapshot")),
        (UNITS[4], timer("hourly snapshot", "hourly")),
    ]
}

/// Where a user's own units live.
fn unit_dir() -> Result<PathBuf, String> {
    if let Some(x) = std::env::var_os("XDG_CONFIG_HOME").filter(|x| !x.is_empty()) {
        return Ok(PathBuf::from(x).join("systemd/user"));
    }
    std::env::var_os("HOME")
        .map(|h| PathBuf::from(h).join(".config/systemd/user"))
        .ok_or_else(|| "no HOME, so no place for a user's units".to_string())
}

/// Write the units into `dir`. Split from `install` so it can be tested
/// without a systemd to talk to.
fn write(dir: &Path, exe: &Path, home: &Path) -> Result<(), String> {
    if dir.join(BY_HAND).exists() {
        return Err(format!(
            "{} is already here, set up by hand, and serves the same database. Stop and \
             remove it first:\n  systemctl --user disable --now {BY_HAND} && rm {}",
            dir.join(BY_HAND).display(),
            quoted(&dir.join(BY_HAND).to_string_lossy()),
        ));
    }
    std::fs::create_dir_all(dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    for (name, text) in units(exe, home) {
        let path = dir.join(name);
        std::fs::write(&path, text).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    Ok(())
}

fn systemctl(args: &[&str]) -> Result<(), String> {
    systemctl_output(args).map(|_| ())
}

fn systemctl_output(args: &[&str]) -> Result<String, String> {
    let out = Command::new("systemctl")
        .arg("--user")
        .args(args)
        .output()
        .map_err(|e| format!("cannot run systemctl: {e}. This machine may not use systemd."))?;
    if out.status.success() {
        return Ok(String::from_utf8_lossy(&out.stdout).into_owned());
    }
    let err = String::from_utf8_lossy(&out.stderr);
    Err(format!("`systemctl --user {}` failed: {}{}", args.join(" "), err.trim(), no_manager(&err)))
}

/// What to do instead when the failure is that no user manager runs here: a
/// container, or a shell over SSH without a login session.
fn no_manager(stderr: &str) -> &'static str {
    if stderr.contains("Failed to connect to") || stderr.contains("not been booted with systemd") {
        "\nThis session has no systemd user manager, so nothing can be installed as a service. \
         Run it in the foreground instead: dscp coordinator, or dscp agent"
    } else {
        ""
    }
}

/// Whether a loaded, active unit runs this binary as the coordinator for this
/// home. `systemctl show` resolves the unit's quoting and specifiers for us.
fn coordinator_unit(show: &str, exe: &Path, home: &Path, default_home: &Path) -> bool {
    let property =
        |name: &str| show.lines().find_map(|line| line.strip_prefix(name).and_then(|value| value.strip_prefix('=')));
    if property("ActiveState") != Some("active") {
        return false;
    }
    let Some(exec) = property("ExecStart").and_then(|value| value.strip_prefix("{ path=")) else {
        return false;
    };
    let Some((path, argv)) = exec.split_once(" ; argv[]=") else { return false };
    if Path::new(path) != exe {
        return false;
    }
    let Some(argv) = argv.split_once(" ; ").map(|(args, _)| args) else { return false };
    let Some(args) = argv.strip_prefix(path).and_then(|rest| rest.strip_prefix(" coordinator")) else {
        return false;
    };
    if !args.is_empty() && !args.starts_with(" --") {
        return false;
    }

    let environment = property("Environment").unwrap_or("");
    if !environment.contains("DSCP_HOME=") {
        return home == default_home;
    }
    let expected = format!("DSCP_HOME={}", home.display());
    environment.match_indices(&expected).any(|(start, _)| {
        if start != 0 && !matches!(environment.as_bytes()[start - 1], b' ' | b'"') {
            return false;
        }
        let rest = &environment[start + expected.len()..];
        rest.is_empty()
            || rest.starts_with('"')
            || rest
                .strip_prefix(' ')
                .is_some_and(|next| next.split_whitespace().next().is_some_and(|item| item.contains('=')))
    })
}

/// Restart every active unit that runs the binary at `exe` as coordinator for `home`.
/// `Ok(false)` means none was found, so a coordinator started by hand needs a
/// manual restart.
pub fn restart_coordinator(exe: &Path, home: &Path) -> Result<bool, String> {
    // No user manager to ask (no systemd, or no session bus, as over SSH without
    // lingering) means no unit runs it: a coordinator here was started by hand.
    // Only failing to restart a unit that was found is an error.
    let Ok(listed) = systemctl_output(&[
        "list-units",
        "--type=service",
        "--state=active",
        "--plain",
        "--full",
        "--no-legend",
        "--no-pager",
        "dscp-*.service",
    ]) else {
        return Ok(false);
    };
    let default_home = super::default_home();
    let mut matches = Vec::new();
    for name in listed.lines().filter_map(|line| line.split_whitespace().next()) {
        if !name.starts_with("dscp-") || !name.ends_with(".service") {
            continue;
        }
        let shown = systemctl_output(&["show", "--property=ActiveState,ExecStart,Environment", "--no-pager", name])?;
        if coordinator_unit(&shown, exe, home, &default_home) {
            matches.push(name);
        }
    }
    for name in &matches {
        systemctl(&["restart", name])?;
    }
    Ok(!matches.is_empty())
}

/// Ask for this user's units to outlive their session. Says what to do when it
/// cannot.
fn linger() {
    let user = std::env::var("USER").unwrap_or_default();
    let lingering =
        Command::new("loginctl").args(["enable-linger", &user]).status().map(|s| s.success()).unwrap_or(false);
    if lingering {
        println!("  kept running after logout and across reboots (lingering is on for {user})");
    } else {
        println!(
            "  NOT kept running after logout: this could not turn lingering on. Once, as an \
             administrator:\n    sudo loginctl enable-linger {user}"
        );
    }
}

fn install_worker(start: bool) -> Result<(), String> {
    let exe = std::env::current_exe().map_err(|e| format!("cannot find this binary: {e}"))?;
    let home = super::home();
    let joined = super::pool::load(&home).ok_or(
        "this machine has not joined a pool, so there is nothing for a worker to connect to. \
         First: dscp join <link>",
    )?;
    let dir = unit_dir()?;
    write_worker(&dir, &exe, &home)?;
    println!("  wrote {WORKER} to {}", dir.display());
    println!("  it runs {} agent with DSCP_HOME={}", exe.display(), home.display());
    if !start {
        println!("  not started (--no-start). To start: systemctl --user daemon-reload && systemctl --user enable --now {WORKER}");
        return Ok(());
    }
    systemctl(&["daemon-reload"])?;
    systemctl(&["enable", "--now", WORKER])?;
    println!("  started, and enabled for every login");
    if joined.tier == 1 {
        // An anchor is what a job is sized against (D16).
        linger();
    } else {
        println!("  it stops when you log out, which is right for a machine that goes home");
    }
    println!("  what it is doing: dscp status");
    Ok(())
}

fn uninstall_worker() -> Result<(), String> {
    let dir = unit_dir()?;
    let path = dir.join(WORKER);
    match std::fs::read_to_string(&path) {
        Ok(text) if !text.starts_with(MARK) => {
            return Err(format!("{} was set up by hand; it is left alone", path.display()))
        }
        Err(_) => {
            println!("  no {WORKER} in {}", dir.display());
            return Ok(());
        }
        Ok(_) => {}
    }
    let _ = systemctl(&["disable", "--now", WORKER]);
    std::fs::remove_file(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let _ = systemctl(&["daemon-reload"]);
    println!("  stopped, and removed {WORKER}");
    println!("  this machine is still a member of its pool; `dscp agent` or another install brings it back");
    Ok(())
}

fn install(start: bool) -> Result<(), String> {
    let exe = std::env::current_exe().map_err(|e| format!("cannot find this binary: {e}"))?;
    let home = super::home();
    let dir = unit_dir()?;
    write(&dir, &exe, &home)?;
    println!("  wrote {} units to {}", UNITS.len(), dir.display());
    println!("  they run {} with DSCP_HOME={}", exe.display(), home.display());
    if !start {
        println!("  not started (--no-start). To start: systemctl --user daemon-reload && systemctl --user enable --now {} {} {}", UNITS[0], UNITS[2], UNITS[4]);
        return Ok(());
    }
    systemctl(&["daemon-reload"])?;
    systemctl(&["enable", "--now", UNITS[0], UNITS[2], UNITS[4]])?;
    println!("  started, and enabled for every login");
    // Without this a user's units stop when the last session ends, and a
    // coordinator that goes home with whoever logged in is not one.
    linger();
    println!("  waiting for it to answer (a first start builds its runtime: a minute or two)");
    if !super::coordinator::answers_within(&home, std::time::Duration::from_secs(300)) {
        println!("  it has not answered in 5 minutes; what it is doing: journalctl --user -u {COORDINATOR}");
        return Ok(());
    }
    println!("  it answers");
    println!("  the web page's owner link: `dscp coordinator link`");
    println!("  to let a machine join: `dscp coordinator invite`");
    Ok(())
}

fn uninstall() -> Result<(), String> {
    let dir = unit_dir()?;
    // Stopping what is not there is not a failure of removing it.
    let _ = systemctl(&["disable", "--now", UNITS[0], UNITS[2], UNITS[4]]);
    let mut removed = 0;
    for name in UNITS {
        if std::fs::remove_file(dir.join(name)).is_ok() {
            removed += 1;
        }
    }
    let _ = systemctl(&["daemon-reload"]);
    println!("  stopped, and removed {removed} units from {}", dir.display());
    println!("  the pool's database, secrets and backups are untouched in {}", super::home().display());
    Ok(())
}

/// The binary a unit starts, read back out of what `quoted` wrote.
fn binary_of(unit: &str) -> Option<PathBuf> {
    let line = unit.lines().find_map(|l| l.strip_prefix("ExecStart=\""))?;
    let mut path = String::new();
    let mut chars = line.chars();
    while let Some(c) = chars.next() {
        match c {
            '"' => return Some(PathBuf::from(path)),
            '\\' | '%' => path.push(chars.next()?),
            c => path.push(c),
        }
    }
    None
}

/// Rewrite the units of ours in `dir` whose binary is gone, for the one at `exe`.
///
/// Only those: a unit that starts something is how its owner left it, and
/// pointing it at whichever copy of the binary `doctor` was run from would be a
/// choice made for them. One whose binary no longer exists can start nothing,
/// which is what moving an install leaves behind.
fn repair_in(dir: &Path, exe: &Path, home: &Path) -> Result<Vec<&'static str>, String> {
    let gone = |name: &str, ours: fn(&str) -> bool| {
        std::fs::read_to_string(dir.join(name))
            .ok()
            .filter(|text| ours(text))
            .and_then(|text| binary_of(&text))
            .is_some_and(|bin| !bin.exists())
    };
    let mut mended = Vec::new();
    if gone(WORKER, |text| text.starts_with(MARK)) {
        write_worker(dir, exe, home)?;
        mended.push(WORKER);
    }
    if gone(COORDINATOR, |_| true) {
        write(dir, exe, home)?;
        mended.push(COORDINATOR);
    }
    Ok(mended)
}

/// `doctor --fix`'s part here. Says what it rewrote, and how many.
pub fn repair() -> usize {
    let (Ok(dir), Ok(exe)) = (unit_dir(), std::env::current_exe()) else { return 0 };
    match repair_in(&dir, &exe, &super::home()) {
        Ok(mended) => {
            for name in &mended {
                println!("  {name} started a binary that is gone; it now starts {}", exe.display());
            }
            if !mended.is_empty() {
                // Each restarts by itself, and now finds something to start.
                if let Err(e) = systemctl(&["daemon-reload"]) {
                    println!("  {e}");
                }
            }
            mended.len()
        }
        Err(e) => {
            println!("  units            : not rewritten: {e}");
            0
        }
    }
}

pub fn run(args: &[String]) -> Result<(), String> {
    if let Some(done) = super::login::run(args) {
        return done;
    }
    let has = |flag: &str| args.iter().any(|a| a == flag);
    match (args.first().map(String::as_str), has("--coordinator")) {
        (Some("install"), true) => install(!has("--no-start")),
        (Some("uninstall"), true) => uninstall(),
        (Some("install"), false) => install_worker(!has("--no-start")),
        (Some("uninstall"), false) => uninstall_worker(),
        _ => Err("usage: service <install|uninstall> [--coordinator] [--no-start]\n\
                  With --coordinator: this machine runs the pool. Without: it contributes to one \
                  it has joined."
            .into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EXE: &str = "/run/media/x/New Volume/bin/dscp-worker";
    const PILOT_HOME: &str = "/home/nworks/.dscp-office-pool";

    fn shown(exec: &str, environment: &str) -> String {
        format!("ActiveState=active\nExecStart={{ path={EXE} ; argv[]={EXE} {exec} ; ignore_errors=no ; start_time=[n/a] ; stop_time=[n/a] ; pid=0 ; code=(null) ; status=0/0 }}\nEnvironment={environment}\n")
    }

    #[test]
    fn upgrade_finds_only_the_coordinator_for_its_binary_and_home() {
        let default = Path::new("/home/nworks/.dscp");
        let pilot = shown("coordinator --port 47615", &format!("DSCP_HOME={PILOT_HOME}"));
        assert!(coordinator_unit(&pilot, Path::new(EXE), Path::new(PILOT_HOME), default));
        assert!(!coordinator_unit(&pilot, Path::new(EXE), default, default));

        let installed = shown("coordinator", "DSCP_HOME=/home/nworks/.dscp");
        assert!(coordinator_unit(&installed, Path::new(EXE), default, default));
        assert!(coordinator_unit(
            &shown("coordinator", "OTHER=1 DSCP_HOME=/home/nworks/.dscp"),
            Path::new(EXE),
            default,
            default
        ));
        assert!(coordinator_unit(&shown("coordinator", ""), Path::new(EXE), default, default));
        assert!(coordinator_unit(&shown("coordinator", "OTHER=1"), Path::new(EXE), default, default));
        assert!(!coordinator_unit(&shown("coordinator", ""), Path::new(EXE), Path::new(PILOT_HOME), default));

        assert!(!coordinator_unit(
            &shown("agent", &format!("DSCP_HOME={PILOT_HOME}")),
            Path::new(EXE),
            Path::new(PILOT_HOME),
            default
        ));
        assert!(!coordinator_unit(
            &shown("coordinator backup", &format!("DSCP_HOME={PILOT_HOME}")),
            Path::new(EXE),
            Path::new(PILOT_HOME),
            default
        ));
        assert!(!coordinator_unit(
            &pilot.replace(&format!("path={EXE}"), "path=/opt/other/dscp-worker"),
            Path::new(EXE),
            Path::new(PILOT_HOME),
            default
        ));
        assert!(!coordinator_unit(
            &shown("coordinator", "DSCP_HOME=/home/nworks/.dscp-other"),
            Path::new(EXE),
            default,
            default
        ));
        assert!(!coordinator_unit(
            &pilot.replace("ActiveState=active", "ActiveState=inactive"),
            Path::new(EXE),
            Path::new(PILOT_HOME),
            default
        ));
    }

    #[test]
    fn upgrade_matches_a_quoted_unit_path_with_spaces() {
        let unit = units(Path::new(EXE), Path::new(PILOT_HOME))[0].1.clone();
        assert!(unit.contains(&format!("ExecStart={} coordinator", quoted(EXE))));
        let shown = shown("coordinator", &format!("DSCP_HOME={PILOT_HOME}"));
        assert!(coordinator_unit(&shown, Path::new(EXE), Path::new(PILOT_HOME), Path::new("/home/nworks/.dscp")));
    }

    #[test]
    fn upgrade_reads_the_structured_execstart_property() {
        // A real `systemctl show` line from https://github.com/systemd/systemd/issues/1435.
        let shown = "ActiveState=active\nExecStart={ path=/usr/bin/dbus-daemon ; argv[]=/usr/bin/dbus-daemon --system --address=systemd: --nofork --nopidfile --systemd-activation ; ignore_errors=no ; start_time=[Do 2015-10-01 16:09:31 CEST] ; stop_time=[n/a] ; pid=421 ; code=(null) ; status=0/0 }\nEnvironment=\n";
        assert!(!coordinator_unit(
            shown,
            Path::new(EXE),
            Path::new("/home/nworks/.dscp"),
            Path::new("/home/nworks/.dscp")
        ));
    }

    fn scratch(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("dscp-svc-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn a_path_with_a_space_or_a_percent_survives_systemd() {
        // This project's own data partition is mounted at `New Volume`.
        let text = &units(Path::new("/run/media/x/New Volume/bin/dscp"), Path::new("/data/50%/dscp"))[0].1;
        assert!(text.contains("ExecStart=\"/run/media/x/New Volume/bin/dscp\" coordinator\n"), "{text}");
        assert!(text.contains("Environment=\"DSCP_HOME=/data/50%%/dscp\"\n"), "{text}");
    }

    #[test]
    fn every_unit_calls_the_binary_and_nothing_inside_it() {
        // A path under `src/<digest>/` would go stale at the next upgrade.
        for (name, text) in units(Path::new("/usr/bin/dscp"), Path::new("/home/u/.dscp")) {
            assert!(!text.contains("/src/"), "{name} names an unpacked path");
            if name.ends_with(".service") {
                assert!(text.contains("ExecStart=\"/usr/bin/dscp\" coordinator"), "{name}: {text}");
            } else {
                assert!(text.contains("Persistent=true"), "{name} would skip a run the machine slept through");
            }
        }
    }

    #[test]
    fn it_will_not_put_a_second_orchestrator_on_one_database() {
        let dir = scratch("byhand");
        std::fs::write(dir.join(BY_HAND), "[Service]\n").unwrap();
        let err = write(&dir, Path::new("/usr/bin/dscp"), Path::new("/home/u/.dscp")).unwrap_err();
        assert!(err.contains("disable --now dscp-orchestrator.service"), "{err}");
        assert!(!dir.join(COORDINATOR).exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_workers_unit_carries_nothing_a_person_typed() {
        let text = worker_unit(Path::new("/home/u/.local/bin/dscp-worker"), Path::new("/home/u/.dscp"));
        assert!(text.contains("ExecStart=\"/home/u/.local/bin/dscp-worker\" agent\n"), "{text}");
        assert!(text.contains("Environment=\"DSCP_HOME=/home/u/.dscp\"\n"), "{text}");
        assert_eq!(text.matches("Environment=").count(), 1, "{text}");
    }

    #[test]
    fn a_worker_unit_somebody_edited_is_not_overwritten() {
        let dir = scratch("worker");
        let (exe, home) = (Path::new("/usr/bin/dscp"), Path::new("/home/u/.dscp"));
        std::fs::write(dir.join(WORKER), "[Service]\nEnvironment=DSCP_NODE_ID=mine\n").unwrap();
        let err = write_worker(&dir, exe, home).unwrap_err();
        assert!(err.contains("set up by hand") && err.contains("disable --now dscp-worker.service"), "{err}");
        std::fs::remove_file(dir.join(WORKER)).unwrap();
        write_worker(&dir, exe, home).unwrap();
        // Its own it replaces, which is what a binary at a new path needs.
        write_worker(&dir, Path::new("/opt/dscp"), home).unwrap();
        assert!(std::fs::read_to_string(dir.join(WORKER)).unwrap().contains("\"/opt/dscp\" agent"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_unit_whose_binary_is_gone_is_rewritten_and_no_other() {
        let dir = scratch("repair");
        let home = Path::new("/home/u/.dscp");
        let here = std::env::current_exe().unwrap();
        // A path with everything `quoted` escapes, and nothing at it.
        let gone = dir.join("was here/50% \"dscp\"");

        // Units that start something are their owner's, wherever they point.
        write_worker(&dir, &here, home).unwrap();
        write(&dir, &here, home).unwrap();
        assert!(repair_in(&dir, Path::new("/opt/dscp"), home).unwrap().is_empty());

        write_worker(&dir, &gone, home).unwrap();
        write(&dir, &gone, home).unwrap();
        assert_eq!(binary_of(&std::fs::read_to_string(dir.join(WORKER)).unwrap()), Some(gone.clone()));
        assert_eq!(repair_in(&dir, &here, home).unwrap(), [WORKER, COORDINATOR]);
        for name in [WORKER, COORDINATOR, UNITS[1]] {
            let text = std::fs::read_to_string(dir.join(name)).unwrap();
            assert_eq!(binary_of(&text), Some(here.clone()), "{name}");
        }

        // One a person wrote is theirs even when it starts nothing.
        std::fs::write(dir.join(WORKER), "[Service]\nExecStart=\"/nowhere/dscp\" agent\n").unwrap();
        std::fs::remove_file(dir.join(COORDINATOR)).unwrap();
        assert!(repair_in(&dir, &here, home).unwrap().is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_session_with_no_user_manager_says_what_to_run_instead() {
        // As systemd 255 and 256 word it, and as a container's does.
        for stderr in [
            "Failed to connect to bus: No medium found",
            "Failed to connect to user scope bus via local transport: $DBUS_SESSION_BUS_ADDRESS and $XDG_RUNTIME_DIR not defined",
            "System has not been booted with systemd as init system (PID 1). Can't operate.",
        ] {
            assert!(no_manager(stderr).contains("dscp coordinator, or dscp agent"), "{stderr}");
        }
        assert_eq!(no_manager("Unit dscp-worker.service not found."), "");
    }

    #[test]
    fn install_writes_all_five() {
        let dir = scratch("write");
        write(&dir, Path::new("/usr/bin/dscp"), Path::new("/home/u/.dscp")).unwrap();
        for name in UNITS {
            assert!(dir.join(name).is_file(), "{name} was not written");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
