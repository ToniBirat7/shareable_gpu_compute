//! `service`: keep this machine's coordinator running without anybody writing
//! a unit file (D36).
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
                 Restart=always\nRestartSec=10\n\n\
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
    let out = Command::new("systemctl")
        .arg("--user")
        .args(args)
        .output()
        .map_err(|e| format!("cannot run systemctl: {e}. This machine may not use systemd."))?;
    if out.status.success() {
        Ok(())
    } else {
        Err(format!(
            "`systemctl --user {}` failed: {}",
            args.join(" "),
            String::from_utf8_lossy(&out.stderr).trim()
        ))
    }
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
    let user = std::env::var("USER").unwrap_or_default();
    let lingering = Command::new("loginctl")
        .args(["enable-linger", &user])
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    if lingering {
        println!("  kept running after logout and across reboots (lingering is on for {user})");
    } else {
        println!(
            "  NOT kept running after logout: this could not turn lingering on. Once, as an \
             administrator:\n    sudo loginctl enable-linger {user}"
        );
    }
    println!("  the web page's owner link: `coordinator link`");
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

pub fn run(args: &[String]) -> Result<(), String> {
    let has = |flag: &str| args.iter().any(|a| a == flag);
    if !has("--coordinator") {
        return Err(
            "usage: service <install|uninstall> --coordinator [--no-start]\n\
             A contributing machine's worker is started by the desktop app, or by the units \
             in packaging/systemd/."
                .into(),
        );
    }
    match args.first().map(String::as_str) {
        Some("install") => install(!has("--no-start")),
        Some("uninstall") => uninstall(),
        _ => Err("usage: service <install|uninstall> --coordinator [--no-start]".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn install_writes_all_five() {
        let dir = scratch("write");
        write(&dir, Path::new("/usr/bin/dscp"), Path::new("/home/u/.dscp")).unwrap();
        for name in UNITS {
            assert!(dir.join(name).is_file(), "{name} was not written");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
