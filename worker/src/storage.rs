//! Where this machine keeps things, and what each folder is for (D37).
//!
//! Everything DSCP owns is under one root, and the tree is the same on a
//! contributor, an anchor and a coordinator: any machine may be chosen to
//! coordinate, and a promotion that had to create or move a folder first would
//! be a promotion that can fail on a full disk. So the tree is defined once,
//! here, made on every machine when it joins or starts, and shown by
//! `dscp storage` with what each part costs and whether it may be cleared.
//!
//! The names are the ones the rest of the worker already uses; this module does
//! not move anything.

use std::path::{Path, PathBuf};

use serde::Serialize;

/// What may be done with a folder, which is the question a person with a full
/// disk is asking.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    /// Losing it loses something: this machine's key, a pool's state, work.
    Kept,
    /// Fetched again when next needed, at the cost of the download.
    Cache,
    /// Made again by the program itself.
    Rebuilt,
    /// Nothing reads it back.
    Scratch,
}

impl Kind {
    fn advice(self) -> &'static str {
        match self {
            Kind::Kept => "keep",
            Kind::Cache => "safe to clear, fetched again",
            Kind::Rebuilt => "safe to clear, made again",
            Kind::Scratch => "safe to clear",
        }
    }
}

pub struct Folder {
    pub name: &'static str,
    pub what: &'static str,
    pub kind: Kind,
    /// Readable by this user alone. A key is a file here, not a keystore entry
    /// (`SECURITY.md`), so the directory is the only fence it has. Applied on
    /// Unix only: on Windows the profile the home sits in is its user's by
    /// default, and nothing narrows it further yet (R).
    #[cfg_attr(not(unix), allow(dead_code))]
    pub private: bool,
}

/// The tree, in the order a person reads it: what is theirs, what the pool
/// gave them, what a coordinator keeps, what can go.
pub const TREE: &[Folder] = &[
    Folder { name: "identity", what: "this machine's key", kind: Kind::Kept, private: true },
    Folder { name: "models", what: "base model weights", kind: Kind::Cache, private: false },
    Folder {
        name: "datasets",
        what: "the parts of a dataset leased to this machine",
        kind: Kind::Cache,
        private: false,
    },
    Folder {
        name: "adapters",
        what: "what this machine trained, and what resumes it",
        kind: Kind::Kept,
        private: false,
    },
    Folder {
        name: "data",
        what: "a pool's state: its own when this machine coordinates, a copy in case it must",
        kind: Kind::Kept,
        private: true,
    },
    Folder {
        name: "coordinator",
        what: "a pool's keys, when this machine coordinates",
        kind: Kind::Kept,
        private: true,
    },
    Folder { name: "backups", what: "copies of a pool's state", kind: Kind::Kept, private: true },
    Folder { name: "snapshots", what: "hourly records of unfinished jobs", kind: Kind::Kept, private: false },
    Folder { name: "runtime", what: "Python and PyTorch", kind: Kind::Rebuilt, private: false },
    Folder { name: "src", what: "the trainer this program carries", kind: Kind::Rebuilt, private: false },
    Folder { name: "hf-cache", what: "downloads from the Hugging Face Hub", kind: Kind::Cache, private: false },
    Folder { name: "pip-cache", what: "wheels, so a reinstall is not a download", kind: Kind::Cache, private: false },
    Folder { name: "logs", what: "what happened, for a person to read", kind: Kind::Scratch, private: false },
    Folder { name: "tmp", what: "downloads in progress", kind: Kind::Scratch, private: false },
];

/// Make every folder of the tree, so a machine that is promoted, leased a
/// dataset or handed a model already has the place for it.
pub fn ensure(home: &Path) -> Result<(), String> {
    for f in TREE {
        let dir = home.join(f.name);
        std::fs::create_dir_all(&dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
        #[cfg(unix)]
        if f.private {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700))
                .map_err(|e| format!("cannot protect {}: {e}", dir.display()))?;
        }
    }
    Ok(())
}

/// Bytes under a path, not following links: a link out of the tree is somebody
/// else's disk, and counting it would promise space that clearing cannot give.
pub(crate) fn size(path: &Path) -> u64 {
    let Ok(meta) = std::fs::symlink_metadata(path) else { return 0 };
    if !meta.is_dir() {
        return meta.len();
    }
    std::fs::read_dir(path).map(|entries| entries.filter_map(|e| e.ok()).map(|e| size(&e.path())).sum()).unwrap_or(0)
}

#[derive(Debug, Clone, Serialize)]
pub struct Row {
    pub name: String,
    pub what: String,
    pub kind: Option<Kind>,
    pub bytes: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct Report {
    pub root: PathBuf,
    pub free_bytes: Option<u64>,
    /// On a disk that can be unplugged. `None` when this platform cannot tell.
    pub removable: Option<bool>,
    pub folders: Vec<Row>,
    pub total_bytes: u64,
}

impl Report {
    /// What the coordinator is told, for the page: the same numbers, without
    /// the root. A path can carry a person's name, and the page is read by
    /// more people than this machine's owner.
    pub fn for_the_pool(&self) -> serde_json::Value {
        serde_json::json!({
            "free_bytes": self.free_bytes,
            "removable": self.removable,
            "total_bytes": self.total_bytes,
            "folders": self.folders,
        })
    }
}

/// The tree's folders, then whatever else is in the root under one row, so the
/// total is what the disk says and nothing is hidden by not having a name.
pub fn report(home: &Path, free_bytes: Option<u64>) -> Report {
    let mut folders: Vec<Row> = TREE
        .iter()
        .map(|f| Row {
            name: f.name.to_string(),
            what: f.what.to_string(),
            kind: Some(f.kind),
            bytes: size(&home.join(f.name)),
        })
        .collect();
    let other: u64 = std::fs::read_dir(home)
        .map(|entries| {
            entries
                .filter_map(|e| e.ok())
                .filter(|e| !TREE.iter().any(|f| e.file_name() == f.name))
                .map(|e| size(&e.path()))
                .sum()
        })
        .unwrap_or(0);
    if other > 0 {
        folders.push(Row {
            name: "(other)".to_string(),
            what: "files this program did not put in a folder above".to_string(),
            kind: None,
            bytes: other,
        });
    }
    let total_bytes = folders.iter().map(|r| r.bytes).sum();
    Report { root: home.to_path_buf(), free_bytes, removable: removable(home), folders, total_bytes }
}

/// `\040` is how the kernel writes a space in a mount point, and node-a's is
/// mounted at `New Volume`.
#[cfg(any(target_os = "linux", test))]
fn unescape(field: &str) -> String {
    let bytes = field.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 3 < bytes.len() {
            if let Ok(v) = u8::from_str_radix(&field[i + 1..i + 4], 8) {
                out.push(v);
                i += 4;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// The `major:minor` of the filesystem a path is on, from the text of
/// `/proc/self/mountinfo`: the mount whose point is the longest prefix.
#[cfg(any(target_os = "linux", test))]
fn device_of(mountinfo: &str, path: &Path) -> Option<String> {
    mountinfo
        .lines()
        .filter_map(|line| {
            let mut cols = line.split_whitespace();
            let dev = cols.nth(2)?;
            let point = unescape(cols.nth(1)?);
            path.starts_with(&point).then(|| (point.len(), dev.to_string()))
        })
        .max_by_key(|(len, _)| *len)
        .map(|(_, dev)| dev)
}

/// Is the root on a disk that hangs off USB?
///
/// Not the kernel's `removable` flag, which a USB hard disk reports as 0: the
/// drive that disconnected under node-a twice in four days, taking a trainer
/// and its supervisor with it, was exactly such a disk.
#[cfg(target_os = "linux")]
fn removable(home: &Path) -> Option<bool> {
    let path = std::fs::canonicalize(home).ok()?;
    let mounts = std::fs::read_to_string("/proc/self/mountinfo").ok()?;
    let dev = device_of(&mounts, &path)?;
    let sys = std::fs::canonicalize(format!("/sys/dev/block/{dev}")).ok()?;
    Some(sys.to_string_lossy().contains("/usb"))
}

#[cfg(not(target_os = "linux"))]
fn removable(_home: &Path) -> Option<bool> {
    None
}

pub(crate) fn human(bytes: u64) -> String {
    let b = bytes as f64;
    if b >= 1e9 {
        format!("{:.1} GB", b / 1e9)
    } else if b >= 1e6 {
        format!("{:.0} MB", b / 1e6)
    } else if b >= 1e3 {
        format!("{:.0} KB", b / 1e3)
    } else {
        format!("{bytes} B")
    }
}

/// The agent running from this root, as its status file tells it: its pid,
/// and whether it holds a job. `None` when nothing has written lately.
fn agent(home: &Path) -> Option<(u64, bool)> {
    let body = std::fs::read_to_string(crate::status::file(home)).ok()?;
    let v: serde_json::Value = serde_json::from_str(&body).ok()?;
    let age = crate::status::now().saturating_sub(v["updated_at"].as_u64()?);
    let alive = v["state"] != "stopped" && age <= 2 * crate::client::HEARTBEAT_INTERVAL.as_secs() + 15;
    alive.then(|| (v["pid"].as_u64().unwrap_or(0), !v["job"].is_null()))
}

/// Empty the named folders. Returns the bytes given back.
///
/// Only what the tree says can be had again, and never while a job is using
/// it. A folder that is a link is somebody else's disk and is left alone.
pub fn clear(home: &Path, names: &[String]) -> Result<u64, String> {
    if let Some((pid, true)) = agent(home) {
        return Err(crate::problems::say("storage-job-running", &[("pid", &pid.to_string())]).lines());
    }
    let mut dirs = Vec::new();
    for name in names {
        let name = name.trim_end_matches('/');
        let folder = TREE
            .iter()
            .find(|f| f.name == name)
            .ok_or_else(|| format!("{name} is not one of this program's folders"))?;
        if folder.kind == Kind::Kept {
            return Err(format!("{name}/ holds {}, which cannot be had again; it is not cleared", folder.what));
        }
        let dir = home.join(folder.name);
        if std::fs::symlink_metadata(&dir).is_ok_and(|m| m.file_type().is_symlink()) {
            return Err(format!("{name}/ is a link to another place; it is not this program's to clear"));
        }
        dirs.push(dir);
    }
    let mut freed = 0;
    for dir in dirs {
        let Ok(entries) = std::fs::read_dir(&dir) else { continue };
        for entry in entries.filter_map(|e| e.ok()) {
            let path = entry.path();
            let bytes = size(&path);
            // `remove_dir_all` does not follow a link, and neither does `is_dir` here.
            let gone = if entry.file_type().is_ok_and(|t| t.is_dir()) {
                std::fs::remove_dir_all(&path)
            } else {
                std::fs::remove_file(&path)
            };
            gone.map_err(|e| format!("cannot remove {}: {e}", path.display()))?;
            freed += bytes;
        }
    }
    Ok(freed)
}

/// What "Free N GB" in the app empties: the folders fetched again when next
/// needed. Not the runtime, which is rebuilt only when an agent starts, so
/// emptied under a running one it would fail the next job.
pub fn downloads() -> Vec<String> {
    TREE.iter().filter(|f| f.kind == Kind::Cache).map(|f| f.name.to_string()).collect()
}

/// Answer the app's request to free the disk, if it made one: the request is
/// taken either way, so one refused is not tried again at every turn.
pub fn answer_clear(home: &Path) -> Option<Result<u64, String>> {
    let request = crate::status::clear_request(home);
    if !request.exists() {
        return None;
    }
    let _ = std::fs::remove_file(&request);
    Some(clear(home, &downloads()))
}

pub(crate) fn digest(path: &Path) -> std::io::Result<[u8; 32]> {
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    std::io::copy(&mut std::fs::File::open(path)?, &mut hasher)?;
    Ok(hasher.finalize().into())
}

/// Copy a tree and read every file back: links stay links, modes stay modes.
fn copy_checked(from: &Path, to: &Path) -> Result<(), String> {
    let meta = std::fs::symlink_metadata(from).map_err(|e| format!("{}: {e}", from.display()))?;
    let failed = |e: std::io::Error| format!("cannot copy {} to {}: {e}", from.display(), to.display());
    if meta.file_type().is_symlink() {
        let target = std::fs::read_link(from).map_err(failed)?;
        #[cfg(unix)]
        std::os::unix::fs::symlink(target, to).map_err(failed)?;
        #[cfg(not(unix))]
        return Err(format!("{} is a link to {}, which this platform cannot copy", from.display(), target.display()));
    } else if meta.is_dir() {
        std::fs::create_dir(to).map_err(failed)?;
        for entry in std::fs::read_dir(from).map_err(failed)? {
            let name = entry.map_err(failed)?.file_name();
            copy_checked(&from.join(&name), &to.join(&name))?;
        }
        // After its contents, so a folder nobody may write is still filled.
        std::fs::set_permissions(to, meta.permissions()).map_err(failed)?;
    } else {
        std::fs::copy(from, to).map_err(failed)?;
        if digest(from).map_err(failed)? != digest(to).map_err(failed)? {
            return Err(format!("{} did not arrive as it left", to.display()));
        }
    }
    Ok(())
}

/// Leave `home` a link to `dest`: made beside the path and renamed onto it, so
/// the path is never absent. `home` is either gone (it was the tree) or a link
/// from an earlier move, and a rename replaces a link.
#[cfg(unix)]
fn point(home: &Path, dest: &Path) -> std::io::Result<()> {
    let link = home.with_file_name(format!(".dscp-link-{}", std::process::id()));
    std::os::unix::fs::symlink(dest, &link).and_then(|_| std::fs::rename(&link, home))
}

#[cfg(not(unix))]
fn point(_: &Path, _: &Path) -> std::io::Result<()> {
    Err(std::io::ErrorKind::Unsupported.into())
}

/// Move everything to another place, and leave the old path pointing at it.
///
/// The link is what makes this one step: the units, the desktop app and the
/// runtime's own scripts all hold the old path, and all of them keep working.
/// Nothing is removed until the copy has been read back, and a move that fails
/// leaves the old root as it was.
pub fn move_to(home: &Path, dest: &Path, free: impl Fn(&Path) -> Option<u64>) -> Result<(), String> {
    if let Some((pid, _)) = agent(home) {
        return Err(crate::problems::say("storage-agent-running", &[("pid", &pid.to_string())]).lines());
    }
    // Before anything is copied: what leaves the old path working is a link
    // (`point`), and there is none here yet.
    if cfg!(not(unix)) {
        return Err("moving the root is not built for this platform yet".into());
    }
    if !dest.is_absolute() {
        return Err(format!("{} is not a full path", dest.display()));
    }
    let real = std::fs::canonicalize(home).map_err(|e| format!("{}: {e}", home.display()))?;
    let parent = dest.parent().ok_or_else(|| format!("{} has no folder above it", dest.display()))?;
    std::fs::create_dir_all(parent).map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
    let parent = std::fs::canonicalize(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    let dest = parent.join(dest.file_name().ok_or_else(|| format!("{} names no folder", dest.display()))?);
    if dest.starts_with(&real) || real.starts_with(&dest) {
        return Err(format!("{} and {} are inside one another", dest.display(), real.display()));
    }
    match std::fs::read_dir(&dest).map(|mut entries| entries.next().is_some()) {
        Ok(true) => return Err(format!("{} is not empty; name a new folder", dest.display())),
        Ok(false) => std::fs::remove_dir(&dest).map_err(|e| format!("{}: {e}", dest.display()))?,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(format!("{}: {e}", dest.display())),
    }
    if removable(&parent) == Some(true) {
        return Err(format!("{} is on a USB disk: unplugging it stops a job and the program with it", dest.display()));
    }

    // On one disk a rename is the whole move. Across two it is a copy, read
    // back, and the old tree set aside until the link is in place.
    let mut aside = None;
    if std::fs::rename(&real, &dest).is_err() {
        let need = size(&real);
        if free(&parent).is_some_and(|have| have < need) {
            return Err(format!(
                "{} has {} free and this needs {}",
                parent.display(),
                human(free(&parent).unwrap_or(0)),
                human(need)
            ));
        }
        if let Err(e) = copy_checked(&real, &dest) {
            let _ = std::fs::remove_dir_all(&dest);
            return Err(e);
        }
        let old = real.with_file_name(format!(".dscp-moved-{}", std::process::id()));
        std::fs::rename(&real, &old).map_err(|e| format!("cannot set {} aside: {e}", real.display()))?;
        aside = Some(old);
    }
    let undo = |e: String| {
        let _ = match &aside {
            Some(old) => std::fs::rename(old, &real),
            None => std::fs::rename(&dest, &real),
        };
        e
    };
    point(home, &dest).map_err(|e| undo(format!("cannot point {} at {}: {e}", home.display(), dest.display())))?;
    if let Some(old) = aside {
        std::fs::remove_dir_all(&old).map_err(|e| format!("moved, but {} is left: {e}", old.display()))?;
    }
    Ok(())
}

/// `dscp storage [--json]`, `dscp storage clear <folder>...`, `dscp storage move <folder>`.
pub fn run(home: &Path, free: impl Fn(&Path) -> Option<u64>, args: &[String]) -> Result<(), String> {
    ensure(home)?;
    match args.first().map(String::as_str) {
        Some("clear") if args.len() > 1 => {
            let freed = clear(home, &args[1..])?;
            println!("cleared {}", human(freed));
            return Ok(());
        }
        Some("clear") => {
            println!("name what to clear: dscp storage clear <folder>...");
            for f in TREE.iter().filter(|f| f.kind != Kind::Kept) {
                println!(
                    "  {:<13} {:>9}   {}",
                    format!("{}/", f.name),
                    human(size(&home.join(f.name))),
                    f.kind.advice()
                );
            }
            return Ok(());
        }
        Some("move") => {
            let dest = args.get(1).ok_or("usage: dscp storage move <new folder>")?;
            move_to(home, Path::new(dest), &free)?;
            println!("everything is now under {dest}");
            println!("  {} is a link to it, so nothing else needs changing.", home.display());
            println!("  To drop the link, set DSCP_HOME={dest} and run `dscp service install` again.");
            return Ok(());
        }
        _ => {}
    }
    let report = report(home, free(home));
    if args.iter().any(|a| a == "--json") {
        println!("{}", serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?);
        return Ok(());
    }
    println!("=== dscp storage ===");
    println!("  everything is under {}", report.root.display());
    if let Some(free) = report.free_bytes {
        println!("  free on this disk : {}", human(free));
    }
    if report.removable == Some(true) {
        println!("  this disk is on USB: unplugging it stops a job and the program with it.");
        println!("  Set DSCP_HOME to a folder on an internal disk.");
    }
    println!();
    for row in &report.folders {
        let name = if row.kind.is_some() { format!("{}/", row.name) } else { row.name.clone() };
        let advice = row.kind.map(Kind::advice).unwrap_or("not this program's to clear");
        println!("  {:<13} {:>9}   {:<48} {advice}", name, human(row.bytes), row.what);
    }
    println!("  {:<13} {:>9}", "total", human(report.total_bytes));
    println!();
    println!("  dscp storage clear <folder>...   empty what is safe to clear");
    println!("  dscp storage move <new folder>   keep everything on another disk");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("dscp-storage-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn the_downloads_are_the_folders_fetched_again_and_nothing_else() {
        assert_eq!(downloads(), ["models", "datasets", "hf-cache", "pip-cache"]);
        for name in downloads() {
            assert_eq!(TREE.iter().find(|f| f.name == name).map(|f| f.kind), Some(Kind::Cache));
        }
    }

    #[test]
    fn a_request_to_free_the_disk_empties_the_downloads_once() {
        let home = scratch("answer");
        ensure(&home).unwrap();
        std::fs::create_dir_all(home.join("models/SmolLM2-135M")).unwrap();
        std::fs::write(home.join("models/SmolLM2-135M/model.safetensors"), vec![0u8; 3000]).unwrap();
        std::fs::write(home.join("datasets/ab12.jsonl"), vec![0u8; 500]).unwrap();
        std::fs::write(home.join("adapters/j1.safetensors"), b"work").unwrap();
        std::fs::write(home.join("runtime/python"), b"py").unwrap();

        assert_eq!(answer_clear(&home), None, "nothing was asked");
        std::fs::write(crate::status::clear_request(&home), b"").unwrap();
        assert_eq!(answer_clear(&home), Some(Ok(3500)));
        assert!(!crate::status::clear_request(&home).exists());
        assert_eq!(std::fs::read_dir(home.join("models")).unwrap().count(), 0);
        assert_eq!(std::fs::read_dir(home.join("datasets")).unwrap().count(), 0);
        // What cannot be had again, and what the running agent needs, stay.
        assert!(home.join("adapters/j1.safetensors").exists());
        assert!(home.join("runtime/python").exists());
        assert_eq!(answer_clear(&home), None, "answered once");
        std::fs::remove_dir_all(&home).ok();
    }

    #[test]
    fn a_request_to_free_the_disk_while_a_job_runs_is_refused_and_taken() {
        let home = scratch("answer-busy");
        ensure(&home).unwrap();
        std::fs::write(home.join("models/w"), vec![0u8; 10]).unwrap();
        let now = crate::status::now();
        let busy = serde_json::json!({"pid": 1, "state": "training", "updated_at": now, "job": {"job_id": "j1"}});
        std::fs::write(crate::status::file(&home), busy.to_string()).unwrap();
        std::fs::write(crate::status::clear_request(&home), b"").unwrap();
        let said = answer_clear(&home).expect("answered");
        assert!(said.unwrap_err().starts_with("A job is running on this machine (agent 1)"));
        assert!(home.join("models/w").exists());
        assert!(!crate::status::clear_request(&home).exists(), "not asked again at every turn");
        std::fs::remove_dir_all(&home).ok();
    }

    #[test]
    fn what_the_pool_is_told_has_the_numbers_and_not_the_path() {
        let home = scratch("pool");
        ensure(&home).unwrap();
        std::fs::write(home.join("models").join("w.bin"), vec![0u8; 4096]).unwrap();
        let report = report(&home, Some(7_000));
        let told = report.for_the_pool();
        // The app reads the root from the status file on its own machine.
        assert_eq!(serde_json::to_value(&report).unwrap()["root"], home.to_str().unwrap());
        // The coordinator, and whoever opens its page, does not.
        assert!(told.get("root").is_none());
        assert!(!told.to_string().contains(home.to_str().unwrap()));
        assert_eq!(told["free_bytes"], 7_000);
        assert_eq!(told["total_bytes"], report.total_bytes);
        let models = told["folders"].as_array().unwrap().iter().find(|f| f["name"] == "models").unwrap();
        assert_eq!((models["bytes"].as_u64(), models["kind"].as_str()), (Some(4096), Some("cache")));
        std::fs::remove_dir_all(&home).unwrap();
    }

    #[test]
    fn every_machine_has_the_whole_tree_and_only_its_owner_reads_the_keys() {
        let home = scratch("ensure");
        ensure(&home).unwrap();
        ensure(&home).unwrap();
        for f in TREE {
            assert!(home.join(f.name).is_dir(), "{} was not made", f.name);
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let mode = std::fs::metadata(home.join(f.name)).unwrap().permissions().mode() & 0o777;
                assert_eq!(mode == 0o700, f.private, "{} is {mode:o}", f.name);
            }
        }
        std::fs::remove_dir_all(&home).unwrap();
    }

    #[test]
    fn the_report_adds_up_to_what_is_on_the_disk() {
        let home = scratch("report");
        ensure(&home).unwrap();
        std::fs::write(home.join("models/a.bin"), vec![0u8; 3000]).unwrap();
        std::fs::create_dir_all(home.join("datasets/corpora")).unwrap();
        std::fs::write(home.join("datasets/corpora/b.bin"), vec![0u8; 500]).unwrap();
        std::fs::write(home.join("status.json"), vec![0u8; 70]).unwrap();
        std::fs::create_dir_all(home.join("target")).unwrap();
        std::fs::write(home.join("target/c"), vec![0u8; 30]).unwrap();
        // A link out of the tree is not this program's space to give back.
        #[cfg(unix)]
        std::os::unix::fs::symlink("/usr", home.join("models/elsewhere")).unwrap();

        let r = report(&home, Some(1));
        let by = |n: &str| r.folders.iter().find(|f| f.name == n).unwrap().bytes;
        assert!((3000..3200).contains(&by("models")), "{}", by("models"));
        assert_eq!(by("datasets"), 500);
        assert_eq!(by("(other)"), 100);
        assert_eq!(r.total_bytes, r.folders.iter().map(|f| f.bytes).sum::<u64>());
        assert_eq!(r.folders.last().unwrap().kind, None);
        std::fs::remove_dir_all(&home).unwrap();
    }

    fn status(home: &Path, job: &str) {
        let body = format!(r#"{{"state":"idle","pid":7,"updated_at":{},"job":{job}}}"#, crate::status::now());
        std::fs::write(crate::status::file(home), body).unwrap();
    }

    #[test]
    fn clearing_empties_what_can_be_had_again_and_nothing_else() {
        let home = scratch("clear");
        ensure(&home).unwrap();
        std::fs::write(home.join("logs/a.log"), vec![0u8; 400]).unwrap();
        std::fs::create_dir_all(home.join("tmp/part/deep")).unwrap();
        std::fs::write(home.join("tmp/part/deep/b"), vec![0u8; 100]).unwrap();
        std::fs::write(home.join("identity/key"), b"secret").unwrap();
        let outside = scratch("clear-outside");
        std::fs::write(outside.join("theirs"), b"theirs").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(&outside, home.join("logs/elsewhere")).unwrap();
        let names = |n: &[&str]| n.iter().map(|s| s.to_string()).collect::<Vec<_>>();

        // A key cannot be had again, and one refusal clears nothing at all.
        assert!(clear(&home, &names(&["logs", "identity"])).unwrap_err().contains("identity/"));
        assert!(clear(&home, &names(&["nonsense"])).is_err());
        assert!(home.join("logs/a.log").exists());
        // Nor while a job holds the files.
        status(&home, r#"{"job_id":"j"}"#);
        assert!(clear(&home, &names(&["logs"])).unwrap_err().starts_with("A job is running on this machine"));
        status(&home, "null");

        // The two files, and the few bytes a link is.
        assert!((500..600).contains(&clear(&home, &names(&["logs/", "tmp"])).unwrap()));
        assert!(home.join("logs").is_dir() && home.join("tmp").is_dir());
        assert_eq!(std::fs::read_dir(home.join("logs")).unwrap().count(), 0);
        assert_eq!(std::fs::read_dir(home.join("tmp")).unwrap().count(), 0);
        // The link went; what it pointed at did not.
        assert_eq!(std::fs::read(outside.join("theirs")).unwrap(), b"theirs");
        assert_eq!(std::fs::read(home.join("identity/key")).unwrap(), b"secret");

        // A folder that is itself a link is another disk's.
        #[cfg(unix)]
        {
            std::fs::remove_dir(home.join("models")).unwrap();
            std::os::unix::fs::symlink(&outside, home.join("models")).unwrap();
            assert!(clear(&home, &names(&["models"])).unwrap_err().contains("is a link"));
            assert!(outside.join("theirs").exists());
        }
        std::fs::remove_dir_all(&home).unwrap();
        std::fs::remove_dir_all(&outside).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn a_copy_keeps_links_and_modes_and_is_read_back() {
        use std::os::unix::fs::PermissionsExt;
        let from = scratch("copy-from");
        ensure(&from).unwrap();
        std::fs::write(from.join("identity/key"), b"secret").unwrap();
        std::fs::write(from.join("models/w.bin"), vec![7u8; 70_000]).unwrap();
        std::os::unix::fs::symlink("w.bin", from.join("models/latest")).unwrap();
        let to = std::env::temp_dir().join(format!("dscp-storage-copy-to-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&to);

        copy_checked(&from, &to).unwrap();
        assert_eq!(std::fs::read(to.join("identity/key")).unwrap(), b"secret");
        assert_eq!(std::fs::metadata(to.join("identity")).unwrap().permissions().mode() & 0o777, 0o700);
        assert_eq!(std::fs::read_link(to.join("models/latest")).unwrap(), Path::new("w.bin"));
        assert_eq!(digest(&to.join("models/w.bin")).unwrap(), digest(&from.join("models/w.bin")).unwrap());
        assert_eq!(size(&to), size(&from));
        std::fs::remove_dir_all(&from).unwrap();
        std::fs::remove_dir_all(&to).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn a_move_leaves_the_old_path_working_and_can_be_done_twice() {
        let base = scratch("move");
        let home = base.join("home");
        ensure(&home).unwrap();
        std::fs::write(home.join("identity/key"), b"secret").unwrap();
        let free = |_: &Path| Some(u64::MAX);

        // Refused: while the agent runs, into itself, onto something that is there.
        status(&home, "null");
        assert!(move_to(&home, &base.join("one"), free).unwrap_err().starts_with("This program is running here"));
        std::fs::remove_file(crate::status::file(&home)).unwrap();
        assert!(move_to(&home, &home.join("inner"), free).unwrap_err().contains("inside one another"));
        assert!(move_to(&home, Path::new("relative"), free).is_err());
        std::fs::create_dir_all(base.join("full")).unwrap();
        std::fs::write(base.join("full/x"), b"x").unwrap();
        assert!(move_to(&home, &base.join("full"), free).unwrap_err().contains("not empty"));
        assert_eq!(std::fs::read(home.join("identity/key")).unwrap(), b"secret");

        move_to(&home, &base.join("one"), free).unwrap();
        assert!(std::fs::symlink_metadata(&home).unwrap().file_type().is_symlink());
        assert_eq!(std::fs::read(home.join("identity/key")).unwrap(), b"secret");
        assert!(base.join("one/identity").is_dir());

        // Again, from the link: the tree moves and the same path follows it.
        std::fs::create_dir_all(base.join("two")).unwrap();
        move_to(&home, &base.join("two"), free).unwrap();
        assert!(!base.join("one").exists());
        assert_eq!(std::fs::read_link(&home).unwrap(), std::fs::canonicalize(base.join("two")).unwrap());
        assert_eq!(std::fs::read(home.join("identity/key")).unwrap(), b"secret");
        ensure(&home).unwrap();
        std::fs::remove_dir_all(&base).unwrap();
    }

    #[test]
    fn the_disk_is_found_through_a_mount_point_with_a_space_in_it() {
        let mounts = "\
28 1 259:2 / / rw,relatime shared:1 - ext4 /dev/nvme0n1p2 rw
97 28 259:5 / /run/media/tonibirat/New\\040Volume rw,nosuid shared:52 - ext4 /dev/nvme0n1p5 rw
99 28 8:17 / /run/media/tonibirat/EA1A rw,nosuid shared:60 - fuseblk /dev/sdb1 rw
";
        let on = |p: &str| device_of(mounts, Path::new(p));
        assert_eq!(on("/run/media/tonibirat/New Volume/dscp").as_deref(), Some("259:5"));
        assert_eq!(on("/run/media/tonibirat/EA1A/x").as_deref(), Some("8:17"));
        assert_eq!(on("/home/someone/.dscp").as_deref(), Some("259:2"));
        // A sibling whose name only starts the same is not on that mount.
        assert_eq!(on("/run/media/tonibirat/EA1AB").as_deref(), Some("259:2"));
    }
}
