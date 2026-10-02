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
    /// (`SECURITY.md`), so the directory is the only fence it has.
    pub private: bool,
}

/// The tree, in the order a person reads it: what is theirs, what the pool
/// gave them, what a coordinator keeps, what can go.
pub const TREE: &[Folder] = &[
    Folder { name: "identity", what: "this machine's key", kind: Kind::Kept, private: true },
    Folder { name: "models", what: "base model weights", kind: Kind::Cache, private: false },
    Folder { name: "datasets", what: "the parts of a dataset leased to this machine", kind: Kind::Cache, private: false },
    Folder { name: "adapters", what: "what this machine trained, and what resumes it", kind: Kind::Kept, private: false },
    Folder { name: "data", what: "a pool's state, when this machine coordinates", kind: Kind::Kept, private: true },
    Folder { name: "coordinator", what: "a pool's keys, when this machine coordinates", kind: Kind::Kept, private: true },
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
fn size(path: &Path) -> u64 {
    let Ok(meta) = std::fs::symlink_metadata(path) else { return 0 };
    if !meta.is_dir() {
        return meta.len();
    }
    std::fs::read_dir(path)
        .map(|entries| entries.filter_map(|e| e.ok()).map(|e| size(&e.path())).sum())
        .unwrap_or(0)
}

#[derive(Debug, Serialize)]
pub struct Row {
    pub name: String,
    pub what: String,
    pub kind: Option<Kind>,
    pub bytes: u64,
}

#[derive(Debug, Serialize)]
pub struct Report {
    pub root: PathBuf,
    pub free_bytes: Option<u64>,
    /// On a disk that can be unplugged. `None` when this platform cannot tell.
    pub removable: Option<bool>,
    pub folders: Vec<Row>,
    pub total_bytes: u64,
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

fn human(bytes: u64) -> String {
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

/// `dscp storage [--json]`.
pub fn run(home: &Path, free_bytes: Option<u64>, args: &[String]) -> Result<(), String> {
    ensure(home)?;
    let report = report(home, free_bytes);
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
