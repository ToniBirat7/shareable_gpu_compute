//! The trainer and `daemon/`, carried inside the binary.
//!
//! A release put a binary on the machine and nothing else, so a worker
//! installed from one had no trainer to run: its first job failed with "no
//! trainer" while `doctor` said READY. Carrying the sources here makes the
//! binary the whole worker, and makes the binary and the trainer one version by
//! construction - they cannot drift apart, which is the mismatch CLAUDE.md
//! already calls load-bearing, and the release signature covers both.
//!
//! Unpacked once per version into `$DSCP_HOME/src/<digest>/`, staged under a
//! dot-prefixed name and renamed, so a half-written tree is never used.

use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

static ARCHIVE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/runtime-src.bin"));

/// Each file's path, relative to the tree's root, and its bytes.
fn entries(mut a: &[u8]) -> Result<Vec<(&str, &[u8])>, String> {
    fn take<'a>(a: &mut &'a [u8], n: usize) -> Result<&'a [u8], String> {
        if a.len() < n {
            return Err("the embedded sources are truncated".into());
        }
        let (head, rest) = a.split_at(n);
        *a = rest;
        Ok(head)
    }
    let mut out = Vec::new();
    while !a.is_empty() {
        let n = u32::from_le_bytes(take(&mut a, 4)?.try_into().unwrap()) as usize;
        let name = std::str::from_utf8(take(&mut a, n)?).map_err(|e| e.to_string())?;
        let len = u64::from_le_bytes(take(&mut a, 8)?.try_into().unwrap()) as usize;
        out.push((name, take(&mut a, len)?));
    }
    Ok(out)
}

/// Names this build's sources: the same tree always gives the same digest.
pub fn digest() -> String {
    hex::encode(&Sha256::digest(ARCHIVE)[..8])
}

/// How many files are carried, for `doctor`.
pub fn file_count() -> usize {
    entries(ARCHIVE).map(|e| e.len()).unwrap_or(0)
}

fn unpack(archive: &[u8], dir: &Path) -> Result<(), String> {
    for (name, bytes) in entries(archive)? {
        if name.split('/').any(|part| part == ".." || part.is_empty()) {
            return Err(format!("refusing an embedded path outside the tree: {name}"));
        }
        let path = dir.join(name);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
        }
        std::fs::write(&path, bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    Ok(())
}

/// The unpacked tree for this build under `home`, unpacking it if needed.
///
/// Older versions beside it are removed unless a process still runs from one.
/// "An upgrade restarts the agent" was not enough: two binaries share a home
/// (the desktop app's beside the command line's, or a newer one asked for
/// `doctor`), and on 2026-11-07 a Mac's coordinator lost `daemon/words.txt`,
/// and its invitations with it, to a `doctor` from another build.
pub fn ensure(home: &Path) -> Result<PathBuf, String> {
    ensure_from(ARCHIVE, &digest(), home)
}

fn ensure_from(archive: &[u8], digest: &str, home: &Path) -> Result<PathBuf, String> {
    let root = home.join("src");
    let dir = root.join(digest);
    if !dir.is_dir() {
        let staging = root.join(format!(".staging-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&staging);
        unpack(archive, &staging)?;
        if let Err(e) = std::fs::rename(&staging, &dir) {
            // Another process may have won the same rename; its tree is this one.
            let _ = std::fs::remove_dir_all(&staging);
            if !dir.is_dir() {
                return Err(format!("{}: {e}", dir.display()));
            }
        }
    }
    // This process runs from it until it ends.
    let held = dir.join(HELD);
    let _ = std::fs::create_dir_all(&held);
    let _ = std::fs::write(held.join(std::process::id().to_string()), b"");
    if let Ok(read) = std::fs::read_dir(&root) {
        for entry in read.filter_map(Result::ok) {
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if name != digest && !name.starts_with('.') && !in_use(&entry.path()) {
                let _ = std::fs::remove_dir_all(entry.path());
            }
        }
    }
    Ok(dir)
}

/// Where a tree's users write their pids.
const HELD: &str = ".held";

/// Whether a process that unpacked or used `tree` still runs. The marks of
/// those that ended are cleared on the way.
fn in_use(tree: &Path) -> bool {
    let Ok(read) = std::fs::read_dir(tree.join(HELD)) else { return false };
    let mut used = false;
    for entry in read.filter_map(Result::ok) {
        match entry.file_name().to_string_lossy().parse::<u32>() {
            Ok(pid) if crate::release::alive(pid) => used = true,
            _ => {
                let _ = std::fs::remove_file(entry.path());
            }
        }
    }
    used
}

#[cfg(test)]
mod tests {
    use super::*;

    fn repo() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("..")
    }

    #[test]
    fn the_binary_carries_the_trainer_and_what_it_imports() {
        let files: std::collections::HashMap<_, _> = entries(ARCHIVE).unwrap().into_iter().collect();
        for name in [
            "worker/trainer.py",
            "daemon/__init__.py",
            "daemon/scheduler/rates.py",
            "daemon/net/codec.py",
            "daemon/data/corpus.py",
        ] {
            let carried = files.get(name).unwrap_or_else(|| panic!("{name} is not embedded"));
            assert_eq!(*carried, std::fs::read(repo().join(name)).unwrap(), "{name} is stale");
        }
        assert!(!files.keys().any(|n| n.contains("__pycache__")));
        assert_eq!(file_count(), files.len());
    }

    #[test]
    fn it_unpacks_once_and_clears_older_versions() {
        let home = std::env::temp_dir().join(format!("dscp-emb-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&home);
        std::fs::create_dir_all(home.join("src/0123456789abcdef/worker")).unwrap();

        let dir = ensure(&home).unwrap();
        assert_eq!(dir, home.join("src").join(digest()));
        assert!(dir.join("worker/trainer.py").is_file());
        assert!(dir.join("daemon/scheduler/rates.py").is_file());
        assert!(!home.join("src/0123456789abcdef").exists(), "an older version was left behind");

        // Twice is the same tree, not a second copy.
        std::fs::write(dir.join("marker"), b"kept").unwrap();
        assert_eq!(ensure(&home).unwrap(), dir);
        assert!(dir.join("marker").exists(), "an unpacked tree was unpacked again");
        std::fs::remove_dir_all(&home).unwrap();
    }

    #[test]
    fn a_version_another_process_still_runs_from_is_kept() {
        let home = std::env::temp_dir().join(format!("dscp-emb-held-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&home);
        // One held by a running process (this one), one by a process gone.
        let (running, ended) = (home.join("src/1111111111111111"), home.join("src/2222222222222222"));
        for (tree, pid) in [(&running, std::process::id()), (&ended, u32::MAX)] {
            std::fs::create_dir_all(tree.join(HELD)).unwrap();
            std::fs::write(tree.join(HELD).join(pid.to_string()), b"").unwrap();
        }
        let dir = ensure(&home).unwrap();
        assert!(running.join(HELD).is_dir(), "a tree a live process runs from was taken away");
        assert!(!ended.exists(), "a tree nobody runs from was kept");
        assert!(dir.join(HELD).join(std::process::id().to_string()).is_file(), "this process did not mark its own");
        std::fs::remove_dir_all(&home).unwrap();
    }

    #[test]
    fn a_path_that_climbs_out_is_refused() {
        let mut bad = Vec::new();
        let name = b"../escape.py";
        bad.extend((name.len() as u32).to_le_bytes());
        bad.extend(name);
        bad.extend(1u64.to_le_bytes());
        bad.push(b'x');
        let home = std::env::temp_dir().join(format!("dscp-emb-bad-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&home);
        assert!(ensure_from(&bad, "bad", &home).is_err());
        assert!(!home.join("src/escape.py").exists());
        let _ = std::fs::remove_dir_all(&home);
    }
}
