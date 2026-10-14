//! Pack the trainer, `daemon/` and the dashboard's static export into the binary
//! (see `src/embedded.rs`).
//!
//! A worker installed from a release had neither: `install.sh` and the desktop
//! `.deb` put a binary on the machine and nothing else, so its first job failed
//! with "no trainer" while `doctor` said READY. Only `deploy.sh` ever copied
//! them, which is how every machine this project tested on got them.
//!
//! The format is the simplest one both ends can agree on without a dependency:
//! for each file, a little-endian u32 path length, the path, a u64 length, the
//! bytes. Sorted by path, so the same tree always packs to the same bytes and
//! the same digest.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};

fn main() {
    // The directory above this crate, or two above when `worker/fuzz` builds
    // these same sources as its library.
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let root = manifest
        .ancestors()
        .skip(1)
        .find(|dir| dir.join("daemon").is_dir())
        .expect("a checkout with daemon/ above this crate")
        .to_path_buf();
    let mut files = vec![
        PathBuf::from("worker/trainer.py"),
        // What a coordinator's timers run (`coordinator backup`, `snapshot`).
        // Standard library only, so any interpreter on the machine runs them.
        PathBuf::from("scripts/ops/backup_db.py"),
        PathBuf::from("scripts/ops/pilot_snapshot.py"),
    ];
    walk(&root, Path::new("daemon"), &mut files, true);
    // The dashboard's static export, when it has been built
    // (`DSCP_EXPORT=1 npx next build` in `dashboard/`): `dscp coordinator`
    // serves it from the orchestrator's own port (D36). Carried as `web/`. A
    // build without it is still a whole worker and an API-only coordinator, so
    // its absence is not an error here; `release.sh` is what insists on it.
    let web = Path::new("dashboard/out");
    println!("cargo:rerun-if-changed={}", root.join(web).display());
    if root.join(web).join("index.html").is_file() {
        walk(&root, web, &mut files, false);
    }
    files.sort();

    let mut out = Vec::new();
    for rel in &files {
        let bytes = fs::read(root.join(rel)).unwrap_or_else(|e| panic!("{}: {e}", rel.display()));
        let name = rel.to_str().expect("a UTF-8 path").replace('\\', "/");
        let name = match name.strip_prefix("dashboard/out/") {
            Some(page) => format!("web/{page}"),
            None => name,
        };
        out.extend((name.len() as u32).to_le_bytes());
        out.extend(name.as_bytes());
        out.extend((bytes.len() as u64).to_le_bytes());
        out.extend(&bytes);
        println!("cargo:rerun-if-changed={}", root.join(rel).display());
    }
    let dest = PathBuf::from(env::var("OUT_DIR").unwrap()).join("runtime-src.bin");
    fs::write(dest, out).expect("writing the packed sources");
}

/// Every file under `rel` (only `.py`, and the `.json` or `.txt` a module reads
/// beside itself, when `python_only`), skipping bytecode
/// caches. Each directory is also a rerun trigger, so a new file is picked up
/// and not only an edited one.
fn walk(root: &Path, rel: &Path, files: &mut Vec<PathBuf>, python_only: bool) {
    println!("cargo:rerun-if-changed={}", root.join(rel).display());
    let mut entries: Vec<_> = fs::read_dir(root.join(rel))
        .unwrap_or_else(|e| panic!("{}: {e}", rel.display()))
        .filter_map(Result::ok)
        .collect();
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        let name = entry.file_name();
        let child = rel.join(&name);
        let kind = entry.file_type().expect("file type");
        if kind.is_dir() {
            if name != "__pycache__" {
                walk(root, &child, files, python_only);
            }
        } else if !python_only || child.extension().is_some_and(|x| x == "py" || x == "json" || x == "txt") {
            files.push(child);
        }
    }
}
