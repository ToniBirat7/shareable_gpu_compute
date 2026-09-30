//! Pack the trainer and `daemon/` into the binary (see `src/embedded.rs`).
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
    let root = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap()).join("..");
    let mut files = vec![PathBuf::from("worker/trainer.py")];
    walk(&root, Path::new("daemon"), &mut files);
    files.sort();

    let mut out = Vec::new();
    for rel in &files {
        let bytes = fs::read(root.join(rel)).unwrap_or_else(|e| panic!("{}: {e}", rel.display()));
        let name = rel.to_str().expect("a UTF-8 path").replace('\\', "/");
        out.extend((name.len() as u32).to_le_bytes());
        out.extend(name.as_bytes());
        out.extend((bytes.len() as u64).to_le_bytes());
        out.extend(&bytes);
        println!("cargo:rerun-if-changed={}", root.join(rel).display());
    }
    let dest = PathBuf::from(env::var("OUT_DIR").unwrap()).join("runtime-src.bin");
    fs::write(dest, out).expect("writing the packed sources");
}

/// Every `.py` under `rel`, skipping bytecode caches. Each directory is also a
/// rerun trigger, so a new file is picked up and not only an edited one.
fn walk(root: &Path, rel: &Path, files: &mut Vec<PathBuf>) {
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
                walk(root, &child, files);
            }
        } else if child.extension().is_some_and(|x| x == "py") {
            files.push(child);
        }
    }
}
