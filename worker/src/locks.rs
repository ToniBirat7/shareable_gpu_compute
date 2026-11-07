//! Hash-locked requirement files for every runtime this binary builds (S14).
//!
//! The pins in `main.rs` and `coordinator.rs` name the top-level packages; the
//! files under `worker/locks/` name every package beneath them at one version
//! and every file by its SHA256, made from those pins by
//! `scripts/ops/lock_runtime.py`. A runtime installs them with
//! `pip --require-hashes --no-deps`, so two machines of one pool hold the same
//! packages, and a wheel that is not the one that was locked is refused.

use std::path::Path;

pub const PYPI: &str = "https://pypi.org/simple";

/// The torch-only subset and the whole runtime, for one torch index.
pub struct Runtime {
    pub torch: &'static str,
    pub full: &'static str,
}

/// The locks for `index`, one of the four `index_for` chooses. `None` for any
/// other (a `DSCP_TORCH_INDEX` override), which is installed unlocked.
pub fn runtime(index: &str) -> Option<Runtime> {
    let last = index.trim_end_matches('/').rsplit('/').next().unwrap_or("");
    let (torch, full) = match last {
        "cpu" => (include_str!("../locks/torch-cpu.txt"), include_str!("../locks/runtime-cpu.txt")),
        "cu126" => (include_str!("../locks/torch-cu126.txt"), include_str!("../locks/runtime-cu126.txt")),
        "cu129" => (include_str!("../locks/torch-cu129.txt"), include_str!("../locks/runtime-cu129.txt")),
        "cu130" => (include_str!("../locks/torch-cu130.txt"), include_str!("../locks/runtime-cu130.txt")),
        _ => return None,
    };
    Some(Runtime { torch, full })
}

impl Runtime {
    /// The whole runtime but torch and what torch brings, every file on PyPI.
    ///
    /// What a runtime that already has torch installs to gain one package
    /// (`add_cipher`, `add_datasets`): the package unlocked pulled whatever
    /// its dependencies' newest release was, and a `huggingface-hub` 2.x that
    /// `datasets` accepted left `transformers` unable to import (2026-11-07).
    /// Everything else is brought to the lock with it; torch's few gigabytes
    /// are not touched.
    pub fn without_torch(&self) -> String {
        let torch: Vec<&str> = blocks(self.torch).map(|(name, _)| name).collect();
        blocks(self.full).filter(|(name, _)| !torch.contains(name)).map(|(_, block)| block).collect()
    }
}

/// Each requirement of a lock as its name and its lines, hashes included.
fn blocks(lock: &str) -> impl Iterator<Item = (&str, String)> {
    let mut out: Vec<(&str, String)> = Vec::new();
    for line in lock.lines() {
        if line.starts_with('#') || line.is_empty() {
            continue;
        }
        if line.starts_with(' ') {
            if let Some((_, block)) = out.last_mut() {
                block.push_str(line);
                block.push('\n');
            }
            continue;
        }
        let name = line.split(['=', ';', ' ']).next().unwrap_or("");
        out.push((name, format!("{line}\n")));
    }
    out.into_iter()
}

pub const COORDINATOR: &str = include_str!("../locks/coordinator.txt");

/// Write `lock` into `tmp` as `name` and install it, hashes required. `index`
/// is where torch comes from; everything else is on PyPI, and a pinned hash
/// makes it the same file whichever index serves it.
pub fn install(py: &Path, lock: &str, name: &str, index: &str, tmp: &Path) -> Result<(), String> {
    let path = tmp.join(name);
    std::fs::write(&path, lock).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
    let file = path.to_string_lossy().into_owned();
    let mut args = vec!["--require-hashes", "--no-deps", "-r", file.as_str(), "--index-url", index];
    if index != PYPI {
        args.extend(["--extra-index-url", PYPI]);
    }
    let done = crate::pip_install(py, &args, tmp);
    let _ = std::fs::remove_file(&path);
    done
}

/// `name==version` lines of a lock, markers dropped.
#[cfg(test)]
fn pins(lock: &str) -> Vec<(String, String)> {
    lock.lines()
        .filter(|l| !l.is_empty() && !l.starts_with([' ', '#']))
        .filter_map(|l| {
            let spec = l.split(';').next()?.trim().trim_end_matches('\\').trim();
            let (name, version) = spec.split_once("==")?;
            Some((name.to_string(), version.to_string()))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const INDEXES: [&str; 4] = ["cpu", "cu126", "cu129", "cu130"];

    fn has(lock: &str, name: &str, version: &str) -> bool {
        pins(lock).iter().any(|(n, v)| n == name && v.split('+').next() == Some(version))
    }

    #[test]
    fn every_lock_holds_the_pins_it_was_made_from() {
        // A pin moved in main.rs without `scripts/ops/lock_runtime.py`
        // afterwards fails here, not on a student's machine.
        for ix in INDEXES {
            let r = runtime(&format!("https://download.pytorch.org/whl/{ix}")).expect(ix);
            for (name, version) in [
                ("torch", crate::TORCH_VERSION),
                ("transformers", crate::TRANSFORMERS_VERSION),
                ("safetensors", crate::SAFETENSORS_VERSION),
                ("cryptography", crate::CRYPTOGRAPHY_VERSION),
                ("datasets", crate::DATASETS_VERSION),
            ] {
                assert!(
                    has(r.full, name, version),
                    "runtime-{ix}.txt lacks {name}=={version}: run scripts/ops/lock_runtime.py"
                );
            }
            assert!(has(r.torch, "torch", crate::TORCH_VERSION), "torch-{ix}.txt");
            let gpu = [("bitsandbytes", crate::BITSANDBYTES_VERSION), ("accelerate", crate::ACCELERATE_VERSION)];
            for (name, version) in gpu {
                assert_eq!(has(r.full, name, version), ix != "cpu", "{name} in runtime-{ix}.txt");
            }
        }
    }

    #[test]
    fn torch_comes_from_its_own_index() {
        for ix in ["cu126", "cu129", "cu130"] {
            let r = runtime(ix).unwrap();
            let want = format!("{}+{ix}", crate::TORCH_VERSION);
            assert!(pins(r.full).iter().any(|(n, v)| n == "torch" && *v == want), "runtime-{ix}.txt");
        }
    }

    #[test]
    fn the_torch_phase_installs_nothing_the_whole_runtime_does_not() {
        // Resolved under the full lock, so the second phase finds the first's
        // packages at the versions it wants and installs nothing twice.
        for ix in INDEXES {
            let r = runtime(ix).unwrap();
            let full = pins(r.full);
            for pin in pins(r.torch) {
                assert!(full.contains(&pin), "{pin:?} of torch-{ix}.txt is not in runtime-{ix}.txt");
            }
        }
    }

    #[test]
    fn every_requirement_carries_a_hash() {
        for lock in INDEXES
            .iter()
            .flat_map(|ix| {
                let r = runtime(ix).unwrap();
                [r.torch, r.full]
            })
            .chain([COORDINATOR])
        {
            let mut lines = lock.lines().peekable();
            while let Some(l) = lines.next() {
                if l.is_empty() || l.starts_with([' ', '#']) {
                    continue;
                }
                let next = lines.peek().copied().unwrap_or("");
                assert!(next.trim_start().starts_with("--hash=sha256:"), "{l} has no hash");
            }
        }
    }

    #[test]
    fn the_coordinator_lock_holds_its_pins() {
        for pin in crate::coordinator::PINS {
            let (name, version) = pin.split_once("==").unwrap();
            assert!(has(COORDINATOR, name, version), "coordinator.txt lacks {pin}: run scripts/ops/lock_runtime.py");
        }
        assert!(!pins(COORDINATOR).iter().any(|(n, _)| n == "torch"), "a coordinator never downloads PyTorch");
    }

    #[test]
    fn a_repair_never_reinstalls_torch_and_brings_the_rest_to_the_lock() {
        for ix in INDEXES {
            let r = runtime(ix).unwrap();
            let repair = r.without_torch();
            let names: Vec<String> = pins(&repair).into_iter().map(|(n, _)| n).collect();
            for gone in ["torch", "triton", "sympy", "nvidia-cublas-cu12"] {
                assert!(!names.iter().any(|n| n == gone), "{gone} in the repair set of {ix}");
            }
            for (name, version) in [
                ("transformers", crate::TRANSFORMERS_VERSION),
                ("datasets", crate::DATASETS_VERSION),
                ("cryptography", crate::CRYPTOGRAPHY_VERSION),
            ] {
                assert!(has(&repair, name, version), "{name} missing from the repair set of {ix}");
            }
            // The package whose float broke node-c's runtime is held too.
            assert!(names.iter().any(|n| n == "huggingface-hub"), "huggingface-hub in {ix}");
            // Every line it keeps is the full lock's, hashes and all.
            assert!(repair.lines().all(|l| r.full.lines().any(|f| f == l)), "{ix}");
            assert!(repair.contains("--hash=sha256:"));
        }
    }

    #[test]
    fn an_override_index_has_no_lock() {
        assert!(runtime("https://example.org/whl/rocm6.4").is_none());
    }
}
