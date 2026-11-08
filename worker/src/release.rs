//! Release signing, and the two atomic replacements that use it (#28).
//!
//! D4 says the worker binary is signed. It was not: `release.sh` produced
//! `SHA256SUMS` and the installer checked it, but that file is served from the
//! same GitHub release as the binary it describes. Whoever can replace one can
//! replace the other, so the checksum detects a truncated download and nothing
//! else.
//!
//! The fix is Syncthing's, and it costs nothing and needs no certificate
//! authority: the release-signing **public** key is compiled into this binary,
//! and an upgrade is verified against it before anything is applied. The key
//! travels with the code, not with the download, so a compromised release page
//! cannot supply a key that vouches for its own contents.
//!
//! This is deliberately not a paid code-signing certificate. Microsoft stated
//! in 2024 that an EV certificate no longer bypasses SmartScreen and paying for
//! one on those grounds "is no longer justified"; SmartScreen reputation needs
//! several weeks and hundreds of clean installs from a wide audience, which a
//! few-hundred-machine department rollout will never organically reach. If DSCP
//! goes public, SignPath Foundation is free for qualifying open source and is
//! named in Microsoft's own documentation - that is the upgrade path, and it
//! sits on top of this rather than replacing it.
//!
//! ## What is signed
//!
//! Only `SHA256SUMS`. It names every asset by digest, so one signature covers
//! all of them and adding an asset later needs no new signing step. The chain
//! is: key (compiled in) -> signature -> SHA256SUMS -> each asset's digest.
//!
//! ## The atomic half
//!
//! Both replacements in this file follow the same rule: **build the new thing
//! somewhere else, verify it there, and only then move it into place.** A
//! failure at any earlier point leaves the working installation untouched,
//! which is the difference between "the download failed, try again" and "the
//! download failed and now nothing runs".

use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use ed25519_dalek::{Signature, Verifier, VerifyingKey};
use sha2::{Digest, Sha256};

/// The release-signing public key, as the 32 raw bytes of an Ed25519 key.
///
/// Written by `./scripts/ops/release.sh keygen`, which writes the same key to
/// `scripts/release-key.pub` (for the installer) at the same moment. Keeping
/// them in step by hand was the obvious alternative and its failure mode is a
/// binary that rejects every signature the build machine can produce, found by
/// a student rather than by the build.
const PUBKEY_HEX: &str = include_str!("../release-key.hex");

/// The public repository that holds only the signed releases and the installer;
/// the source stays private until D36's conditions hold (the owner, 2026-11-07).
const REPO: &str = "ToniBirat7/dscp";
/// The release asset built for the platform this binary runs on, named as
/// `install.sh`, `install.ps1` and `release.sh` name it. `None` where no
/// release is built: a binary that fetched another platform's asset would pass
/// every check below and replace itself with one it cannot start (S2).
pub fn asset() -> Option<String> {
    asset_for(std::env::consts::OS, std::env::consts::ARCH)
}

/// D40: Linux, Windows and macOS, on x86_64 and aarch64.
fn asset_for(os: &str, arch: &str) -> Option<String> {
    if !matches!(arch, "x86_64" | "aarch64") {
        return None;
    }
    match os {
        "linux" => Some(format!("dscp-worker-{arch}-unknown-linux")),
        "windows" => Some(format!("dscp-worker-{arch}-pc-windows.exe")),
        "macos" => Some(format!("dscp-worker-{arch}-apple-darwin")),
        _ => None,
    }
}

fn this_platforms_asset() -> Result<String, String> {
    asset().ok_or_else(|| {
        format!(
            "no release is built for {}; this machine is upgraded by installing the new build",
            std::env::consts::OS
        )
    })
}

/// Whether `staged` starts on this machine and says it is a dscp-worker. A
/// signed asset for another platform, or one this system cannot load, passes
/// the signature and the digest and only then never starts again once it is
/// in place.
/// Returns the version it says it is.
fn starts_here(staged: &Path) -> Result<String, String> {
    let out = std::process::Command::new(staged)
        .arg("version")
        .stdin(std::process::Stdio::null())
        .output()
        .map_err(|e| format!("the new binary does not start on this machine: {e}"))?;
    let said = String::from_utf8_lossy(&out.stdout);
    match said.trim().strip_prefix("dscp-worker ") {
        Some(version) if out.status.success() => Ok(version.trim().to_string()),
        _ => Err(format!("the new binary does not start on this machine (`version` said {:?})", said.trim())),
    }
}

/// What a fetched release has to say it is (S23). The signed list names no
/// version, so any older signed release, from a mirror or a coordinator, used
/// to pass as the one asked for: a rollback with a good signature. The binary
/// the list vouches for does name its version, so that is what is checked.
#[derive(Debug, Clone, PartialEq)]
pub enum Wanted {
    /// A version named: `upgrade v0.12.10`, or the one the pool runs.
    Exactly(String),
    /// "The latest", which is never older than what is running.
    NotOlderThan(String),
}

/// `v0.12.10`, `0.12.10` and `0.12.10-rc1` as (0, 12, 10).
fn release_number(v: &str) -> (u64, u64, u64) {
    let mut parts = v.trim().trim_start_matches('v').split(['.', '-', '+']).map(|p| p.parse().unwrap_or(0));
    (parts.next().unwrap_or(0), parts.next().unwrap_or(0), parts.next().unwrap_or(0))
}

fn check_version(said: &str, wanted: &Wanted) -> Result<(), String> {
    match wanted {
        Wanted::Exactly(v) if release_number(said) != release_number(v) => Err(format!(
            "the release offered as {v} is {said}. Its signature is good, so it is a real release, \
             just not the one asked for; nothing has been installed."
        )),
        Wanted::NotOlderThan(v) if release_number(said) < release_number(v) => Err(format!(
            "the release offered as the latest is {said}, older than this binary's {v}. \
             An older release is installed only by naming it: dscp upgrade v{said}"
        )),
        _ => Ok(()),
    }
}

/// A download that stalls is the normal failure on a campus network, so this is
/// a read timeout on the whole transfer rather than a connect timeout.
const FETCH_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(600);

fn verifying_key() -> Result<VerifyingKey, String> {
    let raw = hex::decode(PUBKEY_HEX.trim()).map_err(|e| format!("release-key.hex is not hex: {e}"))?;
    let bytes: [u8; 32] =
        raw.try_into().map_err(|_| "release-key.hex is not 32 bytes; re-run `release.sh keygen`".to_string())?;
    VerifyingKey::from_bytes(&bytes).map_err(|e| format!("release-key.hex is not a valid Ed25519 key: {e}"))
}

/// Check an Ed25519 signature over the exact bytes of `SHA256SUMS`.
pub fn verify_sums(sums: &[u8], sig: &[u8]) -> Result<(), String> {
    let key = verifying_key()?;
    let sig: [u8; 64] = sig.try_into().map_err(|_| format!("signature is {} bytes, not 64", sig.len()))?;
    key.verify(sums, &Signature::from_bytes(&sig))
        .map_err(|_| "signature does not match this binary's release key".to_string())
}

/// The digest `SHA256SUMS` claims for one named file.
///
/// The format is `<hex>  <name>`, two spaces, as `sha256sum` writes it. Split
/// on whitespace rather than on a fixed column so a `*name` binary-mode marker
/// or a single space does not silently match nothing.
pub fn want_digest(sums: &str, name: &str) -> Option<String> {
    sums.lines().find_map(|line| {
        let mut it = line.split_whitespace();
        let hex = it.next()?;
        let got = it.next()?.trim_start_matches('*');
        (got == name).then(|| hex.to_lowercase())
    })
}

/// SHA-256 of a file, streamed. A release asset is tens of megabytes and a
/// model shard is gigabytes; neither belongs in memory to be hashed.
pub fn digest_file(path: &Path) -> Result<String, String> {
    let mut file = std::fs::File::open(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = file.read(&mut buf).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

/// Put `staged` where `target` is, as nearly atomically as the filesystem
/// allows, and never leave the caller with neither.
///
/// `rename(2)` will not replace a non-empty directory, so an existing target
/// directory is moved aside first and deleted after. That is two syscalls
/// rather than one, and the window between them is the one moment where
/// `target` does not exist. It is microseconds wide and it is recoverable: the
/// displaced copy is still on disk under a `.old-` name, and `sweep_stale` puts
/// it back when a crash in that window left nothing at the target's name.
///
/// Both paths must be on the same filesystem, which is why every caller stages
/// inside the target's own parent directory rather than in `/tmp`.
pub fn replace_atomically(staged: &Path, target: &Path) -> Result<(), String> {
    let parent = target.parent().ok_or_else(|| format!("{} has no parent directory", target.display()))?;
    std::fs::create_dir_all(parent).map_err(|e| format!("cannot create {}: {e}", parent.display()))?;

    let displaced = parent.join(format!(
        ".old-{}-{}",
        target.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default(),
        std::process::id()
    ));
    // A file is replaced by one `rename(2)`, which leaves no moment with
    // neither. Only a directory, which `rename` will not replace, and Windows,
    // which will not rename over a running binary, are moved aside first.
    if cfg!(unix) && staged.is_file() && !target.is_dir() {
        return std::fs::rename(staged, target)
            .map_err(|e| format!("cannot move {} into place at {}: {e}", staged.display(), target.display()));
    }
    let had_target = target.exists();
    if had_target {
        std::fs::rename(target, &displaced).map_err(|e| format!("cannot move {} aside: {e}", target.display()))?;
    }
    if let Err(e) = std::fs::rename(staged, target) {
        // Put back what was there. Failing an upgrade is acceptable; failing an
        // upgrade and taking the working installation with it is not.
        if had_target {
            let _ = std::fs::rename(&displaced, target);
        }
        return Err(format!("cannot move {} into place at {}: {e}", staged.display(), target.display()));
    }
    if had_target {
        if displaced.is_dir() {
            let _ = std::fs::remove_dir_all(&displaced);
        } else {
            let _ = std::fs::remove_file(&displaced);
        }
    }
    Ok(())
}

/// Delete the `.staging-` and `.old-` leftovers of a run that was killed
/// part-way. Called before staging anything, so a machine that lost power in
/// the middle of an upgrade does not accumulate half-built runtimes on a disk
/// D15 is trying to keep under a cap. Says how many it cleared.
///
/// A name ends in the process that made it, and one whose process is still
/// here is a build in progress, not a leftover: `doctor --fix` can be run
/// while a first `provision` is an hour into its download.
pub fn sweep_stale(dir: &Path) -> usize {
    let Ok(entries) = std::fs::read_dir(dir) else { return 0 };
    let mut cleared = 0;
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        if !name.starts_with(".staging-") && !name.starts_with(".old-") {
            continue;
        }
        // Ours end in the process that made them. A name that does not is
        // another program's in a shared folder (the binary's own, `~/.local/bin`),
        // and is left alone (release review, 2026-11-08).
        let Some((stem, maker)) = name.rsplit_once('-').and_then(|(s, p)| Some((s, p.parse::<u32>().ok()?))) else {
            continue;
        };
        if maker != std::process::id() && alive(maker) {
            continue;
        }
        let path = entry.path();
        // A crash between moving the target aside and moving its replacement
        // in leaves nothing at the target's name: what was moved aside goes
        // back rather than being deleted with the copy that could restore it.
        if let Some(target) = stem.strip_prefix(".old-").filter(|t| !t.is_empty()) {
            let at = dir.join(target);
            if !at.exists() && std::fs::rename(&path, &at).is_ok() {
                println!("  put back {target}, moved aside by an interrupted run");
                cleared += 1;
                continue;
            }
        }
        let freed = path.is_dir();
        let _ = if freed { std::fs::remove_dir_all(&path) } else { std::fs::remove_file(&path) };
        println!("  cleared a leftover from an interrupted run: {name}");
        cleared += 1;
    }
    cleared
}

/// Whether process `pid` is still running. When it cannot be told, it is: a
/// leftover kept costs disk, a build in progress deleted costs the build.
///
/// Off Linux this answered "running" for every pid, so a runtime build cut
/// short on Windows or macOS left its staging folder, gigabytes, for good.
#[cfg(unix)]
pub(crate) fn alive(pid: u32) -> bool {
    // A pid past i32 is no process; as a negative number it would name a group.
    let Ok(pid) = libc::pid_t::try_from(pid) else { return false };
    if pid <= 0 {
        return false;
    }
    // Signal 0 is the check alone. EPERM: it runs, as somebody else.
    // SAFETY: kill with signal 0 sends nothing and touches no memory.
    unsafe { libc::kill(pid, 0) == 0 || std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM) }
}

#[cfg(windows)]
pub(crate) fn alive(pid: u32) -> bool {
    use windows_sys::Win32::Foundation::{CloseHandle, GetLastError, ERROR_ACCESS_DENIED, STILL_ACTIVE};
    use windows_sys::Win32::System::Threading::{GetExitCodeProcess, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION};
    // SAFETY: the handle is checked before use and closed once; `code` is a
    // local the call writes one u32 to.
    unsafe {
        let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
        if handle.is_null() {
            // Denied: it runs, as somebody else. Anything else: no such process.
            return GetLastError() == ERROR_ACCESS_DENIED;
        }
        let mut code = 0u32;
        let asked = GetExitCodeProcess(handle, &mut code) != 0;
        CloseHandle(handle);
        !asked || code == STILL_ACTIVE as u32
    }
}

#[cfg(not(any(unix, windows)))]
pub(crate) fn alive(_pid: u32) -> bool {
    true
}

pub(crate) fn http() -> Result<reqwest::blocking::Client, String> {
    for_downloads(reqwest::blocking::Client::builder())
}

/// `b`, made for a download: the timeout and the name `upgrade` uses.
pub(crate) fn for_downloads(b: reqwest::blocking::ClientBuilder) -> Result<reqwest::blocking::Client, String> {
    b.timeout(FETCH_TIMEOUT)
        // GitHub's API refuses a request with no User-Agent, with a 403 that
        // reads like an auth failure.
        .user_agent(concat!("dscp-worker/", env!("CARGO_PKG_VERSION")))
        .build()
        .map_err(|e| format!("cannot build an HTTP client: {e}"))
}

/// The file a `file://` URL names, for a release kept on a share or a disk
/// (`DSCP_RELEASE_BASE=file:///mnt/share/dscp`). Spaces and the like arrive
/// percent-encoded, as a URL carries them.
fn local_path(url: &str) -> Option<PathBuf> {
    let rest = url.strip_prefix("file://")?;
    let raw = rest.as_bytes();
    let mut out = Vec::with_capacity(raw.len());
    let mut i = 0;
    while i < raw.len() {
        let hex = |b: u8| (b as char).to_digit(16);
        match (raw[i], raw.get(i + 1).copied().and_then(hex), raw.get(i + 2).copied().and_then(hex)) {
            (b'%', Some(hi), Some(lo)) => {
                out.push((hi * 16 + lo) as u8);
                i += 3;
            }
            (b, _, _) => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8(out).ok().map(PathBuf::from)
}

/// What a small answer may be. `SHA256SUMS` of every asset and its signature
/// are a few kilobytes, GitHub's latest-release record and a coordinator's
/// JSON replies less than this.
pub(crate) const SMALL_MAX: u64 = 1 << 20;
/// What one release asset may be. The largest, the runtime's Python, is 67 MB.
pub(crate) const DOWNLOAD_MAX: u64 = 4 << 30;

/// At most `limit` bytes of `r`, or a refusal if it had more.
///
/// Nothing bounded a download (W13): a forged version answer, from a hostile
/// coordinator or from the path to a pool that is not sealed, sent `align`
/// to stream gigabytes into `SHA256SUMS` in memory, and the agent was killed.
pub(crate) fn read_capped(r: impl Read, limit: u64, what: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    r.take(limit + 1).read_to_end(&mut out).map_err(|e| format!("reading {what} failed: {e}"))?;
    if out.len() as u64 > limit {
        return Err(format!("{what} is longer than {limit} bytes; refused"));
    }
    Ok(out)
}

/// What a coordinator's JSON answer may be. The largest, a replica's file
/// list or a roster, is tens of kilobytes; this is two orders above.
pub(crate) const REPLY_MAX: u64 = 16 << 20;

/// `.json()` read to at most `REPLY_MAX`. Bare, it read whatever a
/// coordinator sent into memory until the timeout, about a gigabyte a
/// second on a campus LAN (S34).
pub(crate) trait CappedJson {
    fn capped_json<T: serde::de::DeserializeOwned>(self) -> Result<T, String>;
}

impl CappedJson for reqwest::blocking::Response {
    fn capped_json<T: serde::de::DeserializeOwned>(self) -> Result<T, String> {
        let body = read_capped(self, REPLY_MAX, "the reply")?;
        serde_json::from_slice(&body).map_err(|e| e.to_string())
    }
}

fn get_bytes(client: &reqwest::blocking::Client, url: &str) -> Result<Vec<u8>, String> {
    if let Some(path) = local_path(url) {
        return std::fs::read(&path).map_err(|e| format!("cannot read {}: {e}", path.display()));
    }
    let resp = client.get(url).send().map_err(|e| format!("GET {url} failed: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("GET {url} returned {}", resp.status()));
    }
    read_capped(resp, SMALL_MAX, url)
}

/// Stream a URL to a file, printing progress. Returns the bytes written.
pub(crate) fn download_to(client: &reqwest::blocking::Client, url: &str, dest: &Path) -> Result<u64, String> {
    let (mut resp, total): (Box<dyn Read>, u64) = if let Some(path) = local_path(url) {
        let src = std::fs::File::open(&path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        let len = src.metadata().map(|m| m.len()).unwrap_or(0);
        (Box::new(src), len)
    } else {
        let resp = client.get(url).send().map_err(|e| format!("GET {url} failed: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("GET {url} returned {}", resp.status()));
        }
        let total = resp.content_length().unwrap_or(0);
        if total > DOWNLOAD_MAX {
            return Err(format!("GET {url} would send {total} bytes, more than any release asset; refused"));
        }
        (Box::new(resp), total)
    };
    // What it said it would send, or the most any asset is (W13).
    let limit = if total > 0 { total } else { DOWNLOAD_MAX };
    let mut file = std::fs::File::create(dest).map_err(|e| format!("cannot create {}: {e}", dest.display()))?;
    let mut buf = vec![0u8; 1 << 16];
    let mut done: u64 = 0;
    let mut last_shown = 0u64;
    loop {
        let n = resp.read(&mut buf).map_err(|e| format!("download of {url} broke off after {done} bytes: {e}"))?;
        if n == 0 {
            break;
        }
        done += n as u64;
        if done > limit {
            return Err(format!("GET {url} sent more than {limit} bytes; refused"));
        }
        file.write_all(&buf[..n]).map_err(|e| format!("cannot write {}: {e}", dest.display()))?;
        // Every 4 MB rather than every chunk: a progress line per 64 KB is
        // thousands of lines in a log file nobody can then read.
        if done - last_shown >= 4 << 20 {
            last_shown = done;
            if total > 0 {
                println!(
                    "    {:.0}% ({:.1} of {:.1} MB)",
                    100.0 * done as f64 / total as f64,
                    done as f64 / 1e6,
                    total as f64 / 1e6
                );
            } else {
                println!("    {:.1} MB", done as f64 / 1e6);
            }
        }
    }
    file.sync_all().map_err(|e| format!("cannot flush {}: {e}", dest.display()))?;
    if total > 0 && done != total {
        return Err(format!("expected {total} bytes and got {done}; the download was cut short"));
    }
    Ok(done)
}

fn latest_version(client: &reqwest::blocking::Client) -> Result<String, String> {
    let url = format!("https://api.github.com/repos/{REPO}/releases/latest");
    let body = get_bytes(client, &url).map_err(|e| {
        if e.contains("404") {
            // What this actually is, nine times out of ten. GitHub returns 404
            // rather than 403 for a repository an unauthenticated caller cannot
            // see, so "not found" and "private" are the same response and only
            // the operator can tell them apart.
            format!(
                "{e}\nA private repository looks exactly like this to an \
                 unauthenticated request, and this binary deliberately carries \
                 no token. Point DSCP_RELEASE_BASE at a directory holding the \
                 release assets - a departmental web server, or a file:// path \
                 on a share - or upgrade by re-running install.sh."
            )
        } else {
            e
        }
    })?;
    let v: serde_json::Value =
        serde_json::from_slice(&body).map_err(|e| format!("GitHub's release listing was not JSON: {e}"))?;
    v.get("tag_name")
        .and_then(|t| t.as_str())
        .map(|s| s.to_string())
        .ok_or_else(|| "GitHub's release listing has no tag_name".to_string())
}

/// Replace this binary with the newest signed release.
///
/// Nothing is applied until the signature verifies and the digest matches, and
/// a failure at either step deletes what was downloaded rather than leaving it
/// next to the real binary for somebody to find and run.
pub fn upgrade(requested: Option<&str>) -> Result<(), String> {
    let running = std::env::current_exe().map_err(|e| format!("cannot find this binary's own path: {e}"))?;
    let exe = target_for(&running, &crate::home())?;
    let client = http()?;
    // A departmental mirror, for the case this project keeps running into: a
    // closed campus network, or a private repository whose releases an
    // unauthenticated request cannot see at all. The assets are expected to sit
    // directly under it, exactly as `release.sh` writes them into `dist/`.
    //
    // This is not a hole in the trust model. The mirror supplies bytes; the
    // signature still has to verify against the key compiled in here, so an
    // untrustworthy mirror can withhold an upgrade but cannot supply one.
    let wanted = match requested {
        Some(v) => Wanted::Exactly(v.to_string()),
        None => Wanted::NotOlderThan(env!("CARGO_PKG_VERSION").to_string()),
    };
    let (base, version) = match std::env::var("DSCP_RELEASE_BASE") {
        Ok(base) => (base.trim_end_matches('/').to_string(), "from DSCP_RELEASE_BASE".to_string()),
        Err(_) => {
            let version = match requested {
                Some(v) => v.to_string(),
                None => {
                    println!("==> finding the latest release");
                    latest_version(&client)?
                }
            };
            (format!("https://github.com/{REPO}/releases/download/{version}"), version)
        }
    };
    println!("==> {version}");
    let installed = replace_from(&client, &base, &exe, &wanted)?;
    println!("    installed {installed} ({version}) at {}", exe.display());
    if exe != running {
        println!(
            "    {} is in a folder only an administrator can change, so the release is this user's own \
             copy; the agent and the desktop app start it in its place",
            running.display()
        );
    }
    println!("\nRestart any running `dscp agent` to pick it up.");
    Ok(())
}

/// Replace this binary with the release the pool runs, from its coordinator
/// (4.7, D36), over the connection the agent uses: pinned to the pool's key
/// where it is sealed. Returns the path to start again from.
///
/// The coordinator is trusted for which version, as it is for everything a
/// machine does in its pool, and for nothing about the bytes: they are checked
/// against the key compiled in here, as `upgrade`'s are.
/// `version` is what the pool said it runs, and what the release served must be.
pub fn align(pool: &str, version: &str) -> Result<PathBuf, String> {
    let running = std::env::current_exe().map_err(|e| format!("cannot find this binary's own path: {e}"))?;
    let home = crate::home();
    if let Some(copy) = own_copy_at(&home, version).filter(|c| *c != running) {
        println!("  the pool's release is already at {}", copy.display());
        return Ok(copy);
    }
    let exe = target_for(&running, &home)?;
    let client = for_downloads(crate::client::to_pool()?)?;
    replace_from(&client, &format!("{pool}/api/v1/release"), &exe, &Wanted::Exactly(version.to_string()))?;
    Ok(exe)
}

/// This user's own copy of the worker, for a binary a package put where only
/// an administrator writes: `/usr/bin` from a `.deb`, Program Files from an
/// installer (S8). Only as trusted as `DSCP_HOME`, which is this user's: it
/// is checked against the release key when it is fetched, as any release is.
pub fn own_copy(home: &Path) -> PathBuf {
    home.join("bin").join(if cfg!(windows) { "dscp-worker.exe" } else { "dscp-worker" })
}

/// The user's own copy, when it says it is `version`.
fn own_copy_at(home: &Path, version: &str) -> Option<PathBuf> {
    let copy = own_copy(home);
    let said = copy.is_file().then(|| starts_here(&copy).ok()).flatten()?;
    check_version(&said, &Wanted::Exactly(version.to_string())).is_ok().then_some(copy)
}

/// Where a release goes in place of `running`: there, when this user can
/// change its folder, else this user's own copy.
fn target_for(running: &Path, home: &Path) -> Result<PathBuf, String> {
    match running.parent() {
        Some(dir) if writable(dir) => Ok(running.to_path_buf()),
        _ => {
            let copy = own_copy(home);
            let dir = copy.parent().unwrap_or(home);
            std::fs::create_dir_all(dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
            Ok(copy)
        }
    }
}

/// Whether a file can be made in `dir`, found by making one: permission bits
/// say nothing of a read-only mount, an ACL or Program Files.
fn writable(dir: &Path) -> bool {
    let probe = dir.join(format!(".probe-{}", std::process::id()));
    let made = std::fs::File::create(&probe).is_ok();
    let _ = std::fs::remove_file(&probe);
    made
}

/// `SHA256SUMS` and its signature from `base`, checked.
fn signed_sums(client: &reqwest::blocking::Client, base: &str) -> Result<(String, Vec<u8>), String> {
    let sums = String::from_utf8(get_bytes(client, &format!("{base}/SHA256SUMS"))?)
        .map_err(|_| "SHA256SUMS is not text".to_string())?;
    let sig = get_bytes(client, &format!("{base}/SHA256SUMS.sig")).map_err(|e| {
        format!(
            "{e}\nThis release is not signed. Releases published before signing \
             existed cannot be verified, and this refuses to install one rather \
             than telling you it checked something it did not."
        )
    })?;
    verify_sums(sums.as_bytes(), &sig)?;
    Ok((sums, sig))
}

/// Put `base`'s signed asset where `exe` is, and keep the list that vouched
/// for it, so a coordinator on this machine can hand the same release on.
/// Returns the version installed, which is `wanted` or nothing is.
fn replace_from(client: &reqwest::blocking::Client, base: &str, exe: &Path, wanted: &Wanted) -> Result<String, String> {
    let dir = exe.parent().ok_or_else(|| format!("{} has no parent directory", exe.display()))?.to_path_buf();
    sweep_stale(&dir);

    let (sums, sig) = signed_sums(client, base)?;
    println!("    signature ok");

    let name = this_platforms_asset()?;
    let want = want_digest(&sums, &name).ok_or_else(|| format!("SHA256SUMS has no entry for {name}"))?;

    // Staged beside the binary, not in /tmp: the move into place has to be a
    // rename on one filesystem, and /tmp is very often a different one.
    let staged = dir.join(format!(".staging-{}", std::process::id()));
    let result = (|| -> Result<String, String> {
        download_to(client, &format!("{base}/{name}"), &staged)?;
        let got = digest_file(&staged)?;
        if got != want {
            return Err(format!(
                "digest mismatch: SHA256SUMS says {want}, the download hashes to \
                 {got}. The signature over SHA256SUMS was good, so this is a \
                 corrupted or altered asset rather than a wrong key."
            ));
        }
        println!("    checksum ok");
        // Before the running binary is replaced by it.
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&staged, std::fs::Permissions::from_mode(0o755))
                .map_err(|e| format!("cannot make the new binary executable: {e}"))?;
        }
        let said = starts_here(&staged)?;
        check_version(&said, wanted)?;
        Ok(said)
    })();

    let said = match result {
        Ok(said) => said,
        Err(e) => {
            // The issue is specific about this: delete temp files on mismatch.
            // An unverified binary sitting next to a verified one is a trap.
            let _ = std::fs::remove_file(&staged);
            return Err(e);
        }
    };

    // Renaming over a running executable is fine on Linux: the kernel keeps the
    // old inode alive for this process, and the next launch gets the new one.
    replace_atomically(&staged, exe)?;
    refresh_other_name(exe)?;
    keep(&kept(&crate::home()), &sums, &sig);
    Ok(said)
}

/// The other name this binary is installed under, when that is a copy and
/// not a link. Windows has no link a user can make, so the installer puts
/// `dscp.exe` and `dscp-worker.exe` side by side, and replacing only the one
/// running left the other at the old release (S29).
fn other_name(exe: &Path) -> Option<PathBuf> {
    let suffix = std::env::consts::EXE_SUFFIX;
    let other = match exe.file_name()?.to_str()?.strip_suffix(suffix)? {
        "dscp" => "dscp-worker",
        "dscp-worker" => "dscp",
        _ => return None,
    };
    let at = exe.with_file_name(format!("{other}{suffix}"));
    std::fs::symlink_metadata(&at).ok()?.file_type().is_file().then_some(at)
}

/// The same bytes at the other name, put in place as the first were.
fn refresh_other_name(exe: &Path) -> Result<(), String> {
    let Some(other) = other_name(exe) else {
        return Ok(());
    };
    let name = other.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    let staged = other.with_file_name(format!(".staging-{name}-{}", std::process::id()));
    let failed = |e: String| {
        let _ = std::fs::remove_file(&staged);
        format!("{} is upgraded, and its copy {} is not: {e}", exe.display(), other.display())
    };
    std::fs::copy(exe, &staged).map_err(|e| failed(e.to_string()))?;
    replace_atomically(&staged, &other).map_err(failed)
}

/// Where a machine keeps the signed list of the release it runs.
fn kept(home: &Path) -> PathBuf {
    home.join("release")
}

/// Best effort: a machine that cannot keep the list only cannot pass the
/// release on, which `mirror` says when it is asked to.
fn keep(dir: &Path, sums: &str, sig: &[u8]) {
    let _ = std::fs::create_dir_all(dir);
    let _ = std::fs::write(dir.join("SHA256SUMS"), sums);
    let _ = std::fs::write(dir.join("SHA256SUMS.sig"), sig);
}

/// The folder a coordinator serves its own release from, so a machine on
/// another version aligns to the pool's without the internet (4.7): the
/// signed list this binary was installed or upgraded with, else the one
/// published for this version, and this binary itself as the asset. `None`
/// when no signed list names this binary, a build of one's own included,
/// which is then said and nothing is served.
pub fn mirror(home: &Path) -> Option<PathBuf> {
    let dir = kept(home);
    let exe = std::env::current_exe().ok()?;
    let name = asset()?;
    let mine = digest_file(&exe).ok()?;
    let names_me = |(sums, sig): &(String, Vec<u8>)| {
        verify_sums(sums.as_bytes(), sig).is_ok() && want_digest(sums, &name).as_deref() == Some(mine.as_str())
    };
    let held = std::fs::read_to_string(dir.join("SHA256SUMS"))
        .ok()
        .zip(std::fs::read(dir.join("SHA256SUMS.sig")).ok())
        .filter(names_me);
    if held.is_none() {
        // A build of one's own is in no published list, so it does not ask.
        if cfg!(debug_assertions) {
            return None;
        }
        let base = format!("https://github.com/{REPO}/releases/download/v{}", env!("CARGO_PKG_VERSION"));
        let client = reqwest::blocking::Client::builder()
            .timeout(std::time::Duration::from_secs(15))
            .user_agent(concat!("dscp-worker/", env!("CARGO_PKG_VERSION")))
            .build()
            .ok()?;
        let (sums, sig) = signed_sums(&client, &base).ok().filter(names_me)?;
        keep(&dir, &sums, &sig);
    }
    let asset = dir.join(&name);
    if digest_file(&asset).ok().as_deref() != Some(mine.as_str()) {
        let staged = dir.join(format!(".staging-{}", std::process::id()));
        std::fs::copy(&exe, &staged).ok()?;
        if replace_atomically(&staged, &asset).is_err() {
            let _ = std::fs::remove_file(&staged);
            return None;
        }
    }
    Some(dir)
}

/// Where this binary's own release is published, for the coordinator to fetch
/// another platform's build of it on that machine's behalf (D40).
pub fn upstream() -> String {
    format!("https://github.com/{REPO}/releases/download/v{}", env!("CARGO_PKG_VERSION"))
}

/// The public key this binary trusts, for `doctor` to print.
pub fn key_fingerprint() -> String {
    match verifying_key() {
        Ok(k) => hex::encode(&k.to_bytes()[..8]),
        Err(_) => "invalid".to_string(),
    }
}

/// Rewrite the `#!` line of every script in a venv's `bin/` from the path it
/// was built at to the path it now lives at.
///
/// A venv survives being moved for everything this worker actually does -
/// `sys.prefix` is derived from the location of the running interpreter, and
/// wheel shared objects use `$ORIGIN`-relative RUNPATHs because a wheel cannot
/// know its install path at build time. What does not survive is the absolute
/// interpreter path baked into each console script's shebang, so `bin/pip`
/// would be left pointing at a staging directory that no longer exists.
///
/// Nothing here calls `bin/pip` - it is always `python3 -m pip`, which is why
/// this was not load-bearing. It is done anyway because the first thing anyone
/// debugging a runtime reaches for is `bin/pip`, and finding it broken sends
/// them a long way in the wrong direction.
pub fn rewrite_shebangs(bin: &Path, from: &Path, to: &Path) {
    // The path as given and as the filesystem resolves it: a script names the
    // one its interpreter saw. On Windows the resolved one is `\\?\C:\...`
    // with long names, and the given one `C:\...\RUNNER~1\...`.
    let mut names = vec![from.to_string_lossy().to_string()];
    if let Ok(real) = from.canonicalize() {
        let real = real.to_string_lossy().to_string();
        names.push(real.strip_prefix(r"\\?\").map(str::to_string).unwrap_or(real));
    }
    names.dedup();
    let to = to.to_string_lossy().to_string();
    let Ok(entries) = std::fs::read_dir(bin) else { return };
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(&path) else {
            continue; // A real binary, not a script. Nothing to rewrite.
        };
        let Some(from) = names.iter().find(|n| text.contains(n.as_str())) else { continue };
        let _ = std::fs::write(&path, text.replace(from.as_str(), &to));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_process_is_running_until_it_has_ended() {
        assert!(alive(std::process::id()));
        let mut child = if cfg!(windows) {
            std::process::Command::new("cmd").args(["/C", "exit"]).spawn().unwrap()
        } else {
            std::process::Command::new("true").spawn().unwrap()
        };
        let pid = child.id();
        child.wait().unwrap();
        // Waited for, so gone: its staging folder is anybody's to sweep.
        assert!(!alive(pid));
        assert!(!alive(4_194_305) && !alive(u32::MAX) && !alive(0));
    }

    const SUMS: &str = "0123456789abcdef  dscp-worker-x86_64-unknown-linux\n";

    /// Signed at `release.sh keygen` time by the private half, committed beside
    /// the public half.
    const SELFTEST: &[u8] = b"dscp release key self-test\n";
    const SELFTEST_SIG: &[u8] = include_bytes!("../release-key.selftest.sig");

    /// One HTTP answer, `head` then `body`, to the first connection.
    fn answer_once(head: String, body: Vec<u8>) -> String {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/SHA256SUMS", listener.local_addr().unwrap());
        std::thread::spawn(move || {
            let (mut sock, _) = listener.accept().unwrap();
            let mut buf = [0u8; 4096];
            let _ = sock.read(&mut buf);
            let _ = sock.write_all(head.as_bytes());
            let _ = sock.write_all(&body);
        });
        url
    }

    #[test]
    fn a_small_answer_that_is_not_small_is_refused_not_held() {
        // `SHA256SUMS` was read whole into memory for up to ten minutes: a forged
        // version answer sent `align` to stream gigabytes into it (W13).
        let n = SMALL_MAX as usize + 10;
        let url = answer_once(format!("HTTP/1.1 200 OK\r\ncontent-length: {n}\r\n\r\n"), vec![b'x'; n]);
        let err = get_bytes(&http().unwrap(), &url).unwrap_err();
        assert!(err.contains("longer than"), "{err}");
        assert_eq!(read_capped(&b"small"[..], 16, "x").unwrap(), b"small");
    }

    #[test]
    fn an_upgrade_reaches_the_copy_under_the_other_name() {
        let dir = std::env::temp_dir().join(format!("dscp-s29-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let exe = |n: &str| dir.join(format!("{n}{}", std::env::consts::EXE_SUFFIX));
        std::fs::write(exe("dscp-worker"), b"new").unwrap();
        std::fs::write(exe("dscp"), b"old").unwrap();
        refresh_other_name(&exe("dscp-worker")).unwrap();
        assert_eq!(std::fs::read(exe("dscp")).unwrap(), b"new");
        // Run as `dscp`, the other way round.
        std::fs::write(exe("dscp"), b"newer").unwrap();
        refresh_other_name(&exe("dscp")).unwrap();
        assert_eq!(std::fs::read(exe("dscp-worker")).unwrap(), b"newer");
        let left: Vec<_> = std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.file_name()).collect();
        assert_eq!(left.len(), 2, "{left:?}");
        // Any other name, or none beside it, is left alone.
        std::fs::write(dir.join("tool"), b"x").unwrap();
        assert!(other_name(&dir.join("tool")).is_none());
        std::fs::remove_file(exe("dscp")).unwrap();
        refresh_other_name(&exe("dscp-worker")).unwrap();
        assert!(!exe("dscp").exists());
        #[cfg(unix)]
        {
            // A link already follows: it is left a link.
            std::os::unix::fs::symlink("dscp-worker", exe("dscp")).unwrap();
            refresh_other_name(&exe("dscp-worker")).unwrap();
            assert!(std::fs::symlink_metadata(exe("dscp")).unwrap().file_type().is_symlink());
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_download_larger_than_any_asset_is_refused_before_a_byte_is_written() {
        let head = format!("HTTP/1.1 200 OK\r\ncontent-length: {}\r\n\r\n", DOWNLOAD_MAX + 1);
        let url = answer_once(head, Vec::new());
        let dest = std::env::temp_dir().join(format!("dscp-w13-{}", std::process::id()));
        let err = download_to(&http().unwrap(), &url, &dest).unwrap_err();
        assert!(err.contains("more than any release asset"), "{err}");
        assert!(!dest.exists());
    }

    #[test]
    fn a_release_on_a_disk_is_read_from_its_file_url_spaces_and_all() {
        assert_eq!(local_path("https://x/y"), None);
        assert_eq!(
            local_path("file:///run/media/New%20Volume/dist/SHA256SUMS"),
            Some(PathBuf::from("/run/media/New Volume/dist/SHA256SUMS"))
        );
        // A stray percent is a percent, not a panic.
        assert_eq!(local_path("file:///a%zz%"), Some(PathBuf::from("/a%zz%")));
        let dir = std::env::temp_dir().join(format!("dscp-local-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("asset"), b"bytes").unwrap();
        let client = reqwest::blocking::Client::new();
        let url = format!("file://{}/asset", dir.display());
        assert_eq!(get_bytes(&client, &url).unwrap(), b"bytes");
        let copy = dir.join("copy");
        assert_eq!(download_to(&client, &url, &copy).unwrap(), 5);
        assert_eq!(std::fs::read(&copy).unwrap(), b"bytes");
        assert!(get_bytes(&client, &format!("file://{}/nope", dir.display())).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_compiled_in_key_is_a_valid_ed25519_key() {
        verifying_key().expect("release-key.hex should parse");
    }

    #[test]
    fn the_key_in_this_binary_verifies_what_the_build_machine_signs() {
        // The one failure nothing else catches: somebody rotates the signing
        // key and does not commit the public half, or commits a public half
        // that belongs to a different key. Every test above still passes -
        // rejecting a bad signature is easy with the wrong key too - and the
        // first symptom is every student's `upgrade` refusing every release the
        // build machine can produce.
        verify_sums(SELFTEST, SELFTEST_SIG).expect(
            "release-key.hex and the key that signed release-key.selftest.sig \
             are not a pair; re-run `./scripts/ops/release.sh keygen`",
        );
    }

    #[test]
    fn one_altered_byte_breaks_the_signature() {
        let mut tampered = SELFTEST.to_vec();
        tampered[0] ^= 1;
        assert!(verify_sums(&tampered, SELFTEST_SIG).is_err());
    }

    #[test]
    fn a_signature_from_another_key_is_refused() {
        // Not a crafted attack, just the everyday case: somebody else's release
        // page, or a build machine whose key was never committed.
        let sig = [0u8; 64];
        assert!(verify_sums(SUMS.as_bytes(), &sig).is_err());
    }

    #[test]
    fn a_signature_of_the_wrong_length_is_refused_before_verifying() {
        assert!(verify_sums(SUMS.as_bytes(), &[0u8; 8]).is_err());
        assert!(verify_sums(SUMS.as_bytes(), &[]).is_err());
    }

    #[test]
    fn a_binary_asks_only_for_the_release_built_for_its_own_platform() {
        if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
            assert_eq!(asset().as_deref(), Some("dscp-worker-x86_64-unknown-linux"));
        }
        // The names `install.sh`, `install.ps1` and `release.sh` use: one each.
        let all: Vec<_> = ["linux", "windows", "macos"]
            .iter()
            .flat_map(|os| ["x86_64", "aarch64"].map(|arch| asset_for(os, arch).unwrap()))
            .collect();
        assert_eq!(
            all,
            [
                "dscp-worker-x86_64-unknown-linux",
                "dscp-worker-aarch64-unknown-linux",
                "dscp-worker-x86_64-pc-windows.exe",
                "dscp-worker-aarch64-pc-windows.exe",
                "dscp-worker-x86_64-apple-darwin",
                "dscp-worker-aarch64-apple-darwin",
            ]
        );
        assert_eq!(asset_for("freebsd", "x86_64"), None);
        assert_eq!(asset_for("linux", "riscv64"), None);
    }

    #[cfg(unix)]
    #[test]
    fn a_verified_binary_that_cannot_start_here_is_not_put_in_place() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("dscp-starts-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let exec = |name: &str, body: &[u8]| {
            let p = dir.join(name);
            std::fs::write(&p, body).unwrap();
            std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755)).unwrap();
            p
        };
        // A Windows executable's first bytes: the kernel refuses to run it.
        assert!(starts_here(&exec("pe", b"MZ\x90\x00\x03\x00\x00\x00")).is_err());
        assert!(starts_here(&exec("other", b"#!/bin/sh\necho something else\n")).is_err());
        assert!(starts_here(&exec("fails", b"#!/bin/sh\necho dscp-worker 9.9.9\nexit 1\n")).is_err());
        assert_eq!(starts_here(&exec("ok", b"#!/bin/sh\necho dscp-worker 9.9.9\n")).as_deref(), Ok("9.9.9"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_older_signed_release_does_not_pass_as_the_one_asked_for() {
        let exactly = |v: &str| Wanted::Exactly(v.into());
        // The tag a person types and the version a binary prints.
        assert!(check_version("0.12.10", &exactly("v0.12.10")).is_ok());
        assert!(check_version("0.12.10", &exactly("0.12.10")).is_ok());
        // An older signed release served as a newer one (S23).
        let e = check_version("0.12.7", &exactly("v0.12.10")).unwrap_err();
        assert!(e.contains("0.12.7") && e.contains("not the one asked for"), "{e}");
        // The pool runs an older one, named, and that is what aligning is for.
        assert!(check_version("0.12.7", &exactly("0.12.7")).is_ok());
        // "The latest" is never older than what runs; asked by name it may be.
        let latest = Wanted::NotOlderThan("0.12.10".into());
        assert!(check_version("0.12.11", &latest).is_ok());
        assert!(check_version("0.12.10", &latest).is_ok());
        let e = check_version("0.12.9", &latest).unwrap_err();
        assert!(e.contains("dscp upgrade v0.12.9"), "{e}");
        // Numerically, not as text: 0.12.10 is newer than 0.12.9.
        assert!(check_version("0.12.10", &Wanted::NotOlderThan("0.12.9".into())).is_ok());
    }

    #[test]
    fn a_digest_is_found_by_name_not_by_column() {
        let sums = "aa11  install.sh\nbb22  dscp-worker-x86_64-unknown-linux\n";
        assert_eq!(want_digest(sums, "dscp-worker-x86_64-unknown-linux").as_deref(), Some("bb22"));
        assert_eq!(want_digest(sums, "install.sh").as_deref(), Some("aa11"));
        assert_eq!(want_digest(sums, "not-there"), None);
    }

    #[test]
    fn a_name_that_is_a_suffix_of_another_does_not_match_it() {
        // `dscp-worker` is a suffix of the asset name. Matching on `ends_with`
        // or on `contains` would hand back the wrong digest here.
        let sums = "bb22  dscp-worker-x86_64-unknown-linux\n";
        assert_eq!(want_digest(sums, "dscp-worker"), None);
    }

    #[test]
    fn replacing_atomically_leaves_the_old_one_in_place_on_failure() {
        let root = std::env::temp_dir().join(format!("dscp-rep-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let target = root.join("thing");
        std::fs::write(&target, b"original").unwrap();

        // Staging path does not exist, so the second rename fails.
        let err = replace_atomically(&root.join(".staging-nope"), &target);
        assert!(err.is_err());
        assert_eq!(std::fs::read(&target).unwrap(), b"original");

        // And the happy path really does swap.
        let staged = root.join(".staging-1");
        std::fs::write(&staged, b"new").unwrap();
        replace_atomically(&staged, &target).unwrap();
        assert_eq!(std::fs::read(&target).unwrap(), b"new");
        assert!(!staged.exists());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn replacing_a_non_empty_directory_works() {
        // The case plain `fs::rename` cannot do: rename(2) refuses to replace a
        // directory that has anything in it.
        let root = std::env::temp_dir().join(format!("dscp-repd-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let target = root.join("runtime");
        std::fs::create_dir_all(target.join("bin")).unwrap();
        std::fs::write(target.join("bin/python3"), b"old").unwrap();

        let staged = root.join(".staging-2");
        std::fs::create_dir_all(staged.join("bin")).unwrap();
        std::fs::write(staged.join("bin/python3"), b"new").unwrap();

        replace_atomically(&staged, &target).unwrap();
        assert_eq!(std::fs::read(target.join("bin/python3")).unwrap(), b"new");
        assert!(!staged.exists());
        // Nothing left over to count against D15's cap.
        let leftovers: Vec<_> = std::fs::read_dir(&root)
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().to_string())
            .filter(|n| n.starts_with(".old-") || n.starts_with(".staging-"))
            .collect();
        assert!(leftovers.is_empty(), "left behind {leftovers:?}");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn a_sweep_clears_only_the_leftovers() {
        let root = std::env::temp_dir().join(format!("dscp-sweep-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join(".staging-4194999/bin")).unwrap();
        std::fs::create_dir_all(root.join(".old-runtime-4194998/bin")).unwrap();
        // Its maker is still running: a build in progress, which is not a leftover.
        let live = format!(".staging-{}", std::os::unix::process::parent_id());
        std::fs::create_dir_all(root.join(&live)).unwrap();
        std::fs::create_dir_all(root.join("py312/bin")).unwrap();

        assert_eq!(sweep_stale(&root), 2);

        assert!(root.join("py312/bin").exists(), "a real runtime must survive");
        assert!(root.join(&live).exists(), "a build in progress was deleted");
        assert!(!root.join(".staging-4194999").exists());
        assert!(!root.join(".old-runtime-4194998").exists());
        // Nothing stands where it was moved aside from: it is put back.
        assert!(root.join("runtime/bin").exists());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn a_sweep_puts_back_what_a_crash_left_aside_and_leaves_what_is_not_ours() {
        // A crash between moving the binary aside and moving the new one in
        // left neither at its name, and the sweep deleted the copy that could
        // have restored it; it also deleted any `.staging-` or `.old-` file of
        // another program's in the folder (release review, 2026-11-08).
        let root = std::env::temp_dir().join(format!("dscp-sweep-back-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join(".old-dscp-worker-4194997"), b"the working binary").unwrap();
        std::fs::write(root.join(".old-notes-4194996"), b"replaced").unwrap();
        std::fs::write(root.join("notes"), b"current").unwrap();
        std::fs::write(root.join(".staging-area"), b"another program's").unwrap();

        sweep_stale(&root);

        assert_eq!(std::fs::read(root.join("dscp-worker")).unwrap(), b"the working binary");
        assert_eq!(std::fs::read(root.join("notes")).unwrap(), b"current");
        assert!(!root.join(".old-notes-4194996").exists());
        assert!(root.join(".staging-area").exists(), "not ours: its name ends in no process");

        let _ = std::fs::remove_dir_all(&root);
    }
}
