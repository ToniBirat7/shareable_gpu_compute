//! A peer outer sync: the supervisor's half (`docs/design/PEER_SYNC.md`).
//!
//! On a switch the orchestrator's one port carries `2 x G x shard` bytes an
//! outer step, and every group waits on it. Here the replicas of one stage
//! exchange their weights among themselves instead: each sends every other
//! member the tensors that member owns (a reduce-scatter), averages the ones it
//! owns, and sends the average back to everyone (an all-gather). Each port then
//! carries `2 x shard x (G-1)/G`, split across both directions.
//!
//! The bytes move here, in Rust (D4). The arithmetic is the orchestrator's own,
//! run through the runtime's Python on the embedded `daemon/`, so an owner
//! writes exactly what the hub would have. Every error is returned to the
//! caller, which tells the orchestrator and uploads to the hub as always.

use crate::{netif, probe};
use ring::aead;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::net::{IpAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::thread;
use std::time::{Duration, Instant};

const MAGIC: &[u8; 4] = b"DSPS";
/// Inside the orchestrator's `PEER_TIMEOUT_S` (300 s), so a member gives up
/// and falls back before the orchestrator does it for everyone.
const EXCHANGE_FOR: Duration = Duration::from_secs(240);
const IO_TIMEOUT: Duration = Duration::from_secs(60);
/// How long a peer may take to answer at all. On a switch it is milliseconds;
/// this covers a listener still being bound, not a machine that left.
const DIAL_FOR: Duration = Duration::from_secs(60);
const COPY: usize = 8 << 20;
const MAX_HEADER: u32 = 1 << 16;
/// What sealing adds to each piece of a file.
const TAG: usize = 16;

/// What the exchange needs from the orchestrator while it runs.
pub trait Hub: Sync {
    /// Send this member's share: its part of the step's record.
    fn record(&self, share: &Path) -> Result<(), String>;
    /// Whether the step went to the hub meanwhile, because another member
    /// failed. Asked every few seconds while waiting, so one member's failure
    /// reaches the others in seconds rather than at their own deadline.
    fn abandoned(&self) -> bool;
}

/// This member's view of the exchange, as the orchestrator planned it.
#[derive(Debug, Clone, Deserialize)]
pub struct Plan {
    pub me: usize,
    pub port: u16,
    pub token: String,
    pub members: Vec<Member>,
    pub owners: Vec<Vec<String>>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Member {
    pub node: String,
    #[serde(default)]
    pub candidates: Vec<netif::Candidate>,
}

// ───────────────────────── safetensors, by header alone ─────────────────────────

struct Entry {
    name: String,
    dtype: String,
    shape: serde_json::Value,
    begin: u64,
    end: u64,
}

/// A safetensors file's entries, with offsets from the start of the file.
fn header(path: &Path) -> Result<Vec<Entry>, String> {
    let mut f = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut len = [0u8; 8];
    f.read_exact(&mut len).map_err(|e| format!("{}: {e}", path.display()))?;
    let n = u64::from_le_bytes(len);
    if n > 100 << 20 {
        return Err(format!("{}: a {n} byte header is not a safetensors file", path.display()));
    }
    let mut raw = vec![0u8; n as usize];
    f.read_exact(&mut raw).map_err(|e| format!("{}: {e}", path.display()))?;
    let v: serde_json::Map<String, serde_json::Value> =
        serde_json::from_slice(&raw).map_err(|e| format!("{}: {e}", path.display()))?;
    let base = 8 + n;
    let mut out = Vec::new();
    for (name, e) in v {
        if name == "__metadata__" {
            continue;
        }
        let off = e["data_offsets"].as_array().ok_or(format!("{name} has no offsets"))?;
        let (a, b) = (off[0].as_u64().unwrap_or(0), off[1].as_u64().unwrap_or(0));
        out.push(Entry {
            name,
            dtype: e["dtype"].as_str().unwrap_or_default().to_string(),
            shape: e["shape"].clone(),
            begin: base + a,
            end: base + b,
        });
    }
    Ok(out)
}

/// Each tensor's name and bytes, which is what the orchestrator splits owners
/// by. An int8 scale (`name~scale`) is counted into its tensor rather than
/// listed, because it has to go wherever its tensor goes.
pub fn manifest(path: &Path) -> Result<BTreeMap<String, u64>, String> {
    let mut out = BTreeMap::new();
    for e in header(path)? {
        let base = e.name.strip_suffix("~scale").unwrap_or(&e.name).to_string();
        *out.entry(base).or_insert(0) += e.end - e.begin;
    }
    Ok(out)
}

/// The tensors named in `names`, and their scales, from `src` into `out`.
pub fn part(src: &Path, names: &[String], out: &Path) -> Result<(), String> {
    let want: std::collections::HashSet<String> = names
        .iter()
        .flat_map(|n| [n.clone(), format!("{n}~scale")])
        .collect();
    let mut entries: Vec<Entry> = header(src)?.into_iter().filter(|e| want.contains(&e.name)).collect();
    entries.sort_by(|a, b| a.name.cmp(&b.name));
    let mut head = serde_json::Map::new();
    let mut offset = 0u64;
    for e in &entries {
        let n = e.end - e.begin;
        head.insert(e.name.clone(), serde_json::json!({
            "dtype": e.dtype, "shape": e.shape, "data_offsets": [offset, offset + n],
        }));
        offset += n;
    }
    head.insert("__metadata__".into(), serde_json::json!({"format": "pt"}));
    let mut raw = serde_json::to_vec(&head).map_err(|e| e.to_string())?;
    while !raw.len().is_multiple_of(8) {
        raw.push(b' ');
    }
    let mut src_f = File::open(src).map_err(|e| format!("{}: {e}", src.display()))?;
    let mut dst = BufWriter::new(File::create(out).map_err(|e| format!("{}: {e}", out.display()))?);
    let io = |e: std::io::Error| format!("{}: {e}", out.display());
    dst.write_all(&(raw.len() as u64).to_le_bytes()).map_err(io)?;
    dst.write_all(&raw).map_err(io)?;
    let mut buf = vec![0u8; COPY];
    for e in &entries {
        src_f.seek(SeekFrom::Start(e.begin)).map_err(io)?;
        let mut left = (e.end - e.begin) as usize;
        while left > 0 {
            let k = left.min(buf.len());
            src_f.read_exact(&mut buf[..k]).map_err(io)?;
            dst.write_all(&buf[..k]).map_err(io)?;
            left -= k;
        }
    }
    dst.flush().map_err(io)
}

// ───────────────────────── the wire ─────────────────────────

/// What travels ahead of each file: who sent it, for which step, and its hash.
#[derive(Debug, serde::Serialize, Deserialize)]
struct Hello {
    /// A MAC, keyed by the plan's token, over everything else here. The
    /// token itself was sent until 2026-10-05, and whoever could watch one
    /// file cross then held what it takes to send any other. This is good
    /// for this file, to this step, from this machine, and nothing else.
    proof: String,
    job: String,
    step: u32,
    from: String,
    kind: String,
    len: u64,
    sha256: String,
    /// Sixteen random bytes, new for every file, that the key the file is
    /// sealed with is made from. Under the proof with the rest.
    salt: String,
}

impl Hello {
    fn signed(token: &str, job: &str, step: u32, from: &str, kind: &str, len: u64, sha256: String) -> Result<Self, String> {
        let mut salt = [0u8; 16];
        getrandom::getrandom(&mut salt).map_err(|e| format!("no entropy: {e}"))?;
        let mut h = Self {
            proof: String::new(), job: job.into(), step, from: from.into(), kind: kind.into(), len, sha256,
            salt: hex::encode(salt),
        };
        h.proof = h.proof_with(token);
        Ok(h)
    }

    fn said(&self) -> String {
        format!(
            "{}:{}:{}:{}:{}:{}:{}", self.job, self.step, self.from, self.kind, self.len, self.sha256, self.salt,
        )
    }

    fn proof_with(&self, token: &str) -> String {
        hex::encode(crate::probe::hmac(token.as_bytes(), format!("dscp-sync:{}", self.said()).as_bytes()))
    }

    /// What this file is sealed with: the token's, and this file's alone.
    ///
    /// The weights a group trained are what crosses here, and until
    /// 2026-10-05 they crossed readable by anyone on the switch. Sealed in
    /// pieces of `COPY`, each numbered, so a piece changed, dropped or moved
    /// does not open; the length is in the greeting, so neither does a file
    /// cut short. Not what the stages' links have: there is one message and
    /// no answer to make a key from, so learning the token later opens a
    /// recording of this (`SECURITY.md`).
    fn seal(&self, token: &str) -> Sealer {
        let key = crate::probe::hmac(token.as_bytes(), format!("dscp-sync-seal:{}", self.said()).as_bytes());
        let key = aead::UnboundKey::new(&aead::CHACHA20_POLY1305, &key).expect("a MAC is a key's length");
        Sealer { key: aead::LessSafeKey::new(key), count: 0 }
    }
}

struct Sealer {
    key: aead::LessSafeKey,
    count: u64,
}

impl Sealer {
    fn nonce(&mut self) -> aead::Nonce {
        let mut n = [0u8; 12];
        n[4..].copy_from_slice(&self.count.to_be_bytes());
        self.count += 1;
        aead::Nonce::assume_unique_for_key(n)
    }

    /// `piece` in, `piece` and its tag out.
    fn seal(&mut self, piece: &mut Vec<u8>) -> Result<(), String> {
        let nonce = self.nonce();
        self.key.seal_in_place_append_tag(nonce, aead::Aad::empty(), piece)
            .map_err(|_| "could not seal a piece".to_string())
    }

    /// A piece and its tag in; how many of its bytes are the piece.
    fn open(&mut self, piece: &mut [u8]) -> Result<usize, String> {
        let nonce = self.nonce();
        self.key.open_in_place(nonce, aead::Aad::empty(), piece)
            .map(|plain| plain.len())
            .map_err(|_| "a piece does not open: it was changed in transit, or is not the sender's".to_string())
    }
}

fn sha256_of(path: &Path) -> Result<String, String> {
    let mut f = BufReader::new(File::open(path).map_err(|e| format!("{}: {e}", path.display()))?);
    let mut h = Sha256::new();
    let mut buf = vec![0u8; COPY];
    loop {
        let n = f.read(&mut buf).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(hex::encode(h.finalize()))
}

/// Dial `to` by its candidates, cable first, until `deadline`: a peer may not
/// have bound its listener yet when the first part is ready.
fn dial(to: &Member, deadline: Instant, hub: &impl Hub) -> Result<TcpStream, String> {
    let deadline = deadline.min(Instant::now() + DIAL_FOR);
    let locals = netif::locals();
    let zones = netif::zones_from(&locals);
    let egress = |ip: IpAddr| netif::egress_kind(ip, &locals);
    loop {
        for c in &to.candidates {
            for (addr, _) in probe::expand(c, &zones, &egress) {
                if let Ok(s) = TcpStream::connect_timeout(&addr, Duration::from_secs(2)) {
                    return Ok(s);
                }
            }
        }
        if Instant::now() >= deadline {
            return Err(format!("could not reach {}", to.node));
        }
        if hub.abandoned() {
            return Err("the step went to the hub".into());
        }
        thread::sleep(Duration::from_millis(500));
    }
}

fn send(to: &Member, token: &str, hello: &Hello, file: &Path, deadline: Instant, hub: &impl Hub) -> Result<(), String> {
    let mut s = dial(to, deadline, hub)?;
    let io = |e: std::io::Error| format!("sending to {}: {e}", to.node);
    s.set_write_timeout(Some(IO_TIMEOUT)).map_err(io)?;
    s.set_read_timeout(Some(IO_TIMEOUT)).map_err(io)?;
    let head = serde_json::to_vec(hello).map_err(|e| e.to_string())?;
    let mut w = BufWriter::with_capacity(COPY, &s);
    w.write_all(MAGIC).map_err(io)?;
    w.write_all(&(head.len() as u32).to_be_bytes()).map_err(io)?;
    w.write_all(&head).map_err(io)?;
    let mut f = File::open(file).map_err(|e| format!("{}: {e}", file.display()))?;
    let mut sealer = hello.seal(token);
    let mut left = hello.len as usize;
    let mut piece = Vec::with_capacity(COPY + TAG);
    while left > 0 {
        piece.resize(left.min(COPY), 0);
        f.read_exact(&mut piece).map_err(io)?;
        left -= piece.len();
        sealer.seal(&mut piece)?;
        w.write_all(&piece).map_err(io)?;
    }
    w.flush().map_err(io)?;
    drop(w);
    let mut ack = [0u8; 1];
    s.read_exact(&mut ack).map_err(io)?;
    if ack[0] != b'k' {
        return Err(format!("{} refused the {}", to.node, hello.kind));
    }
    Ok(())
}

/// Read one file off an accepted connection, check it, and keep it.
fn receive(mut s: TcpStream, plan: &Plan, job: &str, step: u32, dir: &Path) -> Result<(String, String, PathBuf), String> {
    let io = |e: std::io::Error| e.to_string();
    s.set_nonblocking(false).map_err(io)?;
    s.set_read_timeout(Some(IO_TIMEOUT)).map_err(io)?;
    s.set_write_timeout(Some(IO_TIMEOUT)).map_err(io)?;
    let mut magic = [0u8; 4];
    s.read_exact(&mut magic).map_err(io)?;
    let mut len = [0u8; 4];
    s.read_exact(&mut len).map_err(io)?;
    let n = u32::from_be_bytes(len);
    if &magic != MAGIC || n > MAX_HEADER {
        return Err("not a peer sync connection".into());
    }
    let mut raw = vec![0u8; n as usize];
    s.read_exact(&mut raw).map_err(io)?;
    let h: Hello = serde_json::from_slice(&raw).map_err(|e| e.to_string())?;
    let known = plan.members.iter().enumerate().any(|(i, m)| i != plan.me && m.node == h.from);
    if h.proof != h.proof_with(&plan.token) || h.job != job || h.step != step || !known
        || !(h.kind == "part" || h.kind == "share")
    {
        let _ = s.write_all(b"x");
        return Err(format!("refused a {} from {:?}", h.kind, h.from));
    }
    let path = dir.join(format!("{}-{}.safetensors", h.kind, h.from));
    let staging = path.with_extension("partial");
    let mut f = BufWriter::with_capacity(COPY, File::create(&staging).map_err(io)?);
    let mut hash = Sha256::new();
    let mut sealer = h.seal(&plan.token);
    let mut left = h.len as usize;
    let mut buf = vec![0u8; COPY + TAG];
    while left > 0 {
        let k = left.min(COPY);
        s.read_exact(&mut buf[..k + TAG]).map_err(io)?;
        if let Err(e) = sealer.open(&mut buf[..k + TAG]) {
            drop(f);
            let _ = std::fs::remove_file(&staging);
            let _ = s.write_all(b"x");
            return Err(format!("the {} from {}: {e}", h.kind, h.from));
        }
        hash.update(&buf[..k]);
        f.write_all(&buf[..k]).map_err(io)?;
        left -= k;
    }
    f.flush().map_err(io)?;
    drop(f);
    if hex::encode(hash.finalize()) != h.sha256 {
        let _ = std::fs::remove_file(&staging);
        let _ = s.write_all(b"x");
        return Err(format!("the {} from {} did not match its hash", h.kind, h.from));
    }
    std::fs::rename(&staging, &path).map_err(io)?;
    s.write_all(b"k").map_err(io)?;
    Ok((h.kind, h.from, path))
}

/// The listener, for as long as the exchange runs. Stops when dropped.
struct Inbox {
    rx: mpsc::Receiver<Result<(String, String, PathBuf), String>>,
    stop: Arc<AtomicBool>,
    got: HashMap<(String, String), PathBuf>,
}

impl Inbox {
    fn open(plan: &Plan, job: &str, step: u32, dir: &Path) -> Result<Inbox, String> {
        let listener = probe::bind(plan.port).map_err(|e| format!("cannot listen on {}: {e}", plan.port))?;
        listener.set_nonblocking(true).map_err(|e| e.to_string())?;
        let (tx, rx) = mpsc::channel();
        let stop = Arc::new(AtomicBool::new(false));
        let (plan, job, dir, halt) = (plan.clone(), job.to_string(), dir.to_path_buf(), Arc::clone(&stop));
        thread::spawn(move || {
            while !halt.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((s, _)) => {
                        let (tx, plan, job, dir) = (tx.clone(), plan.clone(), job.clone(), dir.clone());
                        thread::spawn(move || {
                            let _ = tx.send(receive(s, &plan, &job, step, &dir));
                        });
                    }
                    Err(_) => thread::sleep(Duration::from_millis(20)),
                }
            }
        });
        Ok(Inbox { rx, stop, got: HashMap::new() })
    }

    /// Wait until a `kind` has arrived from every one of `from`.
    fn wait(&mut self, kind: &str, from: &[&str], deadline: Instant, hub: &impl Hub) -> Result<(), String> {
        while from.iter().any(|f| !self.got.contains_key(&(kind.to_string(), f.to_string()))) {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Err(format!("no {kind} from every peer in time"));
            }
            if hub.abandoned() {
                return Err("the step went to the hub".into());
            }
            match self.rx.recv_timeout(left.min(Duration::from_secs(1))) {
                Ok(Ok((k, f, p))) => {
                    self.got.insert((k, f), p);
                }
                // A stranger or a corrupt file is refused and not fatal: the
                // real peer's attempt is still to come.
                Ok(Err(e)) => warn!("  peer sync: {e}"),
                Err(_) => {}
            }
        }
        Ok(())
    }

    fn path(&self, kind: &str, from: &str) -> &Path {
        &self.got[&(kind.to_string(), from.to_string())]
    }
}

impl Drop for Inbox {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

// ───────────────────────── the exchange ─────────────────────────

/// Where the arithmetic runs: the runtime's interpreter, and the tree holding
/// `daemon/` (the embedded one, `worker/build.rs`).
pub struct Python<'a> {
    pub exe: &'a Path,
    pub repo: &'a Path,
}

fn python(py: &Python, args: &[&std::ffi::OsStr]) -> Result<(), String> {
    let (exe, repo) = (py.exe, py.repo);
    let out = Command::new(exe)
        .arg("-m").arg("daemon.models.peer_share")
        .args(args)
        .env("PYTHONPATH", repo)
        .current_dir(repo)
        .output()
        .map_err(|e| format!("cannot run {}: {e}", exe.display()))?;
    if !out.status.success() {
        return Err(format!("peer_share failed: {}", String::from_utf8_lossy(&out.stderr).trim()));
    }
    Ok(())
}

/// Send `file` to every member but this one, at once.
fn to_everyone(
    plan: &Plan, job: &str, step: u32, kind: &str, files: &[PathBuf], deadline: Instant, hub: &impl Hub,
) -> Result<(), String> {
    let me = plan.members[plan.me].node.clone();
    thread::scope(|s| {
        let handles: Vec<_> = plan.members.iter().enumerate()
            .filter(|(j, _)| *j != plan.me)
            .map(|(j, m)| {
                let file = &files[j];
                let me = me.clone();
                s.spawn(move || -> Result<(), String> {
                    let size = std::fs::metadata(file).map_err(|e| e.to_string())?.len();
                    let hello = Hello::signed(&plan.token, job, step, &me, kind, size, sha256_of(file)?)?;
                    send(m, &plan.token, &hello, file, deadline, hub)
                })
            })
            .collect();
        handles.into_iter().try_for_each(|h| h.join().unwrap_or(Err("a sender panicked".into())))
    })
}

/// Run one outer step's exchange. Returns this stage's averaged weights, in
/// `work`. `hub` records this member's share with the orchestrator, which is
/// what closes the step, and says when another member has given up on it.
pub fn exchange(
    plan: &Plan,
    job: &str,
    step: u32,
    mine: &Path,
    work: &Path,
    py: &Python,
    hub: &impl Hub,
) -> Result<PathBuf, String> {
    let n = plan.members.len();
    if plan.me >= n || plan.owners.len() != n {
        return Err("the plan does not describe this member".into());
    }
    std::fs::create_dir_all(work).map_err(|e| format!("{}: {e}", work.display()))?;
    let deadline = Instant::now() + EXCHANGE_FOR;
    let mut inbox = Inbox::open(plan, job, step, work)?;
    // Where the seconds go, for the log line: the one number a slow step needs.
    let mut marks: Vec<(&str, Instant)> = vec![("start", Instant::now())];
    let me = plan.members[plan.me].node.as_str();
    let others: Vec<&str> = plan.members.iter().enumerate()
        .filter(|(j, _)| *j != plan.me).map(|(_, m)| m.node.as_str()).collect();

    // Reduce-scatter: every owner its tensors from this member's weights.
    let parts: Vec<PathBuf> = (0..n).map(|j| work.join(format!("for-{j}.safetensors"))).collect();
    for j in (0..n).filter(|j| *j != plan.me) {
        part(mine, &plan.owners[j], &parts[j])?;
    }
    marks.push(("parts", Instant::now()));
    to_everyone(plan, job, step, "part", &parts, deadline, hub)?;
    marks.push(("sent", Instant::now()));
    inbox.wait("part", &others, deadline, hub)?;
    marks.push(("received", Instant::now()));

    // This member's share, from every member's part in plan order.
    let names = work.join("names.json");
    std::fs::write(&names, serde_json::to_vec(&plan.owners[plan.me]).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    let share = work.join(format!("share-{me}.safetensors"));
    let mut args: Vec<std::ffi::OsString> = vec!["share".into(), share.clone().into(), names.into()];
    for (j, m) in plan.members.iter().enumerate() {
        args.push(if j == plan.me { mine.into() } else { inbox.path("part", &m.node).into() });
    }
    python(py, &args.iter().map(|a| a.as_os_str()).collect::<Vec<_>>())?;
    marks.push(("averaged", Instant::now()));

    // All-gather, while the share also goes to the orchestrator as the record.
    let shares = vec![share.clone(); n];
    thread::scope(|s| -> Result<(), String> {
        let rec = s.spawn(|| hub.record(&share));
        let sent = to_everyone(plan, job, step, "share", &shares, deadline, hub);
        let recorded = rec.join().unwrap_or(Err("the record upload panicked".into()));
        sent.and(recorded)
    })?;
    marks.push(("gathered+recorded", Instant::now()));
    inbox.wait("share", &others, deadline, hub)?;
    marks.push(("shares in", Instant::now()));

    let stage = work.join("stage.safetensors");
    let mut args: Vec<std::ffi::OsString> = vec!["stitch".into(), stage.clone().into()];
    for m in &plan.members {
        args.push(if m.node == me { share.clone().into() } else { inbox.path("share", &m.node).into() });
    }
    python(py, &args.iter().map(|a| a.as_os_str()).collect::<Vec<_>>())?;
    marks.push(("stitched", Instant::now()));
    let phases: Vec<String> = marks.windows(2)
        .map(|w| format!("{} {:.1}s", w[1].0, (w[1].1 - w[0].1).as_secs_f64()))
        .collect();
    println!("  peer sync {step}: {}", phases.join(", "));
    Ok(stage)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("dscp-peer-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// A safetensors file: `(name, dtype, values as bytes)`.
    fn write(path: &Path, tensors: &[(&str, &str, Vec<u8>)]) {
        let mut head = serde_json::Map::new();
        let mut off = 0u64;
        for (name, dtype, data) in tensors {
            head.insert(name.to_string(), serde_json::json!({
                "dtype": dtype, "shape": [data.len()], "data_offsets": [off, off + data.len() as u64],
            }));
            off += data.len() as u64;
        }
        let mut raw = serde_json::to_vec(&head).unwrap();
        while !raw.len().is_multiple_of(8) {
            raw.push(b' ');
        }
        let mut f = File::create(path).unwrap();
        f.write_all(&(raw.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&raw).unwrap();
        for (_, _, data) in tensors {
            f.write_all(data).unwrap();
        }
    }

    #[test]
    fn a_manifest_counts_a_scale_into_its_tensor() {
        let d = tmp("manifest");
        let p = d.join("w.safetensors");
        write(&p, &[("a", "I8", vec![1; 64]), ("a~scale", "BF16", vec![0; 4]), ("b", "BF16", vec![0; 10])]);
        let m = manifest(&p).unwrap();
        assert_eq!(m.len(), 2);
        assert_eq!(m["a"], 68);
        assert_eq!(m["b"], 10);
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn a_part_is_exactly_the_named_tensors_and_their_scales() {
        let d = tmp("part");
        let (src, out) = (d.join("w.safetensors"), d.join("p.safetensors"));
        write(&src, &[
            ("a", "I8", vec![7; 64]), ("a~scale", "BF16", vec![9; 4]),
            ("b", "BF16", (0..10).collect()), ("c", "BF16", vec![3; 6]),
        ]);
        part(&src, &["a".into(), "c".into()], &out).unwrap();
        let got = header(&out).unwrap();
        let names: Vec<_> = got.iter().map(|e| e.name.as_str()).collect();
        assert_eq!(names, ["a", "a~scale", "c"]);
        let bytes = std::fs::read(&out).unwrap();
        for e in &got {
            let want: &[u8] = match e.name.as_str() { "a" => &[7; 64], "a~scale" => &[9; 4], _ => &[3; 6] };
            assert_eq!(&bytes[e.begin as usize..e.end as usize], want, "{}", e.name);
        }
        std::fs::remove_dir_all(&d).unwrap();
    }

    fn plan_for(me: usize, port: u16, nodes: &[&str]) -> Plan {
        Plan {
            me, port, token: "t0k3n".into(),
            members: nodes.iter().map(|n| Member {
                node: n.to_string(),
                candidates: vec![netif::Candidate {
                    addr: "127.0.0.1".into(), port, kind: "wired".into(), link_local: false,
                }],
            }).collect(),
            owners: vec![vec![]; nodes.len()],
        }
    }

    struct Quiet;
    impl Hub for Quiet {
        fn record(&self, _: &Path) -> Result<(), String> {
            Ok(())
        }
        fn abandoned(&self) -> bool {
            false
        }
    }

    struct GaveUp;
    impl Hub for GaveUp {
        fn record(&self, _: &Path) -> Result<(), String> {
            Ok(())
        }
        fn abandoned(&self) -> bool {
            true
        }
    }

    /// One the system has just handed out. A number made from the process id
    /// was in the range it hands out, and another test held it once.
    fn a_free_port() -> u16 {
        std::net::TcpListener::bind("0.0.0.0:0").unwrap().local_addr().unwrap().port()
    }

    #[test]
    fn waiting_stops_as_soon_as_the_step_goes_to_the_hub() {
        let d = tmp("abandon");
        let port = a_free_port();
        let plan = plan_for(0, port, &["a", "b"]);
        let mut inbox = Inbox::open(&plan, "job", 3, &d).unwrap();
        let began = Instant::now();
        let err = inbox.wait("part", &["b"], began + Duration::from_secs(60), &GaveUp).unwrap_err();
        assert!(err.contains("hub"), "{err}");
        assert!(began.elapsed() < Duration::from_secs(5));
        // And a peer nobody answers for is not dialled for a full exchange.
        let gone = Member { node: "c".into(), candidates: vec![] };
        assert!(dial(&gone, began + Duration::from_secs(60), &GaveUp).is_err());
        drop(inbox);
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn a_file_crosses_whole_and_a_wrong_token_is_refused() {
        let d = tmp("wire");
        let port = a_free_port();
        let plan = plan_for(0, port, &["a", "b"]);
        let mut inbox = Inbox::open(&plan, "job", 3, &d).unwrap();
        let file = d.join("src.safetensors");
        std::fs::write(&file, (0..=255u8).cycle().take(3 << 20).collect::<Vec<_>>()).unwrap();
        let to = plan.members[0].clone();
        let deadline = Instant::now() + Duration::from_secs(10);
        let hello = |token: &str| Hello::signed(token, "job", 3, "b", "part", 3 << 20, sha256_of(&file).unwrap()).unwrap();
        assert!(send(&to, "wrong", &hello("wrong"), &file, deadline, &Quiet).is_err());
        // The token is not what is sent, and what is sent is for this file
        // only: the same proof under another step, or another hash, is refused.
        assert!(!serde_json::to_string(&hello("t0k3n")).unwrap().contains("t0k3n"));
        let moved = Hello { step: 4, ..hello("t0k3n") };
        assert_ne!(moved.proof, moved.proof_with("t0k3n"));
        assert!(send(&to, "t0k3n", &Hello { sha256: "00".repeat(32), ..hello("t0k3n") }, &file, deadline, &Quiet).is_err());
        // A greeting that proves itself, over a file sealed by somebody who
        // does not hold the token: it does not open, and nothing is kept.
        assert!(send(&to, "wrong", &hello("t0k3n"), &file, deadline, &Quiet).is_err());
        assert!(!d.join("part-b.partial").exists() && !d.join("part-b.safetensors").exists());
        send(&to, "t0k3n", &hello("t0k3n"), &file, deadline, &Quiet).unwrap();
        inbox.wait("part", &["b"], deadline, &Quiet).unwrap();
        assert_eq!(std::fs::read(inbox.path("part", "b")).unwrap(), std::fs::read(&file).unwrap());
        drop(inbox);
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn a_file_is_sealed_in_numbered_pieces_and_no_two_files_under_one_key() {
        let hello = |kind: &str| Hello::signed("t0k3n", "job", 3, "b", kind, 9, "ab".repeat(32)).unwrap();
        let (one, same) = (hello("part"), hello("part"));
        // Two sends of one file are two salts, so two keys.
        assert_ne!(one.salt, same.salt);
        let said = b"the weights".to_vec();
        let mut first = said.clone();
        one.seal("t0k3n").seal(&mut first).unwrap();
        assert_eq!(first.len(), said.len() + TAG);
        assert!(!first.windows(4).any(|w| w == b"weig"));
        assert_eq!(one.seal("t0k3n").open(&mut first.clone()).unwrap(), said.len());
        // Not by the same token for another file, not by another token, not
        // changed, and not as the second piece when it was sent as the first.
        assert!(same.seal("t0k3n").open(&mut first.clone()).is_err());
        assert!(one.seal("other").open(&mut first.clone()).is_err());
        let mut changed = first.clone();
        changed[0] ^= 1;
        assert!(one.seal("t0k3n").open(&mut changed).is_err());
        let mut later = one.seal("t0k3n");
        later.count = 1;
        assert!(later.open(&mut first.clone()).is_err());
    }

    #[test]
    fn what_crosses_between_two_machines_is_not_the_file() {
        let d = tmp("tap");
        let file = d.join("src.safetensors");
        std::fs::write(&file, b"the weights a group trained".repeat(4096)).unwrap();
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let heard = thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            let mut all = Vec::new();
            let mut buf = [0u8; 65536];
            // Until the sender has said everything and waits for its answer.
            s.set_read_timeout(Some(Duration::from_millis(500))).unwrap();
            while let Ok(n) = s.read(&mut buf) {
                if n == 0 {
                    break;
                }
                all.extend_from_slice(&buf[..n]);
            }
            let _ = s.write_all(b"k");
            all
        });
        let to = plan_for(0, port, &["a", "b"]).members[0].clone();
        let size = std::fs::metadata(&file).unwrap().len();
        let hello = Hello::signed("t0k3n", "job", 3, "b", "part", size, sha256_of(&file).unwrap()).unwrap();
        send(&to, "t0k3n", &hello, &file, Instant::now() + Duration::from_secs(10), &Quiet).unwrap();
        let heard = heard.join().unwrap();
        assert!(heard.len() as u64 > size);
        assert!(!heard.windows(11).any(|w| w == b"the weights"));
        assert!(!heard.windows(5).any(|w| w == b"t0k3n"));
        std::fs::remove_dir_all(&d).unwrap();
    }
}
