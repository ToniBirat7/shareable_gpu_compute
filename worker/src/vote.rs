//! The vote, as each machine takes part in it (D37, U5b).
//!
//! Nobody is told the coordinator is gone. A machine notices that its
//! heartbeats go unanswered, and after three of them (`NOTICE`) it does two
//! things, a heartbeat apart:
//!
//! - **It stands**, if the pool said it may coordinate and it holds a copy of
//!   the pool's state. Standing is answering on the pool's port with what it
//!   would coordinate with (`Offer`) and taking the ballots it is given.
//! - **It votes**, one heartbeat later, so that every machine that can stand
//!   is standing before anybody chooses. It asks the machines in the order of
//!   the rule (`succession.rs`), takes the first it can dial whose copy is not
//!   older than its own, and gives it one ballot.
//!
//! **One ballot a term, written to disk before it is sent.** A machine that
//! restarts in the middle of a vote sends the same ballot again and never a
//! second one, which is what makes two majorities at one term impossible.
//!
//! **A candidate that holds the ballots of more than half the roster the pool
//! signed starts coordinating**, by itself, as `coordinator takeover` does:
//! the claim is written (`elected.json`), the copy is put where a coordinator
//! keeps its database, and the coordinator is started on the pool's port.
//!
//! **Every machine goes where the pool went.** From the same third
//! heartbeat, a machine first looks for whoever coordinates the pool now
//! (`pool::reachable`), and when there is one every client in the process
//! goes there from its next request. No agent is restarted.
//!
//! **A candidate nobody chose in a minute makes way.** If another machine it
//! can dial is standing, it stands aside and votes like any other machine.
//! If none is, it stands again at the next term, where every machine has a
//! ballot to give again. The better a machine ranks, the sooner its minute is
//! up, so the room moves down the order one machine at a time and not all at
//! once.

use crate::release::CappedJson;
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{IpAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::election::{self, Ballot, Claim, Roster, Tally};
use crate::identity::Identity;
use crate::pool::{Joined, Statement};
use crate::takeover;

/// Heartbeats unanswered before a machine takes the coordinator for gone.
pub const NOTICE: u32 = 3;
/// Heartbeats a candidate stands before it makes way: the one before anybody
/// votes, the one they vote at, and two more, which is a minute of being
/// voted for. Each place down the order waits one more.
const PATIENCE: u32 = 4;
/// How long a coordinator this machine starts is given to answer.
const START: Duration = Duration::from_secs(180);
/// How long a machine waits to try again when building the coordinator's
/// runtime failed: a network that is down for a while, or a full disk.
const RUNTIME_RETRY_S: u64 = 3600;
/// A ballot and a roster are a few hundred bytes a machine.
const MAX_BODY: usize = 256 * 1024;
const MAX_HEAD: usize = 8 * 1024;
const SLOW: Duration = Duration::from_secs(3);
/// The whole of one request, however slowly its bytes come.
const WHOLE: Duration = Duration::from_secs(5);
/// Requests answered at once, and from any one address.
const AT_ONCE: usize = 32;
const PER_PEER: usize = 4;

/// What a machine that stands would coordinate with.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Offer {
    /// The term it would coordinate at.
    pub term: u64,
    /// The copy of the pool's state it holds: a term, and a sequence in it.
    pub replica: (u64, u64),
    /// The pool's word that it may.
    pub statement: Statement,
    /// The newest roster the pool signed that it has been shown.
    pub roster: Roster,
}

/// The ballot this machine gave last.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub struct Cast {
    pub term: u64,
    pub candidate: String,
}

fn cast_file(home: &Path) -> PathBuf {
    takeover::replica(home).join("ballot.json")
}

pub fn elected_file(home: &Path) -> PathBuf {
    takeover::replica(home).join("elected.json")
}

pub fn last(home: &Path) -> Option<Cast> {
    serde_json::from_slice(&std::fs::read(cast_file(home)).ok()?).ok()
}

/// The copy this machine holds, `(0, 0)` when it holds none.
pub fn copy(home: &Path) -> (u64, u64) {
    std::fs::read(takeover::replica(home).join("replica.json"))
        .ok()
        .and_then(|raw| serde_json::from_slice::<Value>(&raw).ok())
        .map_or((0, 0), |v| (v["term"].as_u64().unwrap_or(0), v["seq"].as_u64().unwrap_or(0)))
}

/// The lowest term this machine could stand at: past its copy, past whoever
/// it last followed, and past any term it gave another machine its ballot in.
pub fn next_term(home: &Path, joined: &Joined, me: &str) -> u64 {
    let voted = last(home).filter(|c| c.candidate != me).map_or(0, |c| c.term);
    copy(home).0.max(joined.term).max(voted) + 1
}

/// This machine's ballot for `candidate` at `term`, on disk before it is
/// returned. Refused when it gave one at this term to another machine, or
/// has voted at a later term.
pub fn give(home: &Path, me: &Identity, pool_id: &str, term: u64, candidate: &str) -> Result<Ballot, String> {
    match last(home) {
        Some(c) if c.term > term => {
            return Err(format!("this machine has already voted at term {}, after term {term}", c.term))
        }
        Some(c) if c.term == term && c.candidate != candidate => {
            return Err(format!("this machine's ballot at term {term} went to another machine"))
        }
        Some(_) => {}
        // A file that is there and cannot be read may be a ballot.
        None if cast_file(home).exists() => {
            return Err(format!("{} cannot be read, so this machine does not vote", cast_file(home).display()))
        }
        None => {}
    }
    let file = cast_file(home);
    let temp = file.with_extension("json.part");
    let said = |e: std::io::Error| format!("cannot write {}: {e}", file.display());
    let text = serde_json::to_vec(&Cast { term, candidate: candidate.to_string() }).map_err(|e| e.to_string())?;
    std::fs::create_dir_all(takeover::replica(home)).map_err(said)?;
    let mut f = std::fs::File::create(&temp).map_err(said)?;
    f.write_all(&text).and_then(|_| f.sync_all()).map_err(said)?;
    std::fs::rename(&temp, &file).map_err(said)?;
    Ok(election::ballot(me, pool_id, term, candidate))
}

/// What a candidate holds while it stands.
pub struct Floor {
    pool_id: String,
    offer: Offer,
    ballots: Vec<Ballot>,
}

impl Floor {
    pub fn new(pool_id: &str, offer: Offer) -> Self {
        Self { pool_id: pool_id.to_string(), offer, ballots: Vec::new() }
    }

    pub fn claim(&self) -> Claim {
        Claim {
            term: self.offer.term,
            statement: self.offer.statement.clone(),
            roster: self.offer.roster.clone(),
            ballots: self.ballots.clone(),
        }
    }

    pub fn count(&self, now: u64) -> Result<Tally, String> {
        election::tally(&self.pool_id, &self.claim(), now, 0)
    }

    /// Take one machine's ballot, and the roster it holds when that is newer
    /// than the one shown so far: a majority is of the newest list the pool
    /// signed that anybody in the room has.
    pub fn take(&mut self, ballot: Ballot, roster: Option<Roster>, now: u64) -> Result<Tally, String> {
        if let Some(newer) = roster.filter(|r| r.made > self.offer.roster.made) {
            let me = &self.offer.statement.device_id;
            if election::verify_roster(&self.pool_id, &newer).is_ok() && newer.ids.contains(me) {
                self.ballots.retain(|b| newer.ids.contains(&b.voter));
                self.offer.roster = newer;
            }
        }
        if self.ballots.iter().any(|b| b.voter == ballot.voter) {
            return self.count(now);
        }
        let mut with = self.claim();
        with.ballots.push(ballot.clone());
        let counted = election::tally(&self.pool_id, &with, now, 0)?;
        self.ballots.push(ballot);
        Ok(counted)
    }
}

fn said(counted: &Tally) -> Value {
    json!({"term": counted.term, "votes": counted.votes, "of": counted.of, "elected": counted.elected()})
}

/// What a candidate answers. Anybody on the network may ask, so nothing is
/// believed that is not signed: a ballot by its voter, a roster by the pool.
pub fn answer(floor: &Mutex<Floor>, method: &str, path: &str, body: &[u8], now: u64) -> (u16, Value) {
    let Ok(mut floor) = floor.lock() else { return (500, json!({"detail": "the candidate stopped"})) };
    match (method, path) {
        ("GET", "/api/v1/pool/candidate") => match floor.count(now) {
            Ok(counted) => {
                let mut reply = said(&counted);
                reply["candidate"] = json!(floor.offer);
                (200, reply)
            }
            Err(why) => (409, json!({"detail": why})),
        },
        ("POST", "/api/v1/pool/ballot") => {
            #[derive(Deserialize)]
            struct Given {
                ballot: Ballot,
                #[serde(default)]
                roster: Option<Roster>,
            }
            let given: Given = match serde_json::from_slice(body) {
                Ok(given) => given,
                Err(e) => return (422, json!({"detail": format!("that is not a ballot: {e}")})),
            };
            match floor.take(given.ballot, given.roster, now) {
                Ok(counted) => (200, said(&counted)),
                Err(why) => (409, json!({"detail": why})),
            }
        }
        _ => (404, json!({"detail": "this machine is standing to coordinate its pool and coordinates nothing yet"})),
    }
}

/// One request off the wire: method, path and body. `None` for anything that
/// is not a small, whole HTTP request.
fn request(stream: &mut impl Read) -> Option<(String, String, Vec<u8>)> {
    let mut raw = Vec::new();
    let mut chunk = [0u8; 4096];
    let head_end = loop {
        if let Some(at) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
            break at;
        }
        if raw.len() > MAX_HEAD {
            return None;
        }
        let n = stream.read(&mut chunk).ok().filter(|n| *n > 0)?;
        raw.extend_from_slice(&chunk[..n]);
    };
    let head = std::str::from_utf8(&raw[..head_end]).ok()?;
    let mut lines = head.split("\r\n");
    let mut first = lines.next()?.split(' ');
    let (method, target) = (first.next()?.to_string(), first.next()?);
    let path = target.split('?').next()?.to_string();
    let length: usize = lines
        .filter_map(|l| l.split_once(':'))
        .find(|(name, _)| name.trim().eq_ignore_ascii_case("content-length"))
        .map_or(Some(0), |(_, v)| v.trim().parse().ok())?;
    if length > MAX_BODY {
        return None;
    }
    let mut body = raw[head_end + 4..].to_vec();
    while body.len() < length {
        let n = stream.read(&mut chunk).ok().filter(|n| *n > 0)?;
        body.extend_from_slice(&chunk[..n]);
    }
    body.truncate(length);
    Some((method, path, body))
}

/// What anybody on the network may send a machine that stands: a request,
/// and what it asks of the floor.
#[cfg(fuzzing)]
pub fn fuzz(mut data: &[u8]) {
    static FLOOR: std::sync::OnceLock<Mutex<Floor>> = std::sync::OnceLock::new();
    let floor = FLOOR.get_or_init(|| {
        let made: Value = serde_json::from_str(include_str!("../coord.selftest.json")).unwrap();
        let statement: Statement = serde_json::from_value(made["statement"].clone()).unwrap();
        let roster =
            Roster { pool_key: statement.pool_key.clone(), made: 0, ids: Vec::new(), signature: String::new() };
        let pool_id = made["pool_id"].as_str().unwrap_or_default();
        Mutex::new(Floor::new(pool_id, Offer { term: 1, replica: (0, 0), statement, roster }))
    });
    if let Some((method, path, body)) = request(&mut data) {
        let _ = answer(floor, &method, &path, &body, 0);
    }
}

/// A stream read until `until` and not a moment after: a read timeout alone
/// is per read, and one byte every few seconds kept it waiting for hours.
struct Within<'a> {
    stream: &'a TcpStream,
    until: Instant,
}

impl Read for Within<'_> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let left = self.until.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(std::io::ErrorKind::TimedOut.into());
        }
        self.stream.set_read_timeout(Some(left.min(SLOW)))?;
        (&mut &*self.stream).read(buf)
    }
}

/// Who is being answered now, by address.
#[derive(Default)]
struct Doors {
    open: HashMap<IpAddr, usize>,
}

impl Doors {
    /// Whether one more from `peer` is let in: not past `AT_ONCE` in all, nor
    /// `PER_PEER` from one address, so one stranger cannot keep the others out.
    fn enter(&mut self, peer: IpAddr) -> bool {
        let mine = self.open.get(&peer).copied().unwrap_or(0);
        if mine >= PER_PEER || self.open.values().sum::<usize>() >= AT_ONCE {
            return false;
        }
        self.open.insert(peer, mine + 1);
        true
    }

    fn leave(&mut self, peer: IpAddr) {
        if let Some(n) = self.open.get_mut(&peer) {
            *n -= 1;
            if *n == 0 {
                self.open.remove(&peer);
            }
        }
    }
}

fn serve(stream: TcpStream, floor: &Mutex<Floor>) {
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_write_timeout(Some(SLOW));
    let (status, reply) = match request(&mut Within { stream: &stream, until: Instant::now() + WHOLE }) {
        Some((method, path, body)) => answer(floor, &method, &path, &body, crate::status::now()),
        None => (400, json!({"detail": "that is not a request this machine reads"})),
    };
    let text = reply.to_string();
    let _ = write!(
        &stream,
        "HTTP/1.1 {status} -\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{text}",
        text.len()
    );
}

/// A machine standing: answering on the pool's port until it is dropped.
pub struct Stand {
    pub floor: Arc<Mutex<Floor>>,
    pub port: u16,
    stop: Arc<AtomicBool>,
    /// Elected, and said so.
    told: bool,
    /// Heartbeats it has stood at this term.
    beats: u32,
}

impl Stand {
    /// Start answering on `port` (0 takes any, for the tests) of `host`.
    /// `yields` is asked between requests: a person's `takeover` on this
    /// machine needs the port this is holding.
    pub fn open(
        floor: Floor,
        host: &str,
        port: u16,
        yields: impl Fn() -> bool + Send + 'static,
    ) -> Result<Self, String> {
        let listener = TcpListener::bind((host, port)).map_err(|e| format!("port {port}: {e}"))?;
        listener.set_nonblocking(true).map_err(|e| e.to_string())?;
        let port = listener.local_addr().map_err(|e| e.to_string())?.port();
        let floor = Arc::new(Mutex::new(floor));
        let stop = Arc::new(AtomicBool::new(false));
        let (held, stopped) = (Arc::clone(&floor), Arc::clone(&stop));
        let doors = Arc::new(Mutex::new(Doors::default()));
        std::thread::spawn(move || {
            while !stopped.load(Ordering::Relaxed) && !yields() {
                match listener.accept() {
                    // Each on its own thread: one at a time, a stranger sending
                    // a byte every few seconds was the only one ever answered.
                    Ok((stream, from)) => {
                        let peer = from.ip();
                        if !doors.lock().is_ok_and(|mut d| d.enter(peer)) {
                            continue;
                        }
                        let (floor, doors) = (Arc::clone(&held), Arc::clone(&doors));
                        let left = Arc::clone(&doors);
                        let spawned = std::thread::Builder::new().spawn(move || {
                            serve(stream, &floor);
                            if let Ok(mut d) = doors.lock() {
                                d.leave(peer);
                            }
                        });
                        if spawned.is_err() {
                            if let Ok(mut d) = left.lock() {
                                d.leave(peer);
                            }
                        }
                    }
                    Err(_) => std::thread::sleep(Duration::from_millis(200)),
                }
            }
        });
        Ok(Self { floor, port, stop, told: false, beats: 0 })
    }

    fn term(&self) -> u64 {
        self.floor.lock().map_or(0, |f| f.offer.term)
    }
}

impl Drop for Stand {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

/// What this machine would stand with, or why it does not stand.
pub fn offer(home: &Path, joined: &Joined, me: &Identity, now: u64) -> Result<Offer, String> {
    if crate::coordinator::dir(home).join("pool.key").is_file() {
        return Err("this machine made the pool".into());
    }
    if takeover::took_over(home) {
        return Err("this machine has taken the pool over already".into());
    }
    let (statement, roster) = takeover::word(home, me)?;
    crate::pool::verify_statement(&joined.pool_id, &statement, now)?;
    election::verify_roster(&joined.pool_id, &roster)?;
    let held = takeover::held(home).ok_or("no roster")?;
    if !crate::succession::rank(&held.roster).contains(&me.device_id) {
        return Err("it is not among the machines that could coordinate".into());
    }
    Ok(Offer { term: next_term(home, joined, &me.device_id), replica: copy(home), statement, roster })
}

/// Ask whoever is at `base` what it stands with.
fn standing(http: &reqwest::blocking::Client, base: &str) -> Option<Offer> {
    let reply: Value = http.get(format!("{base}/api/v1/pool/candidate")).send().ok()?.capped_json().ok()?;
    serde_json::from_value(reply["candidate"].clone()).ok()
}

/// Whether this machine would give `offer`, shown by roster machine `id`, its
/// ballot. Says why not.
fn acceptable(home: &Path, joined: &Joined, id: &str, offer: &Offer, now: u64) -> Result<(), String> {
    crate::pool::verify_statement(&joined.pool_id, &offer.statement, now)?;
    if offer.statement.device_id != id {
        return Err("it shows the pool's word about another machine".into());
    }
    let mine = copy(home);
    if offer.replica < mine {
        return Err(format!(
            "its copy of the pool's state ({:?}) is older than this machine's ({mine:?})",
            offer.replica
        ));
    }
    if offer.term <= mine.0.max(joined.term) {
        return Err(format!("term {} is not after the one this machine knows", offer.term));
    }
    match last(home) {
        Some(c) if c.term > offer.term || (c.term == offer.term && c.candidate != id) => {
            Err(format!("this machine's ballot at term {} is given", c.term))
        }
        _ => Ok(()),
    }
}

/// Where roster machine `entry` is standing, and with what, as far as this
/// machine can dial it. Whoever else answers at its address is not it.
fn candidate(
    http: &reqwest::blocking::Client,
    entry: &crate::succession::Entry,
    me: &Identity,
    port: u16,
) -> Option<(String, Offer)> {
    // Its own interfaces first on its own machine, as when following.
    let own = (entry.id == me.device_id).then_some("127.0.0.1");
    own.into_iter().chain(entry.places()).find_map(|addr| {
        let base = crate::pool::base_of(addr, port);
        let offer = standing(http, &base).filter(|o| o.statement.device_id == entry.id)?;
        Some((base, offer))
    })
}

/// What one heartbeat's vote came to.
#[derive(Default)]
pub struct Round {
    /// Some machine this one can dial is standing, whether or not it may
    /// have this machine's ballot.
    pub standing: bool,
    /// Whose this machine's ballot is with, and how that machine now counts.
    pub given: Option<(String, Value)>,
}

/// Give this machine's ballot to the best candidate it can dial, on `port`.
pub fn vote(home: &Path, joined: &Joined, me: &Identity, port: u16, now: u64) -> Round {
    let mut round = Round::default();
    let (Some(held), Ok(http)) = (takeover::held(home), crate::pool::http()) else { return round };
    for id in crate::succession::rank(&held.roster) {
        let Some(entry) = held.roster.iter().find(|e| e.id == id) else { continue };
        let Some((base, offer)) = candidate(&http, entry, me, port) else { continue };
        round.standing = true;
        if let Err(why) = acceptable(home, joined, &id, &offer, now) {
            println!("  {} is standing at {base}, and gets no ballot from here: {why}", entry.node_id);
            continue;
        }
        let ballot = match give(home, me, &joined.pool_id, offer.term, &id) {
            Ok(ballot) => ballot,
            Err(why) => {
                warn!("  no ballot: {why}");
                return round;
            }
        };
        let sent = http
            .post(format!("{base}/api/v1/pool/ballot"))
            .json(&json!({"ballot": ballot, "roster": held.word}))
            .send()
            .ok()
            .and_then(|r| r.capped_json::<Value>().ok());
        match sent {
            Some(counted) if counted["votes"].is_u64() => round.given = Some((entry.node_id.clone(), counted)),
            Some(refused) => warn!("  {} refused this machine's ballot: {}", entry.node_id, refused["detail"]),
            None => warn!("  {} stopped answering before it took this machine's ballot", entry.node_id),
        }
        // The ballot is given whether or not it arrived; the next heartbeat
        // sends the same one again.
        return round;
    }
    round
}

/// Whether a machine other than this one is standing where this one can dial.
fn another_stands(home: &Path, me: &Identity, port: u16) -> bool {
    let (Some(held), Ok(http)) = (takeover::held(home), crate::pool::http()) else { return false };
    held.roster.iter().any(|e| e.id != me.device_id && candidate(&http, e, me, port).is_some())
}

/// The coordinator this agent started, while it runs.
static COORDINATOR: Mutex<Option<std::process::Child>> = Mutex::new(None);

/// Coordinate the pool from this machine, which was elected to or has
/// already taken it over: put the copy and the claim in place if they are
/// not, and start the coordinator unless one is running.
///
/// It is this agent's child, so it stops with the agent's unit and is
/// started again by the agent. Whatever holds the pool's port is taken for
/// a coordinator that is running.
pub fn coordinate(home: &Path, joined: &Joined) -> Result<(), String> {
    if !takeover::took_over(home) {
        let counted = takeover::prepare(home, joined, crate::status::now())?;
        println!(
            "  taking the pool over at term {}, by {} of {} machine(s) in its roster",
            counted.term, counted.votes, counted.of
        );
    }
    let port = takeover::pool_port(joined).ok_or("the pool is known by no address with a port")?;
    let mut child = COORDINATOR.lock().map_err(|_| "the coordinator's handle is lost")?;
    if let Some(running) = child.as_mut() {
        match running.try_wait() {
            Ok(None) => return Ok(()),
            Ok(Some(status)) => warn!("  the coordinator this machine started stopped ({status}); starting it again"),
            Err(e) => warn!("  the coordinator this machine started cannot be asked after: {e}"),
        }
        *child = None;
    }
    // A candidate that has just stopped holds the port a moment longer.
    let free = (0..10).any(|_| {
        TcpListener::bind(("0.0.0.0", port)).is_ok() || {
            std::thread::sleep(Duration::from_millis(300));
            false
        }
    });
    if !free {
        return Ok(());
    }
    let exe = std::env::current_exe().map_err(|e| format!("this program cannot find itself: {e}"))?;
    let mut cmd = std::process::Command::new(exe);
    cmd.arg("coordinator").env("DSCP_HOME", home).stdin(std::process::Stdio::null());
    // The pool's coordinator outlives this agent, as on Linux (`lifetime.rs`).
    let started =
        crate::lifetime::outlives_us(&mut cmd, 0).map_err(|e| format!("the coordinator could not be started: {e}"))?;
    println!("  started the pool's coordinator on port {port} (pid {})", started.id());
    *child = Some(started);
    Ok(())
}

/// At an agent's start on a machine that took its pool over: the coordinator
/// is this agent's to run, so it is started and waited for before the agent
/// looks for its pool.
pub fn resume(home: &Path, joined: &Joined) {
    if !takeover::took_over(home) {
        return;
    }
    let Some(port) = takeover::pool_port(joined) else { return };
    if let Err(why) = coordinate(home, joined) {
        warn!("  this machine took its pool over and cannot coordinate it: {why}");
        return;
    }
    let Ok(http) = crate::pool::http() else { return };
    let until = std::time::Instant::now() + START;
    while std::time::Instant::now() < until {
        if http.get(format!("http://127.0.0.1:{port}/health")).send().is_ok_and(|r| r.status().is_success()) {
            return;
        }
        std::thread::sleep(Duration::from_secs(2));
    }
    warn!("  the coordinator this machine started has not answered in {}s", START.as_secs());
}

/// The claim this machine was elected with, when it holds one that still
/// counts: its own, by a majority, at a term after its copy's.
pub fn won(home: &Path, joined: &Joined, me: &Identity, now: u64) -> Option<(Claim, Tally)> {
    let claim: Claim = serde_json::from_slice(&std::fs::read(elected_file(home)).ok()?).ok()?;
    let counted = election::tally(&joined.pool_id, &claim, now, 0).ok()?;
    (counted.elected() && counted.device_id == me.device_id && counted.term > copy(home).0.max(joined.term))
        .then_some((claim, counted))
}

type Launch = Box<dyn FnMut(&Path, &Joined) -> Result<(), String> + Send>;

/// One machine's part in a vote, driven by its heartbeats.
pub struct Watch {
    home: PathBuf,
    silent: u32,
    stand: Option<Stand>,
    /// Why it does not stand, said once a silence.
    sat_out: bool,
    /// It stood, nobody chose it, and another machine is standing.
    aside: bool,
    /// The lowest term it stands at next: past every term it has stood at.
    floor_term: u64,
    /// It was elected and coordinates the pool.
    coordinating: bool,
    /// The address a candidate answers on.
    host: String,
    launch: Launch,
    /// Point every client of this process at the pool's new address.
    follow: fn(&str) -> bool,
    /// An interpreter that can serve the coordinator, built if there is none.
    ready: fn(&Path, Option<&str>) -> Result<PathBuf, String>,
    /// Where the pool last answered: its coordinator holds the Python the
    /// interpreter is built on, nearer than where it is published.
    pub pool: String,
    building: Option<std::thread::JoinHandle<Result<PathBuf, String>>>,
    /// When it next tries to have one; `u64::MAX` once it has.
    runtime_next: u64,
}

impl Watch {
    pub fn new(home: &Path) -> Self {
        Self {
            home: home.to_path_buf(),
            silent: 0,
            stand: None,
            sat_out: false,
            aside: false,
            floor_term: 0,
            coordinating: false,
            host: "0.0.0.0".into(),
            launch: Box::new(coordinate),
            follow: crate::client::follow,
            ready: crate::coordinator::interpreter,
            building: None,
            runtime_next: 0,
            pool: String::new(),
        }
    }

    /// Have the coordinator's interpreter before it is needed (U5b step 6).
    /// A machine the pool said may coordinate builds it while the pool
    /// answers, which is while the network is there: a takeover may come
    /// after an outage that took the network with the coordinator. On a
    /// thread, so the heartbeats go on while it downloads.
    fn prepare_runtime(&mut self) {
        if let Some(handle) = self.building.take_if(|h| h.is_finished()) {
            match handle.join() {
                Ok(Ok(py)) => {
                    self.runtime_next = u64::MAX;
                    println!("  this machine could coordinate its pool without the network: {}", py.display());
                }
                Ok(Err(why)) => warn!("  the coordinator's runtime could not be built yet: {why}"),
                Err(_) => warn!("  building the coordinator's runtime panicked"),
            }
            return;
        }
        let now = crate::status::now();
        if self.building.is_some() || now < self.runtime_next {
            return;
        }
        let Ok(me) = Identity::load_or_create(&self.home) else { return };
        if takeover::word(&self.home, &me).is_err() {
            return;
        }
        self.runtime_next = now + RUNTIME_RETRY_S;
        let (home, ready, pool) = (self.home.clone(), self.ready, self.pool.clone());
        self.building = Some(std::thread::spawn(move || ready(&home, Some(pool.as_str()).filter(|p| !p.is_empty()))));
    }

    /// Called at every heartbeat with whether the pool answered it.
    pub fn beat(&mut self, reached: bool) {
        if reached {
            if self.stand.take().is_some() {
                println!("  the pool answers again; this machine stands down");
            }
            // Whatever was being decided, the pool is coordinated.
            if self.silent > 0 {
                let _ = std::fs::remove_file(elected_file(&self.home));
            }
            (self.silent, self.sat_out, self.aside, self.floor_term) = (0, false, false, 0);
            self.prepare_runtime();
            return;
        }
        self.silent += 1;
        if self.silent < NOTICE {
            return;
        }
        let Some(joined) = crate::pool::load(&self.home) else { return };
        let Some(port) = takeover::pool_port(&joined) else { return };
        let Ok(me) = Identity::load_or_create(&self.home) else { return };
        let now = crate::status::now();
        // Whether this machine is in the pool's place now. Not whether it
        // was: a stand-in that handed the pool back has set its claim aside.
        let handed = crate::coordinator::dir(&self.home).join("claim.json.handed").is_file();
        let mine = takeover::took_over(&self.home) || (self.coordinating && !handed);
        if mine {
            // The pool is this machine's to coordinate: keep it running.
            self.stand = None;
            if let Err(why) = (self.launch)(&self.home, &joined) {
                warn!("  this machine took its pool over and cannot coordinate it: {why}");
            }
        }
        // Whoever coordinates the pool now, this agent goes there from its
        // next request: the pool itself at another of its addresses, a
        // machine the others elected, or the coordinator started just above.
        if let Ok(base) = crate::pool::reachable(&self.home, &joined) {
            if (self.follow)(&base) {
                println!("  following the pool to {base}");
            }
            return;
        }
        if mine {
            return;
        }
        if self.stand.is_none() && !self.sat_out && !self.aside {
            self.stand = self.stand_up(&joined, &me, port, now);
            self.sat_out = self.stand.is_none();
        }
        // One heartbeat after noticing, so whoever can stand is standing.
        if self.silent > NOTICE {
            let round = vote(&self.home, &joined, &me, port, now);
            if let Some((who, counted)) = &round.given {
                println!(
                    "  this machine's ballot is with {who}: {} of {} at term {}",
                    counted["votes"], counted["of"], counted["term"]
                );
            }
            if self.aside && !round.standing {
                println!("  nobody this machine can reach is standing any more; it stands again at the next heartbeat");
                self.aside = false;
            }
        }
        self.settle(&joined, now);
        self.make_way(&joined, &me, port, now);
    }

    fn stand_up(&self, joined: &Joined, me: &Identity, port: u16, now: u64) -> Option<Stand> {
        let silent_s = u64::from(self.silent) * crate::client::HEARTBEAT_INTERVAL.as_secs();
        let offer = match offer(&self.home, joined, me, now) {
            Ok(offer) => Offer { term: offer.term.max(self.floor_term), ..offer },
            Err(why) => {
                println!(
                    "  the pool has not answered for {silent_s}s. This machine does not stand to coordinate it: {why}"
                );
                return None;
            }
        };
        let term = offer.term;
        let home = self.home.clone();
        match Stand::open(Floor::new(&joined.pool_id, offer), &self.host, port, move || takeover::took_over(&home)) {
            Ok(stand) => {
                println!("  the pool has not answered for {silent_s}s. This machine stands to coordinate it at term {term}, on port {}", stand.port);
                Some(stand)
            }
            Err(why) => {
                warn!("  the pool has not answered for {silent_s}s, and this machine cannot stand: {why}");
                None
            }
        }
    }

    /// The moment the claim is a majority's: write it down, and coordinate.
    fn settle(&mut self, joined: &Joined, now: u64) {
        let Some(stand) = self.stand.as_mut().filter(|s| !s.told) else { return };
        let (claim, counted) = {
            let Ok(floor) = stand.floor.lock() else { return };
            match floor.count(now) {
                Ok(counted) if counted.elected() => (floor.claim(), counted),
                _ => return,
            }
        };
        let file = elected_file(&self.home);
        let temp = file.with_extension("json.part");
        let kept = serde_json::to_vec_pretty(&claim)
            .map_err(|e| e.to_string())
            .and_then(|text| std::fs::write(&temp, text).map_err(|e| e.to_string()))
            .and_then(|_| std::fs::rename(&temp, &file).map_err(|e| e.to_string()));
        if let Err(why) = kept {
            warn!("  elected, and the claim could not be written: {why}");
            return;
        }
        stand.told = true;
        println!(
            "  elected: {} of {} machine(s) in the pool's roster chose this one, at term {}",
            counted.votes, counted.of, counted.term
        );
        match (self.launch)(&self.home, joined) {
            Ok(()) => {
                // The port is the coordinator's now.
                self.stand = None;
                self.coordinating = true;
            }
            Err(why) => warn!(
                "  elected, and this machine cannot start coordinating: {why}\n  \
                 `dscp coordinator takeover` here tries again and says more."
            ),
        }
    }

    /// A candidate nobody chose in its minute: aside when another machine is
    /// standing, and again at the next term when none is.
    fn make_way(&mut self, joined: &Joined, me: &Identity, port: u16, now: u64) {
        let Some(stand) = self.stand.as_mut().filter(|s| !s.told) else { return };
        stand.beats += 1;
        let place = takeover::held(&self.home)
            .and_then(|h| crate::succession::rank(&h.roster).iter().position(|id| *id == me.device_id))
            .unwrap_or(0);
        if stand.beats < PATIENCE + u32::try_from(place).unwrap_or(u32::MAX - PATIENCE) {
            return;
        }
        let term = stand.term();
        self.floor_term = term + 1;
        if another_stands(&self.home, me, port) {
            println!("  nobody chose this machine at term {term}, and another is standing: it stands aside");
            self.stand = None;
            self.aside = true;
            return;
        }
        // The same listener, a new floor: every machine has a ballot to give
        // again at a new term, and the ones given at the old count for nothing.
        match offer(&self.home, joined, me, now) {
            Ok(offer) => {
                let offer = Offer { term: offer.term.max(self.floor_term), ..offer };
                println!("  nobody chose this machine at term {term}, and nobody else is standing: it stands again at term {}", offer.term);
                if let Ok(mut floor) = stand.floor.lock() {
                    *floor = Floor::new(&joined.pool_id, offer);
                }
                stand.beats = 0;
            }
            Err(why) => {
                println!("  this machine no longer stands to coordinate the pool: {why}");
                self.stand = None;
                self.sat_out = true;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::takeover::tests::a_machine;

    const NOW: u64 = 1_999_395_300;

    fn floor_of(home: &Path, joined: &Joined) -> Floor {
        let me = Identity::load_or_create(home).unwrap();
        Floor::new(&joined.pool_id, offer(home, joined, &me, NOW).unwrap())
    }

    fn done(homes: &[&Path]) {
        for home in homes {
            std::fs::remove_dir_all(home).unwrap();
        }
    }

    #[test]
    fn a_ballot_is_given_once_a_term_and_the_same_one_again() {
        let (home, joined) = a_machine("once", 1, 5);
        let me = Identity::load_or_create(&home).unwrap();
        let first = give(&home, &me, &joined.pool_id, 4, "one").unwrap();
        assert_eq!(last(&home), Some(Cast { term: 4, candidate: "one".into() }));
        // Asked again, as after a restart: the same ballot, byte for byte.
        assert_eq!(give(&home, &me, &joined.pool_id, 4, "one").unwrap().signature, first.signature);
        assert!(give(&home, &me, &joined.pool_id, 4, "two").unwrap_err().contains("went to another machine"));
        assert!(give(&home, &me, &joined.pool_id, 3, "two").unwrap_err().contains("already voted at term 4"));
        // A later term is a new vote, and it stands past the one it gave away.
        give(&home, &me, &joined.pool_id, 5, "two").unwrap();
        assert_eq!(next_term(&home, &joined, &me.device_id), 6);
        assert_eq!(next_term(&home, &joined, "two"), 4);
        // What may be a ballot and cannot be read is not voted over.
        std::fs::write(cast_file(&home), b"{").unwrap();
        assert!(give(&home, &me, &joined.pool_id, 9, "one").unwrap_err().contains("cannot be read"));
        done(&[&home]);
    }

    #[test]
    fn three_of_five_machines_elect_the_one_that_stands() {
        let (lab, joined) = a_machine("lab", 1, 5);
        let stand = Stand::open(floor_of(&lab, &joined), "127.0.0.1", 0, || false).unwrap();
        let homes: Vec<PathBuf> = [2u8, 3].iter().map(|k| a_machine("voter", *k, 5).0).collect();
        let mut counts = Vec::new();
        for home in std::iter::once(&lab).chain(&homes) {
            let me = Identity::load_or_create(home).unwrap();
            let (who, counted) = vote(home, &joined, &me, stand.port, NOW).given.unwrap();
            assert_eq!(who, "lab");
            counts.push((counted["votes"].as_u64().unwrap(), counted["elected"].as_bool().unwrap()));
            // Sent again at the next heartbeat, it is the same ballot and one vote.
            let again = vote(home, &joined, &me, stand.port, NOW).given.unwrap().1;
            assert_eq!(again["votes"], counted["votes"]);
        }
        assert_eq!(counts, [(1, false), (2, false), (3, true)]);
        // What it holds is a claim any machine of the pool counts as elected.
        let claim = stand.floor.lock().unwrap().claim();
        let counted = election::tally(&joined.pool_id, &claim, NOW, 0).unwrap();
        assert_eq!((counted.term, counted.votes, counted.of, counted.elected()), (4, 3, 5, true));
        done(&[&lab, &homes[0], &homes[1]]);
    }

    #[test]
    fn a_machine_votes_for_nobody_it_should_not() {
        let (lab, joined) = a_machine("stale", 1, 5);
        let (voter, _) = a_machine("ahead", 2, 5);
        let me = Identity::load_or_create(&voter).unwrap();
        let stand = Stand::open(floor_of(&lab, &joined), "127.0.0.1", 0, || false).unwrap();
        // A candidate whose copy is older than the voter's has forgotten
        // what the voter remembers.
        std::fs::write(takeover::replica(&voter).join("replica.json"), r#"{"term": 3, "seq": 10}"#).unwrap();
        assert!(vote(&voter, &joined, &me, stand.port, NOW).given.is_none());
        assert_eq!(last(&voter), None);
        std::fs::write(takeover::replica(&voter).join("replica.json"), r#"{"term": 3, "seq": 9}"#).unwrap();
        // A term the voter has moved past, or gave to another machine.
        let later = Joined { term: 4, ..joined.clone() };
        assert!(vote(&voter, &later, &me, stand.port, NOW).given.is_none());
        give(&voter, &me, &joined.pool_id, 4, "another").unwrap();
        assert!(vote(&voter, &joined, &me, stand.port, NOW).given.is_none());
        assert_eq!(stand.floor.lock().unwrap().ballots.len(), 0);
        // Nobody standing where the roster says to look.
        let port = stand.port;
        drop(stand);
        std::thread::sleep(Duration::from_millis(500));
        std::fs::remove_file(cast_file(&voter)).unwrap();
        let nobody = vote(&voter, &joined, &me, port, NOW);
        assert!(nobody.given.is_none() && !nobody.standing);
        assert_eq!(last(&voter), None);
        done(&[&lab, &voter]);
    }

    #[test]
    fn a_candidate_believes_only_what_is_signed() {
        let (lab, joined) = a_machine("signed", 1, 5);
        let (voter, _) = a_machine("signer", 2, 5);
        let me = Identity::load_or_create(&voter).unwrap();
        let floor = Mutex::new(floor_of(&lab, &joined));
        let lab_id = Identity::load_or_create(&lab).unwrap().device_id;
        let post = |ballot: &Ballot| {
            answer(&floor, "POST", "/api/v1/pool/ballot", json!({"ballot": ballot}).to_string().as_bytes(), NOW)
        };
        let good = election::ballot(&me, &joined.pool_id, 4, &lab_id);
        // Another term, another candidate, a signature that is not the voter's.
        assert_eq!(post(&election::ballot(&me, &joined.pool_id, 5, &lab_id)).0, 409);
        assert_eq!(post(&election::ballot(&me, &joined.pool_id, 4, &me.device_id)).0, 409);
        let forged = Ballot { signature: "00".repeat(64), ..good.clone() };
        assert_eq!(post(&forged).0, 409);
        // A machine that is not in the pool.
        let (stranger, _) = a_machine("stranger", 6, 5);
        let them = Identity::load_or_create(&stranger).unwrap();
        let (status, why) = post(&election::ballot(&them, &joined.pool_id, 4, &lab_id));
        assert!(status == 409 && why["detail"].as_str().unwrap().contains("not in the roster"));
        assert_eq!(floor.lock().unwrap().ballots.len(), 0);
        assert_eq!(post(&good), (200, json!({"term": 4, "votes": 1, "of": 5, "elected": false})));
        // What is not a ballot, and what is not asked here.
        assert_eq!(answer(&floor, "POST", "/api/v1/pool/ballot", b"{", NOW).0, 422);
        assert_eq!(answer(&floor, "GET", "/api/v1/pool", b"", NOW).0, 404);
        // A roster nobody signed changes nothing; nor does an older one.
        let mut forged = floor.lock().unwrap().offer.roster.clone();
        forged.made += 1;
        forged.ids.truncate(1);
        floor.lock().unwrap().take(good, Some(forged), NOW).unwrap();
        assert_eq!(floor.lock().unwrap().offer.roster.ids.len(), 5);
        let (_, shown) = answer(&floor, "GET", "/api/v1/pool/candidate", b"", NOW);
        assert_eq!((shown["votes"].as_u64(), shown["candidate"]["term"].as_u64()), (Some(1), Some(4)));
        assert_eq!(shown["candidate"]["replica"], json!([3, 9]));
        done(&[&lab, &voter, &stranger]);
    }

    #[test]
    fn what_is_not_a_small_whole_request_is_answered_and_forgotten() {
        let (lab, joined) = a_machine("wire", 1, 5);
        let stand = Stand::open(floor_of(&lab, &joined), "127.0.0.1", 0, || false).unwrap();
        let send = |bytes: &[u8]| {
            let mut s = TcpStream::connect(("127.0.0.1", stand.port)).unwrap();
            s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
            s.write_all(bytes).unwrap();
            let mut reply = String::new();
            let _ = s.read_to_string(&mut reply);
            reply
        };
        assert!(send(b"\x16\x03\x01 not http at all\r\n\r\n").starts_with("HTTP/1.1 4"));
        assert!(
            send(b"POST /api/v1/pool/ballot HTTP/1.1\r\ncontent-length: 99999999\r\n\r\n").starts_with("HTTP/1.1 400")
        );
        assert!(send(b"POST /api/v1/pool/ballot HTTP/1.1\r\ncontent-length: many\r\n\r\n").starts_with("HTTP/1.1 400"));
        let _ = send(&[b'a'; 9_000]);
        // And it still answers the next machine that asks properly.
        let ok = send(b"GET /api/v1/pool/candidate?x=1 HTTP/1.1\r\nhost: a\r\n\r\n");
        assert!(ok.starts_with("HTTP/1.1 200") && ok.contains("\"votes\":0"), "{ok}");
        done(&[&lab]);
    }

    #[test]
    fn a_stranger_sending_slowly_neither_holds_the_floor_nor_keeps_others_out() {
        // One connection at a time, three seconds a read and no end: one byte
        // every few seconds held the only thread for hours while the
        // coordinator was down, and no ballot could be cast (W19).
        let (lab, joined) = a_machine("slow", 1, 5);
        let stand = Stand::open(floor_of(&lab, &joined), "127.0.0.1", 0, || false).unwrap();
        let began = Instant::now();
        let mut slow = TcpStream::connect(("127.0.0.1", stand.port)).unwrap();
        slow.write_all(b"POST /api/v1/pool/ballot HTTP/1.1\r\n").unwrap();
        let dripping = std::thread::spawn(move || {
            while began.elapsed() < WHOLE * 3 && slow.write_all(b"x").is_ok() {
                std::thread::sleep(Duration::from_millis(500));
            }
            let mut reply = String::new();
            let _ = slow.read_to_string(&mut reply);
            began.elapsed()
        });
        std::thread::sleep(Duration::from_millis(300));
        let mut s = TcpStream::connect(("127.0.0.1", stand.port)).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        s.write_all(b"GET /api/v1/pool/candidate HTTP/1.1\r\nhost: a\r\n\r\n").unwrap();
        let mut ok = String::new();
        let _ = s.read_to_string(&mut ok);
        assert!(ok.starts_with("HTTP/1.1 200"), "{ok}");
        assert!(began.elapsed() < WHOLE, "answered while the stranger was still sending");
        let cut = dripping.join().unwrap();
        assert!(cut < WHOLE * 3, "the stranger was cut at {cut:?}");
        done(&[&lab]);
    }

    #[test]
    fn one_address_has_only_its_share_of_the_doors() {
        let mut doors = Doors::default();
        let (a, b): (IpAddr, IpAddr) = ("10.0.0.1".parse().unwrap(), "10.0.0.2".parse().unwrap());
        assert!((0..PER_PEER).all(|_| doors.enter(a)));
        assert!(!doors.enter(a));
        assert!(doors.enter(b));
        doors.leave(a);
        assert!(doors.enter(a));
        for n in 0..AT_ONCE as u32 {
            doors.enter(IpAddr::from((0x0b00_0000 + n).to_be_bytes()));
        }
        assert!(!doors.enter("10.9.9.9".parse().unwrap()), "no more than AT_ONCE in all");
        (0..PER_PEER).for_each(|_| doors.leave(a));
        assert!(!doors.open.contains_key(&a));
    }

    #[test]
    fn a_machine_stands_only_when_the_pool_said_it_may() {
        let (lab, joined) = a_machine("may", 1, 5);
        let me = Identity::load_or_create(&lab).unwrap();
        let made = offer(&lab, &joined, &me, NOW).unwrap();
        assert_eq!((made.term, made.replica), (4, (3, 9)));
        // The pool's word run out.
        assert!(offer(&lab, &joined, &me, NOW + 8 * 86_400).unwrap_err().contains("run out"));
        // A machine the pool gave no word.
        let (other, _) = a_machine("may-not", 2, 5);
        let them = Identity::load_or_create(&other).unwrap();
        assert!(offer(&other, &joined, &them, NOW).unwrap_err().contains("never said this machine may"));
        // The machine that made the pool does not stand against itself.
        std::fs::create_dir_all(lab.join("coordinator")).unwrap();
        std::fs::write(lab.join("coordinator/pool.key"), [0u8; 32]).unwrap();
        assert!(offer(&lab, &joined, &me, NOW).unwrap_err().contains("made the pool"));
        done(&[&lab, &other]);
    }

    /// A watch on loopback address `host` that records being told to
    /// coordinate instead of starting anything.
    fn a_watch(home: &Path, host: &str) -> (Watch, Arc<AtomicBool>) {
        let launched = Arc::new(AtomicBool::new(false));
        let told = Arc::clone(&launched);
        let mut watch = Watch::new(home);
        watch.host = host.into();
        watch.follow = |_| true;
        watch.ready = |_, _| Ok(PathBuf::new());
        watch.launch = Box::new(move |_, _| {
            told.store(true, Ordering::Relaxed);
            Ok(())
        });
        (watch, launched)
    }

    fn a_free_port() -> u16 {
        TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
    }

    #[test]
    fn a_machine_the_pool_said_may_coordinate_builds_the_runtime_while_the_pool_answers() {
        static BUILT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let (home, _) = a_machine("runtime", 1, 1);
        let (mut watch, _) = a_watch(&home, "127.0.0.1");
        watch.ready = |_, pool| {
            assert_eq!(pool, Some("https://10.0.0.5:47616"));
            BUILT.fetch_add(1, Ordering::Relaxed);
            Ok(PathBuf::from("/py"))
        };
        watch.pool = "https://10.0.0.5:47616".into();
        // Silent heartbeats build nothing: the network may be what went.
        watch.beat(false);
        assert_eq!(BUILT.load(Ordering::Relaxed), 0);
        watch.beat(true);
        watch.building.take().unwrap().join().unwrap().unwrap();
        assert_eq!(BUILT.load(Ordering::Relaxed), 1);
        // Once built it is not built again.
        watch.building = Some(std::thread::spawn(|| Ok(PathBuf::from("/py"))));
        while !watch.building.as_ref().unwrap().is_finished() {
            std::thread::yield_now();
        }
        watch.beat(true);
        watch.beat(true);
        assert_eq!((BUILT.load(Ordering::Relaxed), watch.runtime_next), (1, u64::MAX));
        // A machine the pool gave no word builds nothing.
        let (other, _) = a_machine("runtime-no-word", 2, 5);
        let (mut theirs, _) = a_watch(&other, "127.0.0.1");
        theirs.ready = |_, _| panic!("built on a machine with no word");
        theirs.beat(true);
        assert!(theirs.building.is_none());
        done(&[&home, &other]);
    }

    #[test]
    fn three_silent_heartbeats_stand_a_fourth_votes_and_the_elected_machine_coordinates() {
        // A pool of one machine besides its maker: its own ballot elects it.
        let (home, mut joined) = a_machine("watch", 1, 1);
        joined.bases = vec![format!("http://127.0.0.1:{}", a_free_port())];
        crate::pool::save(&home, &joined).unwrap();
        let me = Identity::load_or_create(&home).unwrap();
        let (mut watch, launched) = a_watch(&home, "127.0.0.1");
        watch.beat(false);
        watch.beat(false);
        assert!(watch.stand.is_none());
        watch.beat(false);
        assert!(watch.stand.is_some() && last(&home).is_none());
        watch.beat(false);
        assert_eq!(last(&home), Some(Cast { term: 4, candidate: me.device_id.clone() }));
        // Elected: told to coordinate, off the port, and the claim is the
        // one a takeover starts with.
        assert!(launched.load(Ordering::Relaxed) && watch.stand.is_none() && watch.coordinating);
        let (claim, counted) = won(&home, &joined, &me, crate::status::now()).unwrap();
        assert_eq!((counted.votes, counted.of, claim.term), (1, 1, 4));
        let (taken, _) = takeover::claim(&home, &joined, &me, crate::status::now()).unwrap();
        assert_eq!(taken.ballots.len(), 1);
        // It goes on being told to at every heartbeat, which is what starts
        // a coordinator that stopped again.
        launched.store(false, Ordering::Relaxed);
        watch.beat(false);
        assert!(launched.load(Ordering::Relaxed) && watch.stand.is_none());
        // The pool answers: no claim left over, and the ballot stays given.
        watch.beat(true);
        assert!(!elected_file(&home).exists() && last(&home).is_some());
        done(&[&home]);
    }

    /// Point `home`'s roster at where its machines answer, as this machine
    /// sees them, and give machine 2 the pool's word too.
    fn rewire(home: &Path, addr_of: impl Fn(&str) -> &'static str) -> (String, String) {
        let cases: Value = serde_json::from_str(include_str!("../../daemon/election.json")).unwrap();
        let word = cases["cases"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["name"] == "the pool's word about another machine")
            .map(|c| c["claim"]["statement"].clone())
            .unwrap();
        let second = word["device_id"].as_str().unwrap().to_string();
        let file = takeover::replica(home).join("roster.json");
        let mut held: Value = serde_json::from_slice(&std::fs::read(&file).unwrap()).unwrap();
        let mut first = String::new();
        for row in held["roster"].as_array_mut().unwrap() {
            let id = row["id"].as_str().unwrap().to_string();
            let who = if row["node_id"] == "lab" {
                first = id.clone();
                "first"
            } else if id == second {
                row["may_coordinate"] = word.clone();
                row["node_id"] = "second".into();
                "second"
            } else {
                "other"
            };
            if who == "second" {
                // It reports no interfaces of its own, as a machine whose
                // interfaces the worker cannot tell apart does: it is found
                // at the address the pool saw it at.
                row["addrs"] = json!([]);
                row["host"] = addr_of(who).into();
            } else {
                row["addrs"] = json!([addr_of(who)]);
            }
        }
        std::fs::write(&file, held.to_string()).unwrap();
        (first, second)
    }

    #[test]
    fn two_candidates_with_half_each_end_with_one_the_room_can_reach() {
        // Four machines. The first two may coordinate; the best of them is
        // reached by half the room only, so each holds two ballots of four.
        const NOWHERE: &str = "127.0.0.9";
        // Linux answers on all of 127/8; a Mac on 127.0.0.1 alone, unless
        // aliased as ci.yml does. A MacBook without them failed here with an
        // assertion that said nothing about why (2026-11-07).
        if std::net::TcpListener::bind("127.0.0.2:0").is_err() {
            eprintln!("skipped: 127.0.0.2 is not on this loopback; `sudo ifconfig lo0 alias 127.0.0.2 up` adds it");
            return;
        }
        let port = a_free_port();
        let homes: Vec<PathBuf> = (1u8..=4).map(|k| a_machine("split", k, 4).0).collect();
        let mut joined = a_machine("split", 1, 4).1;
        joined.bases = vec![format!("http://127.0.0.1:{port}")];
        let mut ids = (String::new(), String::new());
        for (i, home) in homes.iter().enumerate() {
            crate::pool::save(home, &joined).unwrap();
            // Machines 2 and 4 cannot dial the first; everybody can dial the second.
            let blind = i % 2 == 1;
            ids = rewire(home, move |who| match who {
                "first" if blind => NOWHERE,
                "first" => "127.0.0.1",
                "second" => "127.0.0.2",
                _ => NOWHERE,
            });
        }
        let me: Vec<Identity> = homes.iter().map(|h| Identity::load_or_create(h).unwrap()).collect();
        assert_eq!((&me[0].device_id, &me[1].device_id), (&ids.0, &ids.1));
        let (mut first, first_runs) = a_watch(&homes[0], "127.0.0.1");
        let (mut second, second_runs) = a_watch(&homes[1], "127.0.0.2");
        let now = crate::status::now();
        let beat = |first: &mut Watch, second: &mut Watch| {
            first.beat(false);
            second.beat(false);
            for i in [2, 3] {
                vote(&homes[i], &joined, &me[i], port, now);
            }
        };
        let votes = |w: &Watch| w.stand.as_ref().map(|s| s.floor.lock().unwrap().ballots.len());
        for _ in 0..5 {
            beat(&mut first, &mut second);
        }
        // Standing since the third heartbeat, voted for since the fourth.
        assert_eq!((votes(&first), votes(&second)), (Some(2), Some(2)));
        assert_eq!(last(&homes[2]), Some(Cast { term: 4, candidate: ids.0.clone() }));
        assert_eq!(last(&homes[3]), Some(Cast { term: 4, candidate: ids.1.clone() }));
        // A minute of that, and the first makes way for the one it can see.
        beat(&mut first, &mut second);
        assert!(first.stand.is_none() && first.aside);
        assert_eq!(second.stand.as_ref().map(Stand::term), Some(4));
        // The second, with nobody else standing, asks again at the next term,
        // where every machine has a ballot to give.
        beat(&mut first, &mut second);
        assert_eq!((second.stand.as_ref().map(Stand::term), votes(&second)), (Some(5), Some(2)));
        beat(&mut first, &mut second);
        beat(&mut first, &mut second);
        assert!(second_runs.load(Ordering::Relaxed) && !first_runs.load(Ordering::Relaxed));
        let (claim, counted) = won(&homes[1], &joined, &me[1], now).unwrap();
        assert_eq!((claim.term, counted.votes, counted.of), (5, 4, 4));
        // Nobody gave two ballots at one term to get here.
        assert_eq!(last(&homes[0]), Some(Cast { term: 5, candidate: ids.1.clone() }));
        done(&homes.iter().map(PathBuf::as_path).collect::<Vec<_>>());
    }
}
