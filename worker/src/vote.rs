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
//! A candidate that holds the ballots of more than half the roster the pool
//! signed writes the claim (`elected.json`), which is what `coordinator
//! takeover` on that machine starts with, and what every other machine then
//! follows. Starting by itself on that claim is the next step and is not here.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::election::{self, Ballot, Claim, Roster, Tally};
use crate::identity::Identity;
use crate::pool::{Joined, Statement};
use crate::takeover;

/// Heartbeats unanswered before a machine takes the coordinator for gone.
pub const NOTICE: u32 = 3;
/// A ballot and a roster are a few hundred bytes a machine.
const MAX_BODY: usize = 256 * 1024;
const MAX_HEAD: usize = 8 * 1024;
const PATIENCE: Duration = Duration::from_secs(3);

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
fn request(stream: &mut TcpStream) -> Option<(String, String, Vec<u8>)> {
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

fn serve(mut stream: TcpStream, floor: &Mutex<Floor>) {
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_read_timeout(Some(PATIENCE));
    let _ = stream.set_write_timeout(Some(PATIENCE));
    let (status, reply) = match request(&mut stream) {
        Some((method, path, body)) => answer(floor, &method, &path, &body, crate::status::now()),
        None => (400, json!({"detail": "that is not a request this machine reads"})),
    };
    let text = reply.to_string();
    let _ = write!(
        stream,
        "HTTP/1.1 {status} -\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{text}",
        text.len()
    );
}

/// A machine standing: answering on the pool's port until it is dropped.
pub struct Stand {
    pub floor: Arc<Mutex<Floor>>,
    pub port: u16,
    stop: Arc<AtomicBool>,
    told: bool,
}

impl Stand {
    /// Start answering on `port` (0 takes any, for the tests). `yields` is
    /// asked between requests: a person's `takeover` on this machine needs
    /// the port this is holding.
    pub fn open(floor: Floor, port: u16, yields: impl Fn() -> bool + Send + 'static) -> Result<Self, String> {
        let listener = TcpListener::bind(("0.0.0.0", port)).map_err(|e| format!("port {port}: {e}"))?;
        listener.set_nonblocking(true).map_err(|e| e.to_string())?;
        let port = listener.local_addr().map_err(|e| e.to_string())?.port();
        let floor = Arc::new(Mutex::new(floor));
        let stop = Arc::new(AtomicBool::new(false));
        let (held, stopped) = (Arc::clone(&floor), Arc::clone(&stop));
        std::thread::spawn(move || {
            while !stopped.load(Ordering::Relaxed) && !yields() {
                match listener.accept() {
                    // One at a time: a room of machines asks a few times a minute.
                    Ok((stream, _)) => serve(stream, &held),
                    Err(_) => std::thread::sleep(Duration::from_millis(200)),
                }
            }
        });
        Ok(Self { floor, port, stop, told: false })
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
    let reply: Value = http.get(format!("{base}/api/v1/pool/candidate")).send().ok()?.json().ok()?;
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
        return Err(format!("its copy of the pool's state ({:?}) is older than this machine's ({mine:?})", offer.replica));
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

/// Give this machine's ballot to the best candidate it can dial, on `port`.
/// Returns who, and how that machine now counts. `None` when nobody it can
/// reach is standing, or none it may vote for.
pub fn vote(home: &Path, joined: &Joined, me: &Identity, port: u16, now: u64) -> Option<(String, Value)> {
    let held = takeover::held(home)?;
    let http = crate::pool::http().ok()?;
    let order = crate::succession::rank(&held.roster);
    for id in &order {
        let entry = held.roster.iter().find(|e| e.id == *id)?;
        // Its own interfaces first on its own machine, as when following.
        let own = (entry.id == me.device_id).then(|| "127.0.0.1".to_string());
        for addr in own.iter().chain(&entry.addrs) {
            let base = crate::pool::base_of(addr, port);
            let Some(offer) = standing(&http, &base) else { continue };
            if let Err(why) = acceptable(home, joined, id, &offer, now) {
                println!("  {} is standing at {base}, and gets no ballot from here: {why}", entry.node_id);
                break;
            }
            let ballot = match give(home, me, &joined.pool_id, offer.term, id) {
                Ok(ballot) => ballot,
                Err(why) => {
                    warn!("  no ballot: {why}");
                    return None;
                }
            };
            let sent = http
                .post(format!("{base}/api/v1/pool/ballot"))
                .json(&json!({"ballot": ballot, "roster": held.word}))
                .send()
                .ok()
                .and_then(|r| r.json::<Value>().ok());
            match sent {
                Some(counted) if counted["votes"].is_u64() => return Some((entry.node_id.clone(), counted)),
                Some(refused) => warn!("  {} refused this machine's ballot: {}", entry.node_id, refused["detail"]),
                None => warn!("  {} stopped answering before it took this machine's ballot", entry.node_id),
            }
            // The ballot is given whether or not it arrived; the next
            // heartbeat sends the same one again.
            return None;
        }
    }
    None
}

/// The claim this machine was elected with, when it holds one that still
/// counts: its own, by a majority, at a term after its copy's.
pub fn won(home: &Path, joined: &Joined, me: &Identity, now: u64) -> Option<(Claim, Tally)> {
    let claim: Claim = serde_json::from_slice(&std::fs::read(elected_file(home)).ok()?).ok()?;
    let counted = election::tally(&joined.pool_id, &claim, now, 0).ok()?;
    (counted.elected() && counted.device_id == me.device_id && counted.term > copy(home).0.max(joined.term))
        .then_some((claim, counted))
}

/// One machine's part in a vote, driven by its heartbeats.
pub struct Watch {
    home: PathBuf,
    silent: u32,
    stand: Option<Stand>,
    /// Why it does not stand, said once a silence.
    sat_out: bool,
}

impl Watch {
    pub fn new(home: &Path) -> Self {
        Self { home: home.to_path_buf(), silent: 0, stand: None, sat_out: false }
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
            (self.silent, self.sat_out) = (0, false);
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
        if self.stand.is_none() && !self.sat_out {
            self.stand = self.stand_up(&joined, &me, port, now);
            self.sat_out = self.stand.is_none();
        }
        // One heartbeat after noticing, so whoever can stand is standing.
        if self.silent > NOTICE {
            if let Some((who, counted)) = vote(&self.home, &joined, &me, port, now) {
                println!(
                    "  this machine's ballot is with {who}: {} of {} at term {}",
                    counted["votes"], counted["of"], counted["term"]
                );
            }
        }
        self.settle(now);
    }

    fn stand_up(&self, joined: &Joined, me: &Identity, port: u16, now: u64) -> Option<Stand> {
        let silent_s = u64::from(self.silent) * crate::client::HEARTBEAT_INTERVAL.as_secs();
        let offer = match offer(&self.home, joined, me, now) {
            Ok(offer) => offer,
            Err(why) => {
                println!("  the pool has not answered for {silent_s}s. This machine does not stand to coordinate it: {why}");
                return None;
            }
        };
        let term = offer.term;
        let home = self.home.clone();
        match Stand::open(Floor::new(&joined.pool_id, offer), port, move || takeover::took_over(&home)) {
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

    /// Write the claim down the moment it is a majority's.
    fn settle(&mut self, now: u64) {
        let Some(stand) = self.stand.as_mut().filter(|s| !s.told) else { return };
        let Ok(floor) = stand.floor.lock() else { return };
        let Ok(counted) = floor.count(now) else { return };
        if !counted.elected() {
            return;
        }
        let file = elected_file(&self.home);
        let temp = file.with_extension("json.part");
        let kept = serde_json::to_vec_pretty(&floor.claim())
            .map_err(|e| e.to_string())
            .and_then(|text| std::fs::write(&temp, text).map_err(|e| e.to_string()))
            .and_then(|_| std::fs::rename(&temp, &file).map_err(|e| e.to_string()));
        drop(floor);
        match kept {
            Ok(()) => {
                stand.told = true;
                println!(
                    "  elected: {} of {} machine(s) in the pool's roster chose this one, at term {}.\n  \
                     It does not start coordinating by itself yet: `dscp coordinator takeover` here does, \
                     and every other machine follows it.",
                    counted.votes, counted.of, counted.term
                );
            }
            Err(why) => warn!("  elected, and the claim could not be written: {why}"),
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
        let stand = Stand::open(floor_of(&lab, &joined), 0, || false).unwrap();
        let homes: Vec<PathBuf> = [2u8, 3].iter().map(|k| a_machine("voter", *k, 5).0).collect();
        let mut counts = Vec::new();
        for home in std::iter::once(&lab).chain(&homes) {
            let me = Identity::load_or_create(home).unwrap();
            let (who, counted) = vote(home, &joined, &me, stand.port, NOW).unwrap();
            assert_eq!(who, "lab");
            counts.push((counted["votes"].as_u64().unwrap(), counted["elected"].as_bool().unwrap()));
            // Sent again at the next heartbeat, it is the same ballot and one vote.
            let again = vote(home, &joined, &me, stand.port, NOW).unwrap().1;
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
        let stand = Stand::open(floor_of(&lab, &joined), 0, || false).unwrap();
        // A candidate whose copy is older than the voter's has forgotten
        // what the voter remembers.
        std::fs::write(takeover::replica(&voter).join("replica.json"), r#"{"term": 3, "seq": 10}"#).unwrap();
        assert!(vote(&voter, &joined, &me, stand.port, NOW).is_none());
        assert_eq!(last(&voter), None);
        std::fs::write(takeover::replica(&voter).join("replica.json"), r#"{"term": 3, "seq": 9}"#).unwrap();
        // A term the voter has moved past, or gave to another machine.
        let later = Joined { term: 4, ..joined.clone() };
        assert!(vote(&voter, &later, &me, stand.port, NOW).is_none());
        give(&voter, &me, &joined.pool_id, 4, "another").unwrap();
        assert!(vote(&voter, &joined, &me, stand.port, NOW).is_none());
        assert_eq!(stand.floor.lock().unwrap().ballots.len(), 0);
        // Nobody standing where the roster says to look.
        let port = stand.port;
        drop(stand);
        std::thread::sleep(Duration::from_millis(500));
        std::fs::remove_file(cast_file(&voter)).unwrap();
        assert!(vote(&voter, &joined, &me, port, NOW).is_none());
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
        let stand = Stand::open(floor_of(&lab, &joined), 0, || false).unwrap();
        let send = |bytes: &[u8]| {
            let mut s = TcpStream::connect(("127.0.0.1", stand.port)).unwrap();
            s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
            s.write_all(bytes).unwrap();
            let mut reply = String::new();
            let _ = s.read_to_string(&mut reply);
            reply
        };
        assert!(send(b"\x16\x03\x01 not http at all\r\n\r\n").starts_with("HTTP/1.1 4"));
        assert!(send(b"POST /api/v1/pool/ballot HTTP/1.1\r\ncontent-length: 99999999\r\n\r\n").starts_with("HTTP/1.1 400"));
        assert!(send(b"POST /api/v1/pool/ballot HTTP/1.1\r\ncontent-length: many\r\n\r\n").starts_with("HTTP/1.1 400"));
        let _ = send(&[b'a'; 9_000]);
        // And it still answers the next machine that asks properly.
        let ok = send(b"GET /api/v1/pool/candidate?x=1 HTTP/1.1\r\nhost: a\r\n\r\n");
        assert!(ok.starts_with("HTTP/1.1 200") && ok.contains("\"votes\":0"), "{ok}");
        done(&[&lab]);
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

    #[test]
    fn three_silent_heartbeats_stand_a_fourth_votes_and_an_answer_ends_it() {
        // A pool of one machine besides its maker: its own ballot elects it.
        let (home, mut joined) = a_machine("watch", 1, 1);
        let probe = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = probe.local_addr().unwrap().port();
        drop(probe);
        joined.bases = vec![format!("http://127.0.0.1:{port}")];
        crate::pool::save(&home, &joined).unwrap();
        let me = Identity::load_or_create(&home).unwrap();
        let mut watch = Watch::new(&home);
        watch.beat(false);
        watch.beat(false);
        assert!(watch.stand.is_none());
        watch.beat(false);
        assert!(watch.stand.is_some() && last(&home).is_none());
        watch.beat(false);
        assert_eq!(last(&home), Some(Cast { term: 4, candidate: me.device_id.clone() }));
        // Elected, and the claim is where `takeover` reads it.
        let (claim, counted) = won(&home, &joined, &me, crate::status::now()).unwrap();
        assert_eq!((counted.votes, counted.of, claim.term), (1, 1, 4));
        let (taken, _) = takeover::claim(&home, &joined, &me, crate::status::now()).unwrap();
        assert_eq!(taken.ballots.len(), 1);
        // The pool answers: no candidate, no claim, and the ballot stays given.
        watch.beat(true);
        assert!(watch.stand.is_none() && !elected_file(&home).exists());
        assert!(last(&home).is_some());
        done(&[&home]);
    }
}
