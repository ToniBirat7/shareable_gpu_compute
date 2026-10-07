//! `coordinator takeover`: this machine in the pool's place (D37).
//!
//! The pool's coordinator is gone and a person at this machine says it
//! should stand in. Everything it needs is already here: the copy of the
//! pool's state every machine keeps (`data/replica/`), the roster the pool
//! signed, and the pool's word that this machine may. This puts the copy
//! where a coordinator keeps its database, writes the claim other machines
//! will check (`election.rs`), and starts the coordinator on it.
//!
//! One machine's ballot is a majority only of a pool of one. With more, this
//! is a person breaking the tie, and it says so: a machine nobody is sitting
//! at follows an elected coordinator, and this one only where it was told to.
//!
//! What it cannot do is in `daemon/models/election.py` (`Regent`): it holds
//! its own key and not the pool's, so it invites nobody.

use std::path::{Path, PathBuf};

use serde::Deserialize;

use crate::election::{self, Claim, Tally};
use crate::identity::Identity;
use crate::pool::Joined;
use crate::succession::Entry;

/// The roster this machine keeps (`Client::keep_roster`).
#[derive(Deserialize)]
pub struct Held {
    pub roster: Vec<Entry>,
    /// The pool's signature over who is in it. Absent in a roster kept from
    /// a pool older than the vote.
    #[serde(default)]
    pub word: Option<election::Roster>,
}

pub fn replica(home: &Path) -> PathBuf {
    home.join("data").join("replica")
}

pub fn held(home: &Path) -> Option<Held> {
    serde_json::from_slice(&std::fs::read(replica(home).join("roster.json")).ok()?).ok()
}

const NO_COPY: &str = "this machine holds no copy of the pool's state yet. It keeps one from \
                       its first heartbeat as a machine of the pool: run `dscp agent` first.";

/// The pool's word that this machine may coordinate it, and the roster the
/// pool signed, from what this machine keeps. Neither is checked here.
pub fn word(home: &Path, me: &Identity) -> Result<(crate::pool::Statement, election::Roster), String> {
    if crate::vote::copy(home).0 == 0 || !replica(home).join("orchestrator.db").is_file() {
        return Err(NO_COPY.into());
    }
    let held = held(home).ok_or(NO_COPY)?;
    let roster = held.word.ok_or(
        "the roster this machine keeps is not signed by the pool, so nobody could check a claim \
         against it. The pool's coordinator was older than this version.",
    )?;
    let statement = held
        .roster
        .iter()
        .find(|e| e.id == me.device_id)
        .and_then(|e| e.may_coordinate.clone())
        .ok_or(
            "the pool never said this machine may coordinate it. It says so of a machine with a \
             port the pool could open, a copy of its state, and 5 GB free: see `dscp status`.",
        )?;
    Ok((statement, roster))
}

/// What this machine would show to coordinate its pool, and how that counts:
/// the claim the other machines elected it with when they did (`vote.rs`),
/// and otherwise its own ballot and nobody else's, at the next term.
pub fn claim(home: &Path, joined: &Joined, me: &Identity, now: u64) -> Result<(Claim, Tally), String> {
    if let Some(elected) = crate::vote::won(home, joined, me, now) {
        return Ok(elected);
    }
    let (statement, roster) = word(home, me)?;
    let term = crate::vote::next_term(home, joined, &me.device_id);
    // The same record a vote keeps: one ballot a term, a person's or not.
    let ballots = vec![crate::vote::give(home, me, &joined.pool_id, term, &me.device_id)?];
    let claim = Claim { term, statement, roster, ballots };
    let counted = election::tally(&joined.pool_id, &claim, now, 0)
        .map_err(|why| format!("this machine cannot take the pool over: {why}"))?;
    Ok((claim, counted))
}

fn copy_tree(from: &Path, to: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(to)?;
    for entry in std::fs::read_dir(from)? {
        let entry = entry?;
        let dest = to.join(entry.file_name());
        if entry.file_type()?.is_dir() {
            copy_tree(&entry.path(), &dest)?;
        } else {
            std::fs::copy(entry.path(), &dest)?;
        }
    }
    Ok(())
}

/// Put the copy where a coordinator keeps its database, and the claim beside
/// the coordinator's own files.
///
/// The claim first and the database last, renamed into place: the two
/// together are what says this machine took over, so a start that finds both
/// goes on from the database it has been writing and never back to the copy.
fn install(home: &Path, claim: &Claim) -> Result<(), String> {
    let said = |what: &Path, e: std::io::Error| format!("{}: {e}", what.display());
    let from = replica(home);
    let data = home.join("data");
    let own = crate::coordinator::dir(home);
    std::fs::create_dir_all(&own).map_err(|e| said(&own, e))?;
    let text = serde_json::to_vec_pretty(claim).map_err(|e| e.to_string())?;
    std::fs::write(own.join("claim.json"), text).map_err(|e| said(&own.join("claim.json"), e))?;
    std::fs::copy(from.join("roster.json"), own.join("roster.json")).map_err(|e| said(&own.join("roster.json"), e))?;
    for files in ["shards", "datasets"] {
        if from.join(files).is_dir() {
            copy_tree(&from.join(files), &data.join(files)).map_err(|e| said(&data.join(files), e))?;
        }
    }
    let db = data.join("orchestrator.db");
    let staged = data.join("orchestrator.db.part");
    std::fs::copy(from.join("orchestrator.db"), &staged)
        .and_then(|_| std::fs::rename(&staged, &db))
        .map_err(|e| said(&db, e))
}

/// Whether this machine has already taken its pool over.
pub fn took_over(home: &Path) -> bool {
    crate::coordinator::dir(home).join("claim.json").is_file() && home.join("data/orchestrator.db").is_file()
}

/// The port a pool is known by, from the first address this machine has for it.
pub fn pool_port(joined: &Joined) -> Option<u16> {
    let base = joined.bases.first()?;
    base.rsplit_once(':')?.1.parse().ok()
}

/// Everything short of starting: checked, counted, and put in place.
pub fn prepare(home: &Path, joined: &Joined, now: u64) -> Result<Tally, String> {
    let own = crate::coordinator::dir(home);
    if own.join("pool.key").is_file() {
        return Err("this machine made a pool of its own; it has nothing to take over".into());
    }
    if home.join("data/orchestrator.db").is_file() && !own.join("claim.json").is_file() {
        return Err(format!(
            "{} is a coordinator's database already, and not one this machine took over with",
            home.join("data/orchestrator.db").display()
        ));
    }
    let me = Identity::load_or_create(home)?;
    let (claim, counted) = claim(home, joined, &me, now)?;
    install(home, &claim)?;
    Ok(counted)
}

/// `args` are the coordinator's own, as `dscp coordinator` takes them.
pub fn run(home: &Path, args: &[String]) -> Result<(), String> {
    let joined = crate::pool::load(home).ok_or("this machine has not joined a pool, so it has none to take over")?;
    let name = if joined.name.is_empty() { &joined.pool_id } else { &joined.name };
    if !took_over(home) {
        // A pool that still answers has a coordinator, whoever it is.
        if let Ok(base) = crate::pool::reachable(home, &joined) {
            return Err(format!("{name} is being coordinated, at {base}. There is nothing to take over."));
        }
        let counted = prepare(home, &joined, crate::status::now())?;
        println!("=== taking over {name} ===");
        println!("  term     : {}", counted.term);
        println!("  by       : {} of {} machine(s) in the pool's last roster", counted.votes, counted.of);
        if !counted.elected() {
            println!(
                "  That is a person's word and not a vote. This machine's own agent follows it;\n  \
                 another machine does when a person there runs: dscp follow {}",
                joined.node_id
            );
        }
        println!("  It runs the jobs and serves the pool. It cannot invite a machine: only the\n  \
                  machine that made the pool can.");
    }
    crate::coordinator::run(args)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A home that joined the fixture's pool as the machine whose key is 32
    /// bytes of `k`, holding a copy and the roster of `size` machines the
    /// pool signed. Machine 1 is the one the pool said may coordinate.
    pub(crate) fn a_machine(name: &str, k: u8, size: usize) -> (PathBuf, Joined) {
        let home = std::env::temp_dir().join(format!("dscp-takeover-{name}-{k}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&home);
        let cases: serde_json::Value =
            serde_json::from_str(include_str!("../../daemon/election.json")).unwrap();
        let pool_id = cases["pool_id"].as_str().unwrap().to_string();
        std::fs::create_dir_all(home.join("identity")).unwrap();
        std::fs::write(crate::identity::key_path(&home), [k; 32]).unwrap();
        let case = cases["cases"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["claim"]["roster"]["ids"].as_array().unwrap().len() == size && c["says"].is_null())
            .unwrap();
        let claim = &case["claim"];
        let lab = claim["statement"]["device_id"].as_str().unwrap();
        let dir = replica(&home);
        std::fs::create_dir_all(dir.join("shards/job-1")).unwrap();
        std::fs::write(dir.join("orchestrator.db"), b"the copy").unwrap();
        std::fs::write(dir.join("shards/job-1/adapter.safetensors"), b"weights").unwrap();
        std::fs::create_dir_all(dir.join("datasets")).unwrap();
        std::fs::write(dir.join("datasets/abc.jsonl"), b"{\"text\": \"a corpus\"}").unwrap();
        std::fs::write(dir.join("replica.json"), r#"{"term": 3, "seq": 9}"#).unwrap();
        let rows: Vec<serde_json::Value> = claim["roster"]["ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|id| {
                let mut row = serde_json::json!({
                    "id": id, "node_id": &id.as_str().unwrap()[..6], "dialable": true, "free_gb": 50,
                    "replica": [3, 9], "addrs": ["127.0.0.1"],
                });
                if id == lab {
                    row["node_id"] = "lab".into();
                    row["tier"] = 1.into();
                    row["may_coordinate"] = claim["statement"].clone();
                }
                row
            })
            .collect();
        let roster = serde_json::json!({"roster": rows, "word": claim["roster"]});
        std::fs::write(dir.join("roster.json"), roster.to_string()).unwrap();
        let joined = Joined {
            pool_id,
            name: "physics lab".into(),
            bases: vec!["http://192.168.10.5:47615".into()],
            sealed: vec![],
            node_id: "lab".into(),
            tier: 1,
            term: 0,
        };
        (home, joined)
    }

    /// The machine the pool said may coordinate, with `others` more in the
    /// roster, and a moment its word is good at.
    fn a_standby(name: &str, others: usize) -> (PathBuf, Joined, serde_json::Value) {
        let (home, joined) = a_machine(name, 1, others + 1);
        (home, joined, serde_json::json!(1_999_395_200u64))
    }

    #[test]
    fn one_machine_left_of_two_takes_over_by_a_persons_word() {
        let (home, joined, at) = a_standby("two", 1);
        let counted = prepare(&home, &joined, at.as_u64().unwrap()).unwrap();
        assert_eq!((counted.term, counted.votes, counted.of, counted.elected()), (4, 1, 2, false));
        // The copy is where a coordinator keeps its database, files and all,
        // and the copy this machine kept is still its copy.
        assert_eq!(std::fs::read(home.join("data/orchestrator.db")).unwrap(), b"the copy");
        assert_eq!(std::fs::read(home.join("data/shards/job-1/adapter.safetensors")).unwrap(), b"weights");
        assert_eq!(std::fs::read(home.join("data/datasets/abc.jsonl")).unwrap(), b"{\"text\": \"a corpus\"}");
        assert!(replica(&home).join("orchestrator.db").is_file());
        assert!(took_over(&home));
        // What it shows is what any machine of the pool can count.
        let shown: serde_json::Value =
            serde_json::from_slice(&std::fs::read(home.join("coordinator/claim.json")).unwrap()).unwrap();
        let again = election::read(&joined.pool_id, &shown, at.as_u64().unwrap(), 0).unwrap();
        assert_eq!(again, counted);
        assert!(home.join("coordinator/roster.json").is_file());
        assert_eq!(pool_port(&joined), Some(47615));
        std::fs::remove_dir_all(&home).unwrap();
    }

    #[test]
    fn a_machine_without_the_copy_the_roster_or_the_pools_word_takes_nothing() {
        let (home, joined, at) = a_standby("refused", 1);
        let at = at.as_u64().unwrap();
        let roster = replica(&home).join("roster.json");
        let kept = std::fs::read_to_string(&roster).unwrap();

        // The pool's word, run out.
        assert!(prepare(&home, &joined, at + 8 * 86_400).unwrap_err().contains("run out"));
        // A roster nobody signed.
        let mut bare: serde_json::Value = serde_json::from_str(&kept).unwrap();
        bare.as_object_mut().unwrap().remove("word");
        std::fs::write(&roster, bare.to_string()).unwrap();
        assert!(prepare(&home, &joined, at).unwrap_err().contains("not signed by the pool"));
        // A machine the pool said nothing of.
        let mut unsaid: serde_json::Value = serde_json::from_str(&kept).unwrap();
        for row in unsaid["roster"].as_array_mut().unwrap() {
            row.as_object_mut().unwrap().remove("may_coordinate");
        }
        std::fs::write(&roster, unsaid.to_string()).unwrap();
        assert!(prepare(&home, &joined, at).unwrap_err().contains("never said this machine may"));
        // No copy.
        std::fs::write(&roster, &kept).unwrap();
        std::fs::remove_file(replica(&home).join("orchestrator.db")).unwrap();
        assert!(prepare(&home, &joined, at).unwrap_err().contains("holds no copy"));
        // Nothing was put in place by any of those.
        assert!(!took_over(&home) && !home.join("data/orchestrator.db").exists());

        // A machine that made a pool, or already coordinates one.
        std::fs::write(replica(&home).join("orchestrator.db"), b"the copy").unwrap();
        std::fs::write(home.join("data/orchestrator.db"), b"its own").unwrap();
        assert!(prepare(&home, &joined, at).unwrap_err().contains("a coordinator's database already"));
        std::fs::create_dir_all(home.join("coordinator")).unwrap();
        std::fs::write(home.join("coordinator/pool.key"), [0u8; 32]).unwrap();
        assert!(prepare(&home, &joined, at).unwrap_err().contains("made a pool of its own"));
        assert_eq!(std::fs::read(home.join("data/orchestrator.db")).unwrap(), b"its own");
        std::fs::remove_dir_all(&home).unwrap();
    }
}
