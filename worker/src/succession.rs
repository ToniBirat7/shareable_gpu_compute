//! Who should coordinate, if the coordinator were gone (D37).
//!
//! Every machine votes for the best candidate it can dial, and "best" has to
//! be the same answer on every machine or a vote is a coin. So it is a rule
//! over facts every machine holds in its copy of the pool's state. The
//! coordinator computes the same rule (`daemon/models/succession.py`), and
//! `daemon/succession.json` is the cases both are held to.
//!
//! Whether this machine can dial a candidate is not here: that is what makes
//! it a vote. The voter takes the first in this order that it can reach.

use serde::Deserialize;

/// Room for the database, its copies and the files a standby holds (D39).
const MIN_FREE_GB: f64 = 5.0;
/// Two machines booted in the same hour have been up equally long.
const UPTIME_GRAIN_S: u64 = 3600;

/// One machine, as the pool's state describes it.
#[derive(Debug, Clone, Deserialize)]
pub struct Entry {
    pub id: String,
    /// The name the pool shows it by.
    #[serde(default)]
    pub node_id: String,
    #[serde(default = "contributor")]
    pub tier: u8,
    #[serde(default)]
    pub wired: bool,
    #[serde(default)]
    pub battery: bool,
    /// `None` is a machine the pool never managed to test.
    #[serde(default)]
    pub dialable: Option<bool>,
    #[serde(default)]
    pub free_gb: f64,
    /// The copy of the pool's state it holds: a term, and a sequence in it.
    #[serde(default)]
    pub replica: (u64, u64),
    #[serde(default)]
    pub boot_at: u64,
    /// The pool's word that this machine may coordinate it. A row without
    /// one is a machine that says it could; the word is the pool's to give.
    #[serde(default)]
    pub may_coordinate: Option<crate::pool::Statement>,
    /// Where the others would find it, if it were the one.
    #[serde(default)]
    pub addrs: Vec<String>,
    /// The address the pool saw it at. A machine whose interfaces the worker
    /// does not tell apart reports no `addrs`, and this is then all there is.
    #[serde(default)]
    pub host: String,
}

impl Entry {
    /// Every address to try it at: its own first, then the one the pool saw,
    /// each once. The coordinator asks in the same order (`election.moved_on`).
    pub fn places(&self) -> Vec<&str> {
        let mut out: Vec<&str> = Vec::new();
        for a in self.addrs.iter().map(String::as_str).chain(std::iter::once(self.host.as_str())) {
            if !a.is_empty() && !out.contains(&a) {
                out.push(a);
            }
        }
        out
    }
}

/// Where a machine stands among those that could coordinate.
#[derive(Debug, PartialEq)]
pub struct Place {
    /// Counted from 1. `None` when it could not coordinate at all.
    pub place: Option<usize>,
    pub of: usize,
    /// Until when the pool's word that it may is good, when it has one that
    /// verifies against the pool it joined.
    pub word_until: Option<u64>,
}

fn contributor() -> u8 {
    2
}

/// Whether this machine could coordinate at all: reachable, which only a
/// dial-back that succeeded shows; holding a copy; with room to keep one.
pub fn able(e: &Entry) -> bool {
    e.dialable == Some(true) && e.free_gb >= MIN_FREE_GB && e.replica > (0, 0)
}

/// The ids of the machines that could coordinate, best first.
pub fn rank(roster: &[Entry]) -> Vec<String> {
    let mut can: Vec<&Entry> = roster.iter().filter(|e| able(e)).collect();
    can.sort_by_key(|e| {
        (
            // An anchor is a machine its owner said stays on (D16).
            e.tier != 1,
            // The coordinator is the hub of every outer sync.
            !e.wired,
            // A battery is a lid that closes.
            e.battery,
            // The winner must not have forgotten what the others remember.
            std::cmp::Reverse(e.replica),
            // Up longest is likeliest to stay up.
            e.boot_at / UPTIME_GRAIN_S,
            e.id.clone(),
        )
    });
    can.into_iter().map(|e| e.id.clone()).collect()
}

/// Where `node_id` stands among the machines that could coordinate, from
/// the roster this machine keeps. `None` when no roster is held yet, or this
/// machine is not in it.
pub fn place(roster_file: &std::path::Path, node_id: &str, pool_id: &str, now: u64) -> Option<Place> {
    #[derive(Deserialize)]
    struct Held {
        roster: Vec<Entry>,
    }
    let held: Held = serde_json::from_slice(&std::fs::read(roster_file).ok()?).ok()?;
    let order = rank(&held.roster);
    let mine = held.roster.iter().find(|e| e.node_id == node_id)?;
    let word_until = mine
        .may_coordinate
        .as_ref()
        .filter(|s| s.device_id == mine.id && crate::pool::verify_statement(pool_id, s, now).is_ok())
        .map(|s| s.expires);
    Some(Place {
        place: order.iter().position(|id| *id == mine.id).map(|i| i + 1),
        of: order.len(),
        word_until,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_machine_is_tried_at_its_own_addresses_then_where_the_pool_saw_it() {
        let row = |addrs: &[&str], host: &str| -> Entry {
            serde_json::from_value(serde_json::json!({"id": "x", "addrs": addrs, "host": host})).unwrap()
        };
        assert_eq!(row(&["10.0.0.5", "fe80::1"], "10.0.0.5").places(), ["10.0.0.5", "fe80::1"]);
        assert_eq!(row(&[], "10.77.0.11").places(), ["10.77.0.11"]);
        assert_eq!(row(&["10.0.0.5"], "").places(), ["10.0.0.5"]);
        // A row from before `host` was read has none.
        let old: Entry = serde_json::from_value(serde_json::json!({"id": "x"})).unwrap();
        assert!(old.places().is_empty());
    }

    #[derive(Deserialize)]
    struct Case {
        name: String,
        roster: Vec<Entry>,
        order: Vec<String>,
        unable: Vec<String>,
    }

    #[derive(Deserialize)]
    struct Cases {
        cases: Vec<Case>,
    }

    #[test]
    fn a_machine_reads_its_place_from_the_roster_it_keeps() {
        let dir = std::env::temp_dir().join(format!("dscp-roster-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("roster.json");
        let made: serde_json::Value = serde_json::from_str(include_str!("../coord.selftest.json")).unwrap();
        let (pool, word) = (made["pool_id"].as_str().unwrap(), &made["statement"]);
        let until = word["expires"].as_u64().unwrap();
        let place = |file: &std::path::Path, node: &str| super::place(file, node, pool, until - 1);
        assert_eq!(place(&file, "lab"), None);
        // `lab` holds the pool's word. `laptop` holds the same word, which
        // is about another machine and so is not a word about it.
        let roster = serde_json::json!({"roster": [
            {"id": "d1", "node_id": "laptop", "tier": 2, "dialable": true, "free_gb": 50, "replica": [1, 3],
             "may_coordinate": word},
            {"id": word["device_id"], "node_id": "lab", "tier": 1, "wired": true, "dialable": true,
             "free_gb": 50, "replica": [1, 3], "may_coordinate": word},
            {"id": "d3", "node_id": "closed", "tier": 1, "dialable": false, "free_gb": 50, "replica": [1, 3]}
        ], "order": ["never read: each machine works the order out itself"]});
        std::fs::write(&file, roster.to_string()).unwrap();
        assert_eq!(place(&file, "lab"), Some(Place { place: Some(1), of: 2, word_until: Some(until) }));
        assert_eq!(place(&file, "laptop"), Some(Place { place: Some(2), of: 2, word_until: None }));
        assert_eq!(place(&file, "closed"), Some(Place { place: None, of: 2, word_until: None }));
        assert_eq!(place(&file, "not in it"), None);
        // Run out, or read by a machine of another pool: no word.
        assert_eq!(super::place(&file, "lab", pool, until).unwrap().word_until, None);
        assert_eq!(super::place(&file, "lab", "another-pool", until - 1).unwrap().word_until, None);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_order_is_the_one_the_coordinator_computes() {
        let cases: Cases = serde_json::from_str(include_str!("../../daemon/succession.json")).unwrap();
        assert!(cases.cases.len() >= 5);
        for case in cases.cases {
            assert_eq!(rank(&case.roster), case.order, "{}", case.name);
            let mut unable: Vec<String> =
                case.roster.iter().filter(|e| !able(e)).map(|e| e.id.clone()).collect();
            unable.sort();
            assert_eq!(unable, case.unable, "{}", case.name);
            // In whatever order a machine read the roster out of its copy.
            let mut turned = case.roster.clone();
            turned.reverse();
            assert_eq!(rank(&turned), case.order, "{}", case.name);
        }
    }
}
