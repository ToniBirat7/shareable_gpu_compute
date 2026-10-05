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
/// the roster this machine keeps: `(place, of)`, with place counted from 1,
/// or `None` for the place when it could not. `None` altogether when no
/// roster is held yet.
pub fn place(roster_file: &std::path::Path, node_id: &str) -> Option<(Option<usize>, usize)> {
    #[derive(Deserialize)]
    struct Held {
        roster: Vec<Entry>,
    }
    let held: Held = serde_json::from_slice(&std::fs::read(roster_file).ok()?).ok()?;
    let order = rank(&held.roster);
    let mine = held.roster.iter().find(|e| e.node_id == node_id)?;
    Some((order.iter().position(|id| *id == mine.id).map(|i| i + 1), order.len()))
}

#[cfg(test)]
mod tests {
    use super::*;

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
        assert_eq!(place(&file, "lab"), None);
        std::fs::write(&file, r#"{"roster": [
            {"id": "d1", "node_id": "laptop", "tier": 2, "dialable": true, "free_gb": 50, "replica": [1, 3]},
            {"id": "d2", "node_id": "lab", "tier": 1, "wired": true, "dialable": true, "free_gb": 50, "replica": [1, 3]},
            {"id": "d3", "node_id": "closed", "tier": 1, "dialable": false, "free_gb": 50, "replica": [1, 3]}
        ], "order": ["never read: each machine works the order out itself"]}"#).unwrap();
        assert_eq!(place(&file, "lab"), Some((Some(1), 2)));
        assert_eq!(place(&file, "laptop"), Some((Some(2), 2)));
        assert_eq!(place(&file, "closed"), Some((None, 2)));
        assert_eq!(place(&file, "not in it"), None);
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
