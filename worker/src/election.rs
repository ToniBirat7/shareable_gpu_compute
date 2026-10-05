//! What a machine shows to be believed when it takes a pool over (D37).
//!
//! The machine that made the pool holds its key; one that takes over does
//! not and never will. So it shows the pool's word that it may
//! (`pool::Statement`), the roster the pool signed, and one ballot a machine,
//! each signed with that machine's own key. Every part is checked against the
//! one fact this machine has held since it joined: the pool's id.
//!
//! A majority of the roster makes it elected. Fewer still verifies, and is
//! what a person's *Take over this pool* makes with one machine left;
//! `Tally::elected` says which.
//!
//! The same check is `daemon/models/election.py`, and `daemon/election.json`
//! is the cases both are held to.

use ed25519_dalek::{Signature, VerifyingKey};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::identity::{self, Identity};
use crate::pool::{verify_statement, Statement};

const ROSTER_PREFIX: &str = "DSCP-ROSTER-V1";
const BALLOT_PREFIX: &str = "DSCP-BALLOT-V1";

/// One machine's vote for one candidate at one term.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Ballot {
    pub term: u64,
    pub candidate: String,
    pub voter: String,
    pub voter_key: String,
    pub signature: String,
}

/// Who was in the pool at `made`, by the pool's own word.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Roster {
    pub pool_key: String,
    pub made: u64,
    pub ids: Vec<String>,
    pub signature: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Claim {
    pub term: u64,
    pub statement: Statement,
    pub roster: Roster,
    pub ballots: Vec<Ballot>,
}

/// A claim that verified: who, at which term, and by how many.
#[derive(Debug, PartialEq)]
pub struct Tally {
    pub term: u64,
    pub device_id: String,
    pub device_key: String,
    pub votes: usize,
    pub of: usize,
}

impl Tally {
    /// More than half of the roster. Half is not: two halves of a partition
    /// would each have it.
    pub fn elected(&self) -> bool {
        self.votes * 2 > self.of
    }
}

fn ballot_message(pool_id: &str, term: u64, candidate: &str, voter: &str) -> String {
    format!("{BALLOT_PREFIX}:{pool_id}:{term}:{candidate}:{voter}")
}

/// This machine's ballot for `candidate` at `term`.
pub fn ballot(me: &Identity, pool_id: &str, term: u64, candidate: &str) -> Ballot {
    Ballot {
        term,
        candidate: candidate.to_string(),
        voter: me.device_id.clone(),
        voter_key: me.public_key_hex(),
        signature: me.sign_hex(ballot_message(pool_id, term, candidate, &me.device_id).as_bytes()),
    }
}

fn key(hex: &str, what: &str) -> Result<[u8; 32], String> {
    hex::decode(hex)
        .ok()
        .and_then(|b| b.try_into().ok())
        .ok_or(format!("the claim is not one: {what} is not 32 bytes of hex"))
}

/// Did `key` sign `said`? A signature that is not hex is not a claim at all;
/// one of the wrong length is a signature that does not verify.
fn signed(key: &[u8; 32], signature: &str, said: &str) -> Result<bool, String> {
    let raw = hex::decode(signature).map_err(|_| "the claim is not one: a signature is not hex")?;
    let Ok(sig) = <[u8; 64]>::try_from(raw) else { return Ok(false) };
    Ok(VerifyingKey::from_bytes(key)
        .is_ok_and(|k| k.verify_strict(said.as_bytes(), &Signature::from_bytes(&sig)).is_ok()))
}

/// Is `roster` the word of the pool `pool_id` for who was in it?
pub fn verify_roster(pool_id: &str, roster: &Roster) -> Result<(), String> {
    let pool_key = key(&roster.pool_key, "the pool's key")?;
    if identity::device_id(&pool_key) != pool_id {
        return Err("the roster is another pool's".into());
    }
    let mut ids: Vec<&str> = roster.ids.iter().map(String::as_str).collect();
    ids.sort_unstable();
    if ids.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err("the roster names a machine twice".into());
    }
    let digest = hex::encode(Sha256::digest(ids.join(",").as_bytes()));
    let said = format!("{ROSTER_PREFIX}:{pool_id}:{}:{digest}", roster.made);
    if !signed(&pool_key, &roster.signature, &said)? {
        return Err("the roster is not signed by the pool's key".into());
    }
    Ok(())
}

/// Whether `claim` is a machine of pool `pool_id` taking it over, and by how
/// many votes. Says which part is not.
///
/// `not_before` is when the roster this machine holds was made: a pool of
/// one machine last week is not a majority of the pool today. One bad ballot
/// refuses the whole claim, because a candidate checks each as it arrives.
pub fn tally(pool_id: &str, claim: &Claim, now: u64, not_before: u64) -> Result<Tally, String> {
    verify_statement(pool_id, &claim.statement, now)?;
    let candidate = &claim.statement.device_id;
    verify_roster(pool_id, &claim.roster)?;
    if claim.roster.made < not_before {
        return Err("the roster is older than the one held here".into());
    }
    let ids = &claim.roster.ids;
    if !ids.contains(candidate) {
        return Err("the candidate is not in the roster".into());
    }
    let mut voters: Vec<&str> = Vec::new();
    for cast in &claim.ballots {
        if cast.term != claim.term {
            return Err("a ballot is for another term".into());
        }
        if cast.candidate != *candidate {
            return Err("a ballot is for another machine".into());
        }
        if !ids.contains(&cast.voter) {
            return Err("a ballot is from a machine not in the roster".into());
        }
        let voter_key = key(&cast.voter_key, "a voter's key")?;
        if identity::device_id(&voter_key) != cast.voter {
            return Err("a ballot names a key that is not its voter's".into());
        }
        let said = ballot_message(pool_id, claim.term, candidate, &cast.voter);
        if !signed(&voter_key, &cast.signature, &said)? {
            return Err("a ballot is not signed by its voter".into());
        }
        if voters.contains(&cast.voter.as_str()) {
            return Err("a machine voted twice".into());
        }
        voters.push(&cast.voter);
    }
    Ok(Tally {
        term: claim.term,
        device_id: candidate.clone(),
        device_key: claim.statement.device_key.clone(),
        votes: voters.len(),
        of: ids.len(),
    })
}

/// `tally` of a claim as it arrives, which may not be a claim at all.
pub fn read(pool_id: &str, claim: &serde_json::Value, now: u64, not_before: u64) -> Result<Tally, String> {
    let claim: Claim =
        serde_json::from_value(claim.clone()).map_err(|e| format!("the claim is not one: {e}"))?;
    tally(pool_id, &claim, now, not_before)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Deserialize)]
    struct Case {
        name: String,
        claim: serde_json::Value,
        at: u64,
        not_before: u64,
        says: Option<String>,
        votes: usize,
        of: usize,
        elected: bool,
    }

    #[derive(Deserialize)]
    struct Cases {
        pool_id: String,
        cases: Vec<Case>,
    }

    #[test]
    fn a_claim_is_counted_or_refused_as_the_coordinator_would() {
        let made: Cases = serde_json::from_str(include_str!("../../daemon/election.json")).unwrap();
        assert!(made.cases.len() >= 20);
        for case in made.cases {
            let got = read(&made.pool_id, &case.claim, case.at, case.not_before);
            match (&case.says, got) {
                (None, Ok(t)) => {
                    assert_eq!((t.votes, t.of, t.elected()), (case.votes, case.of, case.elected), "{}", case.name);
                }
                (Some(says), Err(e)) => assert!(e.contains(says.as_str()), "{}: {e}", case.name),
                (says, got) => panic!("{}: wanted {says:?}, got {got:?}", case.name),
            }
        }
    }

    #[test]
    fn a_ballot_made_here_is_one_the_tally_counts() {
        let dir = std::env::temp_dir().join(format!("dscp-ballot-{}", std::process::id()));
        let me = Identity::load_or_create(&dir).unwrap();
        let cast = ballot(&me, "a-pool", 7, "the-candidate");
        assert_eq!((cast.term, cast.voter.as_str()), (7, me.device_id.as_str()));
        let key = key(&cast.voter_key, "key").unwrap();
        assert_eq!(identity::device_id(&key), me.device_id);
        let said = |term| ballot_message("a-pool", term, "the-candidate", &me.device_id);
        assert_eq!(signed(&key, &cast.signature, &said(7)), Ok(true));
        // The same signature is no ballot at the next term.
        assert_eq!(signed(&key, &cast.signature, &said(8)), Ok(false));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
