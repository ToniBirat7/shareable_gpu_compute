//! Which pool this machine belongs to, and joining one from a link (D36).
//!
//! Until this a contributing machine was told two things by hand, in an
//! environment file: the coordinator's address and the pool's one shared
//! secret. `dscp join <link>` replaces both. The link names the pool by the
//! hash of its key, lists every address its coordinator answers on, and carries
//! an invitation that expires; what is left on this machine afterwards is
//! `pool.json`, which holds no secret at all. From then on this machine's own
//! key is its credential (`/devices/resume`).
//!
//! **A machine never joins a pool because something on the network said it was
//! one.** Whoever answers at an address signs a nonce, and the signature has to
//! verify under a key that hashes to the id in the link. The same check runs at
//! every start, so an address that now belongs to some other machine is passed
//! over rather than registered with.
//!
//! What that is worth: it runs over plain HTTP, so it stops a stale address, a
//! second coordinator on the same network and a typo. Somebody able to rewrite
//! traffic between the two machines can relay it; it is not TLS.
//!
//! The link's format and the signed bytes are defined in
//! `daemon/models/pool.py` and reproduced here; `tests/unit/test_pool.py` pins
//! the same vectors the tests below check.

use std::net::{IpAddr, Ipv6Addr, SocketAddr, SocketAddrV6};
use std::path::{Path, PathBuf};
use std::time::Duration;

use ed25519_dalek::{Signature, VerifyingKey};
use serde::{Deserialize, Serialize};

use crate::identity;

/// Kept identical to `pool.PROOF_PREFIX`.
const PROOF_PREFIX: &str = "DSCP-POOL-V1";
/// Kept identical to `pool.LINK_PREFIX`.
const LINK_PREFIX: &str = "dscp1,";

/// The list a pool's four words are drawn from, the same file
/// `pool.pool_words` reads. Its order is part of every pool's words.
const WORDS: &str = include_str!("../../daemon/words.txt");

/// Rung 3 of the ladder (ZERO_SETUP 4.2): the record an administrator sets once
/// in the campus DNS, looked up under this machine's search domains.
const SRV_NAME: &str = "_dscp._tcp";

/// Long enough for a coordinator on campus Wi-Fi, short enough that five dead
/// addresses in a link cost seconds rather than a minute.
const DIAL_TIMEOUT: Duration = Duration::from_secs(4);

/// What `dscp join` leaves behind, and all the agent needs to start.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Joined {
    pub pool_id: String,
    #[serde(default)]
    pub name: String,
    /// Every address the coordinator was reachable on, the one that worked
    /// first. `http://host:port`, no trailing slash.
    pub bases: Vec<String>,
    /// The same addresses over TLS on the pool's own key (`pin.rs`), once the
    /// pool has been seen to answer that way. From then on they are the only
    /// ones this machine uses: a pool that stops answering sealed is not
    /// answered in the clear, or anyone on the network could ask it to.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sealed: Vec<String>,
    pub node_id: String,
    pub tier: u8,
    /// The latest term this machine has followed a coordinator at (D37). A
    /// machine that followed a stand-in does not go back to an older term,
    /// which is what the machine that made the pool is at when it returns.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub term: u64,
}

fn is_zero(n: &u64) -> bool {
    *n == 0
}

/// A join link, taken apart.
#[derive(Debug, PartialEq)]
pub struct Link {
    pub pool_id: String,
    pub port: u16,
    pub addrs: Vec<String>,
    pub token: String,
    /// The port the pool answers on over TLS, when its link says it has one.
    pub sealed: Option<u16>,
}

pub fn file(home: &Path) -> PathBuf {
    home.join("pool.json")
}

pub fn load(home: &Path) -> Option<Joined> {
    serde_json::from_str(&std::fs::read_to_string(file(home)).ok()?).ok()
}

/// Written whole and renamed, so a reader never sees half of it.
pub fn save(home: &Path, joined: &Joined) -> Result<(), String> {
    std::fs::create_dir_all(home).map_err(|e| format!("{}: {e}", home.display()))?;
    crate::storage::ensure(home)?;
    let path = file(home);
    let staged = path.with_extension(format!("json.{}", std::process::id()));
    let text = serde_json::to_string_pretty(joined).map_err(|e| e.to_string())?;
    std::fs::write(&staged, text).map_err(|e| format!("{}: {e}", staged.display()))?;
    std::fs::rename(&staged, &path).map_err(|e| format!("{}: {e}", path.display()))
}

/// The tier the pool has this machine at, when it differs from what is on
/// disk. Registration is told it; the next start reads it from here.
pub fn record_tier(home: &Path, tier: u8) {
    if let Some(mut joined) = load(home) {
        if joined.tier != tier {
            joined.tier = tier;
            let _ = save(home, &joined);
        }
    }
}

/// A whole link, its fragment alone, or a `dscp://` form of it.
pub fn parse_link(raw: &str) -> Result<Link, String> {
    parse_link_with(raw, true)
}

/// `parse_link`, where a link with no address is whole when `need_addrs` is
/// false: one claimed from a coordinator found over a bare cable, which has
/// no address but the link-local one a link leaves out (S3).
fn parse_link_with(raw: &str, need_addrs: bool) -> Result<Link, String> {
    let at = raw.find(LINK_PREFIX).ok_or("that is not a join link")?;
    let mut pool_id = None;
    let mut port = None;
    let mut addrs = Vec::new();
    let mut token = None;
    let mut sealed = None;
    for part in raw[at + LINK_PREFIX.len()..].trim().split(',') {
        match part.split_once('=') {
            Some(("p", v)) => pool_id = Some(v.to_string()),
            Some(("o", v)) => port = v.parse::<u16>().ok().filter(|p| *p > 0),
            Some(("t", v)) => token = Some(v.to_string()),
            Some(("s", v)) => sealed = v.parse::<u16>().ok().filter(|p| *p > 0),
            Some(("a", v)) => {
                for a in v.split('+').filter(|a| !a.is_empty()) {
                    let ip: IpAddr = a.parse().map_err(|_| format!("{a} in that link is not an address"))?;
                    addrs.push(ip.to_string());
                }
            }
            _ => {}
        }
    }
    match (pool_id, port, token) {
        (Some(pool_id), Some(port), Some(token)) if pool_id.len() == 32 && (!addrs.is_empty() || !need_addrs) => {
            Ok(Link { pool_id, port, addrs, token, sealed })
        }
        _ => Err("that join link is incomplete; copy the whole of it".into()),
    }
}

/// An address and a port as the start of a URL: IPv6 in brackets.
pub fn base_of(addr: &str, port: u16) -> String {
    if addr.contains(':') {
        format!("http://[{addr}]:{port}")
    } else {
        format!("http://{addr}:{port}")
    }
}

/// Does this signature show that `public_key` signed our nonce, and does that
/// key hash to the pool we were told to expect?
pub fn verify_proof(pool_id: &str, public_key: &str, nonce: &str, signature: &str) -> Result<(), String> {
    let key: [u8; 32] =
        hex::decode(public_key).ok().and_then(|b| b.try_into().ok()).ok_or("the pool's key is not 32 bytes of hex")?;
    if identity::device_id(&key) != pool_id {
        return Err("it is a different pool from the one in the link".into());
    }
    let sig: [u8; 64] = hex::decode(signature)
        .ok()
        .and_then(|b| b.try_into().ok())
        .ok_or("the pool's signature is not 64 bytes of hex")?;
    let key = VerifyingKey::from_bytes(&key).map_err(|_| "the pool's key is not a valid key")?;
    key.verify_strict(format!("{PROOF_PREFIX}:{nonce}").as_bytes(), &Signature::from_bytes(&sig))
        .map_err(|_| "it could not prove it holds the pool's key".to_string())
}

/// The pool's word that a device may coordinate it, for a while (D37).
///
/// Authority moves by this and never by the pool's key. A machine that takes
/// over shows the one it was given while the pool could still speak, and
/// every other machine checks it against the pool id it has held since it
/// joined. Made by `Pool.may_coordinate` in `daemon/models/pool.py`.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Statement {
    pub pool_key: String,
    pub device_id: String,
    pub device_key: String,
    pub expires: u64,
    pub signature: String,
}

const COORD_PREFIX: &str = "DSCP-COORD-V1";

/// A join link as somebody pasted it.
#[cfg(fuzzing)]
pub fn fuzz_link(data: &[u8]) {
    if let Ok(text) = std::str::from_utf8(data) {
        let _ = parse_link(text);
    }
}

/// A pool's proof and its word that a machine may coordinate, as a machine
/// that claims to be the pool sent them. The pool id is the one the key in
/// the input hashes to, so the reader is taken past its first refusal.
#[cfg(fuzzing)]
pub fn fuzz_word(data: &[u8]) {
    let id_of = |key: &str| {
        let key: Option<[u8; 32]> = hex::decode(key).ok().and_then(|b| b.try_into().ok());
        key.map(|k| identity::device_id(&k)).unwrap_or_default()
    };
    if let Ok(s) = serde_json::from_slice::<Statement>(data) {
        let _ = verify_statement(&id_of(&s.pool_key), &s, 0);
        let _ = verify_proof(&id_of(&s.pool_key), &s.pool_key, &s.device_id, &s.signature);
    }
}

/// Is `s` the word of the pool `pool_id`, about the device it names, and
/// still good at `now`? Says which part is not.
pub fn verify_statement(pool_id: &str, s: &Statement, now: u64) -> Result<(), String> {
    let bytes = |hex: &str, what: &str| -> Result<[u8; 32], String> {
        hex::decode(hex).ok().and_then(|b| b.try_into().ok()).ok_or(format!("{what} is not 32 bytes of hex"))
    };
    let pool_key = bytes(&s.pool_key, "the pool's key")?;
    if identity::device_id(&pool_key) != pool_id {
        return Err("the statement is another pool's".into());
    }
    if identity::device_id(&bytes(&s.device_key, "the device's key")?) != s.device_id {
        return Err("the statement names a key that is not that device's".into());
    }
    let sig: [u8; 64] = hex::decode(&s.signature)
        .ok()
        .and_then(|b| b.try_into().ok())
        .ok_or("the statement's signature is not 64 bytes of hex")?;
    let said = format!("{COORD_PREFIX}:{pool_id}:{}:{}:{}", s.device_id, s.device_key, s.expires);
    VerifyingKey::from_bytes(&pool_key)
        .map_err(|_| "the pool's key is not a valid key")?
        .verify_strict(said.as_bytes(), &Signature::from_bytes(&sig))
        .map_err(|_| "the statement is not signed by the pool's key".to_string())?;
    if now >= s.expires {
        return Err("the statement has run out".into());
    }
    Ok(())
}

pub(crate) fn http() -> Result<reqwest::blocking::Client, String> {
    crate::discovery::resolving(crate::dns::http().timeout(DIAL_TIMEOUT))
        .build()
        .map_err(|e| format!("cannot build an HTTP client: {e}"))
}

/// A client whose TLS accepts pool `pool_id`'s key and no other.
fn pinned(pool_id: &str) -> Result<reqwest::blocking::Client, String> {
    crate::discovery::resolving(crate::dns::http().timeout(DIAL_TIMEOUT))
        .use_preconfigured_tls(crate::pin::config(pool_id)?)
        .build()
        .map_err(|e| format!("cannot build an HTTP client: {e}"))
}

/// The ways to dial a base this machine keeps: itself, or, for a link-local
/// address, which a URL cannot scope, the first-contact name through each
/// local cable (S3). A pool found over a bare cable is known by one of those.
fn dials(base: &str) -> Vec<(String, Option<SocketAddr>)> {
    let link_local = base.split_once("://").and_then(|(scheme, rest)| {
        let (ip, port) = rest.strip_prefix('[')?.split_once("]:")?;
        let ip: Ipv6Addr = ip.parse().ok()?;
        let port: u16 = port.trim_end_matches('/').parse().ok()?;
        ip.is_unicast_link_local().then_some((scheme, ip, port))
    });
    let Some((scheme, ip, port)) = link_local else { return vec![(base.to_string(), None)] };
    let named = format!("{scheme}://{}:{port}", crate::discovery::FIRST_CONTACT_HOST);
    zones()
        .into_iter()
        .map(|zone| (named.clone(), Some(SocketAddr::V6(SocketAddrV6::new(ip, port, 0, zone)))))
        .collect()
}

#[cfg(not(test))]
fn zones() -> Vec<u32> {
    crate::netif::zones_from(&crate::netif::locals()).into_iter().map(|(zone, _)| zone).collect()
}

/// Two cables, whatever this machine has.
#[cfg(test)]
fn zones() -> Vec<u32> {
    vec![3, 7]
}

/// A pinned client for one of `dials`' answers: scoped there first, when it is one.
fn pinned_for(pool_id: &str, scoped: Option<SocketAddr>) -> Result<reqwest::blocking::Client, String> {
    if let Some(addr) = scoped {
        crate::discovery::set_found(addr);
    }
    pinned(pool_id)
}

/// A machine's JSON answer, read to at most `release::SMALL_MAX`. Asked of any
/// machine on the network while looking for a pool, and `.json()` read
/// whatever it sent into memory (W13).
fn small_json<T: serde::de::DeserializeOwned>(resp: reqwest::blocking::Response) -> Option<T> {
    let body = crate::release::read_capped(resp, crate::release::SMALL_MAX, "a reply").ok()?;
    serde_json::from_slice(&body).ok()
}

/// `http://host:port` as the same host over TLS on `port`.
fn sealed_base(base: &str, port: u16) -> Option<String> {
    let (host, _) = base.strip_prefix("http://")?.rsplit_once(':')?;
    Some(format!("https://{host}:{port}"))
}

/// The port a pool says it answers on over TLS, if it says so.
fn sealed_port(http: &reqwest::blocking::Client, base: &str) -> Option<u16> {
    let v: serde_json::Value = small_json(http.get(format!("{base}/api/v1/pool")).send().ok()?)?;
    v["sealed_port"].as_u64().and_then(|p| u16::try_from(p).ok()).filter(|p| *p > 0)
}

/// Every address in `bases` over TLS, the one that proves itself first, or
/// nothing if none does: a pool that says it is sealed and is not is left as
/// it was found.
fn seal(http: &reqwest::blocking::Client, bases: &[String], port: u16, pool_id: &str) -> (Vec<String>, String) {
    let mut all: Vec<String> = bases.iter().filter_map(|b| sealed_base(b, port)).collect();
    for at in 0..all.len() {
        for (dial, scoped) in dials(&all[at]) {
            let proved = match scoped {
                None => prove(http, &dial, pool_id).is_ok(),
                Some(_) => pinned_for(pool_id, scoped).is_ok_and(|h| prove(&h, &dial, pool_id).is_ok()),
            };
            if proved {
                all.swap(0, at);
                return (all, dial);
            }
        }
    }
    (Vec::new(), String::new())
}

/// Ask whoever is at `base` to prove it is pool `pool_id`. Its name on success.
fn prove(http: &reqwest::blocking::Client, base: &str, pool_id: &str) -> Result<String, String> {
    #[derive(Deserialize)]
    struct Proof {
        public_key: String,
        signature: String,
    }
    #[derive(Deserialize)]
    struct Info {
        #[serde(default)]
        name: String,
    }
    let mut bytes = [0u8; 16];
    getrandom::getrandom(&mut bytes).map_err(|e| format!("no entropy: {e}"))?;
    let nonce = hex::encode(bytes);
    let resp =
        http.post(format!("{base}/api/v1/pool/prove")).json(&serde_json::json!({ "nonce": nonce })).send().map_err(
            |e| if e.is_timeout() { "no answer".to_string() } else { format!("unreachable ({})", root_cause(&e)) },
        )?;
    if resp.status().as_u16() == 404 {
        return Err("something answers there, and it is not a coordinator this version can join".into());
    }
    if !resp.status().is_success() {
        return Err(format!("it answered {}", resp.status()));
    }
    let proof: Proof = small_json(resp).ok_or_else(|| "it did not answer as a coordinator".to_string())?;
    verify_proof(pool_id, &proof.public_key, &nonce, &proof.signature)?;
    let name = http
        .get(format!("{base}/api/v1/pool"))
        .send()
        .ok()
        .and_then(small_json::<Info>)
        .map(|i| i.name)
        .unwrap_or_default();
    Ok(name)
}

/// The innermost reason a request failed: "Connection refused", not reqwest's
/// "error sending request for url".
fn root_cause(e: &dyn std::error::Error) -> String {
    let mut cause = e;
    while let Some(next) = cause.source() {
        cause = next;
    }
    cause.to_string()
}

/// The first of this pool's addresses that proves it is this pool, with the
/// reason each earlier one was passed over.
///
/// Over TLS on the pool's key wherever the pool answers that way (4.15). A
/// machine that joined before its pool did is moved over the first time it
/// sees the pool say so, and does not go back.
pub fn reachable(home: &Path, joined: &Joined) -> Result<String, String> {
    let plain = pinned(&joined.pool_id)?;
    let mut tried = Vec::new();
    let kept = if joined.sealed.is_empty() { &joined.bases } else { &joined.sealed };
    for (base, scoped) in kept.iter().flat_map(|b| dials(b)) {
        let base = &base;
        let http = if scoped.is_some() { pinned_for(&joined.pool_id, scoped)? } else { plain.clone() };
        match prove(&http, base, &joined.pool_id) {
            // The machine that made the pool, back after another stood in
            // for it and this machine followed that one: it is the old
            // coordinator now, whatever key it holds.
            Ok(_) => {
                let term = term_of(&http, base);
                if term < joined.term {
                    tried.push(format!(
                        "  {base}: it is the machine that made the pool, and the pool has moved on to term {}",
                        joined.term
                    ));
                    continue;
                }
                let current = Joined { term, ..joined.clone() };
                if base.starts_with("https://") {
                    if term > joined.term {
                        let _ = save(home, &current);
                    }
                    crate::client::pin_to(&joined.pool_id);
                    return Ok(base.clone());
                }
                let Some(port) = sealed_port(&http, base) else {
                    if term > joined.term {
                        let _ = save(home, &current);
                    }
                    return Ok(base.clone());
                };
                let (sealed, first) = seal(&http, &joined.bases, port, &joined.pool_id);
                if sealed.is_empty() {
                    println!("  the pool says it answers sealed on port {port} and does not; staying on {base}");
                    if term > joined.term {
                        let _ = save(home, &current);
                    }
                    return Ok(base.clone());
                }
                let _ = save(home, &Joined { sealed, ..current });
                crate::client::pin_to(&joined.pool_id);
                return Ok(first);
            }
            Err(why) => tried.push(format!("  {base}: {why}")),
        }
    }
    if let Some(base) = stand_in(home, joined, &mut tried) {
        return Ok(base);
    }
    Err(format!(
        "this machine's pool ({}) did not answer at any address it is known by:\n{}\n\
         If its coordinator has moved, join again with a fresh link: dscp join <link>",
        if joined.name.is_empty() { &joined.pool_id } else { &joined.name },
        tried.join("\n"),
    ))
}

/// The term whoever is at `base` coordinates at. 1 from a pool older than terms.
fn term_of(http: &reqwest::blocking::Client, base: &str) -> u64 {
    http.get(format!("{base}/api/v1/pool"))
        .send()
        .ok()
        .and_then(small_json::<serde_json::Value>)
        .and_then(|v| v["term"].as_u64())
        .unwrap_or(1)
}

/// A machine of the pool coordinating in place of the one that made it (D37).
///
/// The pool's own coordinator did not answer. Every machine keeps the roster,
/// so each is asked, best first, whether it has taken over, and what it shows
/// is counted here against the pool's id (`election.rs`): the pool's word
/// that it may, the roster the pool signed, and the ballots. An elected one
/// is followed. One that a person put there is followed by its own machine,
/// and by another when a person there says so (`dscp follow`).
///
/// It answers TLS on its own key, the key its claim names, so from here this
/// machine's pin is that device and not the pool.
/// Whether a claim to the pool is one this machine goes to: one the machines
/// elected, this machine's own, or the one a person here named.
fn followable(elected: bool, device_id: &str, mine: &str, word: Option<&str>) -> bool {
    elected || device_id == mine || word == Some(device_id)
}

fn follow_file(home: &Path) -> PathBuf {
    crate::takeover::replica(home).join("follow")
}

/// The machine a person here said to follow, by its device id.
fn following(home: &Path) -> Option<String> {
    let id = std::fs::read_to_string(follow_file(home)).ok()?;
    Some(id.trim().to_string()).filter(|id| !id.is_empty())
}

/// `dscp follow <machine>`: go to the machine a person took the pool over on,
/// though nobody voted for it (D37). With two machines left a vote cannot
/// elect anybody, and `takeover` is a person's word; this is the same word on
/// a second machine. Kept until `dscp follow off`.
pub fn follow(home: &Path, args: &[String]) -> Result<(), String> {
    load(home).ok_or_else(|| not_joined("there is nothing to follow"))?;
    let usage = "usage: dscp follow <machine>|off, a machine by the name the pool shows it by";
    let name = args.first().ok_or(usage)?;
    if name == "off" {
        let _ = std::fs::remove_file(follow_file(home));
        println!("  following whoever the machines elect, and nobody else");
        return Ok(());
    }
    let held = crate::takeover::held(home).ok_or("this machine holds no roster of its pool yet")?;
    let entry = held
        .roster
        .iter()
        .find(|e| e.node_id == *name || e.id == *name)
        .ok_or_else(|| format!("{name} is not a machine in this pool's last roster"))?;
    std::fs::create_dir_all(crate::takeover::replica(home)).map_err(|e| e.to_string())?;
    std::fs::write(follow_file(home), &entry.id)
        .map_err(|e| format!("cannot write {}: {e}", follow_file(home).display()))?;
    println!(
        "  when the pool's coordinator is silent, this machine goes to {} ({}) if it shows a\n  \
         claim to the pool, voted for or not. It still checks that claim against the pool's word.",
        entry.node_id, entry.id
    );
    Ok(())
}

fn stand_in(home: &Path, joined: &Joined, tried: &mut Vec<String>) -> Option<String> {
    let held = crate::takeover::held(home)?;
    let port = crate::takeover::pool_port(joined)?;
    let mine = identity::Identity::load_or_create(home).ok()?.device_id;
    let not_before = held.word.as_ref().map_or(0, |w| w.made);
    let word = following(home);
    let plain = http().ok()?;
    let order = crate::succession::rank(&held.roster);
    let mut entries: Vec<&crate::succession::Entry> = held.roster.iter().collect();
    entries.sort_by_key(|e| order.iter().position(|id| *id == e.id).unwrap_or(usize::MAX));
    for entry in entries {
        // Its own interfaces first on its own machine: the address the roster
        // has for it is the one the pool saw, which a firewall may not let
        // this machine reach itself by.
        let own = (entry.id == mine).then_some("127.0.0.1");
        for addr in own.into_iter().chain(entry.places()) {
            let base = base_of(addr, port);
            let Some(shown) = plain
                .get(format!("{base}/api/v1/pool/claim"))
                .send()
                .ok()
                .and_then(small_json::<serde_json::Value>)
                .filter(|v| !v["claim"].is_null())
            else {
                continue;
            };
            let counted =
                match crate::election::read(&joined.pool_id, &shown["claim"], crate::status::now(), not_before) {
                    Ok(counted) => counted,
                    Err(why) => {
                        tried.push(format!("  {base}: it says it took the pool over, and {why}"));
                        continue;
                    }
                };
            if counted.device_id != entry.id || counted.term < joined.term {
                tried.push(format!("  {base}: what it shows is another machine's claim, or an older term's"));
                continue;
            }
            if !followable(counted.elected(), &counted.device_id, &mine, word.as_deref()) {
                tried.push(format!(
                    "  {base}: {} took the pool over on a person's word, by {} of {} machine(s), not by a vote. \
                     A person here follows it with: dscp follow {}",
                    entry.node_id, counted.votes, counted.of, entry.node_id
                ));
                continue;
            }
            // Sealed where it answers sealed, on the key its claim names.
            let pinned_to_it = pinned(&counted.device_id).ok()?;
            let found = match sealed_port(&plain, &base).and_then(|p| sealed_base(&base, p)) {
                Some(sealed) => prove(&pinned_to_it, &sealed, &counted.device_id).map(|_| sealed),
                None => prove(&plain, &base, &counted.device_id).map(|_| base.clone()),
            };
            match found {
                Ok(found) => {
                    if found.starts_with("https://") {
                        crate::client::pin_to(&counted.device_id);
                    }
                    if counted.term != joined.term {
                        let _ = save(home, &Joined { term: counted.term, ..joined.clone() });
                    }
                    println!(
                        "  {} coordinates this pool in place of the machine that made it (term {}, {} of {})",
                        entry.node_id, counted.term, counted.votes, counted.of
                    );
                    return Some(found);
                }
                Err(why) => tried.push(format!("  {base}: it shows a claim and {why}")),
            }
        }
    }
    None
}

/// What a machine calls itself, and which card, when it runs a worker for each
/// of several (O15): the cards after the first are `<host>-gpu<k>`, so the
/// workers on one machine are told apart in the pool's list.
pub(crate) fn hostname() -> String {
    let host = std::process::Command::new("hostname")
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|h| !h.is_empty())
        .unwrap_or_else(|| "unnamed-worker".to_string());
    match crate::client::card_index() {
        0 => host,
        k => format!("{host}-gpu{k}"),
    }
}

/// Where to ask for a code's link, from the address a person typed beside it.
///
/// An address with no port is the coordinator's port, a name as much as a
/// number: "node-c" alone was dialled as `http://node-c`, which is HTTP's port
/// 80, where no coordinator listens (U40).
fn claim_base(at: &str) -> String {
    let port = crate::coordinator::PORT;
    if at.starts_with("http://") {
        at.trim_end_matches('/').to_string()
    } else if at.parse::<IpAddr>().is_ok() {
        base_of(at, port)
    } else if let Some(v6) = at.strip_prefix('[').and_then(|a| a.strip_suffix(']')) {
        base_of(v6, port)
    } else if !at.contains(':') {
        base_of(at, port)
    } else {
        // `host:port`, or a bracketed IPv6 address with a port.
        format!("http://{at}")
    }
}

/// What a command that needs a pool says on a machine that has none.
pub fn not_joined(so: &str) -> String {
    crate::problems::say("not-joined", &[("so", so)]).lines()
}

/// Why a link was not followed, with every address it names and what each
/// did. The lines printed as they were tried are lost to anything that keeps
/// only the error, which is all the desktop app shows a person (U40).
fn unanswered(tried: &[String]) -> String {
    let port = crate::coordinator::PORT.to_string();
    crate::problems::say("join-unanswered", &[("tried", &tried.join("\n")), ("port", &port)]).lines()
}

/// Turn a code read off a screen into the link it stands for.
fn claim(code: &str, at: &str) -> Result<String, String> {
    #[derive(Deserialize)]
    struct Claimed {
        link: String,
    }
    let base = claim_base(at);
    let resp = http()?
        .post(format!("{base}/api/v1/invites/claim"))
        .json(&serde_json::json!({ "code": code }))
        .send()
        .map_err(|e| format!("no coordinator answered at {base} ({})", root_cause(&e)))?;
    match resp.status().as_u16() {
        200 => Ok(small_json::<Claimed>(resp).ok_or_else(|| format!("bad answer from {base}"))?.link),
        429 => Err("too many tries from this network; wait a minute and go again".into()),
        _ => Err("that code is not usable: it may have expired, or been mistyped. Ask for a fresh one.".into()),
    }
}

/// An address supplied by an administrator is rung 2, ahead of discovery.
fn known_coordinator(home: &Path) -> Option<String> {
    std::env::var("DSCP_ORCHESTRATOR")
        .ok()
        .filter(|value| !value.trim().is_empty())
        .or_else(|| load(home).and_then(|joined| joined.bases.first().cloned()))
}

/// A pool's four words: what a person compares on two screens when this
/// machine found the coordinator by itself, with no link to hold it to.
/// The same as `pool.pool_words`, held to the same vectors.
pub fn words(pool_id: &str) -> String {
    let list: Vec<&str> = WORDS.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')).collect();
    let n = pool_id.get(..16).and_then(|h| u64::from_str_radix(h, 16).ok()).unwrap_or(0);
    let size = list.len() as u64;
    (0..4).map(|i| list[((n / size.pow(i)) % size) as usize]).collect::<Vec<_>>().join(" ")
}

/// The coordinator a `_dscp._tcp` SRV record names, as `host:port`, or None
/// when the network's DNS names none.
fn from_dns() -> Option<String> {
    // hickory is async and this supervisor is not (as `client::pool_ip`).
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().ok()?;
    rt.block_on(async {
        let mut builder = hickory_resolver::TokioResolver::builder_tokio().ok()?;
        builder.options_mut().timeout = Duration::from_millis(300);
        builder.options_mut().attempts = 1;
        srv(&builder.build().ok()?, SRV_NAME).await
    })
}

/// The best target of an SRV lookup: lowest priority, then highest weight.
async fn srv<P: hickory_resolver::ConnectionProvider>(
    resolver: &hickory_resolver::Resolver<P>,
    name: &str,
) -> Option<String> {
    use hickory_resolver::proto::rr::RData;
    let found = resolver.srv_lookup(name).await.ok()?;
    let best = found
        .answers()
        .iter()
        .filter_map(|r| match &r.data {
            RData::SRV(srv) => Some(srv),
            _ => None,
        })
        .min_by_key(|r| (r.priority, std::cmp::Reverse(r.weight)))?;
    let host = best.target.to_utf8();
    let host = host.trim_end_matches('.');
    (!host.is_empty() && best.port > 0).then(|| format!("{}:{}", bracketed_host(host), best.port))
}

fn bracketed_host(host: &str) -> String {
    if host.contains(':') {
        format!("[{host}]")
    } else {
        host.to_string()
    }
}

/// What DNS named, checked before anything is sent to it: it must prove the
/// key of the pool it says it is, and the person must recognise that pool by
/// its name and words. Only then does the code, which carries authority, go to
/// it. A wrong answer from the network costs a refusal, never an invitation.
///
/// `said_yes` is a person's yes given before this ran: the id of the pool
/// they recognised by its words, which the desktop app found with `dscp
/// discover` and showed them (S4). It is that pool or nothing.
fn found_by_network(at: &str, source: &str, said_yes: Option<&str>) -> Result<(), String> {
    let (pool_id, name) = proven(at, source)?;
    let words = words(&pool_id);
    if let Some(id) = said_yes {
        return if id == pool_id {
            Ok(())
        } else {
            Err(format!(
                "{source} found the pool {name} ({words}) at {at}, which is not the one you said yes to. \
                 Ask for the link instead."
            ))
        };
    }
    use std::io::IsTerminal;
    if !std::io::stdin().is_terminal() {
        return Err(format!(
            "{source} found the pool {name} ({words}) at {at}, and joining a pool found that way \
             needs a person to say it is the one they meant. Run this in a terminal, or give the link, \
             or the code with --at {at}."
        ));
    }
    if confirmed(&name, &words, source, &mut std::io::stdin().lock(), &mut std::io::stdout()) {
        Ok(())
    } else {
        Err("not joined: that is not the pool you meant. Ask for the link instead.".into())
    }
}

/// Which pool answers at `at`, proven by its key: its id and its name.
fn proven(at: &str, source: &str) -> Result<(String, String), String> {
    #[derive(Deserialize)]
    struct Pool {
        pool_id: String,
    }
    let base = format!("http://{at}");
    let http = http()?;
    let pool: Pool = http
        .get(format!("{base}/api/v1/pool"))
        .send()
        .map_err(|e| format!("the coordinator found by {source} ({at}) did not answer ({})", root_cause(&e)))
        .and_then(|r| {
            small_json(r).ok_or_else(|| format!("the coordinator found by {source} ({at}) did not answer as one"))
        })?;
    let name = prove(&http, &base, &pool.pool_id)?;
    Ok((pool.pool_id, name))
}

/// The network's rungs of the ladder, in order: campus DNS, the cable, mDNS.
/// Where the first that answers found a coordinator, and by which rung.
fn by_network() -> Option<(String, &'static str)> {
    if let Some(at) = from_dns() {
        return Some((at, "campus DNS"));
    }
    if let Some(at) = crate::discovery::cable() {
        return Some((at, "the cable"));
    }
    crate::discovery::mdns().map(|at| (at, "mDNS"))
}

/// Why no rung found anything, every one of them named.
fn nobody_found() -> String {
    let wired = !crate::netif::zones_from(&crate::netif::locals()).is_empty();
    let cable = if wired { "no coordinator answered" } else { "no wired interface" };
    format!(
        "no coordinator was found (link: not supplied; known coordinator: none; \
         campus DNS: no {SRV_NAME} record; cable: {cable}; \
         mDNS: no _dscp._tcp.local answer). A firewall on the coordinator's machine that \
         blocks UDP {PORT} and 5353 hides it from the cable and mDNS. Give this machine the \
         join link or use --at with the coordinator's address.",
        PORT = crate::coordinator::PORT,
    )
}

/// `dscp discover [--json]`: the pool this network leads to, proven by its
/// key, with the name and words a person checks against their code (S4).
/// Sends nothing that carries authority: the app shows what it says, and
/// joins with `--pool` only on the person's yes.
pub fn discover(args: &[String]) -> Result<(), String> {
    let json = args.iter().any(|a| a == "--json");
    let found = by_network()
        .ok_or_else(nobody_found)
        .and_then(|(at, source)| proven(&at, source).map(|(pool_id, name)| (source, pool_id, name)));
    match (found, json) {
        (Ok((source, pool_id, name)), true) => {
            let words = words(&pool_id);
            println!(
                "{}",
                serde_json::json!({"found": true, "source": source, "pool_id": pool_id, "name": name, "words": words})
            );
            Ok(())
        }
        (Ok((source, pool_id, name)), false) => {
            println!("{source} found the pool {name} ({}), id {pool_id}", words(&pool_id));
            Ok(())
        }
        (Err(why), true) => {
            println!("{}", serde_json::json!({"found": false, "why": why}));
            Ok(())
        }
        (Err(why), false) => Err(why),
    }
}

/// Shows the pool and asks; yes only for a typed yes.
fn confirmed(
    name: &str,
    words: &str,
    source: &str,
    input: &mut impl std::io::BufRead,
    out: &mut impl std::io::Write,
) -> bool {
    let _ = writeln!(out, "\n{source} found a coordinator for the pool\n\n  {name}\n  {words}\n");
    let _ = write!(out, "These four words are shown beside the code you were given. Are they the same? [y/N] ");
    let _ = out.flush();
    let mut line = String::new();
    input.read_line(&mut line).is_ok() && matches!(line.trim().to_ascii_lowercase().as_str(), "y" | "yes")
}

const USAGE: &str = "usage: dscp join <link>\n       dscp join <code> [--at <coordinator's address> | \
                     --pool <the pool id `dscp discover` found>]\n       [--name <what to call this machine>]";

/// `dscp join`: find the pool, check it is the pool, enrol this machine's key.
pub fn join(args: &[String]) -> Result<(), String> {
    let mut given = None;
    let mut at = None;
    let mut name = None;
    let mut confirmed = None;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--at" => at = it.next().cloned(),
            "--name" => name = it.next().cloned(),
            "--pool" => confirmed = it.next().cloned(),
            _ if given.is_none() => given = Some(a.clone()),
            _ => return Err(USAGE.into()),
        }
    }
    let given = given.ok_or(USAGE)?;
    let home = crate::home();

    let link = if given.contains(LINK_PREFIX) {
        parse_link(&given).map_err(|why| crate::problems::say("join-link-bad", &[("why", &why)]).lines())?
    } else {
        let at = match at {
            Some(at) => at,
            // Try the known coordinator, campus DNS, cable and mDNS in order.
            None => {
                if let Some(at) = known_coordinator(&home) {
                    at
                } else if let Some((at, source)) = by_network() {
                    found_by_network(&at, source, confirmed.as_deref())?;
                    at
                } else {
                    return Err(nobody_found());
                }
            }
        };
        parse_link_with(&claim(&given, &at)?, crate::discovery::found().is_none())?
    };

    println!("=== joining a pool ===");
    // A link that names a sealed port is followed there and nowhere else:
    // the invitation in it is not said in the clear to a pool that can hear
    // it sealed.
    let http = pinned(&link.pool_id)?;
    let mut found = None;
    let mut tried = Vec::new();
    // Where it was found first, when a rung found it: over a bare cable that
    // is the only address there is, and the link leaves link-local ones out
    // (S3). Dialled by the first-contact name, kept as the bare address, which
    // the agent scopes again through its cables.
    let mut plains: Vec<(String, String)> = crate::discovery::found()
        .map(|at| {
            let named = format!("http://{}:{}", crate::discovery::FIRST_CONTACT_HOST, at.port());
            (named, base_of(&at.ip().to_string(), at.port()))
        })
        .into_iter()
        .collect();
    plains.extend(link.addrs.iter().map(|a| (base_of(a, link.port), base_of(a, link.port))));
    for (plain, kept) in &plains {
        let plain = plain.clone();
        let base = match link.sealed {
            Some(port) => sealed_base(&plain, port).unwrap_or(plain),
            None => plain,
        };
        match prove(&http, &base, &link.pool_id) {
            Ok(pool_name) => {
                println!("  {base}: it is the pool in the link");
                found = Some((base, pool_name, kept.clone()));
                break;
            }
            Err(why) => {
                println!("  {base}: {why}");
                tried.push(format!("  {base}: {why}"));
            }
        }
    }
    let (base, pool_name, first) = found.ok_or_else(|| unanswered(&tried))?;

    let me = identity::Identity::load_or_create(&home)?;
    let facts = crate::client::probe_host();
    let print = identity::fingerprint(&identity::probe_hardware(facts.gpu_uuid.clone()));
    let wanted = name.unwrap_or_else(hostname);
    // A second machine with the same hostname is ordinary in a lab imaged from
    // one disk; the key tells them apart, so a few characters of it do too.
    let candidates = [wanted.clone(), format!("{wanted}-{}", &me.device_id[..4])];
    let mut enrolled = None;
    for node_id in &candidates {
        let resp = http
            .post(format!("{base}/api/v1/devices/enrol"))
            .bearer_auth(&link.token)
            .json(&serde_json::json!({
                "public_key": me.public_key_hex(),
                "fingerprint": print,
                "node_id": node_id,
                "tier": 2,
                "gpu_name": facts.gpu_name,
                "vram_total_mb": (facts.vram_total_gb * 1000.0) as u64,
            }))
            .send()
            .map_err(|e| format!("{base} stopped answering ({})", root_cause(&e)))?;
        match resp.status().as_u16() {
            200 => {
                let v: serde_json::Value = small_json(resp).ok_or_else(|| "bad answer".to_string())?;
                let tier = v["tier"].as_u64().unwrap_or(2) as u8;
                enrolled = Some((node_id.clone(), tier));
                break;
            }
            409 => println!("  another machine here is already called {node_id}"),
            401 => return Err(crate::problems::say("join-invitation-expired", &[]).lines()),
            other => return Err(format!("the pool refused this machine ({other})")),
        }
    }
    let (node_id, tier) = enrolled.ok_or_else(|| {
        crate::problems::say("join-name-taken", &[("first", &candidates[0]), ("second", &candidates[1])]).lines()
    })?;

    // The address that worked first, then the rest: a laptop that moves from
    // the cable to Wi-Fi finds its coordinator on another of them.
    let is_sealed = base.starts_with("https://");
    let mut bases = vec![first];
    for (_, other) in plains {
        if !bases.contains(&other) {
            bases.push(other);
        }
    }
    let sealed = match link.sealed {
        Some(port) if is_sealed => bases.iter().filter_map(|b| sealed_base(b, port)).collect(),
        _ => Vec::new(),
    };
    save(
        &home,
        &Joined {
            pool_id: link.pool_id,
            name: pool_name.clone(),
            bases,
            sealed,
            node_id: node_id.clone(),
            tier,
            term: 0,
        },
    )?;

    println!();
    println!("  pool      : {}", if pool_name.is_empty() { "(unnamed)" } else { &pool_name });
    println!(
        "  this machine is {node_id}, {}",
        if tier == 1 {
            "an anchor: the pool counts on it staying on"
        } else {
            "a contributor: it works when idle and stops when you need it"
        }
    );
    println!("  recorded in {}; nothing secret is kept there", file(&home).display());
    println!();
    println!("  To start contributing now      : dscp agent");
    println!("  To contribute whenever logged in: dscp service install");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_link_local_base_is_dialled_by_name_through_every_cable() {
        let got = dials("https://[fe80::a]:47616");
        let want = |zone| {
            (
                "https://first-contact.dscp.invalid:47616".to_string(),
                Some(SocketAddr::V6(SocketAddrV6::new("fe80::a".parse().unwrap(), 47616, 0, zone))),
            )
        };
        assert_eq!(got, vec![want(3), want(7)]);
        assert_eq!(dials("http://[2001:db8::1]:47615"), vec![("http://[2001:db8::1]:47615".to_string(), None)]);
        assert_eq!(dials("http://10.0.0.5:47615"), vec![("http://10.0.0.5:47615".to_string(), None)]);
    }

    #[test]
    fn a_claimed_link_with_no_address_is_whole_only_after_a_rung_found_one() {
        let raw = format!("{LINK_PREFIX}p={POOL_ID},o=47615,t=tok");
        assert!(parse_link(&raw).is_err());
        assert!(parse_link_with(&raw, false).is_ok_and(|l| l.addrs.is_empty()));
    }

    // The same vectors as `tests/unit/test_pool.py`: a seed of 0..32, the pool
    // id it hashes to, a nonce and the signature over it.
    const PUBLIC: &str = "03a107bff3ce10be1d70dd18e74bc09967e4d6309ba50d5f1ddc8664125531b8";
    const POOL_ID: &str = "40bca4eaf9d2b097ff8dbaa4d61767ed";
    const NONCE: &str = "00112233445566778899aabbccddeeff";
    const SIGNATURE: &str = "56a0b4f7e07ee06a0b70ea0c4e5262ac946b6b154725319e4e3764657eb87688310b292187f856445af87f6c5591ef392fac43568dafb900abbd4f25b6fdd708";
    const LINK: &str = "http://192.168.10.5:47615/join#dscp1,p=40bca4eaf9d2b097ff8dbaa4d61767ed,o=47615,a=192.168.10.5+2001:db8::7,t=inv1.4600.2.89913c18bfeaf56c128a88fe09a294b8";

    #[derive(Deserialize)]
    struct Made {
        pool_id: String,
        statement: Statement,
    }

    fn made() -> Made {
        serde_json::from_str(include_str!("../coord.selftest.json")).unwrap()
    }

    #[test]
    fn an_address_typed_without_a_port_is_the_coordinators_port() {
        let port = crate::coordinator::PORT;
        assert_eq!(claim_base("node-c"), format!("http://node-c:{port}"));
        assert_eq!(claim_base("node-c.lab.example"), format!("http://node-c.lab.example:{port}"));
        assert_eq!(claim_base("10.0.0.5"), format!("http://10.0.0.5:{port}"));
        assert_eq!(claim_base("fd00::5"), format!("http://[fd00::5]:{port}"));
        assert_eq!(claim_base("[fd00::5]"), format!("http://[fd00::5]:{port}"));
        assert_eq!(claim_base("node-c:9000"), "http://node-c:9000");
        assert_eq!(claim_base("[fd00::5]:9000"), "http://[fd00::5]:9000");
        assert_eq!(claim_base("http://node-c:9000/"), "http://node-c:9000");
    }

    #[test]
    fn a_link_nobody_answered_says_every_address_and_why() {
        let said = unanswered(&[
            "  http://10.0.0.5:47615: unreachable (Connection refused)".into(),
            "  http://100.64.0.2:47615: it is another pool".into(),
        ]);
        assert!(said.contains("http://10.0.0.5:47615: unreachable (Connection refused)"));
        assert!(said.contains("http://100.64.0.2:47615: it is another pool"));
        // A coordinator installed by curl opened nothing in its firewall.
        assert!(said.contains("firewall") && said.contains("TCP 47615"), "{said}");
        assert!(
            said.ends_with("-> on the coordinator's machine, dscp coordinator invite prints the command that opens it")
        );
    }

    #[test]
    fn a_refused_join_is_a_problem_with_its_remedy() {
        // What the terminal, the app's join screen and the page all say: the
        // catalogue's sentence and the one thing to do (G5).
        let bad = join(&["https://pool.example/join#dscp1,p=abc".into()]).unwrap_err();
        assert!(bad.starts_with("That is not a whole join link: that join link is incomplete"), "{bad}");
        assert!(bad.contains("-> copy the whole link again"), "{bad}");
        let none = not_joined("there is nothing to follow");
        assert!(none.starts_with("This machine has not joined a pool, so there is nothing to follow."), "{none}");
        assert!(none.contains("-> dscp join <link>"), "{none}");
        let home = std::env::temp_dir().join(format!("dscp-unjoined-{}", std::process::id()));
        assert_eq!(follow(&home, &["lab0".into()]).unwrap_err(), none);
        assert!(crate::takeover::run(&home, &[]).unwrap_err().starts_with("This machine has not joined a pool"));
    }

    #[test]
    fn the_pools_word_that_a_machine_may_coordinate_verifies_here() {
        let Made { pool_id, statement } = made();
        assert_eq!(pool_id, POOL_ID);
        verify_statement(&pool_id, &statement, statement.expires - 1).unwrap();
    }

    #[test]
    fn a_statement_changed_run_out_or_another_pools_is_no_word_at_all() {
        let Made { pool_id, statement: good } = made();
        let at = good.expires - 1;
        let fails = |s: Statement, pool: &str, now: u64| verify_statement(pool, &s, now).unwrap_err();
        assert!(fails(good.clone(), &pool_id, good.expires).contains("run out"));
        // Good for a week longer, by whoever wanted it to be.
        assert!(fails(Statement { expires: good.expires + 604_800, ..good.clone() }, &pool_id, at)
            .contains("not signed by the pool"));
        // Somebody else's key under this device's name, and their own name with it.
        let stranger = "3b6a27bcceb6a42d62a3a8d02a6f0d73653215771de243a63ac048a18b59da29";
        assert!(fails(Statement { device_key: stranger.into(), ..good.clone() }, &pool_id, at)
            .contains("not that device's"));
        let theirs = identity::device_id(&hex::decode(stranger).unwrap().try_into().unwrap());
        assert!(fails(Statement { device_key: stranger.into(), device_id: theirs, ..good.clone() }, &pool_id, at,)
            .contains("not signed by the pool"));
        // A statement a stranger signed with its own key, as that pool.
        assert!(fails(Statement { pool_key: stranger.into(), ..good.clone() }, &pool_id, at).contains("another pool's"));
        assert!(fails(good.clone(), "00000000000000000000000000000000", at).contains("another pool's"));
        assert!(fails(Statement { signature: "00".into(), ..good }, &pool_id, at).contains("64 bytes"));
    }

    #[test]
    fn a_pools_words_are_the_ones_the_coordinator_shows() {
        // The vectors `tests/unit/test_pool.py` holds `pool.pool_words` to.
        assert_eq!(words(POOL_ID), "scuff syrup zesty clash");
        assert_eq!(words("00000000000000000000000000000000"), "acid acid acid acid");
        assert_eq!(words("ffffffffffffffffffffffffffffffff"), "snack snap colt area");
    }

    #[test]
    fn a_pool_found_by_dns_is_joined_only_on_a_typed_yes() {
        let ask = |typed: &str| {
            let mut out = Vec::new();
            let yes =
                confirmed("Physics lab", "scuff syrup zesty clash", "campus DNS", &mut typed.as_bytes(), &mut out);
            let said = String::from_utf8(out).unwrap();
            assert!(said.contains("Physics lab") && said.contains("scuff syrup zesty clash"), "{said}");
            yes
        };
        assert!(ask("y\n"));
        assert!(ask(" YES \n"));
        assert!(!ask("\n"));
        assert!(!ask("n\n"));
        assert!(!ask(""));
        assert!(!ask("yess\n"));
    }

    /// A DNS server that answers every question with the same SRV records.
    fn fake_dns(records: &'static [(u16, u16, u16, &'static str)]) -> std::net::SocketAddr {
        let sock = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
        let addr = sock.local_addr().unwrap();
        std::thread::spawn(move || {
            let mut q = [0u8; 512];
            while let Ok((n, from)) = sock.recv_from(&mut q) {
                // The question ends at its name's zero byte, then type and class.
                let mut end = 12;
                while end < n && q[end] != 0 {
                    end += q[end] as usize + 1;
                }
                end += 5;
                let mut r = q[..2].to_vec();
                r.extend([0x81, 0x80, 0, 1, 0, records.len() as u8, 0, 0, 0, 0]);
                r.extend(&q[12..end]);
                for (priority, weight, port, target) in records {
                    let mut name = Vec::new();
                    for label in target.split('.') {
                        name.push(label.len() as u8);
                        name.extend(label.as_bytes());
                    }
                    name.push(0);
                    r.extend([0xc0, 0x0c, 0, 33, 0, 1, 0, 0, 0, 60]);
                    r.extend(((6 + name.len()) as u16).to_be_bytes());
                    for v in [priority, weight, port] {
                        r.extend(v.to_be_bytes());
                    }
                    r.extend(name);
                }
                let _ = sock.send_to(&r, from);
            }
        });
        addr
    }

    #[test]
    fn the_record_with_the_lowest_priority_and_then_the_most_weight_is_the_coordinator() {
        use hickory_resolver::config::{ConnectionConfig, NameServerConfig, ResolverConfig};
        use hickory_resolver::net::runtime::TokioRuntimeProvider;
        let at = fake_dns(&[
            (10, 50, 47615, "backup.lab.example"),
            (1, 1, 47615, "slow.lab.example"),
            (1, 9, 47620, "coord.lab.example"),
        ]);
        let mut udp = ConnectionConfig::udp();
        udp.port = at.port();
        let mut tcp = ConnectionConfig::tcp();
        tcp.port = at.port();
        let mut server = NameServerConfig::udp_and_tcp(at.ip());
        server.connections = vec![udp, tcp];
        let config = ResolverConfig::from_name_servers(vec![server]);
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        let found = rt.block_on(async {
            let resolver = hickory_resolver::Resolver::builder_with_config(config, TokioRuntimeProvider::default())
                .build()
                .unwrap();
            srv(&resolver, "_dscp._tcp.lab.example.").await
        });
        assert_eq!(found.as_deref(), Some("coord.lab.example:47620"));
    }

    #[test]
    fn the_coordinators_proof_verifies_here() {
        verify_proof(POOL_ID, PUBLIC, NONCE, SIGNATURE).unwrap();
    }

    #[test]
    fn a_proof_for_another_nonce_or_another_pool_does_not() {
        let other_nonce = "ffeeddccbbaa99887766554433221100";
        assert!(verify_proof(POOL_ID, PUBLIC, other_nonce, SIGNATURE).unwrap_err().contains("could not prove"));
        // A real key, and not the one the link named.
        let stranger = "3b6a27bcceb6a42d62a3a8d02a6f0d73653215771de243a63ac048a18b59da29";
        assert!(verify_proof(POOL_ID, stranger, NONCE, SIGNATURE).unwrap_err().contains("different pool"));
        assert!(verify_proof(POOL_ID, "zz", NONCE, SIGNATURE).is_err());
        assert!(verify_proof(POOL_ID, PUBLIC, NONCE, "00").is_err());
    }

    fn want_again() -> Link {
        parse_link(LINK).unwrap()
    }

    #[test]
    fn the_coordinators_link_is_read_whole_or_as_its_fragment() {
        let want = Link {
            pool_id: POOL_ID.into(),
            port: 47615,
            addrs: vec!["192.168.10.5".into(), "2001:db8::7".into()],
            token: "inv1.4600.2.89913c18bfeaf56c128a88fe09a294b8".into(),
            sealed: None,
        };
        assert_eq!(parse_link(LINK).unwrap(), want);
        // A pool that answers over TLS says where, and that is where it is asked.
        let sealed = parse_link(&format!("{LINK},s=47616")).unwrap();
        assert_eq!(sealed, Link { sealed: Some(47616), ..want_again() });
        assert_eq!(sealed_base("http://192.168.10.5:47615", 47616).unwrap(), "https://192.168.10.5:47616");
        assert_eq!(sealed_base("http://[2001:db8::7]:47615", 47616).unwrap(), "https://[2001:db8::7]:47616");
        assert_eq!(parse_link(&format!("{LINK},s=0")).unwrap().sealed, None);
        assert_eq!(parse_link(LINK.split_once('#').unwrap().1).unwrap(), want);
        assert_eq!(parse_link(&format!("dscp://join/{}\n", LINK.split_once('#').unwrap().1)).unwrap(), want);
    }

    /// A link is pasted by a person and can be anything, a `dscp://` one is
    /// handed over by the desktop of whoever clicked it (4.15). Any text is a
    /// link or a sentence, never a panic, and what is read is what is dialled.
    #[test]
    fn no_text_makes_the_link_reader_do_anything_but_read_or_refuse() {
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let odd = ["é", "\u{0}", "#", ",", "=", "+", "a=", "o=99999", "p=", "dscp://join/", "::", "%"];
        let (mut read, mut refused) = (0, 0);
        for _ in 0..20_000 {
            let mut sent: Vec<char> = LINK.chars().collect();
            for _ in 0..1 + next() % 3 {
                let at = (next() as usize) % sent.len().max(1);
                match next() % 4 {
                    0 => sent.truncate(at),
                    1 => {
                        sent.remove(at);
                    }
                    2 => sent.splice(at..at, odd[(next() as usize) % odd.len()].chars()).for_each(drop),
                    _ => sent[at] = char::from_u32((next() % 0x2000) as u32).unwrap_or('?'),
                }
                if sent.is_empty() {
                    break;
                }
            }
            match parse_link(&sent.into_iter().collect::<String>()) {
                Ok(link) => {
                    read += 1;
                    assert!(link.port > 0 && link.pool_id.len() == 32 && !link.addrs.is_empty());
                    for a in &link.addrs {
                        a.parse::<IpAddr>().expect("an address that is not one was kept");
                    }
                }
                Err(_) => refused += 1,
            }
        }
        assert!(read > 1000 && refused > 1000, "{read} read, {refused} refused");
    }

    #[test]
    fn half_a_link_is_refused_with_what_to_do() {
        for bad in [
            "",
            "http://192.168.10.5:47615/join",
            "dscp1,p=40bca4eaf9d2b097ff8dbaa4d61767ed,o=47615,t=x",
            "dscp1,p=short,o=47615,a=10.0.0.1,t=x",
            "dscp1,p=40bca4eaf9d2b097ff8dbaa4d61767ed,o=0,a=10.0.0.1,t=x",
            "dscp1,p=40bca4eaf9d2b097ff8dbaa4d61767ed,o=47615,a=10.0.0.1",
        ] {
            assert!(parse_link(bad).is_err(), "{bad:?} was accepted");
        }
        assert!(parse_link("dscp1,p=40bca4eaf9d2b097ff8dbaa4d61767ed,o=1,a=lab.local,t=x")
            .unwrap_err()
            .contains("not an address"));
    }

    #[test]
    fn an_ipv6_address_is_bracketed_in_a_url() {
        assert_eq!(base_of("192.168.10.5", 47615), "http://192.168.10.5:47615");
        assert_eq!(base_of("2001:db8::7", 47615), "http://[2001:db8::7]:47615");
    }

    #[test]
    fn what_join_leaves_behind_holds_no_secret_and_reads_back() {
        let home = std::env::temp_dir().join(format!("dscp-pool-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&home);
        assert!(load(&home).is_none());
        let joined = Joined {
            pool_id: POOL_ID.into(),
            name: "physics lab".into(),
            bases: vec!["http://192.168.10.5:47615".into()],
            sealed: Vec::new(),
            node_id: "laptop".into(),
            tier: 2,
            term: 0,
        };
        save(&home, &joined).unwrap();
        assert_eq!(load(&home).unwrap(), joined);
        // A machine that has seen its pool sealed keeps that, and a file from
        // before there was such a thing still reads.
        let moved = Joined { sealed: vec!["https://192.168.10.5:47616".into()], ..joined.clone() };
        save(&home, &moved).unwrap();
        assert_eq!(load(&home).unwrap(), moved);
        save(&home, &joined).unwrap();
        assert!(!std::fs::read_to_string(file(&home)).unwrap().contains("sealed"));
        let text = std::fs::read_to_string(file(&home)).unwrap();
        assert!(!text.contains("inv1") && !text.contains("token"), "{text}");
        record_tier(&home, 1);
        assert_eq!(load(&home).unwrap().tier, 1);
        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn a_claim_nobody_voted_for_is_followed_only_on_a_persons_word() {
        assert!(followable(true, "b", "a", None));
        assert!(followable(false, "a", "a", None));
        assert!(!followable(false, "b", "a", None));
        assert!(!followable(false, "b", "a", Some("c")));
        assert!(followable(false, "b", "a", Some("b")));
    }

    #[test]
    fn follow_names_a_machine_in_the_roster_and_off_forgets_it() {
        let home = std::env::temp_dir().join(format!("dscp-follow-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&home);
        let words = |w: &[&str]| w.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert!(follow(&home, &words(&["lab-2"])).unwrap_err().contains("not joined"));
        let joined = Joined {
            pool_id: POOL_ID.into(),
            name: "physics lab".into(),
            bases: vec!["http://192.168.10.5:47615".into()],
            sealed: Vec::new(),
            node_id: "laptop".into(),
            tier: 2,
            term: 0,
        };
        save(&home, &joined).unwrap();
        assert!(follow(&home, &words(&["lab-2"])).unwrap_err().contains("no roster"));
        std::fs::create_dir_all(crate::takeover::replica(&home)).unwrap();
        std::fs::write(
            crate::takeover::replica(&home).join("roster.json"),
            r#"{"roster": [{"id": "dev-2", "node_id": "lab-2"}]}"#,
        )
        .unwrap();
        assert!(follow(&home, &[]).unwrap_err().contains("usage"));
        assert!(follow(&home, &words(&["lab-9"])).unwrap_err().contains("not a machine"));
        follow(&home, &words(&["lab-2"])).unwrap();
        assert_eq!(following(&home).as_deref(), Some("dev-2"));
        follow(&home, &words(&["dev-2"])).unwrap();
        assert_eq!(following(&home).as_deref(), Some("dev-2"));
        follow(&home, &words(&["off"])).unwrap();
        assert_eq!(following(&home), None);
        let _ = std::fs::remove_dir_all(&home);
    }
}
