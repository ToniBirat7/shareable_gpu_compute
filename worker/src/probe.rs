//! Measuring the link to each peer, so the planner plans on numbers.
//!
//! The solver has consumed measured link throughput since Spike 1
//! (`_order_by_link`, `_link_owners`, and now wired islands), and nothing
//! outside the tests ever reported one. So every real plan was built on
//! "unmeasured", and a cable between two machines could not change it.
//!
//! This is both halves. A listener, always on while the worker is, one port
//! below the data plane so it never collides with a stage's `base + j`. And a
//! prober, run only while this worker is idle, that asks the orchestrator which
//! peers are due, tries each peer's addresses in the orchestrator's order - the
//! cable first - and reports the first path that answers with its throughput.
//!
//! The protocol is deliberately tiny:
//!
//! ```text
//! dialler -> "DSCPPRB1" u16 len  {"node_id", "proof"}
//! listener <- "DSCPPRB1" u16 len {"node_id", "ok"}
//! then, repeatedly:
//! dialler -> u32 n, then n bytes          (n == 0 ends)
//! listener <- u64 microseconds from first byte to last
//! ```
//!
//! `proof` is HMAC-SHA256 of the dialler's node id under the pool's probe
//! secret, so a probe listener is not a free bandwidth sink for anybody on the
//! LAN. The listener names itself back, which is what makes a link-local address
//! answered by the wrong machine a skipped candidate rather than a wrong number.

use std::io::{Read, Write};
use std::net::{IpAddr, SocketAddr, SocketAddrV6, TcpListener, TcpStream};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};
use std::thread;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::netif;

/// `2` since the listener speaks first with a nonce (S21): a mixed pool fails
/// as "not a probe", and a pool runs one version.
const MAGIC: &[u8; 8] = b"DSCPPRB2";
/// The listener's challenge, which the proof is bound to, so a recorded hello
/// is good for one connection and no other (S21).
const NONCE: usize = 16;
/// Rounds one connection may ask for: the prober's own ladder is 1, 16 and
/// 64 MB, so an admitted connection costs a listener 81 MB at most (S21).
const MAX_ROUNDS: usize = 3;
/// For the hello alone, so a silent connection holds one of the two slots
/// briefly rather than for `IO_TIMEOUT` (S21).
const HELLO_TIMEOUT: Duration = Duration::from_secs(2);
/// The most one round may ask the listener to swallow. Enough to time a
/// Thunderbolt link to a few percent; small enough that nobody can use the
/// listener to fill a disk-backed buffer.
const MAX_ROUND: u32 = 64 << 20;
const MAX_HELLO: usize = 4096;
/// Two probes at once at most: a listener is a courtesy, not a service.
const MAX_CONCURRENT: usize = 2;
const IO_TIMEOUT: Duration = Duration::from_secs(10);

/// The pool's probe secret, from the registration reply. Empty on an open pool.
pub static SECRET: RwLock<String> = RwLock::new(String::new());

fn secret() -> String {
    SECRET.read().map(|s| s.clone()).unwrap_or_default()
}

/// HMAC-SHA256, from `sha2`, so a proof needs no second crypto crate.
pub fn hmac(key: &[u8], msg: &[u8]) -> [u8; 32] {
    let mut k = [0u8; 64];
    if key.len() > 64 {
        k[..32].copy_from_slice(&Sha256::digest(key));
    } else {
        k[..key.len()].copy_from_slice(key);
    }
    let mut inner = Sha256::new();
    inner.update(k.map(|b| b ^ 0x36));
    inner.update(msg);
    let mut outer = Sha256::new();
    outer.update(k.map(|b| b ^ 0x5c));
    outer.update(inner.finalize());
    outer.finalize().into()
}

fn proof(secret: &str, node_id: &str, nonce: &[u8; NONCE]) -> String {
    hex::encode(hmac(secret.as_bytes(), format!("probe:{node_id}:{}", hex::encode(nonce)).as_bytes()))
}

fn send_challenge(s: &mut impl Write, nonce: &[u8; NONCE]) -> std::io::Result<()> {
    let mut buf = MAGIC.to_vec();
    buf.extend_from_slice(nonce);
    s.write_all(&buf)
}

fn recv_challenge(s: &mut impl Read) -> std::io::Result<[u8; NONCE]> {
    let mut head = [0u8; 8 + NONCE];
    s.read_exact(&mut head)?;
    if &head[..8] != MAGIC {
        return Err(std::io::Error::other("not a probe"));
    }
    let mut nonce = [0u8; NONCE];
    nonce.copy_from_slice(&head[8..]);
    Ok(nonce)
}

#[derive(Serialize, Deserialize)]
struct Hello {
    node_id: String,
    #[serde(default)]
    proof: String,
    #[serde(default)]
    ok: bool,
}

fn send_hello(s: &mut TcpStream, h: &Hello) -> std::io::Result<()> {
    let body = serde_json::to_vec(h).map_err(std::io::Error::other)?;
    let mut buf = Vec::with_capacity(10 + body.len());
    buf.extend_from_slice(MAGIC);
    buf.extend_from_slice(&(body.len() as u16).to_be_bytes());
    buf.extend_from_slice(&body);
    s.write_all(&buf)
}

fn recv_hello(s: &mut impl Read) -> std::io::Result<Hello> {
    let mut head = [0u8; 10];
    s.read_exact(&mut head)?;
    if &head[..8] != MAGIC {
        return Err(std::io::Error::other("not a probe"));
    }
    let n = u16::from_be_bytes([head[8], head[9]]) as usize;
    if n > MAX_HELLO {
        return Err(std::io::Error::other("hello too large"));
    }
    let mut body = vec![0u8; n];
    s.read_exact(&mut body)?;
    serde_json::from_slice(&body).map_err(std::io::Error::other)
}

/// The first bytes either end reads from the other: a listener's hello from
/// whoever dialled it, and a dialler's challenge from whoever answered.
#[cfg(fuzzing)]
pub fn fuzz(data: &[u8]) {
    let _ = recv_hello(&mut &data[..]);
    let _ = recv_challenge(&mut &data[..]);
}

// ───────────────────────── listening ─────────────────────────

/// A dual-stack listener: IPv4 over Wi-Fi and IPv6 link-local over a cable on
/// one socket. `IPV6_V6ONLY` is set off explicitly because Windows defaults it
/// on, which would make the listener deaf to every IPv4 peer.
pub(crate) fn bind(port: u16) -> std::io::Result<TcpListener> {
    use socket2::{Domain, Protocol, Socket, Type};
    let v6 = (|| -> std::io::Result<TcpListener> {
        let s = Socket::new(Domain::IPV6, Type::STREAM, Some(Protocol::TCP))?;
        s.set_only_v6(false)?;
        #[cfg(unix)]
        s.set_reuse_address(true)?;
        s.bind(&SocketAddr::from((std::net::Ipv6Addr::UNSPECIFIED, port)).into())?;
        s.listen(8)?;
        Ok(s.into())
    })();
    match v6 {
        Ok(l) => Ok(l),
        // A machine with IPv6 switched off still probes over IPv4.
        Err(_) => TcpListener::bind(("0.0.0.0", port)),
    }
}

/// Start the listener on its own thread. Returns an error only if the port is
/// taken, which the caller reports and survives: a worker that cannot be probed
/// still trains, it just plans on fewer numbers.
pub fn serve(port: u16, me: String) -> std::io::Result<()> {
    let listener = bind(port)?;
    let active = Arc::new(AtomicUsize::new(0));
    thread::spawn(move || {
        for conn in listener.incoming() {
            let Ok(stream) = conn else { continue };
            if active.fetch_add(1, Ordering::SeqCst) >= MAX_CONCURRENT {
                active.fetch_sub(1, Ordering::SeqCst);
                continue; // dropped: closes the connection
            }
            let (me, active) = (me.clone(), Arc::clone(&active));
            thread::spawn(move || {
                let _ = answer(stream, &me, &secret());
                active.fetch_sub(1, Ordering::SeqCst);
            });
        }
    });
    Ok(())
}

fn answer(mut s: TcpStream, me: &str, key: &str) -> std::io::Result<()> {
    s.set_write_timeout(Some(IO_TIMEOUT))?;
    s.set_nodelay(true)?;
    let mut nonce = [0u8; NONCE];
    getrandom::getrandom(&mut nonce).map_err(|e| std::io::Error::other(e.to_string()))?;
    send_challenge(&mut s, &nonce)?;
    s.set_read_timeout(Some(HELLO_TIMEOUT))?;
    let hello = recv_hello(&mut s)?;
    s.set_read_timeout(Some(IO_TIMEOUT))?;
    let ok = key.is_empty() || hello.proof == proof(key, &hello.node_id, &nonce);
    send_hello(&mut s, &Hello { node_id: me.to_string(), proof: String::new(), ok })?;
    if !ok {
        return Ok(());
    }
    let mut buf = vec![0u8; 1 << 20];
    let mut rounds = 0;
    loop {
        let mut len = [0u8; 4];
        s.read_exact(&mut len)?;
        let n = u32::from_be_bytes(len);
        if n == 0 || n > MAX_ROUND {
            return Ok(());
        }
        if rounds == MAX_ROUNDS {
            // A fourth round is not the prober's ladder: closed unread.
            return Ok(());
        }
        rounds += 1;
        let mut left = n as usize;
        let mut first: Option<Instant> = None;
        while left > 0 {
            let want = left.min(buf.len());
            let got = s.read(&mut buf[..want])?;
            if got == 0 {
                return Ok(());
            }
            first.get_or_insert_with(Instant::now);
            left -= got;
        }
        let us = first.map(|t| t.elapsed().as_micros() as u64).unwrap_or(0);
        s.write_all(&us.to_be_bytes())?;
    }
}

// ───────────────────────── measuring ─────────────────────────

#[derive(Debug, Deserialize)]
pub struct Target {
    pub node_id: String,
    #[serde(default)]
    pub candidates: Vec<netif::Candidate>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Measured {
    pub dst: String,
    /// The peer's address, without a zone: what the orchestrator knows it by.
    pub via_addr: String,
    pub via_kind: String,
    pub mb_s: f64,
}

/// One dialable form of a candidate: the socket address, and the label and
/// zone-free address to report. A routed path is labelled by both ends
/// (`netif::path_kind`).
pub(crate) fn expand(
    c: &netif::Candidate,
    zones: &[(u32, String)],
    egress: &impl Fn(IpAddr) -> Option<netif::Kind>,
) -> Vec<(SocketAddr, String)> {
    let Ok(ip) = c.addr.parse::<IpAddr>() else { return vec![] };
    match ip {
        IpAddr::V6(v6) if (v6.segments()[0] & 0xffc0) == 0xfe80 => zones
            .iter()
            .map(|(idx, _)| (SocketAddr::V6(SocketAddrV6::new(v6, c.port, 0, *idx)), "wired".to_string()))
            .collect(),
        _ => vec![(SocketAddr::new(ip, c.port), netif::path_kind(&c.kind, egress(ip)))],
    }
}

/// Time one peer's first working path. `None` when nothing answered as that
/// peer - which is a finding too, but not one this reports: absence of a
/// measurement already means "unknown" everywhere in the scheduler. `egress`
/// is `netif::egress_kind` outside the tests.
pub fn measure(
    me: &str,
    t: &Target,
    zones: &[(u32, String)],
    egress: impl Fn(IpAddr) -> Option<netif::Kind>,
) -> Option<Measured> {
    for c in &t.candidates {
        for (addr, kind) in expand(c, zones, &egress) {
            let quick = kind == "wired" || c.link_local;
            let timeout = Duration::from_millis(if quick { 1500 } else { 3000 });
            let Ok(mut s) = TcpStream::connect_timeout(&addr, timeout) else { continue };
            if let Some(mb_s) = time_link(&mut s, me, &t.node_id) {
                return Some(Measured { dst: t.node_id.clone(), via_addr: c.addr.clone(), via_kind: kind, mb_s });
            }
        }
    }
    None
}

fn time_link(s: &mut TcpStream, me: &str, expect: &str) -> Option<f64> {
    s.set_read_timeout(Some(IO_TIMEOUT)).ok()?;
    s.set_write_timeout(Some(IO_TIMEOUT)).ok()?;
    s.set_nodelay(true).ok()?;
    let nonce = recv_challenge(s).ok()?;
    let key = secret();
    let p = if key.is_empty() { String::new() } else { proof(&key, me, &nonce) };
    send_hello(s, &Hello { node_id: me.to_string(), proof: p, ok: false }).ok()?;
    let back = recv_hello(s).ok()?;
    if !back.ok || back.node_id != expect {
        return None;
    }
    // Small first, so a probe over Wi-Fi costs a megabyte of somebody's airtime
    // and not sixty-four; larger only once the link has shown it is fast enough
    // for a small round to be dominated by latency.
    let mut rate = round(s, 1 << 20)?;
    if rate > 40.0 {
        rate = round(s, 16 << 20)?;
    }
    if rate > 400.0 {
        rate = round(s, 64 << 20)?;
    }
    let _ = s.write_all(&0u32.to_be_bytes());
    Some(rate)
}

/// Send `n` bytes and wait for the listener's receipt. MB/s over the whole
/// exchange as the dialler saw it, so socket buffering cannot flatter it.
fn round(s: &mut TcpStream, n: u32) -> Option<f64> {
    let chunk = vec![0x5au8; 1 << 20];
    let start = Instant::now();
    s.write_all(&n.to_be_bytes()).ok()?;
    let mut left = n as usize;
    while left > 0 {
        let k = left.min(chunk.len());
        s.write_all(&chunk[..k]).ok()?;
        left -= k;
    }
    let mut us = [0u8; 8];
    s.read_exact(&mut us).ok()?;
    let secs = start.elapsed().as_secs_f64();
    if secs <= 0.0 {
        return None;
    }
    Some(n as f64 / 1e6 / secs)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whatever a stranger's first bytes are, the answer is a hello or an
    /// error: never a panic in the listener's thread, never a read of more
    /// than a hello is allowed to be (4.15). Seeded, so a failure is a case.
    #[test]
    fn no_first_bytes_make_the_listener_do_anything_but_refuse() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let body = br#"{"node_id":"lab0","proof":"00ff","ok":true}"#;
        let mut valid = MAGIC.to_vec();
        valid.extend_from_slice(&(body.len() as u16).to_be_bytes());
        valid.extend_from_slice(body);
        assert_eq!(recv_hello(&mut valid.as_slice()).unwrap().node_id, "lab0");
        let (mut read, mut refused) = (0, 0);
        for _ in 0..20_000 {
            let mut sent = valid.clone();
            for _ in 0..1 + next() % 3 {
                let at = (next() as usize) % sent.len().max(1);
                match next() % 4 {
                    0 => sent[at] ^= 1 << (next() % 8),
                    1 => sent.truncate(at),
                    2 => sent.insert(at, next() as u8),
                    _ => sent[at] = [0u8, 0x7f, 0x80, 0xff][(next() % 4) as usize],
                }
                if sent.is_empty() {
                    break;
                }
            }
            let mut left = sent.as_slice();
            match recv_hello(&mut left) {
                Ok(_) => read += 1,
                Err(_) => refused += 1,
            }
            assert!(sent.len() - left.len() <= 10 + MAX_HELLO);
        }
        assert!(read > 100 && refused > 10_000, "{read} read, {refused} refused");
    }

    /// A listener on loopback that answers one connection with `key`.
    fn one_listener(me: &'static str, key: &'static str) -> u16 {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        thread::spawn(move || {
            if let Ok((s, _)) = l.accept() {
                let _ = answer(s, me, key);
            }
        });
        port
    }

    fn hello_bytes(h: &Hello) -> Vec<u8> {
        let mut out = Vec::new();
        let body = serde_json::to_vec(h).unwrap();
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&(body.len() as u16).to_be_bytes());
        out.extend_from_slice(&body);
        out
    }

    #[test]
    fn a_recorded_hello_is_refused_by_a_second_listener() {
        // One proper exchange, its hello kept, as a capture on the wire would.
        let mut a = TcpStream::connect(("127.0.0.1", one_listener("lab-b", "pool-key"))).unwrap();
        let nonce = recv_challenge(&mut a).unwrap();
        let said =
            hello_bytes(&Hello { node_id: "lab-a".into(), proof: proof("pool-key", "lab-a", &nonce), ok: false });
        a.write_all(&said).unwrap();
        assert!(recv_hello(&mut a).unwrap().ok, "the proper hello is admitted");

        // Replayed to another connection, which asked with its own nonce.
        let mut b = TcpStream::connect(("127.0.0.1", one_listener("lab-b", "pool-key"))).unwrap();
        let other = recv_challenge(&mut b).unwrap();
        assert_ne!(other, nonce);
        b.write_all(&said).unwrap();
        assert!(!recv_hello(&mut b).unwrap().ok, "a replayed hello was admitted (S21)");
    }

    #[test]
    fn a_fourth_round_closes_the_connection() {
        let mut s = TcpStream::connect(("127.0.0.1", one_listener("lab-b", ""))).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        recv_challenge(&mut s).unwrap();
        s.write_all(&hello_bytes(&Hello { node_id: "lab-a".into(), proof: String::new(), ok: false })).unwrap();
        assert!(recv_hello(&mut s).unwrap().ok);
        let mut receipt = [0u8; 8];
        for _ in 0..MAX_ROUNDS {
            s.write_all(&1u32.to_be_bytes()).unwrap();
            s.write_all(&[0x5a]).unwrap();
            s.read_exact(&mut receipt).unwrap();
        }
        let _ = s.write_all(&1u32.to_be_bytes());
        let _ = s.write_all(&[0x5a]);
        assert!(s.read_exact(&mut receipt).is_err(), "a fourth round was answered");
    }

    #[test]
    fn hmac_matches_the_published_test_vector() {
        // RFC 4231, test case 2.
        let got = hmac(b"Jefe", b"what do ya want for nothing?");
        assert_eq!(hex::encode(got), "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843");
    }

    #[test]
    fn a_probe_measures_a_live_listener_and_names_the_right_peer() {
        let port = {
            let l = TcpListener::bind("127.0.0.1:0").unwrap();
            l.local_addr().unwrap().port()
        };
        serve(port, "listener".into()).unwrap();
        let t = Target {
            node_id: "listener".into(),
            candidates: vec![
                // A dead candidate first, as an unplugged cable would be.
                netif::Candidate { addr: "127.0.0.1".into(), port: 1, kind: "wired".into(), link_local: false },
                netif::Candidate { addr: "127.0.0.1".into(), port, kind: "wireless".into(), link_local: false },
            ],
        };
        let m = measure("dialler", &t, &[], |_| None).expect("the second candidate answers");
        assert_eq!(m.via_kind, "wireless");
        assert!(m.mb_s > 40.0, "loopback should be fast, got {}", m.mb_s);
    }

    #[test]
    fn a_listener_that_is_somebody_else_is_not_measured() {
        let port = {
            let l = TcpListener::bind("127.0.0.1:0").unwrap();
            l.local_addr().unwrap().port()
        };
        serve(port, "someone-else".into()).unwrap();
        let t = Target {
            node_id: "the-peer-we-wanted".into(),
            candidates: vec![netif::Candidate {
                addr: "127.0.0.1".into(),
                port,
                kind: "wired".into(),
                link_local: false,
            }],
        };
        assert_eq!(measure("dialler", &t, &[], |_| None), None);
    }
}
