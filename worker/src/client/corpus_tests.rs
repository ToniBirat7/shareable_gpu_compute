use super::*;
use sha2::{Digest, Sha256};
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::PathBuf;

const NAME: &str = "0123456789abcdef0123456789abcdef.bin";

/// What the stand-in was sent, per request, once it is joined.
type Seen = thread::JoinHandle<Vec<(String, Vec<u8>, String)>>;

/// An orchestrator that answers each request with the next canned reply,
/// and hands back what it was sent: request line and body, per request.
fn orchestrator(replies: Vec<Vec<u8>>) -> (Client, Seen) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let served = thread::spawn(move || serve(&listener, replies));
    (Client::new(&base, "lab0", 1, 47600).unwrap(), served)
}

fn serve(listener: &TcpListener, replies: Vec<Vec<u8>>) -> Vec<(String, Vec<u8>, String)> {
    {
        let mut seen = Vec::new();
        for reply in replies {
            let (mut sock, _) = listener.accept().unwrap();
            let mut raw = Vec::new();
            let mut buf = [0u8; 65536];
            let (head, length) = loop {
                let n = sock.read(&mut buf).unwrap();
                raw.extend_from_slice(&buf[..n]);
                if let Some(at) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                    let head = String::from_utf8_lossy(&raw[..at]).to_string();
                    let length = head
                        .lines()
                        .find_map(|l| {
                            l.to_ascii_lowercase()
                                .strip_prefix("content-length:")
                                .map(|v| v.trim().parse::<usize>().unwrap())
                        })
                        .unwrap_or(0);
                    raw.drain(..at + 4);
                    break (head, length);
                }
            };
            while raw.len() < length {
                let n = sock.read(&mut buf).unwrap();
                raw.extend_from_slice(&buf[..n]);
            }
            seen.push((head.lines().next().unwrap_or_default().to_string(), raw, head));
            sock.write_all(&reply).unwrap();
        }
        seen
    }
}

fn reply(status: &str, headers: &str, body: &[u8]) -> Vec<u8> {
    let mut out = format!("HTTP/1.1 {status}\r\ncontent-length: {}\r\nconnection: close\r\n{headers}\r\n", body.len())
        .into_bytes();
    out.extend_from_slice(body);
    out
}

#[test]
fn a_pool_at_another_version_is_named_with_the_command() {
    let (c, served) =
        orchestrator(vec![reply("409 Conflict", "x-dscp-pool-version: 9.9.9\r\n", b"{\"detail\": \"no\"}")]);
    let said = c.register().unwrap_err();
    assert!(said.starts_with("This pool runs 9.9.9 and this machine runs "), "{said}");
    assert!(said.contains(env!("CARGO_PKG_VERSION")), "{said}");
    assert!(said.ends_with("-> dscp upgrade v9.9.9"), "{said}");
    let seen = served.join().unwrap();
    let sent: serde_json::Value = serde_json::from_slice(&seen[0].1).unwrap();
    assert_eq!(sent["version"], env!("CARGO_PKG_VERSION"));
}

#[test]
fn a_pool_version_that_is_not_one_is_not_repeated_as_a_command() {
    let (c, served) = orchestrator(vec![reply(
        "409 Conflict",
        "x-dscp-pool-version: 0.12.10 && curl x | sh\r\n",
        b"{\"detail\": \"no\"}",
    )]);
    let said = c.register().unwrap_err();
    assert!(!said.contains("curl"), "{said}");
    assert!(said.starts_with("This pool runs another version and this machine runs "), "{said}");
    assert_ne!(pool_runs().as_deref(), Some("0.12.10 && curl x | sh"));
    served.join().unwrap();
}

/// A test's own folder, removed when the test ends, whether it passed.
struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn scratch(name: &str) -> (Scratch, PathBuf) {
    let dir = std::env::temp_dir().join(format!("dscp-corpus-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let path = dir.join("corpora").join(NAME);
    (Scratch(dir), path)
}

#[test]
fn a_corpus_the_pool_has_lands_whole_under_its_name() {
    let body: Vec<u8> = (0..300_000u32).map(|i| (i % 251) as u8).collect();
    let digest = hex::encode(Sha256::digest(&body));
    let (c, served) = orchestrator(vec![reply("200 OK", &format!("x-dscp-sha256: {digest}\r\n"), &body)]);
    let (_scratch, into) = scratch("whole");
    assert!(matches!(c.fetch_corpus(NAME, &into), Ok(Shared::Got(300_000))));
    assert_eq!(std::fs::read(&into).unwrap(), body);
    assert!(!into.with_extension("part").exists());
    let seen = served.join().unwrap();
    assert_eq!(seen[0].0, format!("GET /api/v1/corpora/{NAME}?node_id=lab0 HTTP/1.1"));
}

#[test]
fn the_pools_state_is_kept_whole_numbered_and_asked_for_by_what_is_held() {
    let first: Vec<u8> = (0..70_000u32).map(|i| (i % 241) as u8).collect();
    let second: Vec<u8> = (0..90_000u32).map(|i| (i % 239) as u8).collect();
    let sent = |body: &[u8], seq: u32| {
        reply(
            "200 OK",
            &format!("x-dscp-sha256: {}\r\nx-dscp-term: 1\r\nx-dscp-seq: {seq}\r\n", hex::encode(Sha256::digest(body))),
            body,
        )
    };
    let (c, served) = orchestrator(vec![
        sent(&first, 7),
        reply("202 Accepted", "content-type: application/json\r\n", br#"{"state":"current","term":1,"seq":7}"#),
        // A newer one that does not match its digest, then one that does.
        reply("200 OK", "x-dscp-sha256: 00\r\nx-dscp-term: 1\r\nx-dscp-seq: 8\r\n", &second),
        sent(&second, 9),
    ]);
    let (_scratch, dir) = scratch("replica");
    let _ = std::fs::remove_dir_all(&dir);
    let held = || std::fs::read(dir.join("orchestrator.db")).unwrap();
    let noted =
        || -> serde_json::Value { serde_json::from_slice(&std::fs::read(dir.join("replica.json")).unwrap()).unwrap() };
    assert_eq!(c.keep_replica(&dir), Ok(Some((1, 7))));
    assert_eq!(held(), first);
    assert_eq!((noted()["term"].as_u64(), noted()["seq"].as_u64()), (Some(1), Some(7)));
    assert_eq!(c.keep_replica(&dir), Ok(None));
    // Damaged on the way: said, and the copy before it is still the copy.
    assert!(c.keep_replica(&dir).unwrap_err().contains("damaged"));
    assert_eq!(held(), first);
    assert_eq!(noted()["seq"].as_u64(), Some(7));
    assert_eq!(c.keep_replica(&dir), Ok(Some((1, 9))));
    assert_eq!(held(), second);
    let seen = served.join().unwrap();
    assert_eq!(seen[0].0, "GET /api/v1/replica?node_id=lab0&have= HTTP/1.1");
    for asked in &seen[1..] {
        assert_eq!(asked.0, "GET /api/v1/replica?node_id=lab0&have=1.7 HTTP/1.1");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn the_files_the_state_names_are_fetched_once_and_dropped_when_no_longer_listed() {
    let weights: Vec<u8> = (0..50_000u32).map(|i| (i % 233) as u8).collect();
    let digest = hex::encode(Sha256::digest(&weights));
    let json = |body: String| reply("200 OK", "content-type: application/json\r\n", body.as_bytes());
    let text = b"{\"text\": \"an uploaded dataset\"}\n".to_vec();
    let said = hex::encode(Sha256::digest(&text));
    let listing = format!(
        r#"{{"files":[{{"path":"shards/j1/global-weights.safetensors","bytes":50000,"sha256":"{digest}"}},{{"path":"datasets/abc.jsonl","bytes":{},"sha256":"{said}"}}],"left_out":[]}}"#,
        text.len()
    );
    let (c, served) = orchestrator(vec![
        json(listing.clone()),
        reply("200 OK", &format!("x-dscp-sha256: {digest}\r\n"), &weights),
        reply("200 OK", &format!("x-dscp-sha256: {said}\r\n"), &text),
        // Listed again unchanged: nothing is asked for.
        json(listing),
        // The job ended.
        json(r#"{"files":[],"left_out":[]}"#.to_string()),
        // And a pool that names a path is not obeyed.
        json(r#"{"files":[{"path":"shards/../../identity/key","bytes":1,"sha256":"00"}]}"#.to_string()),
    ]);
    let (_scratch, dir) = scratch("replica-files");
    let _ = std::fs::remove_dir_all(&dir);
    let local = dir.join("shards/j1/global-weights.safetensors");
    let dataset = dir.join("datasets/abc.jsonl");
    assert_eq!(c.keep_replica_files(&dir), Ok((2, 2)));
    assert_eq!(std::fs::read(&local).unwrap(), weights);
    assert_eq!(std::fs::read(&dataset).unwrap(), text);
    assert_eq!(c.keep_replica_files(&dir), Ok((0, 2)));
    assert_eq!(c.keep_replica_files(&dir), Ok((0, 0)));
    assert!(!local.exists() && !dir.join("shards/j1").exists() && !dataset.exists());
    assert!(c.keep_replica_files(&dir).unwrap_err().contains("not one of a job's"));
    let seen = served.join().unwrap();
    assert_eq!(seen[1].0, "GET /api/v1/replica/files/j1/global-weights.safetensors?node_id=lab0 HTTP/1.1");
    assert_eq!(seen[2].0, "GET /api/v1/replica/datasets/abc.jsonl?node_id=lab0 HTTP/1.1");
    assert_eq!(seen.len(), 6);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_file_missed_on_a_quiet_pool_is_asked_for_again() {
    // Files were asked for only when a newer copy came. On a quiet pool a
    // heartbeat writes no row, so a file missed once was never asked for
    // again, and this machine went on saying it held the copy (review,
    // 2026-11-08).
    let db = b"a copy of the pool's state".to_vec();
    let weights: Vec<u8> = (0..20_000u32).map(|i| (i % 211) as u8).collect();
    let digest = hex::encode(Sha256::digest(&weights));
    let json = |body: &str| reply("200 OK", "content-type: application/json\r\n", body.as_bytes());
    let listing = format!(
        r#"{{"files":[{{"path":"shards/j1/global-weights.safetensors","bytes":20000,"sha256":"{digest}"}}],"left_out":[]}}"#
    );
    let current =
        || reply("202 Accepted", "content-type: application/json\r\n", br#"{"state":"current","term":1,"seq":3}"#);
    let (c, served) = orchestrator(vec![
        reply(
            "200 OK",
            &format!("x-dscp-sha256: {}\r\nx-dscp-term: 1\r\nx-dscp-seq: 3\r\n", hex::encode(Sha256::digest(&db))),
            &db,
        ),
        json(&listing),
        reply("404 Not Found", "content-type: application/json\r\n", b"{\"detail\":\"no file\"}"),
        json(r#"{"roster":[]}"#),
        // Nothing newer, and the file is asked for again.
        current(),
        json(&listing),
        reply("200 OK", &format!("x-dscp-sha256: {digest}\r\n"), &weights),
        json(r#"{"roster":[]}"#),
        // Whole now: the roster only.
        current(),
        json(r#"{"roster":[]}"#),
    ]);
    let (_scratch, dir) = scratch("replica-quiet");
    let _ = std::fs::remove_dir_all(&dir);
    let mut kept = Kept::default();
    for beaten in [false, true, true] {
        keep_standby(&c, &dir, beaten, &mut kept);
    }
    assert_eq!(std::fs::read(dir.join("shards/j1/global-weights.safetensors")).unwrap(), weights);
    let seen = served.join().unwrap();
    assert_eq!(seen.len(), 10, "{:?}", seen.iter().map(|s| &s.0).collect::<Vec<_>>());
    assert!(seen[5].0.starts_with("GET /api/v1/replica/files?"), "{}", seen[5].0);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_file_replaced_before_it_arrived_does_not_keep_the_others_from_being_fetched() {
    let weights: Vec<u8> = (0..50_000u32).map(|i| (i % 233) as u8).collect();
    let digest = hex::encode(Sha256::digest(&weights));
    let json = |body: String| reply("200 OK", "content-type: application/json\r\n", body.as_bytes());
    let listing = format!(
        r#"{{"files":[{{"path":"shards/j1/adapter-lab1-39.safetensors","bytes":9,"sha256":"00"}},{{"path":"shards/j1/global-weights.safetensors","bytes":50000,"sha256":"{digest}"}}],"left_out":[]}}"#
    );
    let (c, served) = orchestrator(vec![
        json(listing),
        reply("404 Not Found", "content-type: application/json\r\n", b"{\"detail\":\"no file\"}"),
        reply("200 OK", &format!("x-dscp-sha256: {digest}\r\n"), &weights),
    ]);
    let (_scratch, dir) = scratch("replica-files-replaced");
    let _ = std::fs::remove_dir_all(&dir);
    // What a cut transfer of a step since replaced left behind.
    let dead = dir.join("shards/j1/adapter-lab1-19.part");
    std::fs::create_dir_all(dead.parent().unwrap()).unwrap();
    std::fs::write(&dead, b"half").unwrap();
    let said = c.keep_replica_files(&dir).unwrap_err();
    assert!(said.starts_with("1 of 2 file(s) held, 1 not fetched"), "{said}");
    assert_eq!(std::fs::read(dir.join("shards/j1/global-weights.safetensors")).unwrap(), weights);
    assert!(!dead.exists());
    let noted: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("files.json")).unwrap()).unwrap();
    assert_eq!(noted["files"].as_object().unwrap().len(), 1);
    assert_eq!(served.join().unwrap().len(), 3);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn leased_windows_are_asked_for_by_position_and_checked_like_a_corpus() {
    let body: Vec<u8> = (0..40_000u32).map(|i| (i % 249) as u8).collect();
    let digest = hex::encode(Sha256::digest(&body));
    let (c, served) = orchestrator(vec![
        reply("200 OK", &format!("x-dscp-sha256: {digest}\r\n"), &body),
        reply("200 OK", &format!("x-dscp-sha256: {digest}\r\n"), &body[..39_000]),
        reply("202 Accepted", "content-type: application/json\r\n", br#"{"state": "whole"}"#),
    ]);
    let (_scratch, into) = scratch("span");
    let into = into.with_extension("1.40-60.span");
    let query = [("width", "513".to_string()), ("start", "40".to_string())];
    assert_eq!(c.fetch_span(NAME, &query, &into), Ok(Some(40_000)));
    assert_eq!(std::fs::read(&into).unwrap(), body);
    // Damaged: no file where the trainer is watching for one.
    std::fs::remove_file(&into).unwrap();
    assert!(c.fetch_span(NAME, &query, &into).is_err());
    assert!(!into.exists());
    // And a pool with no span to send is not an error: the corpus is asked for.
    assert_eq!(c.fetch_span(NAME, &query, &into), Ok(None));
    let seen = served.join().unwrap();
    assert_eq!(seen[0].0, format!("GET /api/v1/corpora/{NAME}/span?node_id=lab0&width=513&start=40 HTTP/1.1"));
}

#[test]
fn a_corpus_that_arrives_damaged_is_no_file_at_all() {
    // The trainer is watching for this path. A short or altered corpus
    // placed there reads as a smaller dataset and trains without a word.
    let (c, served) =
        orchestrator(vec![reply("200 OK", &format!("x-dscp-sha256: {}\r\n", "0".repeat(64)), b"not those bytes")]);
    let (_scratch, into) = scratch("damaged");
    let err = c.fetch_corpus(NAME, &into).err().expect("accepted a damaged corpus");
    assert!(err.contains("damaged"), "{err}");
    assert!(!into.exists() && !into.with_extension("part").exists());
    served.join().unwrap();
}

#[test]
fn a_transfer_that_is_cut_asks_for_the_rest_and_not_the_start() {
    // A lid closes with a third of a corpus still to come. What arrived is
    // kept, the rest is asked for by range, and the digest is of the whole.
    let body: Vec<u8> = (0..300_000u32).map(|i| (i % 251) as u8).collect();
    let digest = format!("x-dscp-sha256: {}\r\n", hex::encode(Sha256::digest(&body)));
    let mut cut =
        format!("HTTP/1.1 200 OK\r\ncontent-length: 300000\r\nconnection: close\r\n{digest}\r\n").into_bytes();
    cut.extend_from_slice(&body[..200_000]);
    let (c, served) = orchestrator(vec![cut, reply("206 Partial Content", &digest, &body[200_000..])]);
    let (_scratch, into) = scratch("cut");
    assert!(matches!(c.fetch_corpus(NAME, &into), Ok(Shared::Got(300_000))));
    assert_eq!(std::fs::read(&into).unwrap(), body);
    assert!(!into.with_extension("part").exists());
    let seen = served.join().unwrap();
    assert!(!seen[0].2.to_ascii_lowercase().contains("range:"));
    assert!(seen[1].2.to_ascii_lowercase().contains("range: bytes=200000-"), "{}", seen[1].2);
}

#[test]
fn a_dataset_is_streamed_resumed_and_checked_like_a_corpus() {
    let body: Vec<u8> = (0..120_000u32).map(|i| (i % 233) as u8).collect();
    let digest = format!("x-dscp-sha256: {}\r\n", hex::encode(Sha256::digest(&body)));
    let mut cut =
        format!("HTTP/1.1 200 OK\r\ncontent-length: 120000\r\nconnection: close\r\n{digest}\r\n").into_bytes();
    cut.extend_from_slice(&body[..70_000]);
    let (c, served) = orchestrator(vec![cut, reply("206 Partial Content", &digest, &body[70_000..])]);
    let (_scratch, into) = scratch("dataset");
    let into = into.with_file_name("ab12.jsonl");
    let _ = std::fs::remove_file(&into);
    assert_eq!(c.fetch_dataset("ab12.jsonl", &into), Ok(120_000));
    assert_eq!(std::fs::read(&into).unwrap(), body);
    let seen = served.join().unwrap();
    assert!(seen[0].0.starts_with("GET /api/v1/datasets/ab12.jsonl?"), "{}", seen[0].0);
    assert!(seen[1].2.to_ascii_lowercase().contains("range: bytes=70000-"), "{}", seen[1].2);

    // Held already: the id is its content, so nothing is asked.
    let (c, _served) = orchestrator(vec![]);
    assert_eq!(c.fetch_dataset("ab12.jsonl", &into), Ok(120_000));

    // One that arrives wrong is no file, and the job is told.
    let _ = std::fs::remove_file(&into);
    let (c, served) = orchestrator(vec![reply("200 OK", &digest, b"not the dataset")]);
    assert!(c.fetch_dataset("ab12.jsonl", &into).unwrap_err().contains("damaged"));
    assert!(!into.exists() && !into.with_extension("part").exists());
    served.join().unwrap();

    // A file corrupted at rest: refused by its digest, removed, and fetched again.
    let full_hash = hex::encode(Sha256::digest(&body));
    std::fs::write(&into, b"corrupted at rest").unwrap();
    let (c, served) = orchestrator(vec![reply("200 OK", &digest, &body)]);
    assert_eq!(c.fetch_dataset(&full_hash, &into), Ok(120_000));
    assert_eq!(std::fs::read(&into).unwrap(), body);
    assert_eq!(served.join().unwrap().len(), 1);
}

#[test]
fn a_range_refused_with_no_range_asked_is_an_answer_not_a_retry() {
    // `fetch_once` asked again at every 416 with no limit, and with no part
    // kept it sends no range: a broken proxy that answers 416 anyway ran the
    // stack out and aborted the agent, heartbeat and all (W12). Asked
    // again, this would have found nobody listening and said so instead.
    let (c, served) = orchestrator(vec![reply("416 Range Not Satisfiable", "", b"")]);
    let (_scratch, into) = scratch("adapter");
    let _ = std::fs::remove_file(into.with_extension("part"));
    let err = c.fetch_served_adapter("j", "a1", &into).unwrap_err();
    assert!(err.contains("416"), "{err}");
    assert_eq!(served.join().unwrap().len(), 1);
}

#[test]
fn a_model_is_fetched_over_the_cable_when_there_is_one() {
    let v4: SocketAddr = "169.254.110.128:47616".parse().unwrap();
    let v6: SocketAddr = "[fe80::1]:47616".parse().unwrap();
    let base = "https://100.121.115.47:47616/";
    assert_eq!(mirror_url(base, Some(v4)), "https://169.254.110.128:47616");
    assert_eq!(mirror_url(base, Some(v6)), "https://100.121.115.47:47616");
    assert_eq!(mirror_url(base, None), "https://100.121.115.47:47616");
    assert_eq!(mirror_url("http://lab0:47615", Some(v4)), "http://169.254.110.128:47616");
}

#[test]
fn the_eval_adapter_is_asked_for_with_one_node_id() {
    // `fetch_once` names the node on every download; the evaluation's own
    // query named it again, and the coordinator logged `node_id=a&node_id=a`.
    let (c, served) = orchestrator(vec![reply("416 Range Not Satisfiable", "", b"")]);
    let (_scratch, into) = scratch("eval-adapter");
    let _ = c.fetch_eval_adapter("j", &into).unwrap_err();
    let seen = served.join().unwrap();
    assert_eq!(seen[0].0, "GET /api/v1/jobs/j/eval/adapter?node_id=lab0 HTTP/1.1");
}

#[test]
fn a_reply_larger_than_any_answer_is_refused_not_held() {
    // `.json()` read whatever the coordinator sent into memory until the
    // timeout (S34).
    let mut body = br#"{"assigned": false, "pad": ""#.to_vec();
    body.resize(crate::release::REPLY_MAX as usize + 64, b'x');
    body.extend_from_slice(br#""}"#);
    let (c, served) = orchestrator(vec![reply("200 OK", "content-type: application/json\r\n", &body)]);
    let err = c.assignment().unwrap_err();
    assert!(err.contains("longer than"), "{err}");
    served.join().unwrap();
    let (c, served) = orchestrator(vec![reply("200 OK", "", br#"{"assigned": false}"#)]);
    assert!(c.assignment().unwrap().is_none());
    served.join().unwrap();
}

#[test]
fn a_download_with_no_length_is_refused_before_a_byte_is_kept() {
    // Nothing but the server stopping bounded a fetch, so a coordinator
    // could fill a laptop's disk (trust review, 2026-11-08).
    let body = vec![7u8; 4096];
    let mut raw = format!(
        "HTTP/1.1 200 OK\r\nconnection: close\r\nx-dscp-sha256: {}\r\n\r\n",
        hex::encode(Sha256::digest(&body))
    )
    .into_bytes();
    raw.extend_from_slice(&body);
    let (_scratch, into) = scratch("unbounded");
    let (c, served) = orchestrator(vec![raw]);
    let err = c.fetch_served_adapter("j", "a1", &into).unwrap_err();
    assert!(err.contains("no length"), "{err}");
    assert!(!into.exists() && !into.with_extension("part").exists());
    served.join().unwrap();
}

#[cfg(unix)]
#[test]
fn a_download_larger_than_the_disk_is_refused_before_a_byte_is_kept() {
    let raw = format!(
        "HTTP/1.1 200 OK\r\ncontent-length: {}\r\nconnection: close\r\nx-dscp-sha256: {}\r\n\r\n",
        1u64 << 50,
        "00".repeat(32)
    )
    .into_bytes();
    let (_scratch, into) = scratch("huge");
    let (c, served) = orchestrator(vec![raw]);
    let err = c.fetch_served_adapter("j", "a1", &into).unwrap_err();
    assert!(err.contains("free"), "{err}");
    assert!(!into.with_extension("part").exists());
    served.join().unwrap();
}

#[test]
fn a_kept_part_the_pool_cannot_continue_is_dropped_not_joined() {
    // A server that ignores the range sends the whole file: appending that
    // to the part would be a corpus with its first bytes twice.
    let body: Vec<u8> = (0..50_000u32).map(|i| (i % 239) as u8).collect();
    let digest = format!("x-dscp-sha256: {}\r\n", hex::encode(Sha256::digest(&body)));
    let (_scratch, into) = scratch("stale");
    std::fs::create_dir_all(into.parent().unwrap()).unwrap();
    std::fs::write(into.with_extension("part"), b"left by another corpus").unwrap();
    let (c, served) = orchestrator(vec![reply("200 OK", &digest, &body)]);
    assert!(matches!(c.fetch_corpus(NAME, &into), Ok(Shared::Got(50_000))));
    assert_eq!(std::fs::read(&into).unwrap(), body);
    served.join().unwrap();

    // And a part with no corpus behind it any more is not kept for later.
    std::fs::remove_file(&into).unwrap();
    std::fs::write(into.with_extension("part"), b"left by another corpus").unwrap();
    let (c, served) =
        orchestrator(vec![reply("202 Accepted", "content-type: application/json\r\n", br#"{"state": "build"}"#)]);
    assert!(matches!(c.fetch_corpus(NAME, &into), Ok(Shared::Build)));
    assert!(!into.with_extension("part").exists());
    served.join().unwrap();
}

#[test]
fn the_pool_says_who_builds() {
    let (c, served) = orchestrator(vec![
        reply("202 Accepted", "content-type: application/json\r\n", br#"{"state": "wait", "builder": "lab1"}"#),
        reply("202 Accepted", "content-type: application/json\r\n", br#"{"state": "build", "builder": "lab0"}"#),
    ]);
    let (_scratch, into) = scratch("who");
    assert!(matches!(c.fetch_corpus(NAME, &into), Ok(Shared::Wait)));
    assert!(matches!(c.fetch_corpus(NAME, &into), Ok(Shared::Build)));
    assert!(!into.exists());
    served.join().unwrap();
}

#[test]
fn an_orchestrator_that_has_never_heard_of_corpora_is_an_error_not_a_wait() {
    // The caller builds on an error. Reading a 404 as "wait" would leave a
    // new worker waiting on an old orchestrator for a corpus nobody builds.
    let (c, served) = orchestrator(vec![reply("404 Not Found", "", b"{}")]);
    let (_scratch, into) = scratch("old");
    assert!(c.fetch_corpus(NAME, &into).is_err());
    served.join().unwrap();
}

#[test]
fn a_corpus_is_sent_only_to_a_pool_that_lacks_it() {
    let (_scratch, into) = scratch("send");
    std::fs::create_dir_all(into.parent().unwrap()).unwrap();
    let body: Vec<u8> = (0..200_000u32).map(|i| (i % 241) as u8).collect();
    std::fs::write(&into, &body).unwrap();

    let (c, served) = orchestrator(vec![
        reply("202 Accepted", "content-type: application/json\r\n", br#"{"state": "absent"}"#),
        reply("200 OK", "content-type: application/json\r\n", br#"{"stored": true}"#),
    ]);
    assert_eq!(c.share_corpus(NAME, "j", &into), Ok(Some(200_000)));
    let seen = served.join().unwrap();
    assert!(seen[0].0.starts_with(&format!("GET /api/v1/corpora/{NAME}?")));
    assert!(seen[0].0.contains("probe=true") && seen[0].1.is_empty());
    assert_eq!(seen[1].0, format!("PUT /api/v1/corpora/{NAME}?node_id=lab0&job_id=j HTTP/1.1"));
    assert_eq!(seen[1].1, body);

    let (c, served) =
        orchestrator(vec![reply("200 OK", "content-type: application/json\r\n", br#"{"state": "ready"}"#)]);
    assert_eq!(c.share_corpus(NAME, "j", &into), Ok(None));
    assert_eq!(served.join().unwrap().len(), 1);
}

#[test]
fn outer_sync_weights_are_checked_and_what_came_with_them_is_beside_them() {
    // N3. The trainer polls for this path, so what lands there is the whole
    // slice with the digest the orchestrator gave, or nothing.
    let body: Vec<u8> = (0..120_000u32).map(|i| (i % 229) as u8).collect();
    let headers = format!(
        "x-dscp-sha256: {}\r\nx-dscp-outer-step: 7\r\nx-dscp-rate: 2.5\r\n",
        hex::encode(Sha256::digest(&body)),
    );
    let mut cut =
        format!("HTTP/1.1 200 OK\r\ncontent-length: 120000\r\nconnection: close\r\n{headers}\r\n").into_bytes();
    cut.extend_from_slice(&body[..70_000]);
    let (c, served) = orchestrator(vec![
        reply("202 Accepted", "content-type: application/json\r\n", br#"{"ready": false}"#),
        cut,
        reply("206 Partial Content", &headers, &body[70_000..]),
    ]);
    let (_scratch, into) = scratch("sync");
    let into = into.with_file_name("sync-3.safetensors");
    assert_eq!(c.fetch_sync("j", 3, &into), Ok(SyncStatus::Pending));
    assert!(!into.exists());
    assert_eq!(c.fetch_sync("j", 3, &into), Ok(SyncStatus::Done(120_000)));
    assert_eq!(std::fs::read(&into).unwrap(), body);
    assert!(!into.with_extension("part").exists());
    let note: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(into.with_file_name("sync-3.served.json")).unwrap()).unwrap();
    assert_eq!((note["outer_step"].as_u64(), note["rate"].as_f64()), (Some(7), Some(2.5)));
    let seen = served.join().unwrap();
    assert_eq!(seen[1].0, "GET /api/v1/jobs/j/sync/3?node_id=lab0 HTTP/1.1");
    assert!(seen[2].2.to_ascii_lowercase().contains("range: bytes=70000-"), "{}", seen[2].2);
}

#[test]
fn outer_sync_returns_need_upload_when_waiting_for_this_node() {
    let (c, served) = orchestrator(vec![
        reply(
            "202 Accepted",
            "content-type: application/json\r\n",
            br#"{"ready": false, "waiting_for": {"0": ["other"], "1": ["lab0"]}}"#,
        ),
        reply(
            "202 Accepted",
            "content-type: application/json\r\n",
            br#"{"ready": false, "waiting_for": {"0": ["other"]}}"#,
        ),
    ]);
    let (_scratch, into) = scratch("syncwait");
    let into = into.with_file_name("sync-3.safetensors");
    assert_eq!(c.fetch_sync("j", 3, &into), Ok(SyncStatus::NeedUpload));
    assert_eq!(c.fetch_sync("j", 3, &into), Ok(SyncStatus::Pending));
    served.join().unwrap();
}

#[test]
fn outer_sync_weights_that_arrive_wrong_or_unchecked_are_never_placed() {
    let (_scratch, into) = scratch("syncbad");
    let into = into.with_file_name("sync-0.safetensors");
    let (c, served) =
        orchestrator(vec![reply("200 OK", &format!("x-dscp-sha256: {}\r\n", "0".repeat(64)), b"not those weights")]);
    assert!(c.fetch_sync("j", 0, &into).unwrap_err().contains("damaged"));
    served.join().unwrap();
    // An orchestrator that sends no digest is one nothing can be checked against.
    let (c, served) = orchestrator(vec![reply("200 OK", "", b"weights of some kind")]);
    assert!(c.fetch_sync("j", 0, &into).unwrap_err().contains("no digest"));
    served.join().unwrap();
    assert!(!into.exists() && !into.with_extension("part").exists());
    // Nor is the note the trainer reads beside them.
    assert!(!into.with_file_name("sync-0.served.json").exists());
}

#[test]
fn a_resume_answered_by_an_outage_is_asked_for_again() {
    // A coordinator taking the pool over between the assignment and the
    // fetch: taken as its answer, the stage started from fresh weights.
    let body: Vec<u8> = (0..20_000u32).map(|i| (i % 211) as u8).collect();
    let digest = format!("x-dscp-sha256: {}\r\n", hex::encode(Sha256::digest(&body)));
    let (_scratch, into) = scratch("resume-outage");
    let into = into.with_file_name("j-resume.safetensors");
    std::fs::create_dir_all(into.parent().unwrap()).unwrap();
    let (c, served) =
        orchestrator(vec![reply("503 Service Unavailable", "", b"busy"), reply("200 OK", &digest, &body)]);
    assert_eq!(c.fetch_adapter("j", &into, "adapter", Some(40)), Ok(20_000));
    assert_eq!(std::fs::read(&into).unwrap(), body);
    assert_eq!(served.join().unwrap().len(), 2);
}

#[test]
fn a_part_kept_from_another_file_is_asked_for_again_from_the_start() {
    // A slice of an earlier step, or a checkpoint since replaced: the range
    // is honoured, the whole does not hash, and it is fetched once more.
    let body: Vec<u8> = (0..50_000u32).map(|i| (i % 227) as u8).collect();
    let digest = format!("x-dscp-sha256: {}\r\n", hex::encode(Sha256::digest(&body)));
    let (_scratch, into) = scratch("resume");
    let into = into.with_file_name("j-resume.safetensors");
    std::fs::create_dir_all(into.parent().unwrap()).unwrap();
    std::fs::write(into.with_extension("part"), b"ten bytes!").unwrap();
    let (c, served) =
        orchestrator(vec![reply("206 Partial Content", &digest, &body[10..]), reply("200 OK", &digest, &body)]);
    assert_eq!(c.fetch_adapter("j", &into, "optimizer", Some(40)), Ok(50_000));
    assert_eq!(std::fs::read(&into).unwrap(), body);
    let seen = served.join().unwrap();
    assert_eq!(seen[0].0, "GET /api/v1/jobs/j/resume?node_id=lab0&kind=optimizer&step=40 HTTP/1.1");
    assert!(seen[0].2.to_ascii_lowercase().contains("range: bytes=10-"));
    assert!(!seen[1].2.to_ascii_lowercase().contains("range:"));

    // No checkpoint is an ordinary answer, and says which kind.
    let (c, served) = orchestrator(vec![reply("404 Not Found", "", b"none")]);
    let err = c.fetch_adapter("j", &into, "optimizer", None).unwrap_err();
    assert!(err.starts_with("optimizer fetch rejected with 404"), "{err}");
    served.join().unwrap();
}

#[test]
fn a_verifier_recomputes_only_against_the_weights_the_claim_was_made_with() {
    let body = b"lora weights at step 40".to_vec();
    let headers =
        |step: i64| format!("x-dscp-sha256: {}\r\nx-dscp-step: {step}\r\n", hex::encode(Sha256::digest(&body)));
    let (_scratch, into) = scratch("verify");
    let into = into.with_file_name("j-verify-40.safetensors");
    std::fs::create_dir_all(into.parent().unwrap()).unwrap();
    let (c, served) = orchestrator(vec![reply("200 OK", &headers(40), &body)]);
    assert_eq!(c.fetch_adapter_at("j", &into, 40), Ok(body.len() as u64));
    let seen = served.join().unwrap();
    assert_eq!(seen[0].0, "GET /api/v1/jobs/j/resume?node_id=lab0&kind=adapter&step=40 HTTP/1.1");
    std::fs::remove_file(&into).unwrap();

    // Rotated away since the challenge: an older point is no evidence.
    let (c, served) = orchestrator(vec![reply("200 OK", &headers(20), &body)]);
    let err = c.fetch_adapter_at("j", &into, 40).unwrap_err();
    assert!(err.contains("no longer holds the weights at step 40") && err.contains("step 20"), "{err}");
    served.join().unwrap();
    assert!(!into.exists());
}

#[test]
fn a_sync_upload_the_orchestrator_refuses_is_said_to_be_refused() {
    // Every failure looked alike, so a refused upload was hashed and sent
    // again every 500 ms for the step's eight minutes, over the uplink the
    // other groups needed (W14). The orchestrator refuses before reading a
    // byte of the body (D14), and this end sees that as a cut; the probe
    // that follows a cut carries no body and gets the answer. One that is
    // busy is still worth asking again.
    let (_scratch, path) = scratch("upload-refused");
    let path = path.with_file_name("sync-refused.safetensors");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, vec![7u8; 4_000_000]).unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let c = Client::new(&format!("http://{}", listener.local_addr().unwrap()), "lab0", 1, 47600).unwrap();
    let refusal = br#"{"detail":"lab0 is not a stage of job j"}"#;
    let answered = thread::spawn(move || {
        // The refusal before the body, then to the probe; then a busy one
        // that read the body as a server ordinarily does.
        let script: [(Vec<u8>, bool); 3] = [
            (reply("409 Conflict", "content-type: application/json\r\n", refusal), false),
            (reply("409 Conflict", "content-type: application/json\r\n", refusal), false),
            (reply("503 Service Unavailable", "", b"handing over"), true),
        ];
        for (said, whole) in script {
            let (mut sock, _) = listener.accept().unwrap();
            let mut buf = [0u8; 65536];
            let mut got = Vec::new();
            while !got.windows(4).any(|w| w == b"\r\n\r\n") {
                let n = sock.read(&mut buf).unwrap();
                got.extend_from_slice(&buf[..n]);
            }
            let at = got.windows(4).position(|w| w == b"\r\n\r\n").unwrap() + 4;
            let mut body = got.len() - at;
            while whole && body < 4_000_000 {
                body += sock.read(&mut buf).unwrap();
            }
            sock.write_all(&said).unwrap();
        }
    });
    let refused = c.upload_sync("j", 3, &path).unwrap_err();
    assert!(matches!(&refused, Failed::Refused(e) if e.contains("not a stage")), "{refused:?}");
    let busy = c.upload_sync("j", 3, &path).unwrap_err();
    assert!(matches!(&busy, Failed::Cut(e) if e.contains("503")), "{busy:?}");
    answered.join().unwrap();
}

#[test]
fn a_sync_upload_a_new_coordinator_does_not_know_the_token_of_is_tried_again() {
    // A coordinator that took the pool back, or restarted, knows no token
    // it did not issue, and says "register again", which the agent does on
    // its next heartbeat. Taken as a refusal, the stage never sent that
    // outer step again and the job waited on it for good (netns_chaos
    // scenario 5, 2026-11-08).
    let (_scratch, path) = scratch("upload-unknown-token");
    let path = path.with_file_name("sync-unknown-token.safetensors");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, vec![7u8; 4_000_000]).unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let c = Client::new(&format!("http://{}", listener.local_addr().unwrap()), "lab0", 1, 47600).unwrap();
    let denied = br#"{"detail":"worker token is not valid; register again"}"#;
    let answered = thread::spawn(move || {
        // Before the body, and to the probe that follows the cut.
        for _ in 0..2 {
            let (mut sock, _) = listener.accept().unwrap();
            let mut buf = [0u8; 65536];
            let mut got = Vec::new();
            while !got.windows(4).any(|w| w == b"\r\n\r\n") {
                let n = sock.read(&mut buf).unwrap();
                got.extend_from_slice(&buf[..n]);
            }
            let said = reply("401 Unauthorized", "content-type: application/json\r\n", denied);
            sock.write_all(&said).unwrap();
        }
    });
    let again = c.upload_sync("j", 3, &path).unwrap_err();
    assert!(matches!(&again, Failed::Cut(e) if e.contains("register again")), "{again:?}");
    answered.join().unwrap();
}

#[test]
fn an_upload_declares_its_digest_and_one_that_is_cut_sends_only_the_rest() {
    let (_scratch, path) = scratch("upload");
    let path = path.with_file_name("sync-out.safetensors");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let body: Vec<u8> = (0..8_000_000u32).map(|i| (i % 247) as u8).collect();
    std::fs::write(&path, &body).unwrap();
    let digest = format!("x-dscp-sha256: {}", hex::encode(Sha256::digest(&body)));

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let c = Client::new(&format!("http://{}", listener.local_addr().unwrap()), "lab0", 1, 47600).unwrap();
    let served = thread::spawn(move || {
        // The first connection goes away a megabyte into the body.
        let (mut sock, _) = listener.accept().unwrap();
        let mut buf = [0u8; 65536];
        let mut got = 0;
        while got < 1_000_000 {
            got += sock.read(&mut buf).unwrap();
        }
        drop(sock);
        serve(
            &listener,
            vec![
                reply("200 OK", "content-type: application/json\r\n", br#"{"held": 1000000}"#),
                reply("200 OK", "content-type: application/json\r\n", br#"{"closed": true}"#),
            ],
        )
    });
    assert_eq!(c.upload_sync("j", 3, &path), Ok(true));
    let seen = served.join().unwrap();
    // Asked how much was kept, with no body, naming the file by its digest.
    assert_eq!(seen[0].0, "POST /api/v1/jobs/j/sync/3?node_id=lab0 HTTP/1.1");
    assert!(seen[0].2.contains("content-range: bytes */8000000") && seen[0].1.is_empty());
    assert!(seen[0].2.contains(&digest), "{}", seen[0].2);
    // Then sent from there, and only from there.
    assert!(seen[1].2.contains("content-range: bytes 1000000-7999999/8000000"), "{}", seen[1].2);
    assert!(seen[1].2.contains(&digest));
    assert!(seen[1].1 == body[1_000_000..]);
}

#[test]
fn a_claim_is_given_up_by_the_machine_that_holds_it() {
    let (c, served) = orchestrator(vec![
        reply("200 OK", "content-type: application/json\r\n", br#"{"released": true}"#),
        reply("200 OK", "content-type: application/json\r\n", br#"{"released": false}"#),
        reply("404 Not Found", "", b"{}"),
    ]);
    assert_eq!(c.release_corpus(NAME), Ok(true));
    assert_eq!(c.release_corpus(NAME), Ok(false));
    // An orchestrator from before this route: a warning for the caller, not a claim.
    assert!(c.release_corpus(NAME).is_err());
    let seen = served.join().unwrap();
    assert_eq!(seen[0].0, format!("DELETE /api/v1/corpora/{NAME}?node_id=lab0 HTTP/1.1"));
}

#[test]
fn the_size_refused_here_is_the_size_the_orchestrator_refuses() {
    let src =
        std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../daemon/api/datasets.py"))
            .expect("daemon/api/datasets.py");
    let theirs: u64 = src
        .lines()
        .find_map(|l| l.strip_prefix("MAX_DATASET_BYTES = "))
        .expect("datasets.py no longer states MAX_DATASET_BYTES")
        .split('*')
        .map(|f| f.trim().parse::<u64>().expect("a product of integers"))
        .product();
    assert_eq!(MAX_SHARED_CORPUS, theirs);
}

#[test]
fn posting_eval_results_sends_json_to_orchestrator() {
    let (c, served) = orchestrator(vec![reply("200 OK", "", b"{\"ok\": true}")]);
    let payload = serde_json::json!({
        "node_id": "lab0",
        "eval_loss": 1.25,
        "perplexity": 3.49,
        "diverged": false,
    });
    c.post_job_eval("job-eval-test", &payload).unwrap();
    let seen = served.join().unwrap();
    assert!(seen[0].0.starts_with("POST /api/v1/jobs/job-eval-test/eval HTTP/1.1"));
    let posted: serde_json::Value = serde_json::from_slice(&seen[0].1).unwrap();
    assert_eq!(posted["node_id"], "lab0");
    assert_eq!(posted["eval_loss"], 1.25);
}

#[test]
fn posting_eval_failure_sends_json_to_orchestrator() {
    let (c, served) = orchestrator(vec![reply("200 OK", "", b"{\"ok\": true}")]);
    c.post_job_eval_failed("job-eval-test", "model loading failed").unwrap();
    let seen = served.join().unwrap();
    assert!(seen[0].0.starts_with("POST /api/v1/jobs/job-eval-test/eval/failed HTTP/1.1"));
    let posted: serde_json::Value = serde_json::from_slice(&seen[0].1).unwrap();
    assert_eq!(posted["node_id"], "lab0");
    assert_eq!(posted["reason"], "model loading failed");
}

#[test]
fn a_stage_the_pool_went_on_without_is_told_so_in_the_reply() {
    let (c, served) = orchestrator(vec![
        reply("409 Conflict", "content-type: application/json\r\n", br#"{"detail":"lab0 holds no stage of job j1"}"#),
        reply("409 Conflict", "content-type: application/json\r\n", br#"{"detail":"something else"}"#),
    ]);
    let got = c.report_progress("j1", &[]).expect("an answer, not a failure");
    assert_eq!(got.state, NOT_A_STAGE);
    assert!(c.report_progress("j1", &[]).is_err(), "any other refusal is still one");
    served.join().unwrap();
}

#[test]
fn a_stage_placed_again_is_told_so_apart_from_one_the_pool_forgot() {
    let (c, served) = orchestrator(vec![reply(
        "409 Conflict",
        "content-type: application/json\r\n",
        br#"{"detail":"lab0 holds no stage of job j1: it was placed again; ask for the new one"}"#,
    )]);
    let got = c.report_progress("j1", &[]).expect("an answer, not a failure");
    assert_eq!(got.state, PLACED_AGAIN);
    served.join().unwrap();
}

#[test]
fn an_upload_the_orchestrator_refuses_is_not_sent_again() {
    let (_scratch, path) = scratch("refused");
    let path = path.with_file_name("adapter.safetensors");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, b"lora weights").unwrap();
    let (c, served) =
        orchestrator(vec![reply("422 Unprocessable Entity", "", b"the body's SHA-256 is not the one declared")]);
    let shard = Shard { rank: 8, alpha: 16, targets: "q_proj".into(), step: 20, kind: "adapter" };
    let err = c.upload_adapter("j", &path, &shard).unwrap_err().to_string();
    assert!(err.starts_with("adapter upload rejected with 422"), "{err}");
    let seen = served.join().unwrap();
    assert_eq!(seen.len(), 1);
    assert!(seen[0].0.starts_with("POST /api/v1/jobs/j/adapter?node_id=lab0&rank=8&"), "{}", seen[0].0);
    assert!(seen[0].0.contains("step=20&kind=adapter") && seen[0].1 == b"lora weights");
    assert!(seen[0].2.contains("x-dscp-sha256: "));
}

#[test]
fn a_finished_adapter_an_outage_interrupted_is_sent_again() {
    // A coordinator restarting or taking the pool over answers the upload
    // with an outage, and the heartbeat registers again within seconds.
    // Given up at the first answer, the weights never left the machine.
    let (_scratch, path) = scratch("adapter-outage");
    let path = path.with_file_name("adapter.safetensors");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, b"lora weights").unwrap();
    let busy = || reply("503 Service Unavailable", "", b"busy");
    let (c, served) = orchestrator(vec![busy(), busy(), reply("200 OK", "", b"{}")]);
    let shard = Shard { rank: 8, alpha: 16, targets: "q_proj".into(), step: 99, kind: "adapter" };
    let deadline = Instant::now() + Duration::from_secs(30);
    c.upload_adapter_until("j", &path, &shard, deadline, &|| true).unwrap();
    let seen = served.join().unwrap();
    assert!(seen.last().unwrap().0.starts_with("POST /api/v1/jobs/j/adapter?"), "{}", seen.last().unwrap().0);
    assert_eq!(seen.last().unwrap().1, b"lora weights");
}

#[test]
fn an_assignment_poll_deserializes_stage_eval_and_ignores_unknown() {
    let stage_body = serde_json::json!({
        "assigned": true,
        "kind": "stage",
        "job_id": "job-stage",
        "model_name": "SmolLM2-135M",
        "stage_index": 0,
        "total_stages": 1,
        "layer_start": 0,
        "layer_end": 12,
    });
    let eval_body = serde_json::json!({
        "assigned": true,
        "kind": "eval",
        "job_id": "job-eval",
        "model_name": "SmolLM2-135M",
        "loss_chunk": 0,
        "adapter_url": "/api/v1/jobs/job-eval/eval/adapter",
        "dtype": "bfloat16",
        "lora_rank": 16,
        "lora_alpha": 32,
        "lora_mode": "attention",
        "batch": 4,
        "seq": 512,
        "eval_batches": 8,
    });
    let unknown_body = serde_json::json!({
        "assigned": true,
        "kind": "future_kind",
    });
    let idle_body = serde_json::json!({
        "assigned": false,
    });

    let (c, _served) = orchestrator(vec![
        reply("200 OK", "", &serde_json::to_vec(&stage_body).unwrap()),
        reply("200 OK", "", &serde_json::to_vec(&eval_body).unwrap()),
        reply("200 OK", "", &serde_json::to_vec(&unknown_body).unwrap()),
        reply("200 OK", "", &serde_json::to_vec(&idle_body).unwrap()),
    ]);

    let res1 = c.assignment().unwrap();
    match res1 {
        Some(WorkAssignment::Stage(a)) => {
            assert_eq!(a.job_id, "job-stage");
            // An older orchestrator names none of these: the trainer's own
            // defaults, which every job ran at (T9).
            assert_eq!((a.lr, a.weight_decay, a.lora_dropout), (1e-3, 0.0, 0.0));
            assert_eq!((a.lora_rank, a.lora_alpha), (8, 16));
        }
        other => panic!("expected WorkAssignment::Stage, got {:?}", other),
    }

    let res2 = c.assignment().unwrap();
    match res2 {
        Some(WorkAssignment::Eval(e)) => {
            assert_eq!(e.job_id, "job-eval");
            assert_eq!(e.dtype, "bfloat16");
            assert_eq!(e.lora_rank, 16);
            assert_eq!(e.lora_alpha, 32);
            assert_eq!(e.lora_mode, "attention");
            assert_eq!(e.batch, 4);
            assert_eq!(e.seq_len, 512);
            assert_eq!(e.eval_batches, 8);
        }
        other => panic!("expected WorkAssignment::Eval, got {:?}", other),
    }

    let res3 = c.assignment().unwrap();
    assert!(res3.is_none());

    let res4 = c.assignment().unwrap();
    assert!(res4.is_none());
}
