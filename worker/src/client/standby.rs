//! Keeping the pool's state on a machine that may have to stand in as its
//! coordinator (D37; split out of `client.rs`, W25).

use super::*;

impl Client {
    /// Keep the pool's state as its coordinator last gave it, in `dir` (D37).
    ///
    /// Every machine keeps one, because any of them may be the one that has
    /// to stand in. `Some((term, seq))` when a newer copy arrived, `None` when
    /// the one held is the latest. The copy is checked against its digest
    /// before it replaces the last, so what is in `dir` is always a whole
    /// database: the newest that arrived intact.
    ///
    /// `replica.json` is written after the file is in place. Stopped between
    /// the two, this machine believes it holds an older copy than it does and
    /// asks again, which is the safe way round.
    pub fn keep_replica(&self, dir: &std::path::Path) -> Result<Option<(u64, u64)>, String> {
        let note = dir.join("replica.json");
        let held: serde_json::Value =
            std::fs::read(&note).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
        let db = dir.join("orchestrator.db");
        let have = match (held["term"].as_u64(), held["seq"].as_u64()) {
            (Some(term), Some(seq)) if db.exists() => format!("{term}.{seq}"),
            _ => String::new(),
        };
        let query = [("have", have)];
        let ask = Ask { what: "replica", route: "/replica", query: &query };
        let number = std::cell::Cell::new(None);
        let got = self.fetch_resumed(&ask, &db, &|headers| {
            let n = |name: &str| headers.get(name)?.to_str().ok()?.parse::<u64>().ok();
            number.set(n("x-dscp-term").zip(n("x-dscp-seq")));
        })?;
        let bytes = match got {
            Fetched::Told(_) => return Ok(None),
            Fetched::Whole(bytes) => bytes,
        };
        let (term, seq) = number.get().ok_or("the pool sent its state with no number")?;
        let said = serde_json::json!({
            "term": term, "seq": seq, "bytes": bytes, "at": crate::status::now(), "from": self.base(),
        });
        let temp = note.with_extension("json.part");
        std::fs::write(&temp, serde_json::to_vec_pretty(&said).map_err(|e| e.to_string())?)
            .and_then(|_| std::fs::rename(&temp, &note))
            .map_err(|e| format!("cannot write {note:?}: {e}"))?;
        Ok(Some((term, seq)))
    }

    /// Keep the list of who is in the pool, beside the copy of its state (D37).
    ///
    /// The same rows are in the database, which this program does not read;
    /// this is them as a machine that votes needs them: each machine, its
    /// key, and what ranks it. Returns how many machines are in it.
    pub fn keep_roster(&self, dir: &std::path::Path) -> Result<usize, String> {
        let resp = self
            .authed(self.http().get(self.url("/replica/roster")).query(&[("node_id", self.node_id.as_str())]))
            .send()
            .map_err(|e| format!("roster: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("roster rejected with {}", resp.status()));
        }
        let said: serde_json::Value = resp.capped_json().map_err(|e| format!("roster: {e}"))?;
        let count = said["roster"].as_array().ok_or("roster: the pool sent no list")?.len();
        let note = dir.join("roster.json");
        let temp = note.with_extension("json.part");
        std::fs::create_dir_all(dir)
            .and_then(|_| std::fs::write(&temp, serde_json::to_vec_pretty(&said).unwrap_or_default()))
            .and_then(|_| std::fs::rename(&temp, &note))
            .map_err(|e| format!("cannot write {note:?}: {e}"))?;
        Ok(count)
    }

    /// Keep the files the pool's state names, beside the copy of it (D37).
    ///
    /// The database's rows point at files: the weights at a job's last outer
    /// close, the point it resumes from. A copy of the database without them
    /// knows every job and can resume none. The pool lists them with their
    /// digests; this fetches the ones not held, and removes the ones no longer
    /// listed, which are a finished job's. Returns how many it fetched and how
    /// many it now holds.
    ///
    /// A path is `shards/<job>/<name>` or `datasets/<name>` and nothing else is
    /// written: what the pool says is a name, and is never joined to a folder
    /// as a path.
    pub fn keep_replica_files(&self, dir: &std::path::Path) -> Result<(usize, usize), String> {
        #[derive(Deserialize)]
        struct Listed {
            files: Vec<Entry>,
            #[serde(default)]
            left_out: Vec<serde_json::Value>,
        }
        #[derive(Deserialize)]
        struct Entry {
            path: String,
            bytes: u64,
            sha256: String,
        }
        let resp = self
            .authed(self.http().get(self.url("/replica/files")).query(&[("node_id", self.node_id.as_str())]))
            .send()
            .map_err(|e| format!("replica files: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("replica files rejected with {}", resp.status()));
        }
        let listed: Listed = resp.capped_json().map_err(|e| format!("replica files: {e}"))?;
        let note = dir.join("files.json");
        let held: std::collections::BTreeMap<String, String> = std::fs::read(&note)
            .ok()
            .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
            .and_then(|v| serde_json::from_value(v["files"].clone()).ok())
            .unwrap_or_default();
        let plain = one_part;
        let mut now = std::collections::BTreeMap::new();
        let mut fetched = 0;
        let (mut missed, mut first) = (0, None::<String>);
        for f in &listed.files {
            let parts: Vec<&str> = f.path.split('/').collect();
            // A job's own file, or an uploaded dataset a job reads (U2).
            let (local, route) = match parts.as_slice() {
                ["shards", job, name] if plain(job) && plain(name) => {
                    (dir.join("shards").join(job).join(name), format!("/replica/files/{job}/{name}"))
                }
                ["datasets", name] if plain(name) => {
                    (dir.join("datasets").join(name), format!("/replica/datasets/{name}"))
                }
                _ => return Err(format!("the pool named a file that is not one of a job's: {:?}", f.path)),
            };
            let have = std::fs::metadata(&local).map(|m| m.len()).ok();
            if held.get(&f.path) != Some(&f.sha256) || have != Some(f.bytes) {
                let ask = Ask { what: "replica file", route: &route, query: &[] };
                // One file that cannot be had is not the others. Over a slow
                // link a file named by its step is replaced before it arrives
                // and its fetch answers 404; stopping there left every file
                // after it unfetched, round after round (2026-10-12).
                if let Err(e) = self.fetch_resumed(&ask, &local, &|_| {}) {
                    missed += 1;
                    first.get_or_insert(e);
                    continue;
                }
                fetched += 1;
            }
            now.insert(f.path.clone(), f.sha256.clone());
        }
        // A part of a file no longer listed is never asked for again.
        let wanted: std::collections::BTreeSet<std::path::PathBuf> =
            listed.files.iter().map(|f| dir.join(&f.path).with_extension("part")).collect();
        // What is no longer listed is a job that ended, or one grown past
        // what a standby holds.
        for job in std::fs::read_dir(dir.join("shards")).into_iter().flatten().flatten() {
            let name = job.file_name().to_string_lossy().into_owned();
            for file in std::fs::read_dir(job.path()).into_iter().flatten().flatten() {
                let rel = format!("shards/{name}/{}", file.file_name().to_string_lossy());
                // A part is a transfer that was cut; the next round continues it.
                let part = rel.ends_with(".part") && wanted.contains(&file.path());
                if !now.contains_key(&rel) && !part {
                    let _ = std::fs::remove_file(file.path());
                }
            }
            let _ = std::fs::remove_dir(job.path());
        }
        for file in std::fs::read_dir(dir.join("datasets")).into_iter().flatten().flatten() {
            let rel = format!("datasets/{}", file.file_name().to_string_lossy());
            let part = rel.ends_with(".part") && wanted.contains(&file.path());
            if !now.contains_key(&rel) && !part {
                let _ = std::fs::remove_file(file.path());
            }
        }
        let said = serde_json::json!({"files": now, "left_out": listed.left_out});
        let temp = note.with_extension("json.part");
        std::fs::create_dir_all(dir)
            .and_then(|_| std::fs::write(&temp, serde_json::to_vec_pretty(&said).unwrap_or_default()))
            .and_then(|_| std::fs::rename(&temp, &note))
            .map_err(|e| format!("cannot write {note:?}: {e}"))?;
        if let Some(e) = first {
            return Err(format!("{} of {} file(s) held, {missed} not fetched: {e}", now.len(), listed.files.len()));
        }
        Ok((fetched, now.len()))
    }
}

/// What a standby's rounds remember of the last (D37).
#[derive(Default)]
pub(super) struct Kept {
    /// A refusal was said once: a pool with no database to copy answers the
    /// same every time, and thirty seconds apart that is a log of nothing else.
    refused: bool,
    /// Whether the last round fetched every file the copy names. Asked again
    /// until one has: they were asked for only when a newer copy came, and on
    /// a quiet pool (a heartbeat writes no row) a file missed once was never
    /// asked for again, while this machine went on saying it held that copy
    /// (review, 2026-11-08). False at the start, so a restart checks what it
    /// holds; a file held as listed is not fetched again.
    whole: bool,
}

/// One round of keeping the pool's state: the copy, its files, the roster.
pub(super) fn keep_standby(c: &Client, replica: &std::path::Path, beaten: bool, kept: &mut Kept) {
    // A roster asked for before this machine's first heartbeat describes
    // it with no storage, and so without the pool's word that it may
    // stand in. One held from before a restart is the better of the two
    // until that heartbeat, or a coordinator lost in those thirty seconds
    // takes this machine's right to stand with it.
    let wordless = |beaten: bool, dir: &std::path::Path| !beaten && dir.join("roster.json").is_file();
    match c.keep_replica(replica) {
        Ok(Some((term, seq))) => {
            kept.refused = false;
            // The rows changed, so what they point at may have.
            kept.whole = match c.keep_replica_files(replica) {
                Ok((fetched, held)) => {
                    println!("  holding the pool's state: term {term}, copy {seq}, {held} file(s), {fetched} fetched");
                    true
                }
                Err(e) => {
                    warn!("  holding the pool's state without its files: {e}");
                    false
                }
            };
            if wordless(beaten, replica) {
                return;
            }
            if let Err(e) = c.keep_roster(replica) {
                warn!("  holding the pool's state without its roster: {e}");
            }
        }
        Ok(None) => {
            kept.refused = false;
            if !kept.whole {
                kept.whole = match c.keep_replica_files(replica) {
                    Ok((fetched, held)) => {
                        if fetched > 0 {
                            println!("  holding the pool's files: {held} file(s), {fetched} fetched");
                        }
                        true
                    }
                    Err(_) => false,
                };
            }
            // The roster every time, changed copy or not. What a machine
            // holds is told with the ask above, so the roster kept with a
            // first copy says it holds none; and the pool's word that it
            // may stand in is renewed here, or runs out on a quiet pool.
            if !wordless(beaten, replica) {
                let _ = c.keep_roster(replica);
            }
        }
        Err(e) if !kept.refused => {
            kept.refused = true;
            warn!("  not holding the pool's state: {e}");
        }
        Err(_) => {}
    }
}
