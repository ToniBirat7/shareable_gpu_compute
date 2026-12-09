//! What a worker sends the pool and fetches from it: shards, syncs, peer
//! shares, verdicts, adapters, datasets and corpora (split out of `client.rs`, W25).

use super::*;

impl Client {
    /// Hand this stage's trained LoRA weights to the orchestrator.
    ///
    /// Raw bytes, not multipart: it is one file with no fields around it. The
    /// orchestrator checks the sender against the plan and puts the shards back
    /// together in layer order once every stage has sent one.
    ///
    /// This is the artefact the job exists to produce (D2: the submitter owns
    /// these weights, not the machines that computed them), so a failure here
    /// is reported loudly even though the training itself succeeded.
    pub fn upload_adapter(&self, job_id: &str, path: &std::path::Path, shard: &Shard) -> Result<String, Failed> {
        let bytes =
            std::fs::metadata(path).map_err(|e| Failed::Refused(format!("cannot read {}: {e}", path.display())))?.len();
        let query = [
            ("rank", shard.rank.to_string()),
            ("alpha", shard.alpha.to_string()),
            ("targets", shard.targets.clone()),
            ("step", shard.step.to_string()),
            ("kind", shard.kind.to_string()),
        ];
        self.send_file_said("adapter upload", &format!("/jobs/{job_id}/adapter"), &query, path)?;
        Ok(format!("{bytes} bytes"))
    }

    /// `upload_adapter`, sent again after an outage until `deadline` or until
    /// `go_on` says stop. An outage is a coordinator taking the pool over or
    /// restarting (401 "register again", which the heartbeat answers within
    /// seconds), or one too busy to answer: given up at the first one, the
    /// finished weights stayed on this machine for good (review, 2026-11-08).
    pub fn upload_adapter_until(
        &self,
        job_id: &str,
        path: &std::path::Path,
        shard: &Shard,
        deadline: Instant,
        go_on: &dyn Fn() -> bool,
    ) -> Result<String, Failed> {
        loop {
            match self.upload_adapter(job_id, path, shard) {
                Err(Failed::Cut(e)) if Instant::now() < deadline && go_on() => {
                    warn!("  {e}; sending it again");
                    thread::sleep(UPLOAD_AGAIN);
                }
                other => return other,
            }
        }
    }

    /// Send a file with its SHA-256, and continue from what the orchestrator
    /// kept when a try is cut.
    ///
    /// The orchestrator checks the digest over the whole file before the file
    /// takes its name there, so what a merge or an outer step reads is what
    /// this machine wrote. A try that stops is asked about (`content-range:
    /// bytes */<total>`) and the rest is sent from there: over campus Wi-Fi a
    /// checkpoint is a minute, and a lid closing in the last seconds of it
    /// should not cost the whole minute again. `Ok` is the reply's body.
    fn send_file(
        &self,
        what: &str,
        route: &str,
        query: &[(&str, String)],
        path: &std::path::Path,
    ) -> Result<String, String> {
        self.send_file_said(what, route, query, path).map_err(|e| e.to_string())
    }

    /// `send_file`, saying whether a failure is an answer or an outage: a 4xx
    /// is the orchestrator's word, and sending again will not change it.
    fn send_file_said(
        &self,
        what: &str,
        route: &str,
        query: &[(&str, String)],
        path: &std::path::Path,
    ) -> Result<String, Failed> {
        use std::io::{Seek, SeekFrom};

        let unreadable = |e: std::io::Error| Failed::Refused(format!("cannot read {}: {e}", path.display()));
        let total = std::fs::metadata(path).map_err(unreadable)?.len();
        let digest = hex::encode(crate::storage::digest(path).map_err(unreadable)?);
        let post = |http: &reqwest::blocking::Client, api: &str| {
            http.post(format!("{api}{route}"))
                .query(&[("node_id", self.node_id.as_str())])
                .query(query)
                .header("x-dscp-sha256", digest.as_str())
        };
        let mut from = 0u64;
        let mut stalled = 0;
        loop {
            let sent = self.heavy(|http, api| {
                let unreadable = |e: std::io::Error| format!("cannot read {}: {e}", path.display());
                let mut file = std::fs::File::open(path).map_err(unreadable)?;
                file.seek(SeekFrom::Start(from)).map_err(unreadable)?;
                let req = post(http, api)
                    .header("content-type", "application/octet-stream")
                    // The default 10 s covers a request, not a 20 MB upload
                    // over campus Wi-Fi. Spike 1 measured 9.8 MB/s in its slow
                    // direction.
                    .timeout(Duration::from_secs(180))
                    .body(reqwest::blocking::Body::sized(file, total - from));
                Ok(if from > 0 {
                    req.header("content-range", format!("bytes {from}-{}/{total}", total - 1))
                } else {
                    req
                })
            });
            let cut = match sent {
                Ok(resp) if resp.status().is_success() => {
                    return resp.text().map_err(|e| Failed::Cut(format!("{what} reply could not be read: {e}")));
                }
                Ok(resp) => {
                    let status = resp.status();
                    let text = resp.text().unwrap_or_default();
                    // A 409 that says what is held: this try started from the
                    // wrong place, which asking again puts right. Any other
                    // refusal is an answer, and sending again will not change it.
                    let misplaced = status == reqwest::StatusCode::CONFLICT
                        && serde_json::from_str::<serde_json::Value>(&text).is_ok_and(|v| v["detail"]["held"].is_u64());
                    if !misplaced {
                        let said = format!("{what} rejected with {status}: {text}");
                        if status == reqwest::StatusCode::UNAUTHORIZED {
                            WAKE.forgotten();
                        }
                        return Err(if outage(status, device_refused()) {
                            Failed::Cut(said)
                        } else {
                            Failed::Refused(said)
                        });
                    }
                    "the orchestrator held another length than this try continued from".to_string()
                }
                Err(e) => e,
            };
            thread::sleep(CORPUS_RETRY);
            let asked = self
                .heavy(|http, api| {
                    Ok(post(http, api)
                        .header("content-range", format!("bytes */{total}"))
                        .timeout(Duration::from_secs(30)))
                })
                .ok();
            let kept = match asked {
                Some(resp) if resp.status().is_success() => resp
                    .capped_json::<serde_json::Value>()
                    .ok()
                    .and_then(|v| v["held"].as_u64())
                    // All of it kept and no reply is a file the orchestrator never
                    // finished checking: sent again whole.
                    .filter(|kept| *kept < total)
                    .unwrap_or(0),
                Some(resp) if resp.status().is_client_error() => {
                    // Refused before a byte of the body was read (D14), which
                    // reaches this end as a cut connection, not as the answer:
                    // asked with no body, the answer arrives (W14).
                    let status = resp.status();
                    let text = resp.text().unwrap_or_default();
                    let said = format!("{what} rejected with {status}: {text}");
                    if status == reqwest::StatusCode::UNAUTHORIZED {
                        WAKE.forgotten();
                    }
                    return Err(if outage(status, device_refused()) {
                        Failed::Cut(said)
                    } else {
                        Failed::Refused(said)
                    });
                }
                _ => 0,
            };
            stalled = if kept > from { 0 } else { stalled + 1 };
            if stalled >= UPLOAD_STALLS {
                return Err(Failed::Cut(format!("{what} failed: {cut}; gave up with {kept} of {total} bytes kept")));
            }
            warn!("  {what} cut at {kept} of {total} bytes ({cut}); sending the rest");
            from = kept;
        }
    }

    /// Put this stage's weights in as its group's contribution to one outer step.
    ///
    /// Returns whether the step closed on this upload. Not an error either way:
    /// a stage that is not last simply waits, and the caller polls.
    pub fn upload_sync(&self, job_id: &str, outer_step: u32, path: &std::path::Path) -> Result<bool, Failed> {
        let body = self.send_file_said("sync upload", &format!("/jobs/{job_id}/sync/{outer_step}"), &[], path)?;
        let v: serde_json::Value =
            serde_json::from_str(&body).map_err(|e| Failed::Refused(format!("sync upload reply was not JSON: {e}")))?;
        match uplink_said(&v) {
            Some(p) => status::raise(p),
            None => status::clear("uplink-slow"),
        }
        // `accepted: false` means this stage was late and the step is already
        // closed - which is a reason to go and fetch, not a reason to fail.
        Ok(v["closed"].as_bool().unwrap_or(false) || !v["accepted"].as_bool().unwrap_or(true))
    }

    /// The averaged weights for this stage's layers, once every group has arrived.
    ///
    /// `Ok(SyncStatus::Pending)` while the step is still open, which is the normal answer for
    /// however long the slowest group takes. Written by rename so the trainer,
    /// which is watching for the file, cannot read a half-written one.
    pub fn fetch_sync(&self, job_id: &str, outer_step: u32, into: &std::path::Path) -> Result<SyncStatus, String> {
        // What the weights came with, written before they take their name: the
        // trainer is polling for exactly that path and reads this beside it.
        let beside = |headers: &reqwest::header::HeaderMap| {
            let text = |name: &str| headers.get(name).and_then(|v| v.to_str().ok());
            let span = match (
                text("x-dscp-span-start").and_then(|s| s.parse::<i64>().ok()),
                text("x-dscp-span-end").and_then(|s| s.parse::<i64>().ok()),
            ) {
                (Some(start), Some(end)) => {
                    let epoch = text("x-dscp-span-epoch").and_then(|s| s.parse::<u64>().ok());
                    Some((start, end, epoch.unwrap_or(0)))
                }
                _ => None,
            };
            let reseed = text("x-dscp-reseed").is_some_and(|s| s == "1" || s == "true");
            // D35: the group's updates per step for the interval these weights start.
            let rate = text("x-dscp-rate").and_then(|s| s.parse::<f64>().ok());
            let served = text("x-dscp-outer-step").and_then(|s| s.parse::<u32>().ok()).unwrap_or(outer_step + 1);
            write_served(into, served, reseed, rate, span);
        };
        // Streamed beside and renamed once its digest matches, so the trainer
        // cannot load whatever had arrived so far, and a fetch that is cut asks
        // for the rest: a stage's slice at 1.7B is over a gigabyte.
        let ask = Ask { what: "sync", route: &format!("/jobs/{job_id}/sync/{outer_step}"), query: &[] };
        match self.fetch_resumed(&ask, into, &beside)? {
            Fetched::Whole(n) => Ok(SyncStatus::Done(n)),
            // 202: the step is still open.
            Fetched::Told(v) => {
                let waiting_for_me = v
                    .get("waiting_for")
                    .and_then(|w| w.as_object())
                    .map(|w| {
                        w.values().any(|val| {
                            val.as_str() == Some(&self.node_id)
                                || val
                                    .as_array()
                                    .is_some_and(|arr| arr.iter().any(|item| item.as_str() == Some(&self.node_id)))
                        })
                    })
                    .unwrap_or(false);
                if waiting_for_me {
                    Ok(SyncStatus::NeedUpload)
                } else {
                    Ok(SyncStatus::Pending)
                }
            }
        }
    }

    /// Offer this stage's tensors in place of its weights: a peer outer sync
    /// (`docs/design/PEER_SYNC.md`). True means the orchestrator allows one for
    /// this step; false, including an orchestrator that predates the endpoint,
    /// means the hub.
    pub fn peer_manifest(
        &self,
        job_id: &str,
        outer_step: u32,
        tensors: &std::collections::BTreeMap<String, u64>,
    ) -> bool {
        let body = serde_json::json!({ "tensors": tensors });
        let Ok(resp) = self.heavy(|http, api| {
            Ok(http
                .post(format!("{api}/jobs/{job_id}/sync/{outer_step}/manifest"))
                .query(&[("node_id", self.node_id.as_str())])
                .json(&body)
                .timeout(Duration::from_secs(30)))
        }) else {
            return false;
        };
        resp.status().is_success()
            && resp.capped_json::<serde_json::Value>().map(|v| v["path"] == "peer").unwrap_or(false)
    }

    /// `GET .../sync/{step}/{what}` (`plan` or `served`): `None` while the
    /// orchestrator answers 202.
    pub fn peer_poll(&self, job_id: &str, outer_step: u32, what: &str) -> Result<Option<serde_json::Value>, String> {
        let resp = self
            .heavy(|http, api| {
                Ok(http
                    .get(format!("{api}/jobs/{job_id}/sync/{outer_step}/{what}"))
                    .query(&[("node_id", self.node_id.as_str())])
                    .timeout(Duration::from_secs(30)))
            })
            .map_err(|e| format!("peer {what} failed: {e}"))?;
        if resp.status() == reqwest::StatusCode::ACCEPTED {
            return Ok(None);
        }
        if !resp.status().is_success() {
            return Err(format!("peer {what} rejected with {}", resp.status()));
        }
        resp.capped_json().map(Some).map_err(|e| format!("peer {what} reply was not JSON: {e}"))
    }

    /// This member's exchange failed: the step goes to the hub for everyone.
    pub fn peer_fallback(&self, job_id: &str, outer_step: u32, reason: &str) {
        let body = serde_json::json!({ "reason": reason });
        let _ = self.heavy(|http, api| {
            Ok(http
                .post(format!("{api}/jobs/{job_id}/sync/{outer_step}/fallback"))
                .query(&[("node_id", self.node_id.as_str())])
                .json(&body)
                .timeout(Duration::from_secs(30)))
        });
    }

    /// This owner's averaged tensors: its part of the step's record.
    pub fn peer_share(&self, job_id: &str, outer_step: u32, path: &std::path::Path) -> Result<(), String> {
        self.send_file("share upload", &format!("/jobs/{job_id}/sync/{outer_step}/share"), &[], path).map(|_| ())
    }

    /// One spot-check to run, or nothing (#33, D14).
    ///
    /// Asked for only when this machine has no assignment. Verification is real
    /// GPU work and a stage that stopped training to check somebody else's
    /// arithmetic would be trading the pool's throughput for its own audit.
    ///
    /// A 403 is the ordinary answer on a Tier 2 machine - verification is Tier 1
    /// work by D16, because a verdict decides whether somebody is paid - so it is
    /// reported as "nothing to do" rather than as an error that would fill a
    /// laptop's log every five seconds.
    pub fn verification_work(&self) -> Result<Option<Challenge>, String> {
        let resp = self
            .authed(self.http().get(self.url("/verify/work")))
            .query(&[("limit", "1")])
            .send()
            .map_err(|e| format!("asking for verification work failed: {e}"))?;
        if resp.status() == reqwest::StatusCode::FORBIDDEN {
            return Ok(None);
        }
        if !resp.status().is_success() {
            return Err(format!("verification work rejected with {}", resp.status()));
        }
        let v: serde_json::Value = resp.capped_json().map_err(|e| format!("verification work was not JSON: {e}"))?;
        let first = match v["work"].as_array().and_then(|a| a.first()) {
            Some(one) => one.clone(),
            None => return Ok(None),
        };
        let ch: Challenge = serde_json::from_value(first).map_err(|e| format!("unusable challenge: {e}"))?;
        local_names(&ch.job_id, &ch.model_name)?;
        Ok(Some(ch))
    }

    /// Send what this machine computed for a challenged micro-batch.
    ///
    /// The evidence and not the tensor: a real boundary activation is around a
    /// million floats. And no verdict - the orchestrator compares against the
    /// claim, so a verifier can decline to answer but cannot decide an answer.
    pub fn submit_verdict(&self, job_id: &str, body: &serde_json::Value) -> Result<bool, String> {
        let resp = self
            .authed(self.http().post(self.url(&format!("/jobs/{job_id}/verdict"))))
            .json(body)
            .send()
            .map_err(|e| format!("submitting a verdict failed: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("verdict rejected with {}: {}", resp.status(), resp.text().unwrap_or_default()));
        }
        let v: serde_json::Value = resp.capped_json().map_err(|e| format!("the verdict reply was not JSON: {e}"))?;
        Ok(v["ok"].as_bool().unwrap_or(false))
    }

    /// Fetch the merged adapter to resume a job from.
    ///
    /// The whole model's weights, not this stage's: a re-plan moves layers
    /// between machines, so the stage that takes over a dead node's range needs
    /// the same file the node itself would have read. The trainer picks out the
    /// keys for the layers it now holds.
    /// `at_step` is the step this stage resumes at. The orchestrator serves
    /// nothing newer: after a loss-spike rollback, newer is the weights that
    /// spiked.
    pub fn fetch_adapter(
        &self,
        job_id: &str,
        into: &std::path::Path,
        kind: &str,
        at_step: Option<i64>,
    ) -> Result<u64, String> {
        let mut query = vec![("kind", kind.to_string())];
        if let Some(step) = at_step {
            query.push(("step", step.to_string()));
        }
        // The resume endpoint, not the artefact one. That one is assembled from
        // the shards of whichever stages are running now, and the stage asking
        // this question is one that has not uploaded anything yet, so it would
        // always be told the set is incomplete.
        let ask = Ask { what: kind, route: &format!("/jobs/{job_id}/resume"), query: &query };
        match self.fetch_resumed(&ask, into, &|_| {})? {
            Fetched::Whole(n) => Ok(n),
            Fetched::Told(v) => Err(format!("{kind} fetch answered {v} where the file was expected")),
        }
    }

    /// The adapter as it was at `step` exactly, for a verifier (W3): the claim
    /// it checks was computed from those weights and no others, and LoRA
    /// weights move every step. Err, and nothing kept, when the pool no longer
    /// holds that point, so the check is skipped rather than failed against an
    /// older or newer checkpoint.
    pub fn fetch_adapter_at(&self, job_id: &str, into: &std::path::Path, step: i64) -> Result<u64, String> {
        let query = vec![("kind", "adapter".to_string()), ("step", step.to_string())];
        let ask = Ask { what: "adapter", route: &format!("/jobs/{job_id}/resume"), query: &query };
        let served = std::cell::Cell::new(None::<i64>);
        let note = |h: &reqwest::header::HeaderMap| {
            served.set(h.get("x-dscp-step").and_then(|v| v.to_str().ok()).and_then(|s| s.parse().ok()));
        };
        let n = match self.fetch_resumed(&ask, into, &note)? {
            Fetched::Whole(n) => n,
            Fetched::Told(v) => return Err(format!("adapter fetch answered {v} where the file was expected")),
        };
        if served.get() != Some(step) {
            let _ = std::fs::remove_file(into);
            return Err(format!(
                "the pool no longer holds the weights at step {step} (it served {}); skipping this check",
                served.get().map_or("no step".to_string(), |s| format!("step {s}"))
            ));
        }
        Ok(n)
    }

    /// Fetch an adapter a served request named, for the stage that must attach it.
    ///
    /// The whole model's adapter, from the serving job's own route: a worker
    /// has no operator token, and holding a stage of the serving job is what
    /// entitles it. Streamed beside, checked by digest, renamed.
    pub fn fetch_served_adapter(&self, job_id: &str, adapter: &str, into: &std::path::Path) -> Result<u64, String> {
        let ask = Ask { what: "adapter", route: &format!("/jobs/{job_id}/adapters/{adapter}"), query: &[] };
        match self.fetch_resumed(&ask, into, &|_| {})? {
            Fetched::Whole(n) => Ok(n),
            Fetched::Told(v) => Err(format!("adapter fetch answered {v} where the file was expected")),
        }
    }

    /// Fetch the assembled adapter for post-training evaluation.
    pub fn fetch_eval_adapter(&self, job_id: &str, into: &std::path::Path) -> Result<u64, String> {
        let ask = Ask { what: "eval_adapter", route: &format!("/jobs/{job_id}/eval/adapter"), query: &[] };
        match self.fetch_resumed(&ask, into, &|_| {})? {
            Fetched::Whole(n) => Ok(n),
            Fetched::Told(v) => Err(format!("eval adapter fetch answered {v} where the file was expected")),
        }
    }

    /// Report post-training evaluation results for a finished job.
    pub fn post_job_eval(&self, job_id: &str, payload: &serde_json::Value) -> Result<(), String> {
        let resp = self
            .authed(self.http().post(self.url(&format!("/jobs/{job_id}/eval"))).json(payload))
            .send()
            .map_err(|e| format!("posting eval results failed: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("posting eval results rejected with {}", resp.status()));
        }
        Ok(())
    }

    /// Report evaluation failure for a finished job.
    pub fn post_job_eval_failed(&self, job_id: &str, reason: &str) -> Result<(), String> {
        let payload = serde_json::json!({
            "node_id": &self.node_id,
            "reason": reason,
        });
        let resp = self
            .authed(self.http().post(self.url(&format!("/jobs/{job_id}/eval/failed"))).json(&payload))
            .send()
            .map_err(|e| format!("posting eval failure failed: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("posting eval failure rejected with {}", resp.status()));
        }
        Ok(())
    }

    /// Fetch an uploaded corpus, unless it is already here.
    ///
    /// Skipped when the file exists, because the orchestrator names a dataset
    /// by its content hash: the same id is always the same bytes, so a second
    /// download can only produce what is already on disk. That is what makes a
    /// re-plan onto the same machine cheap, and a recovery not re-download a
    /// corpus mid-run.
    pub fn fetch_dataset(&self, dataset_id: &str, into: &std::path::Path) -> Result<u64, String> {
        if let Ok(meta) = std::fs::metadata(into) {
            let clean = dataset_id.strip_suffix(".jsonl").unwrap_or(dataset_id);
            let is_hash = clean.len() >= 32 && clean.chars().all(|c| c.is_ascii_hexdigit());
            let valid = if is_hash {
                crate::storage::digest(into)
                    .ok()
                    .map(hex::encode)
                    .is_some_and(|h| clean.starts_with(&h) || h.starts_with(clean))
            } else {
                true
            };
            if valid {
                return Ok(meta.len());
            }
            warn!("  dataset {} at {} is damaged at rest; removing to refetch", dataset_id, into.display());
            let _ = std::fs::remove_file(into);
        }
        // Streamed beside and renamed once its digest matches, as a built
        // corpus is: never in memory, and a transfer that is cut is continued.
        let ask = Ask { what: "dataset", route: &format!("/datasets/{dataset_id}"), query: &[] };
        match self.fetch_resumed(&ask, into, &|_| {})? {
            Fetched::Whole(n) => Ok(n),
            Fetched::Told(v) => Err(format!("dataset fetch answered {v} where the file was expected")),
        }
    }

    /// Ask the pool for a built corpus, and take it if there is one.
    ///
    /// Streamed to a file beside `into` and renamed, never held in memory: a
    /// corpus is as large as the dataset, and the trainer that is watching for
    /// `into` must not see half of one. The digest is checked before the
    /// rename, so a transfer cut short is no file rather than a short corpus.
    ///
    /// A transfer that is cut keeps what arrived and asks for the rest, as a
    /// model download does (`daemon/models/fetch.py`): on Wi-Fi a gigabyte is
    /// minutes, and a lid closing in the last of them should cost seconds.
    pub fn fetch_corpus(&self, name: &str, into: &std::path::Path) -> Result<Shared, String> {
        let ask = Ask { what: "corpus", route: &format!("/corpora/{name}"), query: &[] };
        Ok(match self.fetch_resumed(&ask, into, &|_| {})? {
            Fetched::Whole(n) => Shared::Got(n),
            Fetched::Told(v) if v["state"] == "wait" => Shared::Wait,
            Fetched::Told(_) => Shared::Build,
        })
    }

    /// Ask the pool for some of a corpus's windows: the ones this machine is
    /// leased, or the held-out set (D25). `None` when the pool has no span to
    /// send and says what to do instead (`absent`, `whole`).
    ///
    /// Checked and placed as a corpus is, so the trainer watching for `into`
    /// sees a whole span or none.
    pub fn fetch_span(
        &self,
        name: &str,
        query: &[(&str, String)],
        into: &std::path::Path,
    ) -> Result<Option<u64>, String> {
        let ask = Ask { what: "span", route: &format!("/corpora/{name}/span"), query };
        Ok(match self.fetch_resumed(&ask, into, &|_| {})? {
            Fetched::Whole(n) => Some(n),
            Fetched::Told(_) => None,
        })
    }

    /// A file the orchestrator serves with its SHA-256, kept through cuts.
    ///
    /// `placed` runs once the digest has matched and before the file takes its
    /// name: whatever has to be beside the file when a reader first sees it.
    pub(super) fn fetch_resumed(
        &self,
        ask: &Ask,
        into: &std::path::Path,
        placed: &dyn Fn(&reqwest::header::HeaderMap),
    ) -> Result<Fetched, String> {
        let got = self.fetch_kept(ask, into, placed);
        if self.shows && shown_as(ask.what).is_some() {
            crate::status::fetched();
        }
        got
    }

    fn fetch_kept(
        &self,
        ask: &Ask,
        into: &std::path::Path,
        placed: &dyn Fn(&reqwest::header::HeaderMap),
    ) -> Result<Fetched, String> {
        let temp = into.with_extension("part");
        let held = |p: &std::path::Path| std::fs::metadata(p).map(|m| m.len()).unwrap_or(0);
        let mut stalled = 0;
        let mut outages = 0;
        loop {
            let before = held(&temp);
            let cut = match self.fetch_once(ask, into, &temp, placed) {
                Ok(fetched) => return Ok(fetched),
                Err(Failed::Refused(e)) => return Err(e),
                Err(Failed::Cut(e)) => e,
            };
            let now = held(&temp);
            // Nothing kept is nothing to resume, and the caller decides what
            // next; but an answer that was an outage is asked again first, a
            // few seconds' worth: a takeover's new token is that far away.
            if now == 0 {
                outages += 1;
                if !cut.contains(" fetch answered ") || outages >= CORPUS_STALLS {
                    return Err(cut);
                }
                warn!("  {cut}; asking again");
                thread::sleep(CORPUS_RETRY);
                continue;
            }
            stalled = if now > before { 0 } else { stalled + 1 };
            if stalled >= CORPUS_STALLS {
                return Err(format!("{cut}; gave up with {now} bytes kept for the next try"));
            }
            warn!("  {} transfer cut at {now} bytes ({cut}); asking for the rest", ask.what);
            thread::sleep(CORPUS_RETRY);
        }
    }

    fn fetch_once(
        &self,
        ask: &Ask,
        into: &std::path::Path,
        temp: &std::path::Path,
        placed: &dyn Fn(&reqwest::header::HeaderMap),
    ) -> Result<Fetched, Failed> {
        use sha2::{Digest, Sha256};
        use std::io::{Read, Write};

        let what = ask.what;
        let have = std::fs::metadata(temp).map(|m| m.len()).unwrap_or(0);
        let mut resp = self
            .heavy(|http, api| {
                let req = http
                    .get(format!("{api}{}", ask.route))
                    .query(&[("node_id", self.node_id.as_str())])
                    .query(ask.query)
                    .timeout(CORPUS_TIMEOUT);
                Ok(if have > 0 { req.header("range", format!("bytes={have}-")) } else { req })
            })
            .map_err(|e| Failed::Cut(format!("{what} fetch failed: {e}")))?;
        let status = resp.status();
        if status == reqwest::StatusCode::ACCEPTED {
            // The pool no longer has what a kept part came from.
            let _ = std::fs::remove_file(temp);
            let v: serde_json::Value =
                resp.capped_json().map_err(|e| Failed::Refused(format!("{what} reply was not JSON: {e}")))?;
            return Ok(Fetched::Told(v));
        }
        if status == reqwest::StatusCode::RANGE_NOT_SATISFIABLE && have > 0 {
            // The part is longer than the file: not a resume point. Asked again
            // whole, once: with no part there is no range to refuse, and a
            // server that refuses one anyway is answered below rather than
            // asked until the stack runs out and the agent aborts (W12).
            let _ = std::fs::remove_file(temp);
            return self.fetch_once(ask, into, temp, placed);
        }
        if !status.is_success() {
            let said = resp.text().unwrap_or_default();
            // A coordinator taking the pool over (401 "register again") or
            // too busy to answer: worth asking again, and a 401 wakes the
            // heartbeat to register. Taken as an answer, a resume fetched
            // during a takeover started the stage fresh (review, 2026-11-08).
            if outage(status, device_refused()) {
                if status == reqwest::StatusCode::UNAUTHORIZED {
                    WAKE.forgotten();
                }
                return Err(Failed::Cut(format!("{what} fetch answered {status}: {said}")));
            }
            return Err(Failed::Refused(format!("{what} fetch rejected with {status}: {said}")));
        }
        let headers = resp.headers().clone();
        let want = headers.get("x-dscp-sha256").and_then(|v| v.to_str().ok()).unwrap_or_default().to_string();
        if want.is_empty() {
            // Not placed unchecked: every machine in a pool runs one version,
            // and a file nothing verified is what this exists to stop.
            return Err(Failed::Refused(format!(
                "the orchestrator sent the {what} with no digest; it is older than this worker"
            )));
        }
        if let Some(dir) = into.parent() {
            std::fs::create_dir_all(dir).map_err(|e| Failed::Refused(format!("cannot create {dir:?}: {e}")))?;
        }
        // The length is the bound: the body stops there, so a coordinator
        // cannot stream into this disk until it is full, and one that names
        // no length, or more than the disk holds, is refused before a byte.
        let Some(coming) = resp.content_length() else {
            return Err(Failed::Refused(format!("the {what} came with no length, so nothing bounds it")));
        };
        if let Some((free, _)) = into.parent().and_then(crate::disk_free_gb) {
            let free = (free * 1e9) as u64;
            if coming.saturating_add(FETCH_FLOOR_BYTES) > free {
                return Err(Failed::Refused(format!(
                    "the {what} is {coming} bytes and this disk has {free} free; it would leave less than {FETCH_FLOOR_BYTES}"
                )));
            }
        }
        let disk = |e: std::io::Error| Failed::Refused(format!("cannot write {temp:?}: {e}"));
        let mut hash = Sha256::new();
        let mut buf = vec![0u8; 1 << 20];
        let mut total = 0u64;
        // 206 continues the part; a 200 is the whole file, whatever was asked.
        let resumed = status == reqwest::StatusCode::PARTIAL_CONTENT;
        let shown = shown_as(what).filter(|_| self.shows);
        let size = Some(if resumed { have + coming } else { coming });
        let mut said: Option<Instant> = None;
        let mut file = if resumed {
            let mut kept = std::fs::File::open(temp).map_err(disk)?;
            loop {
                let n = kept.read(&mut buf).map_err(disk)?;
                if n == 0 {
                    break;
                }
                hash.update(&buf[..n]);
                total += n as u64;
            }
            std::fs::OpenOptions::new().append(true).open(temp).map_err(disk)?
        } else {
            std::fs::File::create(temp).map_err(disk)?
        };
        loop {
            let n = match resp.read(&mut buf) {
                Ok(n) => n,
                Err(e) => {
                    let _ = file.sync_all();
                    return Err(Failed::Cut(format!("{what} body failed: {e}")));
                }
            };
            if n == 0 {
                break;
            }
            hash.update(&buf[..n]);
            file.write_all(&buf[..n]).map_err(disk)?;
            total += n as u64;
            if let Some(kind) = shown {
                if said.is_none_or(|at| at.elapsed() >= PROGRESS_EVERY) {
                    said = Some(Instant::now());
                    crate::status::fetching(kind, total, size);
                }
            }
        }
        file.sync_all().map_err(disk)?;
        if hex::encode(hash.finalize()) != want {
            // Removed, or the next try would resume from bytes known to be wrong.
            let _ = std::fs::remove_file(temp);
            if resumed {
                // The part was of another file than the one now served: a slice
                // of an earlier step, a checkpoint since replaced. Asked for
                // again from the start, once, since nothing is kept now.
                return self.fetch_once(ask, into, temp, placed);
            }
            return Err(Failed::Refused(format!("the {what} arrived damaged ({total} bytes, digest does not match)")));
        }
        placed(&headers);
        std::fs::rename(temp, into).map_err(|e| Failed::Refused(format!("cannot place {into:?}: {e}")))?;
        Ok(Fetched::Whole(total))
    }

    /// Give the pool a corpus this machine holds, unless it already has it.
    ///
    /// `Ok(None)` when the pool had it. Asked first because the alternative is
    /// sending the whole file to be told it was not needed. `job_id` is the job
    /// it was built for: the coordinator marks a private job's corpus by it
    /// before the file is there to be asked for (D12).
    pub fn share_corpus(&self, name: &str, job_id: &str, path: &std::path::Path) -> Result<Option<u64>, String> {
        let bytes = std::fs::metadata(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?.len();
        if bytes > MAX_SHARED_CORPUS {
            return Err(format!(
                "{bytes} bytes is over the {MAX_SHARED_CORPUS} the pool carries; \
                 every machine that reads this dataset builds its own"
            ));
        }
        let probe = self
            .authed(self.http().get(self.url(&format!("/corpora/{name}"))))
            .query(&[("node_id", self.node_id.as_str()), ("probe", "true")])
            .send()
            .map_err(|e| format!("corpus probe failed: {e}"))?;
        if probe.status() == reqwest::StatusCode::OK {
            return Ok(None);
        }
        if probe.status() != reqwest::StatusCode::ACCEPTED {
            return Err(format!("corpus probe rejected with {}", probe.status()));
        }
        let resp = self
            .heavy(|http, api| {
                let file = std::fs::File::open(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
                Ok(http
                    .put(format!("{api}/corpora/{name}"))
                    .query(&[("node_id", self.node_id.as_str()), ("job_id", job_id)])
                    .header("content-type", "application/octet-stream")
                    .timeout(CORPUS_TIMEOUT)
                    .body(file))
            })
            .map_err(|e| format!("corpus upload failed: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("corpus upload rejected with {}: {}", resp.status(), resp.text().unwrap_or_default()));
        }
        Ok(Some(bytes))
    }

    /// Give up this machine's claim to build a corpus, so the next machine to
    /// ask is told to build instead of waiting out the claim.
    pub fn release_corpus(&self, name: &str) -> Result<bool, String> {
        let resp = self
            .authed(self.http().delete(self.url(&format!("/corpora/{name}"))))
            .query(&[("node_id", self.node_id.as_str())])
            .send()
            .map_err(|e| format!("corpus release failed: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("corpus release rejected with {}", resp.status()));
        }
        let body: serde_json::Value = resp.capped_json().map_err(|e| format!("corpus release: {e}"))?;
        Ok(body["released"].as_bool().unwrap_or(false))
    }
}
