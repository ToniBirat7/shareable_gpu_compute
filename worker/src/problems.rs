//! One catalogue of problems, the same everywhere (ZERO_SETUP 4.6).
//!
//! `daemon/problems.json` is compiled in, and it is the file the coordinator
//! reads (`daemon/problems.py`): a condition has one code, one sentence and
//! one remedy, whichever of the terminal, the app and the page is saying it.

use serde::{Deserialize, Serialize};

const CATALOGUE: &str = include_str!("../../daemon/problems.json");

/// Read back as `daemon/problems.py` writes one, for a failure the fetcher
/// can name (`--problem-file`, T13b).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Problem {
    pub code: String,
    /// `fixing-itself`, `one-action` or `cannot-run`.
    pub kind: String,
    pub sentence: String,
    /// The one thing to do, usually a command. Empty when there is nothing.
    pub remedy: String,
    /// What the app can do about it itself, as a button (F16): `free-space`,
    /// `restart-worker` or `join`. Empty, and not written, for the rest.
    #[serde(skip_serializing_if = "String::is_empty", default)]
    pub action: String,
}

impl Problem {
    /// As a terminal prints it: the sentence, and the remedy on its own line.
    pub fn lines(&self) -> String {
        if self.remedy.is_empty() {
            self.sentence.clone()
        } else {
            format!("{}\n  -> {}", self.sentence, self.remedy)
        }
    }
}

/// The problem `code`, with `{name}` in its sentence and remedy filled in.
///
/// A code the catalogue does not have is a mistake in this program, caught by
/// the test below for every code it uses; at run time it still says something.
pub fn say(code: &str, fields: &[(&str, &str)]) -> Problem {
    let all: serde_json::Value = serde_json::from_str(CATALOGUE).unwrap_or_default();
    let entry = &all[code];
    let fill = |key: &str| {
        let mut text = entry[key].as_str().unwrap_or_default().to_string();
        for (name, value) in fields {
            text = text.replace(&format!("{{{name}}}"), value);
        }
        text
    };
    Problem {
        code: code.to_string(),
        kind: entry["kind"].as_str().unwrap_or("one-action").to_string(),
        sentence: if entry.is_null() { code.to_string() } else { fill("sentence") },
        remedy: fill("remedy"),
        action: entry["action"].as_str().unwrap_or_default().to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_code_this_program_raises_is_in_the_catalogue_and_fills_whole() {
        let used: [(&str, &[(&str, &str)]); 28] = [
            ("version-differs", &[("pool", "0.11.0"), ("mine", "0.10.1")]),
            ("pool-unreachable", &[]),
            ("pool-forgot", &[]),
            ("device-refused", &[("name", "lab0")]),
            ("join-link-bad", &[("why", "that join link is incomplete; copy the whole of it")]),
            ("join-unanswered", &[("tried", "  http://10.0.0.5:47615: unreachable"), ("port", "47615")]),
            ("join-invitation-expired", &[]),
            ("join-name-taken", &[("first", "lab0"), ("second", "lab0-3f2a")]),
            ("not-joined", &[("so", "there is nothing to follow")]),
            ("register-refused", &[("why", "401")]),
            ("job-start-failed", &[("job", "j1"), ("why", "no runtime at ~/.dscp/runtime")]),
            ("pairing-refused", &[("why", "no identity")]),
            ("disk-low", &[("free", "1.2 GB")]),
            ("no-nvidia-here", &[]),
            ("disk-removable", &[]),
            (
                "mac-background-denied",
                &[("home", "/Volumes/Mac/dscp/home"), ("exe", "/Volumes/Mac/dscp/bin/dscp-worker")],
            ),
            ("links-unsealed", &[]),
            ("runtime-building", &[]),
            ("runtime-failed", &[("why", "no route to download.pytorch.org")]),
            ("runtime-no-room", &[("free", "3.1 GB"), ("need", "12 GB")]),
            ("storage-job-running", &[("pid", "4242")]),
            ("storage-agent-running", &[("pid", "4242")]),
            ("runtime-behind", &[("have", "torch 2.12.1 (this release pins 2.13.0)"), ("why", "the disk filled up")]),
            ("behind-nat", &[("seen", "203.0.113.9")]),
            ("uplink-slow", &[("rate", "0.27"), ("sync", "31 minutes"), ("covered", "61 s")]),
            ("wsl-nat", &[]),
            ("port-closed", &[("ports", "47599 and 47600"), ("command", "sudo ufw allow 47599:47620/tcp")]),
            (
                "port-closed-on",
                &[
                    ("open", "10.0.0.5 (enp3s0)"),
                    ("closed", "10.0.1.5 (wlan0)"),
                    ("ports", "47599"),
                    ("command", "sudo ufw allow 47599:47620/tcp"),
                ],
            ),
        ];
        for (code, fields) in used {
            let p = say(code, fields);
            assert_ne!(p.sentence, code, "{code} is not in the catalogue");
            assert!(!p.sentence.contains('{') && !p.remedy.contains('{'), "{code}: {p:?}");
            assert!(["fixing-itself", "one-action", "cannot-run"].contains(&p.kind.as_str()));
        }
        let p = say("version-differs", &[("pool", "0.11.0"), ("mine", "0.10.1")]);
        assert_eq!(p.remedy, "dscp upgrade v0.11.0");
        assert_eq!(p.lines(), format!("{}\n  -> dscp upgrade v0.11.0", p.sentence));
    }

    #[test]
    fn a_remedy_the_app_can_take_carries_its_action_to_the_app() {
        let low = say("disk-low", &[("free", "1.2 GB")]);
        assert_eq!(low.action, "free-space");
        assert_eq!(serde_json::to_value(&low).unwrap()["action"], "free-space");
        // None, and not written, where the app has nothing to press.
        let away = serde_json::to_value(say("pool-unreachable", &[])).unwrap();
        assert!(away.get("action").is_none());
    }
}
