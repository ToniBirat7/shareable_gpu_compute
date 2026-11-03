//! One catalogue of problems, the same everywhere (ZERO_SETUP 4.6).
//!
//! `daemon/problems.json` is compiled in, and it is the file the coordinator
//! reads (`daemon/problems.py`): a condition has one code, one sentence and
//! one remedy, whichever of the terminal, the app and the page is saying it.

use serde::Serialize;

const CATALOGUE: &str = include_str!("../../daemon/problems.json");

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Problem {
    pub code: String,
    /// `fixing-itself`, `one-action` or `cannot-run`.
    pub kind: String,
    pub sentence: String,
    /// The one thing to do, usually a command. Empty when there is nothing.
    pub remedy: String,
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
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_code_this_program_raises_is_in_the_catalogue_and_fills_whole() {
        let used: [(&str, &[(&str, &str)]); 14] = [
            ("version-differs", &[("pool", "0.11.0"), ("mine", "0.10.1")]),
            ("pool-unreachable", &[]),
            ("pool-forgot", &[]),
            ("device-refused", &[("name", "lab0")]),
            ("register-refused", &[("why", "401")]),
            ("job-start-failed", &[("job", "j1"), ("why", "no runtime at ~/.dscp/runtime")]),
            ("pairing-refused", &[("why", "no identity")]),
            ("disk-low", &[("free", "1.2 GB")]),
            ("disk-removable", &[]),
            ("links-unsealed", &[]),
            ("runtime-building", &[]),
            ("runtime-failed", &[("why", "no route to download.pytorch.org")]),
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
}
