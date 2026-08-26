//! Levels for a supervisor whose whole output is `println!`.
//!
//! The agent runs under systemd on machines nobody is watching, so its output
//! is read after the fact with `journalctl` rather than live in a terminal. All
//! of it arrived at the same priority, which meant `journalctl -p err -u
//! dscp-worker` - the one query an operator actually runs - returned nothing at
//! all, including for the job that failed and the trainer that ignored SIGTERM.
//!
//! journald reads a `<N>` prefix on a line from a service's stdout or stderr
//! and takes it as the syslog priority (the sd-daemon convention). So a level
//! costs four characters and no dependency. The prefix is emitted only when
//! systemd is actually listening, which it announces by setting
//! `JOURNAL_STREAM`; run by hand, `dscp-worker doctor` prints exactly what it
//! always printed.
//!
//! `println!` is left alone deliberately. It is the informational stream,
//! journald already records it at info, and wrapping seventy lines of banner
//! would obscure the ones that matter here.

use std::sync::OnceLock;

const ERR: &str = "<3>";
const WARN: &str = "<4>";

fn under_journald() -> bool {
    static UNDER: OnceLock<bool> = OnceLock::new();
    *UNDER.get_or_init(|| std::env::var_os("JOURNAL_STREAM").is_some())
}

pub fn prefix(level: &'static str) -> &'static str {
    if under_journald() {
        level
    } else {
        ""
    }
}

pub fn err_prefix() -> &'static str {
    prefix(ERR)
}

pub fn warn_prefix() -> &'static str {
    prefix(WARN)
}

/// Something went wrong that an operator has to know about.
macro_rules! error {
    ($($arg:tt)*) => {
        eprintln!("{}{}", $crate::log::err_prefix(), format_args!($($arg)*))
    };
}

/// Degraded, retried, or recovered from. Worth finding, not worth paging on.
macro_rules! warn {
    ($($arg:tt)*) => {
        eprintln!("{}{}", $crate::log::warn_prefix(), format_args!($($arg)*))
    };
}
