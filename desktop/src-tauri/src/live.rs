//! The pool's live state, pushed (`GET /api/v1/events`), while the window is open.
//!
//! The pages polled the pool every four to ten seconds (ZERO_SETUP 4.8). Here
//! one stream is held for the window and every event it carries is handed to
//! the page (`pool-event`), which asks again only for what changed; `pool-live`
//! says whether the stream is open, so the page polls at its own pace when it
//! is not. Nothing is held while the window is closed (D31).

use std::time::Duration;

use serde_json::{json, Value};
use tauri::{AppHandle, Emitter, Manager};

/// The kinds a page acts on (`daemon/api/events.py`). `ping` keeps the
/// stream's read timeout from firing and goes no further.
const KINDS: [&str; 3] = ["cluster", "job_state", "job_progress"];

/// The coordinator pings every 15 s. Nothing for this long is a stream that
/// died where nothing said so.
const SILENT: Duration = Duration::from_secs(40);
const RETRY: Duration = Duration::from_secs(5);
/// The most a frame may hold before its blank line. The coordinator's are a
/// few hundred bytes; a stream past this one is let go (U50).
pub const FRAME_MAX: usize = 1 << 20;

/// Take the whole frames out of `buf`, as (kind, data), leaving a partial one.
pub fn frames(buf: &mut String) -> Vec<(String, String)> {
    let mut out = Vec::new();
    while let Some(end) = buf.find("\n\n") {
        let frame: String = buf.drain(..end + 2).collect();
        let (mut kind, mut data) = (String::from("message"), String::new());
        for line in frame.lines() {
            if let Some(v) = line.strip_prefix("event:") {
                kind = v.trim().to_string();
            } else if let Some(v) = line.strip_prefix("data:") {
                if !data.is_empty() {
                    data.push('\n');
                }
                data.push_str(v.strip_prefix(' ').unwrap_or(v));
            }
        }
        // A comment (`: ping` from an older coordinator) has neither.
        if !(kind == "message" && data.is_empty()) {
            out.push((kind, data));
        }
    }
    out
}

fn window_open(app: &AppHandle) -> bool {
    app.get_webview_window("main").is_some()
}

/// Hold the stream while the window is open, for as long as the app runs.
pub fn start(app: AppHandle) {
    std::thread::spawn(move || {
        // Made again when the key the pool answers on changes.
        let mut held: Option<(Option<String>, reqwest::Client)> = None;
        loop {
            if window_open(&app) {
                let at = crate::agent::endpoint(&crate::agent::load_settings());
                if held.as_ref().map(|(pin, _)| pin) != Some(&at.pin) {
                    held =
                        crate::agent::client(at.pin.as_deref(), None, Some(SILENT)).ok().map(|c| (at.pin.clone(), c));
                }
                if let Some((_, http)) = &held {
                    let url = format!("{}/api/v1/events", at.url);
                    let emit = |name: &str, v: Value| {
                        let _ = app.emit(name, v);
                    };
                    tauri::async_runtime::block_on(follow(&url, http, &emit, &|| window_open(&app)));
                    let _ = app.emit("pool-live", false);
                }
            }
            std::thread::sleep(RETRY);
        }
    });
}

/// One stream, until it ends, falls silent (the client's read timeout), or
/// the window closes.
async fn follow(url: &str, http: &reqwest::Client, emit: &dyn Fn(&str, Value), open: &dyn Fn() -> bool) {
    let Ok(mut r) = http.get(url).send().await else { return };
    if !r.status().is_success() {
        return;
    }
    emit("pool-live", Value::Bool(true));
    let mut buf = String::new();
    while let Ok(Some(chunk)) = r.chunk().await {
        if !open() {
            return;
        }
        // Said again with everything heard, pings included: a page that loaded
        // after the stream opened, or a window opened again from the tray
        // while it stayed open, missed the first. The page drops repeats.
        emit("pool-live", Value::Bool(true));
        buf.push_str(&String::from_utf8_lossy(&chunk));
        for (kind, data) in frames(&mut buf) {
            if KINDS.contains(&kind.as_str()) {
                let data: Value = serde_json::from_str(&data).unwrap_or(Value::Null);
                emit("pool-event", json!({ "kind": kind, "data": data }));
            }
        }
        if buf.len() > FRAME_MAX {
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{follow, frames};
    use serde_json::Value;
    use std::io::{Read, Write};
    use std::sync::Mutex;
    use std::time::{Duration, Instant};

    /// A stream that sends `body` and then says nothing, as a coordinator
    /// behind a proxy that kept its side open does.
    fn a_stream_that_goes_quiet(body: &'static str) -> String {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/api/v1/events", listener.local_addr().unwrap());
        std::thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            let mut req = [0u8; 1024];
            let _ = s.read(&mut req);
            let head = "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n\r\n";
            s.write_all(head.as_bytes()).unwrap();
            s.write_all(body.as_bytes()).unwrap();
            std::thread::sleep(Duration::from_secs(5));
        });
        url
    }

    #[test]
    fn events_reach_the_page_and_a_silent_stream_is_let_go() {
        let url = a_stream_that_goes_quiet(
            "event: cluster\ndata: {\"why\": \"a joined\"}\n\nevent: ping\ndata: {}\n\n\
             event: job_state\ndata: {\"job_id\": \"j\"}\n\n",
        );
        let http = reqwest::Client::builder().read_timeout(Duration::from_millis(500)).build().unwrap();
        let said = Mutex::new(Vec::<(String, Value)>::new());
        let emit = |name: &str, v: Value| said.lock().unwrap().push((name.to_string(), v));
        let began = Instant::now();
        tauri::async_runtime::block_on(follow(&url, &http, &emit, &|| true));
        assert!(began.elapsed() < Duration::from_secs(4), "a silent stream was held");
        let said = said.into_inner().unwrap();
        // Live first, and said again with what follows; never anything else.
        assert_eq!(said[0], ("pool-live".to_string(), Value::Bool(true)));
        assert!(said.iter().filter(|(n, _)| n == "pool-live").all(|(_, v)| *v == Value::Bool(true)));
        let events: Vec<_> = said.iter().filter(|(n, _)| n == "pool-event").map(|(_, v)| v).collect();
        let kinds: Vec<_> = events.iter().map(|v| v["kind"].as_str().unwrap_or("")).collect();
        assert_eq!(kinds, ["cluster", "job_state"]);
        assert_eq!(events[1]["data"]["job_id"], "j");
    }

    #[test]
    fn a_stream_that_never_ends_a_frame_is_let_go() {
        // 2 MB with no blank line: held, it grew without end and every chunk
        // searched all of it again (U50).
        let body: &'static str = Box::leak("data: x".repeat(300_000).into_boxed_str());
        let url = a_stream_that_goes_quiet(body);
        let http = reqwest::Client::builder().read_timeout(Duration::from_secs(3)).build().unwrap();
        let began = Instant::now();
        tauri::async_runtime::block_on(follow(&url, &http, &|_: &str, _: Value| {}, &|| true));
        assert!(began.elapsed() < Duration::from_secs(2), "held past {} bytes", super::FRAME_MAX);
    }

    #[test]
    fn frames_are_taken_whole_and_a_partial_one_waits() {
        let mut buf = String::from(
            "event: cluster\ndata: {\"why\": \"a joined\"}\n\n: ping\n\nevent: ping\ndata: {}\n\nevent: job_st",
        );
        let got = frames(&mut buf);
        assert_eq!(
            got,
            [("cluster".to_string(), "{\"why\": \"a joined\"}".to_string()), ("ping".to_string(), "{}".to_string()),]
        );
        assert_eq!(buf, "event: job_st");
        buf.push_str("ate\ndata: {\"job_id\": \"j\"}\n\n");
        assert_eq!(frames(&mut buf), [("job_state".to_string(), "{\"job_id\": \"j\"}".to_string())]);
        assert!(buf.is_empty());
    }
}
