//! DSCP desktop (D31): a tray icon and, only while it is open, a window.
//!
//! The window is built when asked for and destroyed when closed, so the
//! webview's processes exist only while somebody is looking. What stays
//! resident is this process and its tray: a status line, pause, open, quit.
//! Quitting stops the agent if this app started it, and only then.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod agent;
// The worker's own check of a pool's certificate, not a copy of it.
#[path = "../../../worker/src/hashid.rs"]
mod hashid;
mod live;
#[path = "../../../worker/src/pin.rs"]
mod pin;

use std::time::Duration;

use serde_json::Value;
use tauri::menu::{Menu, MenuItem, PredefinedMenuItem, Submenu};
use tauri::tray::TrayIconBuilder;
use tauri::{AppHandle, Manager, RunEvent, State, WebviewUrl, WebviewWindowBuilder};

use agent::{Agent, Settings};

/// How often the tray re-reads the agent's status. One small local file.
const TRAY_EVERY: Duration = Duration::from_secs(3);

/// The client for the pool's GETs, made again when the key the pool is to
/// answer on changes: a join, a leave, or the agent following a stand-in.
/// A join link opened from outside the app (`dscp://join/dscp1,...`), held
/// until the page takes it. The window is built only when shown, so an event
/// alone would be lost when the click is what opens it.
#[derive(Default)]
struct Offered(std::sync::Mutex<Option<String>>);

/// A link clicked in a browser or another app. Offered on the Join card, never
/// joined: a click on a stranger's page must not move this machine into a
/// pool, so a person reads the pool and presses Join.
fn offer(app: &AppHandle, url: &str) {
    if !offerable(url) {
        return;
    }
    *app.state::<Offered>().0.lock().unwrap_or_else(|p| p.into_inner()) = Some(url.to_string());
    show_main(app);
    use tauri::Emitter;
    let _ = app.emit("join-offered", url);
}

/// A join link, as the Join card would take it pasted; anything else a page
/// put in a `dscp://` URL is dropped before a person sees it.
fn offerable(url: &str) -> bool {
    url.contains("dscp1,") && agent::join_args(url, "").is_some()
}

#[tauri::command]
fn take_offered(offered: State<Offered>) -> Option<String> {
    offered.0.lock().unwrap_or_else(|p| p.into_inner()).take()
}

#[derive(Default)]
struct Http(std::sync::Mutex<Option<(Option<String>, reqwest::Client)>>);

impl Http {
    fn for_pin(&self, pin: &Option<String>) -> Result<reqwest::Client, String> {
        let mut held = self.0.lock().unwrap_or_else(|p| p.into_inner());
        if let Some((had, c)) = held.as_ref() {
            if had == pin {
                return Ok(c.clone());
            }
        }
        let c = agent::client(pin.as_deref(), Some(Duration::from_secs(8)), None)?;
        *held = Some((pin.clone(), c.clone()));
        Ok(c)
    }
}

#[tauri::command]
fn local_status(agent: State<Agent>) -> Option<Value> {
    let mut v = agent::read_status()?;
    v["managed"] = Value::Bool(agent.managed());
    Some(v)
}

/// Pause for `span` (`hour`, `tomorrow`, or none for until resumed), or resume.
#[tauri::command]
fn set_paused(paused: bool, span: Option<String>) -> Result<(), String> {
    let until = span.filter(|_| paused).and_then(|s| agent::pause_end(&s, chrono::Local::now()));
    agent::set_paused(paused, until)
}

#[tauri::command]
fn request_pairing() -> Result<(), String> {
    agent::request_pairing()
}

#[tauri::command]
fn free_space() -> Result<(), String> {
    agent::request_clear()
}

#[tauri::command]
fn get_settings() -> Settings {
    agent::load_settings()
}

/// Off the main thread, as `leave_pool` is: stopping the agent can take 20 s.
#[tauri::command(async)]
fn save_settings(settings: Settings, agent: State<Agent>) -> Result<(), String> {
    let before = agent::load_settings();
    agent::save_settings(&settings)?;
    let restart_worthy = before.orchestrator != settings.orchestrator
        || before.node_name != settings.node_name
        || before.vram_limit_gb != settings.vram_limit_gb
        || before.enrolment_secret != settings.enrolment_secret;
    // Run only for a pool (S10): clearing the coordinator by hand stops it.
    match (settings.manage_agent && agent::has_pool(&settings), agent.managed()) {
        (true, true) if restart_worthy => agent.restart(&settings),
        (true, false) => agent.start(&settings),
        (false, true) => {
            agent.stop();
            Ok(())
        }
        _ => Ok(()),
    }
}

/// The pool this machine joined by link, if it has.
#[tauri::command]
fn get_pool() -> Option<Value> {
    agent::pool()
}

/// Whether there is a pool to work for, joined or set by hand (S10).
#[tauri::command]
fn has_pool() -> bool {
    agent::has_pool(&agent::load_settings())
}

/// Join from what was pasted: a link, or a code and the coordinator's address.
/// The worker does it (`dscp join`); the agent this app runs is then restarted
/// so that it is in the pool just joined and not the one before.
#[tauri::command(async)]
fn join_pool(link: String, at: String, pool: Option<String>, agent: State<Agent>) -> Result<Value, String> {
    let pool = agent::join(&link, &at, pool.as_deref().unwrap_or(""))?;
    let settings = agent::load_settings();
    if settings.manage_agent {
        agent.restart(&settings)?;
    }
    Ok(pool)
}

/// What this network leads to, for a code typed with no address (S4). Off
/// the main thread: the ladder's rungs take a second or two.
#[tauri::command(async)]
fn discover_pool() -> Result<Value, String> {
    agent::discover()
}

#[tauri::command(async)]
fn leave_pool(agent: State<Agent>) -> Result<(), String> {
    if agent.managed() {
        agent.stop();
    }
    agent::leave_pool()
}

/// Why this machine lends no GPU, or nothing when it can (D40).
#[tauri::command]
fn cannot_lend() -> Option<Value> {
    agent::cannot_lend()
}

#[tauri::command]
fn start_agent(agent: State<Agent>) -> Result<(), String> {
    agent.start(&agent::load_settings())
}

/// Restart the agent this app runs (F21). Off the main thread: stopping it
/// can take 20 s. One this app does not run is not this app's to restart.
#[tauri::command(async)]
fn restart_agent(agent: State<Agent>) -> Result<(), String> {
    if !agent.managed() {
        return Err("This app does not run the worker here, so it cannot restart it.".into());
    }
    agent.restart(&agent::load_settings())
}

/// The end of the agent's own output, for when something goes wrong (F21).
#[tauri::command]
fn agent_log() -> String {
    agent::agent_log()
}

/// A GET under the orchestrator's `/api/v1`, made here rather than in the page.
#[tauri::command]
async fn api_get(path: String, http: State<'_, Http>) -> Result<Value, String> {
    let path = agent::api_path(&path)?;
    let at = agent::endpoint(&agent::load_settings());
    if at.url.is_empty() {
        return Err(agent::NO_POOL.into());
    }
    let url = format!("{}/api/v1/{path}", at.url);
    let r = http.for_pin(&at.pin)?.get(&url).send().await.map_err(|e| format!("cannot reach the coordinator: {e}"))?;
    let status = r.status();
    if !status.is_success() {
        return Err(format!("{status} from {url}"));
    }
    capped_json(r, &url).await
}

/// The most of a reply `api_get` reads. The largest the pages ask for (a
/// pool's jobs) is well under a megabyte.
const REPLY_MAX: usize = 16 << 20;

/// A reply's JSON, read no further than `REPLY_MAX` (U50).
async fn capped_json(mut r: reqwest::Response, url: &str) -> Result<Value, String> {
    let over = || format!("the answer from {url} is over {} MB", REPLY_MAX >> 20);
    if r.content_length().is_some_and(|n| n > REPLY_MAX as u64) {
        return Err(over());
    }
    let mut body = Vec::new();
    while let Some(chunk) = r.chunk().await.map_err(|e| format!("bad answer from {url}: {e}"))? {
        if body.len() + chunk.len() > REPLY_MAX {
            return Err(over());
        }
        body.extend_from_slice(&chunk);
    }
    serde_json::from_slice(&body).map_err(|e| format!("bad answer from {url}: {e}"))
}

fn show_main(app: &AppHandle) {
    if let Some(w) = app.get_webview_window("main") {
        let _ = w.unminimize();
        let _ = w.show();
        let _ = w.set_focus();
        return;
    }
    let built = WebviewWindowBuilder::new(app, "main", WebviewUrl::App("index.html".into()))
        .title("DSCP")
        .inner_size(1100.0, 740.0)
        .min_inner_size(960.0, 620.0)
        .build();
    if let Err(e) = built {
        eprintln!("could not open the window: {e}");
    }
}

/// The one table of what this machine is doing (F18), `src/states.json`: the
/// window's word and tone for each state, and the tray's line. The window
/// reads the same file (`describe` in `src/parts.tsx`), so the two cannot say
/// different things; the tray used to print a guard's raw codes.
fn states() -> &'static Value {
    static TABLE: std::sync::OnceLock<Value> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| serde_json::from_str(include_str!("../../src/states.json")).unwrap_or(Value::Null))
}

/// A guard's reasons in words, the file the web and the window say them from
/// (`dashboard/lib/aside.json`).
fn reasons() -> &'static Value {
    static WORDS: std::sync::OnceLock<Value> = std::sync::OnceLock::new();
    WORDS.get_or_init(|| serde_json::from_str(include_str!("../../../dashboard/lib/aside.json")).unwrap_or(Value::Null))
}

/// Which row of the table a status is, as `stateKey` in `src/parts.tsx`.
fn state_key(v: Option<&Value>, has_pool: bool, mac: bool) -> &'static str {
    // No NVIDIA card (D40): always so on a Mac, and from what a running agent
    // found anywhere else.
    let no_card = |v: &&Value| {
        v["fresh"].as_bool() == Some(true)
            && v["stopped"].as_bool() != Some(true)
            && v["problems"].as_array().is_some_and(|ps| ps.iter().any(|p| p["code"] == "no-nvidia-here"))
    };
    if mac || v.filter(no_card).is_some() {
        return "no-gpu";
    }
    let Some(v) = v.filter(|v| v["stopped"].as_bool() != Some(true)) else {
        return if has_pool { "not-running" } else { "no-pool" };
    };
    if v["fresh"].as_bool() != Some(true) {
        return "not-responding";
    }
    if !v["runtime_build"].is_null() {
        return "setting-up";
    }
    match v["state"].as_str().unwrap_or("") {
        "training" => "training",
        "idle" => "idle",
        "paused" if v["paused_until"].is_u64() => "paused-until",
        "paused" => "paused",
        "yielded" => "yielded",
        "offline" => "offline",
        _ => "starting",
    }
}

/// The tray's first line: the table's, with what it names filled in.
fn tray_line(v: Option<&Value>, has_pool: bool) -> String {
    tray_line_on(v, has_pool, cfg!(target_os = "macos"))
}

/// `tray_line` on a Mac (`mac`) or anything else, so both are tested anywhere.
fn tray_line_on(v: Option<&Value>, has_pool: bool, mac: bool) -> String {
    let line = states()["states"][state_key(v, has_pool, mac)]["tray"].as_str().unwrap_or("Starting");
    let Some(v) = v else { return line.into() };
    let reasons = v["yield_reason"]
        .as_str()
        .unwrap_or("")
        .split(',')
        .filter(|r| !r.is_empty() && *r != "paused")
        .map(|r| reasons()[r].as_str().unwrap_or(r))
        .collect::<Vec<_>>()
        .join(", ");
    let until = v["paused_until"]
        .as_u64()
        .map(|u| agent::until_words(agent::local(u), chrono::Local::now()))
        .unwrap_or_default();
    line.replace("{model}", v["job"]["model"].as_str().unwrap_or("a job"))
        .replace("{phase}", v["runtime_build"]["phase"].as_str().unwrap_or(""))
        .replace("{until}", &until)
        .replace("{reasons}", &reasons)
        .trim_end_matches(" - ")
        .to_string()
}

/// What to tell the person when the agent replaced itself with the pool's
/// version at its last start (D36: a service aligns without asking, and the
/// app does and says so), once per agent process: its pid and the words.
fn aligned_note(v: &Value) -> Option<(u64, String)> {
    let from = v["aligned_from"].as_str().filter(|f| !f.is_empty())?;
    if v["fresh"].as_bool() != Some(true) {
        return None;
    }
    let to = v["version"].as_str().unwrap_or("the pool's version");
    Some((v["pid"].as_u64()?, format!("Updated itself from {from} to {to}, the version your pool runs.")))
}

/// What to tell the person when a run's part on this machine has ended
/// (F19), once per run: which run and when it ended, and the words. Not for a
/// part the agent's own stop ended, which the person did or saw.
fn ended_note(v: &Value) -> Option<(String, String)> {
    let last = &v["last_job"];
    let key = format!("{}@{}", last["job_id"].as_str()?, last["ended_at"].as_u64()?);
    let model = last["model"].as_str().unwrap_or("A run");
    let steps = match last["steps"].as_u64().unwrap_or(0) {
        1 => "1 step".to_string(),
        n => format!("{n} steps"),
    };
    let said = match last["ended"].as_str()? {
        "finished" => format!("{model} finished. This machine ran {steps} of it."),
        "cancelled" => format!("{model} was cancelled. This machine ran {steps} of it."),
        "failed" => format!("{model} failed on this machine after {steps}."),
        "released" => format!("{model} went on without this machine after {steps}; it is free for the next run."),
        "stepped-aside" => format!("This machine stepped aside from {model} after {steps}."),
        _ => return None,
    };
    Some((key, said))
}

/// What the tray could not do, said: it has no window to say it in (U16).
fn tell(app: &AppHandle, said: &str) {
    use tauri_plugin_notification::NotificationExt;
    let _ = app.notification().builder().title("DSCP").body(said).show();
}

fn build_tray(app: &AppHandle) -> tauri::Result<()> {
    let line = MenuItem::with_id(app, "status", "Starting", false, None::<&str>)?;
    // A pause that ends by itself, or one until resumed (F17). Only one of
    // the two is in the menu at a time, as the window offers only one.
    let pause = Submenu::with_items(
        app,
        "Pause sharing",
        true,
        &[
            &MenuItem::with_id(app, "pause-hour", "For an hour", true, None::<&str>)?,
            &MenuItem::with_id(app, "pause-tomorrow", "Until tomorrow morning", true, None::<&str>)?,
            &MenuItem::with_id(app, "pause-on", "Until I resume", true, None::<&str>)?,
        ],
    )?;
    let resume = MenuItem::with_id(app, "resume", "Resume sharing", true, None::<&str>)?;
    let open = MenuItem::with_id(app, "open", "Open DSCP", true, None::<&str>)?;
    let quit = MenuItem::with_id(app, "quit", "Quit DSCP", true, None::<&str>)?;
    let menu = Menu::with_items(
        app,
        &[&line, &PredefinedMenuItem::separator(app)?, &pause, &open, &PredefinedMenuItem::separator(app)?, &quit],
    )?;
    let icon = app.default_window_icon().cloned().ok_or(tauri::Error::InvalidIcon(std::io::Error::other("no icon")))?;
    let tray = TrayIconBuilder::with_id("dscp")
        .icon(icon)
        .tooltip("DSCP")
        .menu(&menu)
        .on_menu_event(|app, e| match e.id.as_ref() {
            id @ ("pause-hour" | "pause-tomorrow" | "pause-on") => {
                let span = id.trim_start_matches("pause-");
                if let Err(e) = agent::set_paused(true, agent::pause_end(span, chrono::Local::now())) {
                    tell(app, &format!("Could not pause sharing: {e}"));
                }
            }
            "resume" => {
                if let Err(e) = agent::set_paused(false, None) {
                    tell(app, &format!("Could not resume sharing: {e}"));
                }
            }
            "open" => show_main(app),
            "quit" => app.exit(0),
            _ => {}
        })
        .build(app)?;

    // Keep the tray's words current. A thread, not a timer in the page: the
    // page usually does not exist.
    let notes = app.clone();
    std::thread::spawn(move || {
        let mut last = String::new();
        let mut told = 0u64;
        let mut shows_resume = false;
        let mut quit_stops = false;
        // The run that had ended when the tray started is not news.
        let mut ended = agent::read_status().as_ref().and_then(ended_note).map(|(key, _)| key);
        loop {
            let v = agent::read_status();
            if let Some((pid, said)) = v.as_ref().and_then(aligned_note).filter(|(pid, _)| *pid != told) {
                use tauri_plugin_notification::NotificationExt;
                let _ = notes.notification().builder().title("DSCP").body(said).show();
                told = pid;
            }
            if let Some((key, said)) = v.as_ref().and_then(ended_note).filter(|(key, _)| ended.as_ref() != Some(key)) {
                use tauri_plugin_notification::NotificationExt;
                let _ = notes.notification().builder().title("DSCP").body(said).show();
                ended = Some(key);
            }
            // Quit stops the agent this app runs, and only that one, so it
            // says so when there is one; it read "Quit DSCP" either way (F21).
            let stops = notes.state::<Agent>().managed();
            if stops != quit_stops {
                let _ = quit.set_text(if stops { "Quit DSCP and stop sharing" } else { "Quit DSCP" });
                quit_stops = stops;
            }
            let text = tray_line(v.as_ref(), agent::has_pool(&agent::load_settings()));
            if text != last {
                let _ = line.set_text(&text);
                let _ = tray.set_tooltip(Some(format!("DSCP - {text}")));
                last = text;
            }
            let paused = agent::paused();
            if paused != shows_resume {
                let (out, into): (&dyn tauri::menu::IsMenuItem<_>, &dyn tauri::menu::IsMenuItem<_>) =
                    if paused { (&pause, &resume) } else { (&resume, &pause) };
                let _ = menu.remove(out);
                let _ = menu.insert(into, 2);
                shows_resume = paused;
            }
            std::thread::sleep(TRAY_EVERY);
        }
    });
    Ok(())
}

fn main() {
    let hidden = std::env::args().any(|a| a == "--hidden");
    let app = tauri::Builder::default()
        // First: a second launch shows this one's window rather than starting a
        // second agent supervisor. With its `deep-link` feature, a link that
        // launched the second one reaches this one's `on_open_url`.
        .plugin(tauri_plugin_single_instance::init(|app, _, _| show_main(app)))
        .plugin(tauri_plugin_deep_link::init())
        .plugin(tauri_plugin_opener::init())
        .plugin(tauri_plugin_notification::init())
        .plugin(tauri_plugin_autostart::init(
            tauri_plugin_autostart::MacosLauncher::LaunchAgent,
            Some(vec!["--hidden"]),
        ))
        .manage(Agent::default())
        .manage(Http::default())
        .manage(Offered::default())
        .invoke_handler(tauri::generate_handler![
            local_status,
            set_paused,
            request_pairing,
            free_space,
            get_settings,
            save_settings,
            cannot_lend,
            start_agent,
            restart_agent,
            agent_log,
            api_get,
            get_pool,
            has_pool,
            join_pool,
            discover_pool,
            leave_pool,
            take_offered,
        ])
        .setup(move |app| {
            build_tray(app.handle())?;
            {
                use tauri_plugin_deep_link::DeepLinkExt;
                // An installed app has the scheme from its package (`.desktop`,
                // registry, Info.plist); a development build registers itself.
                #[cfg(all(debug_assertions, any(target_os = "linux", windows)))]
                let _ = app.deep_link().register_all();
                let handle = app.handle().clone();
                app.deep_link().on_open_url(move |e| {
                    for url in e.urls() {
                        offer(&handle, url.as_str());
                    }
                });
                // The link this process was started with.
                for url in app.deep_link().get_current().ok().flatten().unwrap_or_default() {
                    offer(app.handle(), url.as_str());
                }
            }
            live::start(app.handle().clone());
            #[cfg(unix)]
            {
                let handle = app.handle().clone();
                let mut signals =
                    signal_hook::iterator::Signals::new([signal_hook::consts::SIGTERM, signal_hook::consts::SIGINT])?;
                std::thread::spawn(move || {
                    if signals.forever().next().is_some() {
                        handle.exit(0);
                    }
                });
            }
            let settings = agent::load_settings();
            // Nothing is started, or built, for no pool (S10).
            if settings.manage_agent && agent::has_pool(&settings) {
                if let Err(e) = app.state::<Agent>().start(&settings) {
                    eprintln!("worker not started: {e}");
                }
            }
            if !hidden {
                show_main(app.handle());
            }
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("the app to build");

    app.run(|app, event| match event {
        // The last window closing asks to exit with no code; the tray is still
        // there, so stay. `app.exit(0)` from the tray's Quit carries a code.
        RunEvent::ExitRequested { api, code, .. } if code.is_none() => {
            api.prevent_exit();
            // The first time only: a closed window that kept sharing, said
            // nowhere, reads as a program that would not stop (F21).
            if !agent::told_closing() {
                use tauri_plugin_notification::NotificationExt;
                let said = if app.state::<Agent>().managed() {
                    "Still sharing: DSCP is in the tray. Quit it there to stop."
                } else {
                    "DSCP is still in the tray."
                };
                let _ = app.notification().builder().title("DSCP").body(said).show();
            }
        }
        RunEvent::Exit => app.state::<Agent>().stop(),
        _ => {}
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What the window may ask of Tauri, against what its code imports (U54).
    /// `core:default` and `opener:default` granted every window, webview,
    /// menu and tray command and revealing any file, none of which it uses.
    #[test]
    fn the_window_is_granted_what_its_code_uses_and_nothing_else() {
        let here = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let cap: Value =
            serde_json::from_str(&std::fs::read_to_string(here.join("capabilities/default.json")).unwrap()).unwrap();
        let mut granted: Vec<&str> = cap["permissions"].as_array().unwrap().iter().filter_map(Value::as_str).collect();
        granted.sort_unstable();
        assert_eq!(
            granted,
            [
                "autostart:allow-disable",
                "autostart:allow-enable",
                "autostart:allow-is-enabled",
                "core:event:allow-listen",
                "core:event:allow-unlisten",
                "opener:allow-default-urls",
                "opener:allow-open-url",
            ]
        );
        // And the code imports no other part of Tauri, which would fail in
        // the app with nothing granting it.
        let mut used = std::collections::BTreeSet::new();
        let mut dirs = vec![here.join("../src")];
        while let Some(dir) = dirs.pop() {
            for e in std::fs::read_dir(dir).unwrap().flatten() {
                let p = e.path();
                if p.is_dir() {
                    dirs.push(p);
                } else if p.extension().is_some_and(|x| x == "ts" || x == "tsx") {
                    let text = std::fs::read_to_string(&p).unwrap();
                    for (i, _) in text.match_indices("\"@tauri-apps/") {
                        let rest = &text[i + 1..];
                        used.insert(rest[..rest.find('"').unwrap()].to_string());
                    }
                }
            }
        }
        assert_eq!(
            used.into_iter().collect::<Vec<_>>(),
            [
                "@tauri-apps/api/core",
                "@tauri-apps/api/event",
                "@tauri-apps/plugin-autostart",
                "@tauri-apps/plugin-opener"
            ]
        );
    }

    /// A server that answers one request with `body` as JSON.
    fn answering(body: Vec<u8>) -> String {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/api/v1/workers", listener.local_addr().unwrap());
        std::thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            let _ = s.read(&mut [0u8; 1024]);
            let head =
                format!("HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n", body.len());
            let _ = s.write_all(head.as_bytes());
            let _ = s.write_all(&body);
        });
        url
    }

    #[test]
    fn a_reply_is_read_up_to_a_limit() {
        let read = |body: Vec<u8>| {
            let url = answering(body);
            tauri::async_runtime::block_on(async {
                let r = reqwest::get(&url).await.unwrap();
                capped_json(r, &url).await
            })
        };
        assert_eq!(read(br#"{"workers": []}"#.to_vec()).unwrap()["workers"], serde_json::json!([]));
        let mut big = b"[".to_vec();
        big.extend(std::iter::repeat_n(b'0', REPLY_MAX));
        big.push(b']');
        let said = read(big).unwrap_err();
        assert!(said.contains("over 16 MB"), "{said}");
    }

    /// The tray of a machine that is not a Mac, on whatever runs the tests.
    fn tray_line(v: Option<&Value>, has_pool: bool) -> String {
        tray_line_on(v, has_pool, false)
    }

    #[test]
    fn a_mac_lends_no_gpu_whatever_its_agent_says() {
        assert_eq!(tray_line_on(None, true, true), "Lends no GPU - no NVIDIA card here");
        let v = serde_json::json!({"fresh": true, "state": "idle"});
        assert_eq!(tray_line_on(Some(&v), true, true), "Lends no GPU - no NVIDIA card here");
    }

    #[test]
    fn a_join_link_is_offered_and_nothing_else_a_url_can_carry() {
        let fragment =
            "dscp1,p=40bca4eaf9d2b097ff8dbaa4d61767ed,o=47615,a=192.168.10.5+2001:db8::7,t=inv1.4600.2.89913c18";
        assert!(offerable(&format!("dscp://join/{fragment}")));
        assert!(offerable(&format!("http://192.168.10.5:47615/join#{fragment}")));
        assert!(!offerable("dscp://join/"));
        assert!(!offerable("dscp://open/settings"));
        // Not one word of the link's characters: never shown as a link to join.
        assert!(!offerable(&format!("dscp://join/{fragment}%20--at%20evil")));
        assert!(!offerable(&format!("dscp://join/{fragment} --at evil")));
    }

    #[test]
    fn an_agent_that_aligned_itself_is_said_once_by_its_pid() {
        let v = serde_json::json!({
            "fresh": true, "pid": 41, "version": "0.12.0", "aligned_from": "0.11.1",
        });
        let (pid, said) = aligned_note(&v).unwrap();
        assert_eq!(pid, 41);
        assert_eq!(said, "Updated itself from 0.11.1 to 0.12.0, the version your pool runs.");
        // Nothing when it did not, or when the agent is gone.
        assert!(aligned_note(&serde_json::json!({"fresh": true, "pid": 41, "aligned_from": ""})).is_none());
        assert!(aligned_note(&serde_json::json!({"fresh": false, "pid": 41, "aligned_from": "0.11.1"})).is_none());
    }

    #[test]
    fn the_tray_says_what_the_window_says() {
        assert_eq!(tray_line(None, true), "Not running - nothing is shared");
        // A machine in no pool has nothing to run, and the tray says what to do.
        assert_eq!(tray_line(None, false), "No pool yet - join one to share");
        let v = serde_json::json!({"fresh": true, "state": "training", "job": {"model": "SmolLM2-360M"}});
        assert_eq!(tray_line(Some(&v), true), "Sharing - SmolLM2-360M");
        let v = serde_json::json!({"fresh": false, "stopped": true, "state": "training"});
        assert_eq!(tray_line(Some(&v), true), "Not running - nothing is shared");
        let v = serde_json::json!({"fresh": true, "state": "paused"});
        assert_eq!(tray_line(Some(&v), true), "Paused by you");
        let v = serde_json::json!({"fresh": true, "state": "idle", "problems": [{"code": "no-nvidia-here"}]});
        assert_eq!(tray_line(Some(&v), true), "Lends no GPU - no NVIDIA card here");
    }

    #[test]
    fn the_tray_says_a_guards_reasons_in_words_and_never_its_codes() {
        let v = serde_json::json!({"fresh": true, "state": "yielded", "yield_reason": "gpu-busy,thermal"});
        assert_eq!(tray_line(Some(&v), true), "Stepped aside - another program is using the GPU, running hot");
        let v = serde_json::json!({"fresh": true, "state": "yielded", "yield_reason": "battery"});
        assert_eq!(tray_line(Some(&v), true), "Stepped aside - on battery");
        // A code this app has not heard of is said as it came, not dropped.
        let v = serde_json::json!({"fresh": true, "state": "yielded", "yield_reason": "battery,lid-closed"});
        assert_eq!(tray_line(Some(&v), true), "Stepped aside - on battery, lid-closed");
    }

    #[test]
    fn the_tray_tells_every_state_the_window_tells() {
        let build = serde_json::json!({"fresh": true, "state": "starting",
                                       "runtime_build": {"phase": "installing PyTorch", "step": 2, "steps": 4}});
        assert_eq!(tray_line(Some(&build), true), "Setting up - installing PyTorch");
        // A status no live agent wrote: stopped, or gone quiet.
        let stopped = serde_json::json!({"fresh": false, "stopped": true, "state": "stopped"});
        assert_eq!(tray_line(Some(&stopped), true), "Not running - nothing is shared");
        let quiet = serde_json::json!({"fresh": false, "stopped": false, "state": "training"});
        assert_eq!(tray_line(Some(&quiet), true), "Not responding - the worker may have crashed");
        let offline = serde_json::json!({"fresh": true, "state": "offline"});
        assert_eq!(tray_line(Some(&offline), true), "Can't reach the pool");
        // One table: every line the tray prints begins with the window's word.
        for (key, s) in states()["states"].as_object().unwrap() {
            let word = s["word"].as_str().unwrap();
            assert!(s["tray"].as_str().unwrap().starts_with(word), "{key}");
        }
    }

    #[test]
    fn a_run_that_ends_is_told_once_and_one_the_agent_stopped_is_not() {
        let last = |ended: &str, steps: u64| {
            serde_json::json!({"fresh": true, "last_job": {"job_id": "j1", "model": "SmolLM2-135M", "mode": "lora",
                               "steps": steps, "ended": ended, "started_at": 100, "ended_at": 900}})
        };
        let (key, said) = ended_note(&last("finished", 412)).unwrap();
        assert_eq!(key, "j1@900");
        assert_eq!(said, "SmolLM2-135M finished. This machine ran 412 steps of it.");
        assert_eq!(
            ended_note(&last("stepped-aside", 1)).unwrap().1,
            "This machine stepped aside from SmolLM2-135M after 1 step."
        );
        assert_eq!(ended_note(&last("failed", 37)).unwrap().1, "SmolLM2-135M failed on this machine after 37 steps.");
        assert_eq!(
            ended_note(&last("released", 40)).unwrap().1,
            "SmolLM2-135M went on without this machine after 40 steps; it is free for the next run."
        );
        assert!(ended_note(&last("stopped", 5)).is_none());
        assert!(ended_note(&serde_json::json!({"fresh": true, "last_job": null})).is_none());
        // The same run, ended again after a rewind, is another ending.
        let mut again = last("finished", 500);
        again["last_job"]["ended_at"] = serde_json::json!(1900);
        assert_ne!(ended_note(&again).unwrap().0, key);
    }

    #[test]
    fn a_timed_pause_says_in_the_tray_when_it_ends() {
        let until = chrono::Local::now().timestamp() as u64 + 3600;
        let v = serde_json::json!({"fresh": true, "state": "paused", "paused_until": until});
        let words = agent::until_words(agent::local(until), chrono::Local::now());
        assert_eq!(tray_line(Some(&v), true), format!("Paused until {words}"));
    }
}
