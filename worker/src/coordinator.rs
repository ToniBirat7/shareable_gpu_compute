//! `coordinator`: this binary as the pool's coordinator (D36).
//!
//! Starting a pool used to need a checkout, `uv`, Node for the dashboard,
//! hand-written units and two secrets somebody chose. The binary already
//! carries `daemon/` (`embedded`), so the orchestrator is one more thing it can
//! run: unpack the sources, find or build an interpreter that can serve them,
//! make the secrets once, and hand over to `python -m daemon.coordinator`,
//! which also serves the dashboard's static export from the same port.
//!
//! The orchestrator stays Python (D9). What moved is who launches it.

use crate::release::CappedJson;
use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use qrcode::{render::unicode::Dense1x2, EcLevel, QrCode};

/// Where the coordinator listens unless told otherwise.
///
/// Inside 47599-47620, the one range every firewall instruction for this
/// project already opens, so a pool needs no second rule. Not 8000: on both
/// machines this project has been tested on, another project already had it.
/// Clear of the data plane (47600 and up, one per pipeline boundary), the
/// supervisor's own loopback socket (47610) and the peer sync (47620).
pub const PORT: u16 = 47615;

// Checked when this is compiled, since every operand is a constant.
const _: () = {
    assert!(PORT >= 47599 && PORT <= 47620, "outside the range firewalls are told to open");
    assert!(PORT != super::IPC_PORT && PORT != super::PROBE_PORT);
    // The peer sync's port (`daemon/scheduler/peer_sync.py`).
    assert!(PORT != 47620);
    // A group of P stages takes DATA_PORT..DATA_PORT+P-1; ten is past any plan (D6).
    assert!(PORT >= super::DATA_PORT + 10);
};

/// What the orchestrator imports, and nothing from the torch index: a machine
/// that only coordinates never downloads PyTorch. The versions are `uv.lock`'s,
/// and a test holds them to it.
// Not read at run time any more: `scripts/ops/lock_runtime.py` makes
// `worker/locks/coordinator.txt` from it, and the tests hold both to `uv.lock`.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) const PINS: [&str; 7] = [
    "fastapi==0.136.1",
    // `/api/v1/endpoints` and the join link read this machine's addresses
    // through it. Left out at first, and that route answered 500 from every
    // coordinator the binary started.
    "psutil==7.2.2",
    "uvicorn==0.47.0",
    "pydantic==2.13.4",
    "pydantic-settings==2.15.0",
    "numpy==2.4.4",
    "cryptography==50.0.2",
];

const CAN_SERVE: &str = "import fastapi, uvicorn, pydantic_settings, numpy, cryptography, psutil";

pub(crate) fn dir(home: &Path) -> PathBuf {
    home.join("coordinator")
}

fn can_serve(py: &Path) -> bool {
    py.exists()
        && Command::new(py)
            .args(["-c", CAN_SERVE])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
}

/// An interpreter that can serve the orchestrator: the coordinator's own, the
/// training runtime if it happens to have what is needed, or one built now,
/// on the Python fetched from `pool` when there is one to ask.
pub(crate) fn interpreter(home: &Path, pool: Option<&str>) -> Result<PathBuf, String> {
    let own = super::python_in(&dir(home).join("venv"));
    if can_serve(&own) {
        return Ok(own);
    }
    let training = super::python_path();
    if can_serve(&training) {
        return Ok(training);
    }
    build(home, pool)
}

/// Build the coordinator's interpreter beside its secrets, staged and renamed
/// like the training runtime, so a download that breaks leaves nothing that
/// looks finished.
fn build(home: &Path, pool: Option<&str>) -> Result<PathBuf, String> {
    let root = dir(home);
    std::fs::create_dir_all(&root).map_err(|e| format!("cannot create {}: {e}", root.display()))?;
    // An agent stopped while it built one ahead (`vote.rs`) leaves its stage.
    crate::release::sweep_stale(&root);
    let staged = root.join(format!(".staging-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&staged);

    println!("  first start: building the coordinator's runtime (a few tens of MB, no PyTorch)");
    let from = super::python_at(&staged, pool)?;
    println!("    on {from}");
    let py = super::python_in(&staged);
    let tmp = home.join("tmp");
    std::fs::create_dir_all(&tmp).map_err(|e| format!("cannot create {}: {e}", tmp.display()))?;
    // `PINS` at the versions `uv.lock` resolved, every file by its hash (S14).
    if let Err(e) =
        crate::locks::install(&py, crate::locks::COORDINATOR, "coordinator.lock.txt", crate::locks::PYPI, &tmp)
    {
        let _ = std::fs::remove_dir_all(&staged);
        return Err(format!("installing the coordinator's packages failed: {e}"));
    }
    if !can_serve(&py) {
        let _ = std::fs::remove_dir_all(&staged);
        return Err("the coordinator's runtime was built and cannot import what it needs".into());
    }
    let venv = root.join("venv");
    let _ = std::fs::remove_dir_all(&venv);
    std::fs::rename(&staged, &venv).map_err(|e| format!("{}: {e}", venv.display()))?;
    Ok(super::python_in(&venv))
}

/// What a worker has to present to join, and what an operator presents to
/// submit and cancel.
pub struct Secrets {
    pub enrolment: String,
    pub operator: String,
}

/// The pool's secrets, made on first use and never chosen by a person.
///
/// Mode 0600, written whole and renamed into place. Nothing prints them except
/// `coordinator secrets`, which a person runs on purpose.
pub fn secrets(home: &Path) -> Result<Secrets, String> {
    let path = dir(home).join("secrets.json");
    if let Ok(text) = std::fs::read_to_string(&path) {
        let v: serde_json::Value = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        let get = |k: &str| v[k].as_str().filter(|s| s.len() >= 32).map(str::to_string);
        return match (get("enrolment_secret"), get("operator_token")) {
            (Some(enrolment), Some(operator)) => Ok(Secrets { enrolment, operator }),
            _ => Err(format!(
                "{} does not hold both secrets. Move it aside to have new ones made; \
                 every worker then has to join again.",
                path.display()
            )),
        };
    }
    let fresh = || -> Result<String, String> {
        let mut bytes = [0u8; 16];
        getrandom::getrandom(&mut bytes).map_err(|e| format!("no entropy: {e}"))?;
        Ok(hex::encode(bytes))
    };
    let made = Secrets { enrolment: fresh()?, operator: fresh()? };
    std::fs::create_dir_all(dir(home)).map_err(|e| format!("{}: {e}", dir(home).display()))?;
    let body = serde_json::json!({
        "enrolment_secret": made.enrolment,
        "operator_token": made.operator,
    });
    let staged = path.with_extension(format!("json.{}", std::process::id()));
    {
        use std::io::Write;
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut f = opts.open(&staged).map_err(|e| format!("{}: {e}", staged.display()))?;
        f.write_all(body.to_string().as_bytes()).map_err(|e| format!("{}: {e}", staged.display()))?;
    }
    std::fs::rename(&staged, &path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(made)
}

/// `coordinator secrets`: what to give a worker, printed because somebody asked.
fn show_secrets(home: &Path) -> Result<(), String> {
    let s = secrets(home)?;
    println!("# For a machine joining this pool, with its coordinator's address:");
    println!("DSCP_ENROLMENT_SECRET={}", s.enrolment);
    println!("# For whoever submits and cancels jobs:");
    println!("DSCP_OPERATOR_TOKEN={}", s.operator);
    Ok(())
}

/// `coordinator link`: the owner's way into the web page.
///
/// The page cannot submit or cancel without the operator token, and a person
/// should not have to copy one. The token rides in the fragment, which a
/// browser keeps to itself: it is in no request, so in no access log.
fn show_link(home: &Path) -> Result<(), String> {
    let s = secrets(home)?;
    let port = recorded_port(home);
    println!("Open one of these in the browser of whoever runs this pool.");
    println!("It lets that browser submit and cancel jobs; treat it like a password.\n");
    // Over HTTPS first when there is a certificate: it is the one a browser
    // accepts and the only one that keeps the token off the network.
    if let Some((https, names)) = page_https(home) {
        for name in &names {
            println!(
                "  https://{name}:{https}/#operator={}   (encrypted, on the certificate you supplied)",
                s.operator
            );
        }
    }
    // A coordinator started on one address answers on that one alone.
    if let Some(only) = recorded_host(home) {
        println!("  http://{}:{port}/#operator={}   (the one address it answers on)", bracketed(&only), s.operator);
        return Ok(());
    }
    println!("  http://127.0.0.1:{port}/#operator={}   (this machine)", s.operator);
    for e in super::netif::endpoints() {
        println!("  http://{}:{port}/#operator={}   ({}, {})", bracketed(&e.addr), s.operator, e.kind, e.iface);
    }
    Ok(())
}

/// `coordinator upgrade [version]`: this binary replaced by the newest signed
/// release, and the coordinator running from it started again at once.
///
/// There is no draining, on the owner's word (2026-10-11). The pool's state is
/// in its database; a machine whose coordinator went away says so, keeps trying
/// and comes back by its own key when it answers (`test_coordinator.sh` restarts
/// one under a registered machine); and a machine on the old version is turned
/// away by the new one and replaces itself from its mirror (4.7). A restart is
/// seconds, which is the gap a job's machines have to ride out.
fn upgrade(home: &Path, version: Option<&str>) -> Result<(), String> {
    let base = local_base(home);
    let before = running_jobs(&base);
    if let Some(n) = before {
        println!("A coordinator answers on this machine with {n} job{} running.", if n == 1 { "" } else { "s" });
    }
    // Before the upgrade: once the file is replaced, /proc/self/exe names it "(deleted)".
    let exe = std::env::current_exe().map_err(|e| format!("cannot find this binary: {e}"))?;
    crate::release::upgrade(version)?;
    match crate::service::restart_coordinator(&exe, home)? {
        true => println!("\nEvery matching coordinator unit was restarted and runs the new version."),
        false if before.is_some() => println!(
            "\nThe coordinator here was not restarted, so it still runs the old version.\n\
             Stop it and start it again: dscp coordinator, or dscp service install --coordinator to keep it running."
        ),
        false => println!("\nNo coordinator answered here and no matching unit was restarted. The next `dscp coordinator` runs the new version."),
    }
    Ok(())
}

/// How many jobs the coordinator on this machine says are running, or None
/// when none answers.
fn running_jobs(base: &str) -> Option<u64> {
    let client = crate::dns::http().timeout(std::time::Duration::from_secs(3)).build().ok()?;
    let v: serde_json::Value = client.get(format!("{base}/health")).send().ok()?.capped_json().ok()?;
    v["jobs"]["running"].as_u64()
}

/// The link as a QR code in half blocks, or nothing when it would not fit an
/// 80-column terminal: a wrapped code scans as nothing.
fn qr(text: &str) -> Option<String> {
    let code = QrCode::with_error_correction_level(text, EcLevel::L).ok()?;
    if code.width() + 8 > 80 {
        return None;
    }
    // Filled light modules keep the code visible on a dark terminal.
    Some(code.render::<Dense1x2>().dark_color(Dense1x2::Light).light_color(Dense1x2::Dark).build())
}

/// `coordinator invite`: a link and a code that let a machine join.
///
/// Asked of the running coordinator rather than computed here, so there is one
/// place an invitation is made and the code printed is one that coordinator
/// will answer for.
fn invite(home: &Path, args: &[String]) -> Result<(), String> {
    const USAGE: &str = "usage: coordinator invite [--anchor] [--hours N]";
    let mut tier = 2;
    let mut hours = 24.0_f64;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--anchor" => tier = 1,
            "--hours" => hours = it.next().and_then(|h| h.parse().ok()).ok_or(USAGE)?,
            _ => return Err(USAGE.into()),
        }
    }
    let s = secrets(home)?;
    let base = local_base(home);
    let resp = crate::dns::http()
        .build()
        .expect("an HTTP client")
        .post(format!("{base}/api/v1/invites"))
        .bearer_auth(&s.operator)
        .json(&serde_json::json!({ "tier": tier, "ttl_s": hours * 3600.0 }))
        .send()
        .map_err(|_| down(&base))?;
    if !resp.status().is_success() {
        let status = resp.status();
        return Err(format!("the coordinator refused ({status}): {}", resp.text().unwrap_or_default()));
    }
    let v: serde_json::Value = resp.capped_json().map_err(|e| format!("bad answer: {e}"))?;
    let text = |k: &str| v[k].as_str().unwrap_or_default().to_string();
    println!(
        "An invitation to join {} as {}, good for {hours} hours.",
        text("name"),
        if tier == 1 { "an anchor (a machine the pool counts on staying on)" } else { "a contributor" },
    );
    println!("Anyone who has it can add a machine until then.\n");
    println!("On the machine that is joining, either of:\n");
    let link = text("link");
    println!("  dscp join {link}\n");
    if std::io::stdout().is_terminal() {
        if let Some(code) = qr(&link) {
            println!("Point a phone or laptop camera at this code to open the same link:\n{code}\n");
        }
    }
    // The port only when it is not the one a joining machine assumes.
    let at = |addr: &str| match v["port"].as_u64() {
        Some(p) if p != u64::from(PORT) => format!("{}:{p}", bracketed(addr)),
        _ => addr.to_string(),
    };
    let addrs: Vec<&str> = v["addresses"].as_array().into_iter().flatten().filter_map(|a| a.as_str()).collect();
    println!("  dscp join {} --at {}", text("code"), at(addrs.first().copied().unwrap_or("<this machine's address>")));
    // The first is whichever network card was listed first, not the one the
    // joiner shares: an office address is no use from home (node-c, 2026-10-14).
    if addrs.len() > 1 {
        let rest: Vec<String> = addrs[1..].iter().map(|a| format!("--at {}", at(a))).collect();
        println!("  (from another network: {})", rest.join(" or "));
    }
    // What a machine that found this pool through the network's DNS, with no
    // address given, shows its person before it sends the code (rung 3).
    if let Some(words) = v["words"].as_str().filter(|w| !w.is_empty()) {
        println!("\nThis pool's words are \"{words}\". A machine that finds the pool by itself shows the same four before it joins.");
    }
    // Installed by curl, nothing opened this machine's firewall, and only the
    // joining machine can see whether it lets the coordinator be reached.
    if let Some((kind, command)) = crate::coordinator_firewall() {
        println!("\nThis machine runs {kind}. If the joining machine says nothing answered, open DSCP's ports here:");
        println!("  {command}");
    }
    Ok(())
}

/// The port the running coordinator said it was on, or ours.
fn recorded_port(home: &Path) -> String {
    std::fs::read_to_string(dir(home).join("port")).map(|p| p.trim().to_string()).unwrap_or_else(|_| PORT.to_string())
}

/// The one address the running coordinator was started on, when it was not
/// every address.
fn recorded_host(home: &Path) -> Option<String> {
    std::fs::read_to_string(dir(home).join("host")).ok().map(|h| h.trim().to_string()).filter(|h| !h.is_empty())
}

/// Where the commands on this machine reach the running coordinator: loopback,
/// unless it answers on one other address only.
fn local_base(home: &Path) -> String {
    let host = recorded_host(home).unwrap_or_else(|| "127.0.0.1".into());
    format!("http://{}:{}", bracketed(&host), recorded_port(home))
}

/// What a command that has to reach the coordinator here says when none answers.
/// One just installed as a service may still be building its runtime, and a
/// second one started by hand beside it is the wrong remedy.
fn down(base: &str) -> String {
    format!(
        "no coordinator answers on this machine ({base}). \
         One started by `dscp service install --coordinator` may still be starting: \
         journalctl --user -u dscp-coordinator.service. Otherwise start it: dscp coordinator"
    )
}

/// Whether the coordinator here answers before `limit` passes: what
/// `service install --coordinator` waits for, so the command it prints next
/// finds one. The port is read again each time: a first start records it.
pub(crate) fn answers_within(home: &Path, limit: std::time::Duration) -> bool {
    let Ok(client) = crate::dns::http().timeout(std::time::Duration::from_secs(3)).build() else {
        return false;
    };
    let until = std::time::Instant::now() + limit;
    loop {
        if client.get(format!("{}/health", local_base(home))).send().is_ok_and(|r| r.status().is_success()) {
            return true;
        }
        if std::time::Instant::now() >= until {
            return false;
        }
        std::thread::sleep(std::time::Duration::from_millis(500));
    }
}

/// `coordinator backup` and `coordinator snapshot`: what the timers run.
///
/// The scripts are carried and unpacked like the trainer, so their path
/// changes with every version; a unit that named it would go stale at the
/// first upgrade. The units name this binary, and it finds them.
fn housekeeping(home: &Path, what: &str) -> Result<(), String> {
    let src = super::repo_root();
    let py = interpreter(home, None)?;
    let mut cmd = Command::new(&py);
    match what {
        "backup" => {
            cmd.arg(src.join("scripts/ops/backup_db.py"))
                .arg(home.join("data/orchestrator.db"))
                .arg(home.join("backups"))
                .args(["--keep", "7"]);
        }
        _ => {
            cmd.arg(src.join("scripts/ops/pilot_snapshot.py"))
                .arg("--out")
                .arg(home.join("snapshots"))
                .arg("--orchestrator")
                .arg(local_base(home))
                .arg("--data")
                .arg(home.join("data"))
                .env("DSCP_OPERATOR_TOKEN", secrets(home)?.operator);
        }
    }
    let status = cmd.status().map_err(|e| format!("could not start {}: {e}", py.display()))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("the {what} exited with {status}"))
    }
}

/// The owner's certificate for the page and its key, in the coordinator's folder.
const PAGE_CERT: &str = "page-cert.pem";
const PAGE_KEY: &str = "page-key.pem";

/// Where the page is also served over HTTPS and for which names, when the
/// coordinator is using a certificate the owner supplied (it writes this itself).
fn page_https(home: &Path) -> Option<(u16, Vec<String>)> {
    let v: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir(home).join("page.json")).ok()?).ok()?;
    let names = v["names"].as_array()?.iter().filter_map(|n| n.as_str().map(String::from)).collect();
    Some((u16::try_from(v["port"].as_u64()?).ok()?, names))
}

/// An address as it is written in a URL: IPv6 in brackets.
fn bracketed(addr: &str) -> String {
    if addr.contains(':') {
        format!("[{addr}]")
    } else {
        addr.to_string()
    }
}

/// The command that serves the orchestrator, ready to run.
fn command(home: &Path, src: &Path, py: &Path, s: &Secrets, extra: &[String]) -> Command {
    let mut cmd = Command::new(py);
    let interfaces = crate::netif::locals();
    let discovery_interfaces: Vec<String> = interfaces
        .iter()
        .filter(|i| {
            i.usable
                && matches!(
                    i.kind,
                    crate::netif::Kind::Wired | crate::netif::Kind::Wireless | crate::netif::Kind::Other
                )
                && i.addrs.iter().any(|a| a.is_ipv6() && crate::netif::is_link_local(a))
        })
        .flat_map(|i| {
            i.addrs
                .iter()
                .filter(|a| a.is_ipv6() && crate::netif::is_link_local(a))
                .map(|a| format!("{}={}", i.index, a))
                .collect::<Vec<_>>()
        })
        .collect();
    // The same interfaces' IPv4 addresses, for mDNS on 224.0.0.251 (S16): a
    // network with IPv6 off still finds the pool.
    let discovery_interfaces4: Vec<String> = interfaces
        .iter()
        .filter(|i| {
            i.usable
                && matches!(
                    i.kind,
                    crate::netif::Kind::Wired | crate::netif::Kind::Wireless | crate::netif::Kind::Other
                )
        })
        .flat_map(|i| {
            i.addrs
                .iter()
                .filter(|a| a.is_ipv4() && !a.is_loopback())
                .map(|a| format!("{}={}", i.index, a))
                .collect::<Vec<_>>()
        })
        .collect();
    let wired_interfaces: Vec<String> = interfaces
        .iter()
        .filter(|i| i.usable && i.kind == crate::netif::Kind::Wired)
        .filter(|i| i.addrs.iter().any(|a| a.is_ipv6() && crate::netif::is_link_local(a)))
        .flat_map(|i| {
            i.addrs
                .iter()
                .filter(|a| a.is_ipv6() && crate::netif::is_link_local(a))
                .map(|a| format!("{}={}", i.index, a))
                .collect::<Vec<_>>()
        })
        .collect();
    cmd.args(["-m", "daemon.coordinator", "--host", "0.0.0.0"])
        .arg("--port")
        .arg(PORT.to_string())
        .arg("--db")
        .arg(home.join("data/orchestrator.db"))
        .arg("--log-file")
        .arg(home.join("logs/audit.jsonl"));
    if crate::takeover::took_over(home) {
        // A machine in the pool's place has no key of the pool's: it answers
        // on its own, with the claim other machines check (D37).
        cmd.arg("--successor")
            .arg(dir(home).join("claim.json"))
            .arg("--device-key")
            .arg(crate::identity::key_path(home))
            .arg("--held-roster")
            .arg(dir(home).join("roster.json"));
        if let Some(name) = crate::pool::load(home).map(|j| j.name).filter(|n| !n.is_empty()) {
            cmd.arg("--pool-name").arg(name);
        }
    } else {
        cmd.arg("--pool-key").arg(dir(home).join("pool.key"));
    }
    // A certificate the owner supplies for the page (4.15): two files put in
    // the coordinator's folder, and the page is then also served over HTTPS on a
    // port of its own. Both or neither; the coordinator says when it cannot use them.
    let (page_cert, page_key) = (dir(home).join(PAGE_CERT), dir(home).join(PAGE_KEY));
    if page_cert.is_file() && page_key.is_file() {
        cmd.arg("--page-cert").arg(&page_cert).arg("--page-key").arg(&page_key);
    }
    cmd
        // The same API over TLS on the pool's own key, one port up (4.15).
        .arg("--tls-port")
        .arg(port_of(extra).parse::<u16>().map_or(0, |p| p.saturating_add(1)).to_string())
        // After the defaults, so anything given on the command line wins.
        .args(extra)
        .env("PYTHONPATH", src)
        .env("DSCP_HOME", home)
        .env("DSCP_DISCOVERY_IFACES", discovery_interfaces.join(","))
        .env("DSCP_DISCOVERY_IFACES4", discovery_interfaces4.join(","))
        .env("DSCP_DISCOVERY_WIRED_IFACES", wired_interfaces.join(","))
        // The pool's version is this binary's: the worker and the trainer a
        // machine runs are the same file, and a pool runs one version.
        .env("DSCP_POOL_VERSION", env!("CARGO_PKG_VERSION"));
    let web = src.join("web");
    if web.join("index.html").is_file() {
        cmd.env("DSCP_WEB_DIR", web);
    }
    // Somebody who set these on purpose (a unit file from before the binary
    // made its own) keeps what they set.
    if std::env::var_os("DSCP_ENROLMENT_SECRET").is_none() {
        cmd.env("DSCP_ENROLMENT_SECRET", &s.enrolment);
    }
    if std::env::var_os("DSCP_OPERATOR_TOKEN").is_none() {
        cmd.env("DSCP_OPERATOR_TOKEN", &s.operator);
    }
    cmd
}

/// `coordinator key`: a key for one person to use the served models with.
///
/// Like `invite`, a request to the coordinator already running on this
/// machine, carrying the operator token from the secrets file beside it: the
/// keys live in its memory and its database, and a second process writing the
/// database would be a key the running one had never heard of.
fn key(home: &Path, args: &[String]) -> Result<(), String> {
    const USAGE: &str = "usage: coordinator key add <name> [--daily-tokens N] | key list | key revoke <id>";
    let s = secrets(home)?;
    let base = local_base(home);
    let http = crate::dns::http().build().expect("an HTTP client");
    let url = format!("{base}/api/v1/keys");
    let req = match args.first().map(String::as_str) {
        Some("add") => {
            let name = args.get(1).filter(|n| !n.starts_with("--")).ok_or(USAGE)?;
            let daily: u64 = match args.get(2).map(String::as_str) {
                None => 0,
                Some("--daily-tokens") => args.get(3).and_then(|n| n.parse().ok()).ok_or(USAGE)?,
                Some(_) => return Err(USAGE.into()),
            };
            http.post(&url).json(&serde_json::json!({ "name": name, "daily_tokens": daily }))
        }
        Some("list") => http.get(&url),
        Some("revoke") => http.delete(format!("{url}/{}", args.get(1).ok_or(USAGE)?)),
        _ => return Err(USAGE.into()),
    };
    let resp = req.bearer_auth(&s.operator).send().map_err(|_| down(&base))?;
    if !resp.status().is_success() {
        let status = resp.status();
        return Err(format!("the coordinator refused ({status}): {}", resp.text().unwrap_or_default()));
    }
    let v: serde_json::Value = resp.capped_json().map_err(|e| format!("bad answer: {e}"))?;
    match args[0].as_str() {
        "add" => {
            println!("A key for {}, shown this once:\n", v["name"].as_str().unwrap_or_default());
            println!("  {}\n", v["key"].as_str().unwrap_or_default());
            println!("It opens the served models (/v1) and nothing else.");
            println!("To take it back: dscp coordinator key revoke {}", v["key_id"].as_str().unwrap_or_default());
        }
        "list" => {
            let keys = v["keys"].as_array().cloned().unwrap_or_default();
            if keys.is_empty() {
                println!("No keys. Make one: dscp coordinator key add <name>");
            }
            for k in keys {
                let used = k["today"]["prompt_tokens"].as_u64().unwrap_or(0)
                    + k["today"]["completion_tokens"].as_u64().unwrap_or(0);
                let limit = match k["daily_tokens"].as_u64().unwrap_or(0) {
                    0 => "no limit".to_string(),
                    n => format!("of {n}"),
                };
                println!(
                    "  {}  {:<24} {used} tokens today ({limit}){}",
                    k["key_id"].as_str().unwrap_or_default(),
                    k["name"].as_str().unwrap_or_default(),
                    if k["revoked_at"].is_null() { "" } else { "  revoked" },
                );
            }
        }
        _ => println!("Revoked. The next request with it is refused."),
    }
    Ok(())
}

/// `refuse <machine> [why]` and `admit <machine>`: put a machine out of the
/// pool for good, or let it back. The machine is named as the Fleet page
/// names it, or by its device id.
fn refuse(home: &Path, what: &str, args: &[String]) -> Result<(), String> {
    let usage = || {
        format!(
            "usage: coordinator {what} <machine's name or device id>{}",
            if what == "refuse" { " [why]" } else { "" }
        )
    };
    let named = args.first().ok_or_else(usage)?;
    let s = secrets(home)?;
    let base = format!("{}/api/v1/devices", local_base(home));
    let http = crate::dns::http().build().expect("an HTTP client");
    let down = |_| down(&base);
    let listed: serde_json::Value =
        http.get(&base).send().map_err(down)?.capped_json().map_err(|e| format!("bad answer: {e}"))?;
    let devices = listed["devices"].as_array().cloned().unwrap_or_default();
    let found: Vec<_> = devices
        .iter()
        .filter(|d| d["node_id"].as_str() == Some(named) || d["device_id"].as_str() == Some(named))
        .collect();
    let device = match found.as_slice() {
        [one] => one["device_id"].as_str().unwrap_or_default().to_string(),
        [] => {
            return Err(format!(
                "this pool knows no machine called {named}. See them: the Fleet page, or GET /api/v1/devices"
            ))
        }
        many => {
            return Err(format!(
                "{} machines have been called {named}. Name one by its device id: {}",
                many.len(),
                many.iter().filter_map(|d| d["device_id"].as_str()).collect::<Vec<_>>().join(", "),
            ))
        }
    };
    let url = format!("{base}/{device}/refuse");
    let req = if what == "refuse" {
        http.post(&url).json(&serde_json::json!({ "reason": args[1..].join(" ") }))
    } else {
        http.delete(&url)
    };
    let resp = req.bearer_auth(&s.operator).send().map_err(down)?;
    if !resp.status().is_success() {
        let status = resp.status();
        return Err(format!("the coordinator refused ({status}): {}", resp.text().unwrap_or_default()));
    }
    if what == "refuse" {
        println!("{named} is out of the pool, and its key and its name are refused from now on.");
        println!("A machine with a new key is a new machine: an invitation that has not run out still lets one in.");
        println!("To let it back: dscp coordinator admit {named}");
    } else {
        println!("{named} may join again. It does at its next start.");
    }
    Ok(())
}

/// The port the coordinator will listen on: the last `--port` given, or ours.
/// The address given with `--host`, when it is one address: `0.0.0.0` and
/// `::` are every address, as the orchestrator reads them.
fn host_of(extra: &[String]) -> Option<String> {
    let mut host = None;
    let mut it = extra.iter();
    while let Some(a) = it.next() {
        if let Some(v) = a.strip_prefix("--host=") {
            host = Some(v.to_string());
        } else if a == "--host" {
            host = it.next().cloned();
        }
    }
    host.filter(|h| !matches!(h.as_str(), "" | "0.0.0.0" | "::"))
}

fn port_of(extra: &[String]) -> String {
    let mut port = PORT.to_string();
    let mut it = extra.iter();
    while let Some(a) = it.next() {
        if let Some(v) = a.strip_prefix("--port=") {
            port = v.to_string();
        } else if a == "--port" {
            if let Some(v) = it.next() {
                port = v.clone();
            }
        }
    }
    port
}

pub fn run(args: &[String]) -> Result<(), String> {
    let home = super::home();
    match args.first().map(String::as_str) {
        Some("secrets") => return show_secrets(&home),
        Some("link") => return show_link(&home),
        Some("invite") => return invite(&home, &args[1..]),
        Some("key") => return key(&home, &args[1..]),
        Some(what @ ("refuse" | "admit")) => return refuse(&home, what, &args[1..]),
        Some(what @ ("backup" | "snapshot")) => return housekeeping(&home, what),
        Some("takeover") => return crate::takeover::run(&home, &args[1..]),
        Some("upgrade") => return upgrade(&home, args.get(1).map(String::as_str)),
        // Kept running on Windows (`login.rs`): detached by its Run value, then kept.
        Some("keep") if args.get(1).map(String::as_str) == Some("--detach") => {
            return crate::login::detach_from(&["coordinator", "keep"], &args[2..], "coordinator.log")
        }
        Some("keep") => return crate::login::keep(),
        _ => {}
    }
    // The machine that made the pool, taking it back from a stand-in (D37):
    // the coordinator does it before it serves.
    let reclaiming: Vec<String>;
    let args = match args.first().map(String::as_str) {
        Some("reclaim") => {
            reclaiming = [&args[1..], &["--reclaim".to_string()]].concat();
            &reclaiming[..]
        }
        _ => args,
    };
    // A machine in the pool's place answers where the pool was known to: the
    // port every other machine has for it.
    let stood_in: Vec<String>;
    let args = match crate::pool::load(&home).as_ref().and_then(crate::takeover::pool_port) {
        Some(port) if crate::takeover::took_over(&home) && port_of(args) == PORT.to_string() => {
            stood_in = [&["--port".to_string(), port.to_string()], args].concat();
            &stood_in[..]
        }
        _ => args,
    };
    for d in ["data", "logs"] {
        let p = home.join(d);
        std::fs::create_dir_all(&p).map_err(|e| format!("cannot create {}: {e}", p.display()))?;
    }
    let src = super::repo_root();
    if !src.join("daemon/coordinator.py").is_file() {
        return Err(format!(
            "no coordinator in {}. DSCP_REPO names a tree from before the binary carried one; \
             unset it.",
            src.display()
        ));
    }
    let py = interpreter(&home, None)?;
    let s = secrets(&home)?;
    let port = port_of(args);

    println!("=== coordinator ===");
    println!("  home     : {}", home.display());
    println!("  secrets  : {} (see `dscp coordinator secrets`)", dir(&home).join("secrets.json").display());
    // For `coordinator link`, `invite` and `key`, which have to reach this one.
    let host = host_of(args);
    let _ = std::fs::write(dir(&home).join("port"), &port);
    let _ = match &host {
        Some(h) => std::fs::write(dir(&home).join("host"), h),
        None => std::fs::remove_file(dir(&home).join("host")),
    };
    if src.join("web/index.html").is_file() {
        println!("  web page : {}/ on this machine; `dscp coordinator link` signs its owner in", local_base(&home));
    } else {
        println!("  web page : not in this build (it was built without the dashboard's export)");
    }
    match &host {
        Some(h) => println!("  reachable: http://{}:{port}  (the one address it was started on)", bracketed(h)),
        None => {
            for e in super::netif::endpoints() {
                println!("  reachable: http://{}:{port}  ({}, {})", bracketed(&e.addr), e.kind, e.iface);
            }
        }
    }
    println!();

    let mut cmd = command(&home, &src, &py, &s, args);
    // The Python its runtime was built on, for a machine to build its own on
    // from here (4.4): checked by the asker against the digest it carries.
    cmd.env("DSCP_RUNTIME_DIR", home.join("pip-cache"));
    // This binary, signed, for a machine on another version to align to (4.7).
    match crate::release::mirror(&home) {
        Some(dir) => {
            println!("  release  : {} held for machines on another version", env!("CARGO_PKG_VERSION"));
            cmd.env("DSCP_RELEASE_DIR", dir);
            // Another platform's build, fetched the first time one asks.
            cmd.env("DSCP_RELEASE_UPSTREAM", crate::release::upstream());
        }
        None => println!(
            "  release  : not held (no signed list names this binary); a machine on another \
             version is told to run `dscp upgrade`"
        ),
    }
    #[cfg(unix)]
    {
        // Become the orchestrator, so a signal sent to this process (a unit
        // stopping, Ctrl-C) reaches it with nothing in between to forward it.
        use std::os::unix::process::CommandExt;
        Err(format!("could not start {}: {}", py.display(), cmd.exec()))
    }
    #[cfg(not(unix))]
    {
        // No exec on Windows: the orchestrator is a child, and ends with this.
        crate::lifetime::hold_children();
        let status = cmd.status().map_err(|e| format!("could not start {}: {e}", py.display()))?;
        if status.code() == Some(3) {
            // It stood aside for another machine (`MOVED_ON`): said with the
            // same code, so its keeper does not start it again (`login::keep`).
            println!("  the pool is coordinated by another machine now; this one stood aside");
            std::process::exit(3);
        }
        if status.success() {
            Ok(())
        } else {
            Err(format!("the coordinator exited with {status}"))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // As `daemon/models/pool.py` writes one for a machine with four addresses.
    const QR_LINK: &str = "http://100.110.244.74:47615/join#dscp1,p=40bca4eaf9d2b097ff8dbaa4d61767ed,o=47615,\
                           a=100.110.244.74+192.168.100.23+fd7a:115c:a1e0:ab12:4843:cd96:626e:f44a+\
                           2400:1a00:b030:5c4e:9a3b:72ff:fe11:3c2d,t=A0b1C2d3E4f5G6h7I8j9K-L_mNoPqRsTuVwXyZ0123Q,s=47616";

    #[test]
    fn invite_qr_has_uniform_terminal_width_and_only_half_blocks() {
        let rendered = qr(QR_LINK).unwrap();
        let widths: Vec<_> = rendered.lines().map(|line| line.chars().count()).collect();
        assert!(!widths.is_empty());
        assert!(widths.iter().all(|&width| width == widths[0] && width <= 80));
        assert!(rendered.lines().all(|line| line.chars().all(|ch| matches!(ch, ' ' | '█' | '▀' | '▄'))));
    }

    #[test]
    fn invite_qr_matches_the_encoded_modules_inside_its_quiet_zone() {
        let code = QrCode::with_error_correction_level(QR_LINK, EcLevel::L).unwrap();
        let rendered = qr(QR_LINK).unwrap();
        let rows: Vec<Vec<char>> = rendered.lines().map(|line| line.chars().collect()).collect();
        let side = code.width() + 8;
        assert_eq!(rows.len(), side.div_ceil(2));
        assert!(rows.iter().all(|row| row.len() == side));
        let colors = code.to_colors();

        for y in 0..side {
            for x in 0..side {
                let (top_dark, bottom_dark) = match rows[y / 2][x] {
                    ' ' => (true, true),
                    '▄' => (true, false),
                    '▀' => (false, true),
                    '█' => (false, false),
                    other => panic!("unexpected QR character: {other}"),
                };
                let dark = if y % 2 == 0 { top_dark } else { bottom_dark };
                let expected = if (4..side - 4).contains(&x) && (4..side - 4).contains(&y) {
                    colors[(y - 4) * code.width() + x - 4] == qrcode::Color::Dark
                } else {
                    false
                };
                assert_eq!(dark, expected, "module at ({x}, {y})");
            }
        }
    }

    #[test]
    fn invite_qr_returns_none_for_text_too_wide_or_too_long_to_encode() {
        assert!(qr(&"x".repeat(600)).is_none());
        assert!(qr(&"x".repeat(5000)).is_none());
    }

    fn scratch(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("dscp-coord-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn secrets_are_made_once_and_kept_private() {
        let home = scratch("secrets");
        let first = secrets(&home).unwrap();
        assert_eq!(first.enrolment.len(), 32);
        assert_ne!(first.enrolment, first.operator);
        let again = secrets(&home).unwrap();
        assert_eq!(first.enrolment, again.enrolment);
        assert_eq!(first.operator, again.operator);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(home.join("coordinator/secrets.json")).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o600, "the secrets are readable by others");
        }
        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn a_damaged_secrets_file_is_not_silently_replaced() {
        // Replacing it would lock every enrolled worker out with no word said.
        let home = scratch("damaged");
        std::fs::create_dir_all(home.join("coordinator")).unwrap();
        std::fs::write(home.join("coordinator/secrets.json"), "{\"enrolment_secret\": \"short\"}").unwrap();
        assert!(secrets(&home).is_err());
        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn the_pins_are_the_lockfiles() {
        // Two languages, one set of versions: the orchestrator is tested
        // against `uv.lock`, so that is what a coordinator must install.
        let lock = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("../uv.lock")).expect("uv.lock");
        // A Windows checkout ends its lines in CRLF.
        let lock = lock.replace("\r\n", "\n");
        for pin in PINS {
            let (name, version) = pin.split_once("==").unwrap();
            let entry = format!("name = \"{name}\"\nversion = \"{version}\"");
            assert!(lock.contains(&entry), "{pin} is not what uv.lock holds");
        }
    }

    #[test]
    fn a_port_on_the_command_line_is_the_one_announced() {
        let args = |a: &[&str]| a.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(port_of(&args(&[])), PORT.to_string());
        assert_eq!(port_of(&args(&["--port", "8010"])), "8010");
        assert_eq!(port_of(&args(&["--port=9000", "--host", "::"])), "9000");
    }

    #[test]
    fn the_page_certificate_is_offered_only_when_both_files_are_there_and_it_says_where() {
        let home = scratch("page");
        std::fs::create_dir_all(dir(&home)).unwrap();
        let s = secrets(&home).unwrap();
        let src = std::env::temp_dir();
        let args = |c: &Command| c.get_args().map(|a| a.to_string_lossy().to_string()).collect::<Vec<_>>();
        assert!(!args(&command(&home, &src, Path::new("py"), &s, &[])).contains(&"--page-cert".into()));
        std::fs::write(dir(&home).join(PAGE_CERT), "x").unwrap();
        assert!(!args(&command(&home, &src, Path::new("py"), &s, &[])).contains(&"--page-cert".into()), "a cert alone");
        std::fs::write(dir(&home).join(PAGE_KEY), "x").unwrap();
        let given = args(&command(&home, &src, Path::new("py"), &s, &[]));
        assert!(given.contains(&"--page-cert".into()) && given.contains(&"--page-key".into()));
        // What the coordinator wrote is what the link reads, and nothing when it wrote none.
        assert_eq!(page_https(&home), None);
        std::fs::write(dir(&home).join("page.json"), r#"{"port": 47617, "names": ["pool.campus.example"]}"#).unwrap();
        assert_eq!(page_https(&home), Some((47617, vec!["pool.campus.example".to_string()])));
        std::fs::write(dir(&home).join("page.json"), "{").unwrap();
        assert_eq!(page_https(&home), None);
        std::fs::remove_dir_all(&home).unwrap();
    }

    #[test]
    fn one_address_on_the_command_line_is_the_only_one_offered() {
        let args = |a: &[&str]| a.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(host_of(&args(&[])), None);
        assert_eq!(host_of(&args(&["--host", "0.0.0.0"])), None);
        assert_eq!(host_of(&args(&["--host=::"])), None);
        assert_eq!(host_of(&args(&["--host", "127.0.0.1", "--port", "18611"])), Some("127.0.0.1".into()));
        assert_eq!(host_of(&args(&["--host=0.0.0.0", "--host", "fe80::1"])), Some("fe80::1".into()));
    }

    #[test]
    fn it_serves_the_carried_sources_with_the_pools_secrets() {
        let home = scratch("command");
        let src = home.join("src/x");
        std::fs::create_dir_all(src.join("web")).unwrap();
        std::fs::write(src.join("web/index.html"), "x").unwrap();
        let s = Secrets { enrolment: "e".repeat(32), operator: "o".repeat(32) };
        let cmd = command(&home, &src, Path::new("python3"), &s, &["--port".into(), "8010".into()]);
        let args: Vec<_> = cmd.get_args().map(|a| a.to_string_lossy().to_string()).collect();
        assert_eq!(&args[..3], ["-m", "daemon.coordinator", "--host"]);
        // The caller's port comes after ours, so argparse keeps theirs.
        let ports: Vec<_> =
            args.iter().enumerate().filter(|(_, a)| *a == "--port").map(|(i, _)| args[i + 1].clone()).collect();
        assert_eq!(ports, [PORT.to_string(), "8010".to_string()]);
        let env: std::collections::HashMap<_, _> = cmd
            .get_envs()
            .filter_map(|(k, v)| Some((k.to_string_lossy().to_string(), v?.to_string_lossy().to_string())))
            .collect();
        assert_eq!(env["PYTHONPATH"], src.to_string_lossy());
        assert_eq!(env["DSCP_WEB_DIR"], src.join("web").to_string_lossy());
        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn install_waits_for_a_coordinator_that_answers_late() {
        use std::io::{Read, Write};
        use std::net::TcpListener;
        use std::time::Duration;
        let home = scratch("answers");
        std::fs::create_dir_all(dir(&home)).unwrap();
        // A port nothing holds yet, recorded the way a started coordinator records it.
        let port = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        std::fs::write(dir(&home).join("port"), port.to_string()).unwrap();
        assert!(!answers_within(&home, Duration::from_millis(600)), "nothing listens yet");
        let late = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(800));
            let listener = TcpListener::bind(("127.0.0.1", port)).unwrap();
            let (mut conn, _) = listener.accept().unwrap();
            let _ = conn.read(&mut [0; 1024]);
            conn.write_all(b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\nconnection: close\r\n\r\n{}").unwrap();
        });
        assert!(answers_within(&home, Duration::from_secs(10)), "a coordinator that answers late is waited for");
        late.join().unwrap();
        let _ = std::fs::remove_dir_all(&home);
    }
}
