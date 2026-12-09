//! Talking to the orchestrator: register, heartbeat, ask for work.
//!
//! One institution runs one orchestrator (D9), so a worker that can reach it
//! simply tells it what it has. There is no DHT and no discovery here.
//!
//! Blocking, not async. The rest of this supervisor is plain `std::net`, and a
//! heartbeat every thirty seconds does not justify carrying a second
//! concurrency model beside it. The loop runs on its own thread.
//!
//! Three things this reports that the orchestrator cannot work out for itself:
//!
//! - **Free VRAM, not total.** A lab machine with someone logged in has less to
//!   offer than its spec sheet says, and D18's guard depends on that being said
//!   honestly.
//! - **The address peers should dial.** Taken from the routing table, not from
//!   the HTTP connection: a worker behind NAT sees a different source address
//!   than the one its peers on the same LAN must use.
//! - **Yielding.** D18's guard firing is a decision this machine made, and D13
//!   is explicit that it must be told rather than inferred from silence.
//! - **What the trainer is doing.** The trainer already writes one JSON object
//!   per line to stdout because this supervisor has to follow it anyway. Those
//!   lines are forwarded verbatim rather than reshaped: reshaping them would
//!   mean understanding them, and the supervisor does not need to.

use crate::release::CappedJson;
use std::net::{IpAddr, SocketAddr, SocketAddrV6, UdpSocket};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::thread;
use std::time::{Duration, Instant};

use crate::assignment::{
    local_names, one_group, one_part, Assignment, EvalAssignment, Reply, Shard, WorkAssignment, NOT_A_STAGE,
    NO_RESTART, PLACED_AGAIN,
};
use crate::guard;
use crate::{netif, probe, problems, status};

use serde::{Deserialize, Serialize};

mod standby;
mod transfer;

use standby::{keep_standby, Kept};

/// D13 fits suspicion to observed inter-arrival times, so the interval only has
/// to be regular; the detector learns whatever value this is.
pub const HEARTBEAT_INTERVAL: Duration = Duration::from_secs(30);

/// Long enough to ride out the multi-second Wi-Fi spikes Spike 1 measured,
/// short enough that a wedged orchestrator does not stall the loop.
const HTTP_TIMEOUT: Duration = Duration::from_secs(10);
/// The coordinator holds a request for a served model open for twenty seconds
/// when nothing is waiting; this is that, and the room a slow link needs.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(35);
/// A whole corpus over the slowest link measured (6 MB/s of Wi-Fi) at the
/// largest size the pool carries, with room.
/// What a download leaves free on the disk at least: past this a fetch is
/// refused rather than filling the disk the machine itself runs on.
const FETCH_FLOOR_BYTES: u64 = 1_000_000_000;

const CORPUS_TIMEOUT: Duration = Duration::from_secs(1800);
/// The orchestrator's `MAX_DATASET_BYTES`. Checked here too, so a corpus it
/// would refuse is not sent to find that out.
const MAX_SHARED_CORPUS: u64 = 2 * 1024 * 1024 * 1024;

/// Tries that kept no new byte before a corpus transfer is given up.
const CORPUS_STALLS: u32 = 3;
const CORPUS_RETRY: Duration = Duration::from_secs(2);

/// An answer that is not the coordinator's word on the request: busy, between
/// machines, or new and not yet knowing this machine's token ("register
/// again", which the agent's next heartbeat does). Asked again, it changes.
/// Not a 401 once the pool has refused this device: registering again will not
/// change it, and a sync asked again every 500 ms re-hashed the whole file for
/// the step's eight minutes (W14).
fn outage(status: reqwest::StatusCode, refused: bool) -> bool {
    status.is_server_error()
        || status == reqwest::StatusCode::TOO_MANY_REQUESTS
        || (status == reqwest::StatusCode::UNAUTHORIZED && !refused)
}

/// Whether the pool has refused this device (`device-refused`, raised by `register`).
fn device_refused() -> bool {
    status::problems().iter().any(|p| p.code == "device-refused")
}

/// Why a transfer stopped: `Cut` is worth asking again, `Refused` is not.
#[derive(Debug, PartialEq)]
pub(crate) enum Failed {
    Cut(String),
    Refused(String),
}

impl std::fmt::Display for Failed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Failed::Cut(e) | Failed::Refused(e) => f.write_str(e),
        }
    }
}

/// A file to ask the orchestrator for, and what to call it when it fails.
struct Ask<'a> {
    what: &'a str,
    route: &'a str,
    query: &'a [(&'a str, String)],
}

/// How many tries in a row an upload may make with nothing more of it kept.
const UPLOAD_STALLS: u32 = 3;

/// Between tries of an upload an outage interrupted. Each try hashes the
/// whole file again, so not every half second (W14).
const UPLOAD_AGAIN: Duration = Duration::from_secs(2);

/// What asking for a served file came to.
enum Fetched {
    /// It is on disk under its name: this many bytes.
    Whole(u64),
    /// A 202: no file, and what the orchestrator said instead.
    Told(serde_json::Value),
}

/// What the pool answered about a corpus this machine wants.
pub enum Shared {
    /// It was there, and is now on disk: this many bytes.
    Got(u64),
    /// Nobody has it and this machine is the one to build it.
    Build,
    /// Another machine is building it. Ask again.
    Wait,
}

#[derive(Serialize)]
struct RegisterBody<'a> {
    node_id: &'a str,
    /// This binary's release. A pool runs one version (the frame header has
    /// none to compare), and the coordinator refuses another here, with the
    /// command, rather than letting it fail mid-job as `FrameTooLarge`.
    version: &'static str,
    tier: u8,
    vram_free_gb: f64,
    vram_total_gb: f64,
    tflops: f64,
    gpu_name: String,
    runtime: String,
    host: String,
    port: u16,
    compute_capability: String,
    /// D24. Which enrolled device this worker is. Empty for a pool that has not
    /// enrolled a key, which the orchestrator treats exactly as it always did -
    /// that is what makes turning identity on unable to break a running
    /// deployment.
    device_id: String,
    /// Every interface that could carry the data plane, not only the one that
    /// routes to the orchestrator (`netif`). An orchestrator too old to read it
    /// ignores it and plans on `host` exactly as before.
    endpoints: Vec<netif::Endpoint>,
}

/// D24. A public key and what this machine says about itself.
///
/// The **fingerprint is hashed here rather than sent as its parts**. It is a
/// stable cross-context identifier for somebody's personal machine, and the
/// orchestrator has no use for the raw `machine_id` and chassis UUID that go
/// into it - only for whether two records are probably one laptop.
#[derive(Serialize)]
struct EnrolBody<'a> {
    public_key: &'a str,
    fingerprint: &'a str,
    node_id: &'a str,
    tier: u8,
    gpu_name: String,
    vram_total_mb: u64,
}

#[derive(Deserialize)]
pub struct Enrolled {
    pub device_id: String,
    #[serde(default)]
    pub new: bool,
}

/// A batch of the trainer's own JSON lines, passed straight through.
///
/// `node_id` is what identifies the reporter. The stage index inside an event
/// cannot: a job with several data-parallel groups has several stages numbered
/// zero, on different machines, doing different work.
#[derive(Serialize)]
struct ProgressBody<'a> {
    node_id: &'a str,
    events: &'a [serde_json::Value],
}

#[derive(Serialize)]
struct HeartbeatBody<'a> {
    node_id: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    vram_free_gb: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    yielded: Option<bool>,
    /// Which of D18's guards fired (#35). Omitted when nothing did.
    ///
    /// The bool alone makes a yielded machine look like a shrug on the
    /// dashboard. An operator looking at a lab that has gone quiet needs to
    /// know whether it is a room of unplugged laptops or a rack that is
    /// overheating, and those are the same `yielded: true`.
    #[serde(skip_serializing_if = "Option::is_none")]
    yield_reason: Option<&'a str>,
    /// Folder sizes and free space (`dscp storage`), so the page shows what the
    /// command does. Omitted until measured.
    #[serde(skip_serializing_if = "Option::is_none")]
    storage: Option<serde_json::Value>,
    /// What is wrong here now, from the catalogue. Always sent, because an
    /// empty list is how the pool learns that something was fixed.
    problems: Vec<problems::Problem>,
    /// What ranks this machine as a coordinator, should the pool need one (D37).
    standby: Standby,
}

/// The two facts about a machine that only it knows and that decide how it
/// ranks as a coordinator. The rest the pool already has.
#[derive(Serialize, Clone, Copy)]
struct Standby {
    /// Whether it has a battery at all: a lid that closes, plugged in or not.
    battery: bool,
    /// When it booted, in seconds since the epoch. 0 where that cannot be read.
    boot_at: u64,
}

/// Read once: the boot time does not change, and reading the clock twice
/// gives two answers a second apart that would reorder two machines.
fn standby() -> Standby {
    static SAID: std::sync::OnceLock<Standby> = std::sync::OnceLock::new();
    *SAID.get_or_init(|| {
        let up =
            std::fs::read_to_string("/proc/uptime").ok().and_then(|s| s.split_whitespace().next()?.parse::<f64>().ok());
        Standby {
            battery: guard::on_battery().is_some(),
            boot_at: up.map(|u| crate::status::now().saturating_sub(u as u64)).unwrap_or(0),
        }
    })
}

/// Resolve a host to one address, in Rust, never through glibc.
///
/// `std`'s resolver calls `getaddrinfo`, which loads its NSS modules with
/// `dlopen` at runtime. The release binary is statically linked so it runs on
/// whatever glibc a student's laptop has, and those modules are not inside it:
/// a static build **segfaults** on the first hostname lookup and works
/// perfectly against a bare IP, which is the worst possible way to find out.
/// Verified by doing exactly that.
fn resolve(host: &str) -> Option<IpAddr> {
    resolve_all(host).into_iter().next()
}

/// Every address `host` names, through the same resolver: the only way any
/// code here may turn a name into addresses (see `resolve`).
pub fn resolve_all(host: &str) -> Vec<IpAddr> {
    if let Ok(ip) = host.parse::<IpAddr>() {
        return vec![ip];
    }
    if let Some(at) = crate::discovery::scoped(host, 0) {
        return vec![at.ip()];
    }
    crate::dns::lookup(host)
}

/// The address a peer on the same network would have to dial to reach us.
///
/// A UDP connect sends nothing; it only makes the kernel pick a route, which is
/// the point. Asking the hostname resolver instead returns whatever /etc/hosts
/// says, which on a laptop is usually 127.0.0.1.
pub fn local_address_towards(orchestrator: &str) -> String {
    // A link-local pool needs its zone to route to, which only its scoped
    // address keeps (S3).
    let to = match crate::discovery::scoped(pool_host(orchestrator), 9) {
        Some(at) => at,
        None => {
            let Some(ip) = pool_ip(orchestrator) else { return String::new() };
            SocketAddr::new(ip, 9)
        }
    };
    let any = if to.is_ipv4() { "0.0.0.0:0" } else { "[::]:0" };
    if let Ok(sock) = UdpSocket::bind(any) {
        if sock.connect(to).is_ok() {
            if let Ok(addr) = sock.local_addr() {
                return addr.ip().to_string();
            }
        }
    }
    String::new()
}

/// The host the orchestrator's URL names, unbracketed.
fn pool_host(orchestrator: &str) -> &str {
    let authority =
        orchestrator.trim_start_matches("http://").trim_start_matches("https://").split('/').next().unwrap_or("");
    // An IPv6 host is bracketed, and holds the colons a port is split at (S24).
    match authority.strip_prefix('[') {
        Some(v6) => v6.split(']').next().unwrap_or(""),
        None => authority.split(':').next().unwrap_or(""),
    }
}

/// The address the orchestrator's URL names.
pub fn pool_ip(orchestrator: &str) -> Option<IpAddr> {
    resolve(pool_host(orchestrator))
}

/// One spot-check the orchestrator wants run (#33).
///
/// It carries the claim's **indices and not its values**. A verifier handed the
/// committed values could echo them back and pass everything without computing
/// anything, which is the cheapest possible way to be a useless verifier.
#[derive(Debug, Clone, Deserialize)]
pub struct Challenge {
    pub job_id: String,
    /// Whose claim is being checked - not this machine.
    pub node_id: String,
    pub step: u32,
    pub microbatch: u32,
    pub layers: (u32, u32),
    #[serde(default)]
    pub indices: Vec<u64>,
    /// The step whose adapter reproduces the weights that made the claim.
    /// "The current adapter" is a different model.
    pub weights_at: i64,
    #[serde(default)]
    pub group_id: u32,
    #[serde(default = "one_group")]
    pub groups: u32,
    #[serde(default)]
    pub model_name: String,
    #[serde(default)]
    pub dataset: Option<serde_json::Value>,
    #[serde(default = "one_group")]
    pub microbatches: u32,
    #[serde(default = "one_group")]
    pub batch: u32,
    #[serde(default)]
    pub seq_len: u32,
    #[serde(default)]
    pub lora_rank: u32,
    #[serde(default)]
    pub lora_alpha: u32,
    /// The windows the claim says its micro-batch was made of, by id in
    /// `corpus`, cut `width` wide (D20). Empty from a claim that names none.
    #[serde(default)]
    pub windows: Vec<u64>,
    #[serde(default)]
    pub corpus: String,
    #[serde(default)]
    pub width: u32,
}

impl Challenge {
    /// What to ask the pool for the claim's windows, when it names them.
    pub fn windows_query(&self) -> Option<Vec<(&'static str, String)>> {
        if self.windows.is_empty() || self.corpus.is_empty() || self.width < 2 {
            return None;
        }
        let ids = self.windows.iter().map(u64::to_string).collect::<Vec<_>>().join(",");
        Some(vec![("width", self.width.to_string()), ("windows", ids)])
    }
}

/// The token this worker was given at registration, for the life of the process.
///
/// Process-global rather than a field, because `Client` is built fresh at half a
/// dozen call sites - the poller, the heartbeat thread, each upload - and a
/// credential held per instance would be minted once and then unavailable to
/// every other one.
static TOKEN: RwLock<String> = RwLock::new(String::new());

/// A request answered 401 "register again" wakes the heartbeat thread, which
/// registers (W33). While a trainer runs that thread is the only one that
/// does, and asleep for its 30 s it left every progress report and sync of
/// that time refused after the coordinator changed. Not within `IN_FLIGHT` of
/// a registration or of the last beat: a 401 then is a request sent with the
/// old token, a beat just after a registration reads to the detector as an
/// interval of a fraction of a second, and a pool that keeps refusing the
/// registration would be asked every second, as often as progress is sent.
pub(crate) struct Wake {
    state: Mutex<(bool, Option<Instant>)>,
    rung: Condvar,
}

const IN_FLIGHT: Duration = Duration::from_secs(5);

impl Wake {
    pub(crate) const fn new() -> Self {
        Wake { state: Mutex::new((false, None)), rung: Condvar::new() }
    }

    /// The coordinator does not know this machine's token. Not once the pool
    /// refused the device: the heartbeat would only be refused again.
    pub(crate) fn forgotten(&self) {
        if device_refused() {
            return;
        }
        if let Ok(mut s) = self.state.lock() {
            if s.1.is_some_and(|at| at.elapsed() < IN_FLIGHT) {
                return;
            }
            s.0 = true;
            self.rung.notify_all();
        }
    }

    /// A registration went through.
    pub(crate) fn registered(&self) {
        if let Ok(mut s) = self.state.lock() {
            *s = (false, Some(Instant::now()));
        }
    }

    /// Quiet for `IN_FLIGHT` from a beat, as from a registration.
    fn beaten(s: &mut (bool, Option<Instant>)) {
        *s = (false, Some(Instant::now()));
    }

    /// Sleep `interval`, or until `forgotten`. True when woken early.
    pub(crate) fn until_next_beat(&self, interval: Duration) -> bool {
        let Ok(s) = self.state.lock() else {
            thread::sleep(interval);
            return false;
        };
        match self.rung.wait_timeout_while(s, interval, |s| !s.0) {
            Ok((mut s, waited)) => {
                Self::beaten(&mut s);
                !waited.timed_out()
            }
            Err(_) => false,
        }
    }
}

pub(crate) static WAKE: Wake = Wake::new();

/// This machine's storage, as last measured, for the next heartbeat to carry.
/// Process-wide for the reason the token is: several `Client`s heartbeat.
static STORAGE: RwLock<Option<serde_json::Value>> = RwLock::new(None);

/// Set what the heartbeats tell the coordinator about this machine's disk.
pub fn set_storage(report: serde_json::Value) {
    if let Ok(mut slot) = STORAGE.write() {
        *slot = Some(report);
    }
}

/// What the last registration advertised. The heartbeat compares the machine's
/// interfaces against it and registers again when they differ, so a cable
/// plugged in mid-afternoon reaches the planner within one beat rather than at
/// the end of the next job.
static ADVERTISED: RwLock<Vec<netif::Endpoint>> = RwLock::new(Vec::new());

/// Where the heavy transfers go when a cable joins this machine to the
/// orchestrator's: outer-sync shards and checkpoints, a whole model per group
/// per outer step. `None` sends them the way everything else goes. Found by
/// `refresh_bulk_route` at registration, and forgotten on the first transfer
/// that fails over it, so an unplugged cable costs one retry and no more.
static BULK: RwLock<Option<(SocketAddr, reqwest::blocking::Client)>> = RwLock::new(None);

/// The name the bulk client resolves to the cable's address. A zone cannot go
/// in a URL, so the address is pinned by `ClientBuilder::resolve` instead, and
/// `.invalid` makes sure nothing ever resolves this name any other way.
const BULK_HOST: &str = "dscp-orchestrator.invalid";

#[derive(Deserialize)]
struct OrchestratorAddrs {
    instance: String,
    #[serde(default)]
    addrs: Vec<String>,
}

/// The pool whose key every request's TLS is checked against, once this
/// machine has found its pool answering that way (`pool::reachable`). Empty
/// on a machine that was pointed at an address by hand.
static PINNED: RwLock<String> = RwLock::new(String::new());

/// The version the pool said it runs when it turned this machine away for
/// running another (`register`, 409), for the agent to align to.
static POOL_RUNS: RwLock<Option<String>> = RwLock::new(None);

pub fn pool_runs() -> Option<String> {
    POOL_RUNS.read().ok().and_then(|v| v.clone())
}

/// A release's version as the pool states it (`0.12.10`, `1.0.0-rc.1`):
/// it is shown as the command to run and is the version the agent aligns
/// to, so anything else the header says is not taken.
fn a_version(v: &str) -> bool {
    let core = v.split(['-', '+']).next().unwrap_or("");
    v.len() <= 32
        && v.chars().all(|c| c.is_ascii_alphanumeric() || ".-+".contains(c))
        && core.split('.').count() == 3
        && core.split('.').all(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
}

/// The id `pin_to` was last told, or empty.
pub fn pinned() -> String {
    PINNED.read().map(|p| p.clone()).unwrap_or_default()
}

pub fn pin_to(pool_id: &str) {
    if let Ok(mut slot) = PINNED.write() {
        *slot = pool_id.to_string();
    }
    crate::status::update(|s| s.pin = pool_id.to_string());
}

/// Where the pool is now, when that is not where this agent first found it,
/// and how many times it has moved (D37). A machine of the pool that takes
/// it over answers at another address and on another key, and every client
/// in this process, whichever thread built it and with whatever address,
/// goes there from its next request.
static FOLLOWED: RwLock<(u64, String, String)> = RwLock::new((0, String::new(), String::new()));

fn followed() -> (u64, String) {
    FOLLOWED.read().map(|f| (f.0, f.1.clone())).unwrap_or_default()
}

/// How many times this process has followed its pool somewhere else. A
/// coordinator that took the pool over started from a copy, which may not
/// hold what was sent to the last one.
pub fn moves() -> u64 {
    followed().0
}

/// Go to `base` from now on. The pin is whatever `pin_to` was last told,
/// which whoever found `base` set first. False when that is where this
/// process already goes.
pub fn follow(base: &str) -> bool {
    let base = base.trim_end_matches('/');
    let pin = pinned();
    let Ok(mut now) = FOLLOWED.write() else { return false };
    if now.1 == base && now.2 == pin {
        return false;
    }
    *now = (now.0 + 1, base.to_string(), pin);
    // The cable led to the coordinator that is gone.
    if let Ok(mut bulk) = BULK.write() {
        *bulk = None;
    }
    crate::status::update(|s| s.orchestrator = base.to_string());
    true
}

/// Where a model fetch reaches the pool's mirror, and the pool it must be (D106).
///
/// The fetcher is a Python process, so it is told: the address, over the cable
/// when one joins this machine to the coordinator, as `heavy` sends a
/// checkpoint, and the pool's id, which it checks the certificate against as
/// `pin.rs` does. A joined machine knows its pool from its join file, never
/// from `DSCP_ORCHESTRATOR`, and fetched every model from the Hub until this.
pub fn mirror_root(base: &str) -> (String, String) {
    let (moved, now) = followed();
    let base = if moved > 0 && !now.is_empty() { now } else { base.to_string() };
    let cable = BULK.read().ok().and_then(|b| b.as_ref().map(|(sa, _)| *sa));
    (mirror_url(&base, cable), pinned())
}

/// The cable's address in place of the pool's when it is IPv4: a link-local
/// IPv6 address needs a zone, which a URL cannot carry.
fn mirror_url(base: &str, cable: Option<SocketAddr>) -> String {
    let base = base.trim_end_matches('/');
    match cable {
        Some(SocketAddr::V4(v4)) => format!("{}://{v4}", base.split("://").next().unwrap_or("http")),
        _ => base.to_string(),
    }
}

/// A client builder for talking to the pool: pinned to it when there is a pin.
pub(crate) fn to_pool() -> Result<reqwest::blocking::ClientBuilder, String> {
    let pool_id = PINNED.read().map(|p| p.clone()).unwrap_or_default();
    // A pool reached over a bare cable is known by a name only this resolves (S3).
    let b = crate::discovery::resolving(crate::dns::http());
    if pool_id.is_empty() {
        return Ok(b);
    }
    Ok(b.use_preconfigured_tls(crate::pin::config(&pool_id)?))
}

fn bulk_client(sa: SocketAddr, timeout: Duration) -> Option<reqwest::blocking::Client> {
    to_pool().ok()?.timeout(timeout).pool_idle_timeout(POOL_IDLE_TIMEOUT).resolve(BULK_HOST, sa).build().ok()
}

/// The addresses of the orchestrator this machine would reach through a cable:
/// link-local ones through each local wired zone, routed ones only when the
/// kernel's route to them leaves through a wired interface. Pure apart from the
/// routing lookup, which is a UDP connect and sends nothing.
fn wired_routes(addrs: &[String], port: u16, locals: &[netif::Local]) -> Vec<SocketAddr> {
    let own: Vec<IpAddr> = locals.iter().flat_map(|l| l.addrs.clone()).collect();
    let zones = netif::zones_from(locals);
    let mut out = Vec::new();
    for a in addrs {
        let Ok(ip) = a.parse::<IpAddr>() else { continue };
        if own.contains(&ip) {
            continue; // our own address: the orchestrator is on this machine
        }
        match ip {
            IpAddr::V6(v6) if (v6.segments()[0] & 0xffc0) == 0xfe80 => {
                for (idx, _) in &zones {
                    out.push(SocketAddr::V6(SocketAddrV6::new(v6, port, 0, *idx)));
                }
            }
            _ => {
                if netif::egress_kind(ip, locals) == Some(netif::Kind::Wired) {
                    out.push(SocketAddr::new(ip, port));
                }
            }
        }
    }
    out
}

/// This worker's token, for handing to the Python fetcher (#34).
///
/// The model mirror lives on the orchestrator and requires an enrolled worker,
/// but the fetcher is a separate process talking to it with `urllib` - so the
/// credential has to cross as an environment variable. Empty on an open pool,
/// where the mirror does not ask for one.
pub fn token() -> String {
    TOKEN.read().map(|t| t.clone()).unwrap_or_default()
}

/// The one thing a person types when installing a worker. Empty means the pool
/// is open, which is a legitimate way to run this and is the orchestrator's
/// decision to make, not ours: we send what we have and let it refuse.
fn enrolment_secret() -> String {
    std::env::var("DSCP_ENROLMENT_SECRET").unwrap_or_default()
}

/// Where a client goes and what it goes with, as of one move of the pool.
struct Conn {
    moved: u64,
    base: String,
    http: reqwest::blocking::Client,
}

fn pool_http() -> Result<reqwest::blocking::Client, String> {
    to_pool()?
        .timeout(HTTP_TIMEOUT)
        // Below the orchestrator's keep-alive, or every slow request fails.
        .pool_idle_timeout(POOL_IDLE_TIMEOUT)
        .build()
        .map_err(|e| format!("cannot build an HTTP client: {e}"))
}

/// What a dial-back answered: each port and whether it opened, and the
/// address the pool dialled, which an older pool does not say.
pub type DialedBack = (Vec<(u16, bool)>, Option<String>);

pub struct Client {
    conn: std::sync::Mutex<Conn>,
    node_id: String,
    tier: u8,
    data_port: u16,
    /// D24. Set once the key has been enrolled, and sent with every
    /// registration so a session belongs to this laptop rather than to a label.
    device_id: String,
    /// A dataset this fetches is one the job in hand waits on, and its
    /// progress goes in the status file for the app (F22).
    shows: bool,
}

/// How often a download the app shows writes its progress.
const PROGRESS_EVERY: Duration = Duration::from_secs(1);

/// What a fetch is, as the app shows it: the data a run trains on, whether a
/// dataset as uploaded, a corpus built from one or the windows leased of it.
fn shown_as(what: &str) -> Option<&'static str> {
    matches!(what, "dataset" | "corpus" | "span").then_some("dataset")
}

/// How long to wait for the orchestrator to acknowledge a goodbye.
///
/// Short, because this runs while the machine is on its way down and the whole
/// point is to be quick. A goodbye nobody hears costs the pool a couple of
/// minutes of detector patience; a shutdown that hangs waiting to say it costs
/// a student their laptop closing.
pub const DETACH_TIMEOUT: Duration = Duration::from_secs(3);

/// How long a pooled connection may sit idle before this client drops it.
///
/// **Must stay below the orchestrator's keep-alive.** uvicorn closes an idle
/// keep-alive connection after `timeout_keep_alive` seconds; reqwest's default
/// is to keep one for **90**. So every request made more than that many seconds
/// after the last one was handed a socket the server had already closed, and
/// reqwest reported it as `error sending request for url` - a message that reads
/// like the network is down when the network is idle and fine.
///
/// Measured against the live orchestrator from node-a, one connection, varying
/// the idle gap: 0 s -> 200, 3 s -> 200, **8 s -> RemoteDisconnected**, and the
/// next request on a fresh connection -> 200. The assignment poll interval is
/// longer than the keep-alive, so it failed essentially every time.
///
/// It only became fatal with more than one group: a missed poll is a missed
/// heartbeat, phi-accrual calls the machine dead, recovery re-plans, and
/// `recovery found nothing left that can hold the job` rejects a job whose
/// stages are all healthy and training. Four multi-group runs died this way,
/// each with the surviving group holding at the barrier.
const POOL_IDLE_TIMEOUT: Duration = Duration::from_secs(2);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SyncStatus {
    Done(u64),
    Pending,
    NeedUpload,
}

impl Client {
    pub fn new(base: &str, node_id: &str, tier: u8, data_port: u16) -> Result<Self, String> {
        // Where the pool has moved to, over the address this was called
        // with: a thread started before the move still names the old one.
        let (moved, now) = followed();
        let base = if now.is_empty() { base.trim_end_matches('/').to_string() } else { now };
        Ok(Self {
            conn: std::sync::Mutex::new(Conn { moved, base, http: pool_http()? }),
            node_id: node_id.to_string(),
            tier,
            data_port,
            device_id: String::new(),
            shows: false,
        })
    }

    /// Show the progress of the datasets this fetches in the status file.
    pub fn showing_progress(mut self) -> Self {
        self.shows = true;
        self
    }

    /// Where this client goes, and with what, after any move of the pool
    /// since it was built.
    fn conn(&self) -> (String, reqwest::blocking::Client) {
        let (moved, now) = followed();
        let mut conn = self.conn.lock().unwrap_or_else(|p| p.into_inner());
        if conn.moved != moved {
            if let Ok(http) = pool_http() {
                *conn = Conn { moved, base: now, http };
            }
        }
        (conn.base.clone(), conn.http.clone())
    }

    pub(crate) fn base(&self) -> String {
        self.conn().0
    }

    fn http(&self) -> reqwest::blocking::Client {
        self.conn().1
    }

    /// The same device as the client that enrolled or resumed it. Every client
    /// that registers needs it: the poll loop re-registers after every job, and
    /// one built without it opened each later session bound to no device, so a
    /// laptop's credit stopped reaching it from its second job on.
    pub fn with_device(mut self, device_id: &str) -> Self {
        self.device_id = device_id.to_string();
        self
    }

    /// D24. Present this machine's public key and take the name it hashes to.
    ///
    /// Called once, before the first registration. Best effort on purpose: an
    /// orchestrator too old to have the route, or a pool that has not turned
    /// identity on, leaves `device_id` empty and everything downstream behaves
    /// exactly as it did - which is what makes this safe to ship to a fleet
    /// that is already running.
    ///
    /// The enrolment secret, like registration, because it buys the same thing:
    /// the right to be known.
    pub fn enrol_device(
        &mut self,
        public_key: &str,
        fingerprint: &str,
        gpu_name: String,
        vram_total_mb: u64,
    ) -> Result<Enrolled, String> {
        let body =
            EnrolBody { public_key, fingerprint, node_id: &self.node_id, tier: self.tier, gpu_name, vram_total_mb };
        let mut rb = self.http().post(self.url("/devices/enrol")).json(&body);
        let secret = enrolment_secret();
        if !secret.is_empty() {
            rb = rb.bearer_auth(secret);
        }
        let resp = rb.send().map_err(|e| format!("enrol failed: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("enrol refused with {}", resp.status()));
        }
        let got: Enrolled = resp.capped_json().map_err(|e| format!("enrol reply is not JSON: {e}"))?;
        self.device_id = got.device_id.clone();
        Ok(got)
    }

    /// D24. Prove the key this machine already holds, and take a token for it.
    ///
    /// **This is what makes a laptop that wakes on a different subnet still
    /// itself.** Registration mints a token from the enrolment secret, so a
    /// worker that restarted was a machine nobody had seen before; a signature
    /// over a nonce says which machine, and says it without the shared secret
    /// having to be on the laptop at all.
    ///
    /// Returns the `node_id` the orchestrator has on file, which may not be the
    /// one this process was started with - the device is what is durable and
    /// the label is not.
    pub fn resume_device(&mut self, device_id: &str, sign: impl FnOnce(&[u8]) -> String) -> Result<String, String> {
        let node_id = self.prove_device(device_id, sign)?;
        self.device_id = device_id.to_string();
        Ok(node_id)
    }

    /// The challenge and the signature, and the token they buy.
    fn prove_device(&self, device_id: &str, sign: impl FnOnce(&[u8]) -> String) -> Result<String, String> {
        #[derive(Serialize)]
        struct ChallengeBody<'a> {
            device_id: &'a str,
        }
        #[derive(Deserialize)]
        struct ChallengeReply {
            nonce: String,
        }
        #[derive(Serialize)]
        struct ResumeBody<'a> {
            device_id: &'a str,
            nonce: &'a str,
            signature: &'a str,
        }
        #[derive(Deserialize)]
        struct ResumeReply {
            #[serde(default)]
            node_id: String,
            #[serde(default)]
            token: String,
        }

        let ch: ChallengeReply = self
            .http()
            .post(self.url("/devices/challenge"))
            .json(&ChallengeBody { device_id })
            .send()
            .map_err(|e| format!("challenge failed: {e}"))?
            .capped_json()
            .map_err(|e| format!("challenge reply is not JSON: {e}"))?;

        let signature = sign(&crate::identity::resume_message(&ch.nonce, device_id));
        let resp = self
            .http()
            .post(self.url("/devices/resume"))
            .json(&ResumeBody { device_id, nonce: &ch.nonce, signature: &signature })
            .send()
            .map_err(|e| format!("resume failed: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("resume refused with {}", resp.status()));
        }
        let got: ResumeReply = resp.capped_json().map_err(|e| format!("resume reply is not JSON: {e}"))?;
        if !got.token.is_empty() {
            if let Ok(mut slot) = TOKEN.write() {
                *slot = got.token.clone();
            }
        }
        Ok(got.node_id)
    }

    /// A fresh token for this machine's own key, when the one it holds has
    /// stopped working and there is no shared secret to fall back on (D36).
    fn renew_token(&self) -> Result<(), String> {
        let me = crate::identity::Identity::load_or_create(&crate::home())?;
        self.prove_device(&me.device_id, |msg| me.sign_hex(msg)).map(|_| ())
    }

    /// Attach whatever credential this request should carry.
    ///
    /// The worker token once we have one, the enrolment secret before that -
    /// and nothing at all on an open pool, which is why every route still works
    /// against an orchestrator that was never given a secret.
    fn authed(&self, rb: reqwest::blocking::RequestBuilder) -> reqwest::blocking::RequestBuilder {
        let token = TOKEN.read().map(|t| t.clone()).unwrap_or_default();
        let bearer = if token.is_empty() { enrolment_secret() } else { token };
        if bearer.is_empty() {
            rb
        } else {
            rb.bearer_auth(bearer)
        }
    }

    fn url(&self, path: &str) -> String {
        format!("{}/api/v1{}", self.base(), path)
    }

    /// Look for the orchestrator on the far end of a cable, and remember it.
    ///
    /// Only for `http://`: over TLS the certificate names the ordinary host,
    /// and a second name for the same server would fail it. A match must be
    /// *this* orchestrator - the instance id is compared - so a second one on
    /// the same wire is never mistaken for it.
    pub fn refresh_bulk_route(&self) {
        let found = self.find_bulk_route();
        if let Ok(mut slot) = BULK.write() {
            match (&found, slot.as_ref()) {
                (Some((sa, _)), prev) if prev.map(|p| p.0) != Some(*sa) => {
                    println!("  heavy transfers  : over the cable to {sa}");
                }
                (None, Some(_)) => println!("  heavy transfers  : back to {}", self.base()),
                _ => {}
            }
            *slot = found;
        }
    }

    fn find_bulk_route(&self) -> Option<(SocketAddr, reqwest::blocking::Client)> {
        // The cable carries what the base does, sealed or not: the same
        // scheme and the same port, at another of the pool's addresses.
        let base = self.base();
        let (scheme, rest) = base.split_once("://")?;
        let authority = rest.split('/').next()?;
        let port: u16 = authority.rsplit_once(':').and_then(|(_, p)| p.parse().ok()).unwrap_or(80);
        let theirs: OrchestratorAddrs = self.http().get(self.url("/endpoints")).send().ok()?.capped_json().ok()?;
        for sa in wired_routes(&theirs.addrs, port, &netif::locals()) {
            let Some(http) = bulk_client(sa, Duration::from_secs(3)) else { continue };
            let same = http
                .get(format!("{scheme}://{BULK_HOST}:{port}/api/v1/endpoints"))
                .send()
                .ok()
                .and_then(|r| r.capped_json::<OrchestratorAddrs>().ok())
                .is_some_and(|o| o.instance == theirs.instance);
            if same {
                // The real client: long enough for a shard, not three seconds.
                return bulk_client(sa, HTTP_TIMEOUT).map(|c| (sa, c));
            }
        }
        None
    }

    /// Send one heavy request over the cable if there is one, else the usual
    /// way. `build` is called once per path tried, so it re-reads whatever file
    /// it sends rather than holding a second copy of a gigabyte in memory.
    ///
    /// Only a transport failure falls back: an HTTP error status is the
    /// orchestrator's answer, and it would give the same one over Wi-Fi.
    fn heavy(
        &self,
        build: impl Fn(&reqwest::blocking::Client, &str) -> Result<reqwest::blocking::RequestBuilder, String>,
    ) -> Result<reqwest::blocking::Response, String> {
        let bulk = BULK.read().ok().and_then(|b| b.clone());
        if let Some((sa, http)) = bulk {
            let base = self.base();
            let scheme = base.split("://").next().unwrap_or("http");
            let api = format!("{scheme}://{BULK_HOST}:{}/api/v1", sa.port());
            match self.authed(build(&http, &api)?).send() {
                Ok(resp) => return Ok(resp),
                Err(e) => {
                    warn!("  cable to the orchestrator failed ({e}); using {}", self.base());
                    if let Ok(mut slot) = BULK.write() {
                        *slot = None;
                    }
                }
            }
        }
        let api = format!("{}/api/v1", self.base());
        self.authed(build(&self.http(), &api)?).send().map_err(|e| e.to_string())
    }

    pub fn register(&self) -> Result<(), String> {
        let facts = crate::host::probe_host();
        let endpoints = netif::endpoints();
        let body = RegisterBody {
            node_id: &self.node_id,
            version: env!("CARGO_PKG_VERSION"),
            tier: self.tier,
            vram_free_gb: facts.vram_free_gb,
            vram_total_gb: facts.vram_total_gb,
            // Left at zero rather than guessed. The solver weights by measured
            // capability, and inventing a number here would corrupt a plan more
            // quietly than reporting nothing.
            tflops: 0.0,
            gpu_name: facts.gpu_name,
            runtime: facts.runtime,
            host: local_address_towards(&self.base()),
            port: self.data_port,
            compute_capability: facts.compute_capability,
            device_id: self.device_id.clone(),
            endpoints: endpoints.clone(),
        };
        // Deliberately not `authed`: where there is an enrolment secret it is
        // what registration presents, and a stale token from a previous
        // orchestrator must not be sent in its place. A machine that joined
        // with an invitation has no secret: it presents the token its key
        // bought, and buys another when that one has been rotated away.
        let secret = enrolment_secret();
        let send = || {
            let rb = self.http().post(self.url("/workers/register")).json(&body);
            let bearer = if secret.is_empty() { token() } else { secret.clone() };
            let rb = if bearer.is_empty() { rb } else { rb.bearer_auth(bearer) };
            rb.send().map_err(|e| {
                status::raise(problems::say("pool-unreachable", &[]));
                format!("register failed: {e}")
            })
        };
        let mut resp = send()?;
        if resp.status().as_u16() == 401 && secret.is_empty() && !self.device_id.is_empty() {
            self.renew_token()?;
            resp = send()?;
        }
        if resp.status().as_u16() == 409 {
            // Another version than the pool's. The coordinator's sentence
            // names both and the command, so it is passed on as it is.
            let named =
                resp.headers().get("x-dscp-pool-version").and_then(|v| v.to_str().ok()).filter(|v| a_version(v));
            if let (Some(v), Ok(mut slot)) = (named, POOL_RUNS.write()) {
                *slot = Some(v.to_string());
            }
            let pool = named.unwrap_or("another version").to_string();
            let p = problems::say("version-differs", &[("pool", &pool), ("mine", env!("CARGO_PKG_VERSION"))]);
            let said = p.lines();
            status::raise(p);
            return Err(said);
        }
        if resp.headers().contains_key("x-dscp-refused") {
            // The pool's owner refused this machine. Nothing here mends
            // that, so it is said once and in its own words, not as a
            // registration that failed for a reason to go looking for.
            let p = problems::say("device-refused", &[("name", &self.node_id)]);
            let said = p.lines();
            for other in ["register-refused", "pool-forgot"] {
                status::clear(other);
            }
            status::raise(p);
            return Err(said);
        }
        if !resp.status().is_success() {
            let (code, text) = (resp.status(), resp.text().unwrap_or_default());
            status::raise(problems::say("register-refused", &[("why", &format!("{code} {text}"))]));
            return Err(format!("register rejected with {code}: {text}"));
        }
        if let Ok(mut slot) = POOL_RUNS.write() {
            *slot = None;
        }
        for settled in ["pool-unreachable", "version-differs", "register-refused", "pool-forgot", "device-refused"] {
            status::clear(settled);
        }
        // The credential for every other route. An open pool returns none, and
        // an empty token means `authed` sends nothing - which is correct there.
        if let Ok(v) = resp.capped_json::<serde_json::Value>() {
            if let Some(t) = v.get("token").and_then(|t| t.as_str()) {
                if let Ok(mut slot) = TOKEN.write() {
                    *slot = t.to_string();
                }
            }
            WAKE.registered();
            // The tier the pool has this machine at, which for one that joined
            // by invitation is the pool's to say. Kept for the next start.
            if let Some(t) = v.get("tier").and_then(|t| t.as_u64()) {
                if t as u8 != self.tier {
                    println!("  the pool has this machine at tier {t}");
                    crate::pool::record_tier(&crate::home(), t as u8);
                }
            }
            // What this worker's probe listener checks and its prober presents.
            if let Some(t) = v.get("probe_token").and_then(|t| t.as_str()) {
                if let Ok(mut slot) = probe::SECRET.write() {
                    *slot = t.to_string();
                }
            }
        }
        if let Ok(mut slot) = ADVERTISED.write() {
            *slot = endpoints;
        }
        // Registration is when interfaces are (re)read, so it is when a cable
        // to the orchestrator is looked for. Beside the heartbeat, not before
        // it: the search dials every wired address the orchestrator
        // advertises, three seconds each, and a machine that reaches the pool
        // only through a tunnel reaches none of them. From node-c it took
        // 174 s (G6, 2026-11-07), during which nothing printed "registered"
        // and no heartbeat thread ran, so the detector read 80 s of silence
        // as suspect and every served job planned in that window was
        // re-planned onto one machine and rejected. Until a cable is found,
        // heavy transfers take the route that registered.
        let (base, node_id, tier, port, device) =
            (self.base(), self.node_id.clone(), self.tier, self.data_port, self.device_id.clone());
        std::thread::spawn(move || {
            if let Ok(c) = Client::new(&base, &node_id, tier, port) {
                c.with_device(&device).refresh_bulk_route();
            }
        });
        Ok(())
    }

    /// Peers this worker should measure its link to now, with every address of
    /// each in the order to try them. Empty from an orchestrator too old to
    /// have the route, which is the same as having nobody to probe.
    pub fn probe_targets(&self) -> Result<Vec<probe::Target>, String> {
        let resp = self
            .authed(self.http().get(self.url(&format!("/workers/{}/probe-targets", self.node_id))))
            .send()
            .map_err(|e| format!("probe targets: {e}"))?;
        if resp.status().as_u16() == 404 {
            return Ok(Vec::new());
        }
        if !resp.status().is_success() {
            return Err(format!("probe targets rejected with {}", resp.status()));
        }
        #[derive(Deserialize)]
        struct Targets {
            #[serde(default)]
            targets: Vec<probe::Target>,
        }
        let t: Targets = resp.capped_json().map_err(|e| format!("probe targets: {e}"))?;
        Ok(t.targets)
    }

    /// Ask the orchestrator to dial this machine back on ports it is
    /// listening on, and say which answered (Sprint O). `None` from an
    /// orchestrator too old to have the route: nothing was learned.
    ///
    /// The orchestrator dials where the request came from and nowhere else,
    /// so a machine with two addresses asks once from each (`from`), and
    /// `first` marks the one that starts a round.
    pub fn reachable(&self, ports: &[u16], from: Option<IpAddr>, first: bool) -> Result<Option<DialedBack>, String> {
        let bound;
        let http = match from {
            Some(ip) => {
                bound = to_pool()?
                    .timeout(HTTP_TIMEOUT)
                    .local_address(ip)
                    .build()
                    .map_err(|e| format!("cannot build an HTTP client: {e}"))?;
                &bound
            }
            None => &self.http(),
        };
        let resp = self
            .authed(http.post(self.url(&format!("/workers/{}/reachable", self.node_id))))
            .json(&serde_json::json!({ "ports": ports, "first": first }))
            .send()
            .map_err(|e| format!("dial-back: {e}"))?;
        if matches!(resp.status().as_u16(), 404 | 405) {
            return Ok(None);
        }
        if !resp.status().is_success() {
            return Err(format!("dial-back rejected with {}", resp.status()));
        }
        let v: serde_json::Value = resp.capped_json().map_err(|e| format!("dial-back: {e}"))?;
        let ports = ports.iter().map(|p| (*p, v["ports"][p.to_string()].as_bool().unwrap_or(false))).collect();
        // Where the pool dialled: the request's source, which behind a NAT is
        // the router and not this machine (S19).
        Ok(Some((ports, v["address"].as_str().map(str::to_string))))
    }

    /// Report one measured link, and which of the peer's addresses carried it.
    pub fn record_link(&self, m: &probe::Measured) -> Result<(), String> {
        let body = serde_json::json!({
            "src": self.node_id, "dst": m.dst, "mb_s": m.mb_s,
            "via_addr": m.via_addr, "via_kind": m.via_kind,
        });
        let resp = self
            .authed(self.http().post(self.url("/workers/link")))
            .json(&body)
            .send()
            .map_err(|e| format!("link report: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("link report rejected with {}", resp.status()));
        }
        Ok(())
    }

    /// Report that no path to `dst` answered as `dst` (S11), so the pool does
    /// not plan a boundary this machine would dial and never reach.
    pub fn record_unreached(&self, dst: &str) -> Result<(), String> {
        let body = serde_json::json!({ "src": self.node_id, "dst": dst });
        let resp = self
            .authed(self.http().post(self.url("/workers/unreached")))
            .json(&body)
            .send()
            .map_err(|e| format!("unreached report: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("unreached report rejected with {}", resp.status()));
        }
        Ok(())
    }

    /// One heartbeat. Refreshes free VRAM, because it moves.
    pub fn heartbeat(&self, verdict: Option<&guard::Verdict>) -> Result<(), String> {
        let facts = crate::host::probe_host();
        let body = HeartbeatBody {
            node_id: &self.node_id,
            vram_free_gb: Some(facts.vram_free_gb),
            yielded: verdict.map(|v| v.yielded),
            // Sent only with a yield. A reason attached to `yielded: false`
            // would be a stale one the orchestrator then has to know to ignore.
            yield_reason: verdict.filter(|v| v.yielded && !v.reason.is_empty()).map(|v| v.reason.as_str()),
            storage: STORAGE.read().ok().and_then(|s| s.clone()),
            problems: status::problems(),
            standby: standby(),
        };
        let resp = self
            .authed(self.http().post(self.url("/workers/heartbeat")))
            .json(&body)
            .send()
            .map_err(|e| format!("heartbeat failed: {e}"))?;
        // 409 means the orchestrator restarted and has forgotten us; 401 means
        // it no longer accepts our token, which a restart also causes because
        // the signing salt is per process. Both say the same thing: register
        // again rather than heartbeat into a void.
        if matches!(resp.status().as_u16(), 401 | 409) {
            return Err("unregistered".into());
        }
        if !resp.status().is_success() {
            return Err(format!("heartbeat rejected with {}", resp.status()));
        }
        Ok(())
    }

    /// A code the owner types into a browser to follow this machine on the web
    /// dashboard. Returns the code and how many seconds it lives.
    pub fn pairing_code(&self, device_id: &str) -> Result<(String, u64), String> {
        #[derive(serde::Deserialize)]
        struct Minted {
            code: String,
            expires_in: u64,
        }
        let resp = self
            .authed(self.http().post(self.url(&format!("/devices/{device_id}/pair"))))
            .send()
            .map_err(|e| format!("cannot reach the orchestrator: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("the orchestrator refused a pairing code ({})", resp.status()));
        }
        let m: Minted = resp.capped_json().map_err(|e| format!("bad pairing answer: {e}"))?;
        Ok((m.code, m.expires_in))
    }

    /// "I am going." The message that was missing (D23).
    ///
    /// Until this existed the only departure signal was D18's `yielded: true`,
    /// which means "pausing, expect me back". Closing a lid, `systemctl stop`,
    /// a power cut and a crash were one event to the orchestrator: silence,
    /// aged by the failure detector, which takes a couple of missed heartbeats
    /// and then a stall clock to act on. Saying so takes one request, and it is
    /// the difference between a job hibernating at five o'clock and hibernating
    /// at five past.
    ///
    /// A short timeout because this runs while the machine is on its way down.
    /// A goodbye nobody hears costs the pool a couple of minutes of detector
    /// patience; a shutdown that hangs waiting to say it costs the student
    /// their laptop closing.
    pub fn detach(&self, reason: &str) -> Result<(), String> {
        #[derive(serde::Serialize)]
        struct Body<'a> {
            node_id: &'a str,
            reason: &'a str,
        }
        let resp = self
            .authed(self.http().post(self.url(&format!("/workers/{}/detach", self.node_id))))
            .timeout(DETACH_TIMEOUT)
            .json(&Body { node_id: &self.node_id, reason })
            .send()
            .map_err(|e| format!("detach failed: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("detach rejected with {}", resp.status()));
        }
        Ok(())
    }

    pub fn assignment(&self) -> Result<Option<WorkAssignment>, String> {
        let resp = self
            .authed(self.http().get(self.url(&format!("/workers/{}/assignment", self.node_id))))
            .send()
            .map_err(|e| format!("assignment poll failed: {e}"))?;
        if matches!(resp.status().as_u16(), 401 | 409) {
            return Err("unregistered".into());
        }
        if !resp.status().is_success() {
            return Err(format!("assignment poll rejected with {}", resp.status()));
        }
        let val: serde_json::Value =
            resp.capped_json().map_err(|e| format!("assignment was not what we expected: {e}"))?;
        let assigned = val.get("assigned").and_then(|v| v.as_bool()).unwrap_or(false);
        if !assigned {
            return Ok(None);
        }
        let kind = val.get("kind").and_then(|v| v.as_str()).unwrap_or("stage");
        match kind {
            "stage" => {
                let a: Assignment = serde_json::from_value(val)
                    .map_err(|e| format!("stage assignment was not what we expected: {e}"))?;
                local_names(&a.job_id, &a.model_name)?;
                Ok(Some(WorkAssignment::Stage(Box::new(a))))
            }
            "eval" => {
                let e: EvalAssignment = serde_json::from_value(val)
                    .map_err(|e| format!("eval assignment was not what we expected: {e}"))?;
                local_names(&e.job_id, &e.model_name)?;
                Ok(Some(WorkAssignment::Eval(e)))
            }
            unknown => {
                warn!("ignoring unknown assignment kind: {unknown}");
                Ok(None)
            }
        }
    }

    /// Forward a batch of trainer output to the orchestrator.
    ///
    /// Losing a batch costs resolution on a chart, not correctness: the
    /// trainer's final `done` event carries the whole loss curve at full
    /// precision, so a run that dropped batches still ends with a complete one.
    /// That is why the caller logs a failure and carries on rather than
    /// stopping a training run over a reporting hop.
    /// Forward a batch and return the job state the orchestrator answered with.
    ///
    /// That state is how a cancel reaches a running stage. Its supervisor is
    /// blocked reading the trainer's stdout and is not polling for anything, so
    /// there is nowhere to push an instruction to - but it posts progress every
    /// couple of seconds, and the reply comes back down the channel the work is
    /// already reporting on. Nothing new has to be reachable, which matters on
    /// a pool where half the machines cannot be dialled at all.
    pub fn report_progress(&self, job_id: &str, events: &[serde_json::Value]) -> Result<Reply, String> {
        // An empty list is still sent: it is the supervisor's keepalive, and
        // the reply is what it is for.
        let body = ProgressBody { node_id: &self.node_id, events };
        let resp = self
            .authed(self.http().post(self.url(&format!("/jobs/{job_id}/progress"))))
            .json(&body)
            .send()
            .map_err(|e| format!("progress report failed: {e}"))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let said = resp.text().unwrap_or_default();
            // An answer, not a failure: the pool went on without this stage,
            // and nothing it computes from here counts (W27).
            if status == reqwest::StatusCode::CONFLICT && said.contains("holds no stage") {
                let state = if said.contains("placed again") { PLACED_AGAIN } else { NOT_A_STAGE };
                return Ok(Reply { state: state.into(), restart_at: NO_RESTART, dropped: Vec::new() });
            }
            if status == reqwest::StatusCode::UNAUTHORIZED {
                WAKE.forgotten();
            }
            return Err(format!("progress report rejected with {status}: {said}"));
        }
        // A reply we cannot parse is not a failed report - the events landed,
        // which is what this call is for. An unknown state just means no cancel
        // and no rollback were seen this round.
        let v = resp.capped_json::<serde_json::Value>().unwrap_or_default();
        Ok(Reply {
            state: v["state"].as_str().unwrap_or_default().to_string(),
            // -1 unless this stage's group was rewound after a loss spike. It
            // rides this response rather than the assignment because a training
            // stage polls for nothing, which is the same reason a cancel does.
            restart_at: v["restart_at"].as_i64().unwrap_or(-1),
            dropped: v["dropped"]
                .as_array()
                .map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect())
                .unwrap_or_default(),
        })
    }

    /// A job's state as the pool holds it, or None when it does not answer
    /// or does not know the job. `GET /jobs/{id}` is open and changes nothing,
    /// where an empty progress batch would read as this machine's stage alive.
    pub fn job_state(&self, job_id: &str) -> Option<String> {
        let resp = self.http().get(self.url(&format!("/jobs/{job_id}?outputs=false"))).send().ok()?;
        if !resp.status().is_success() {
            return None;
        }
        resp.capped_json::<serde_json::Value>().ok()?["state"].as_str().map(str::to_string)
    }

    /// The next request for the model this stage is serving, if one came.
    ///
    /// Held open by the coordinator until there is one or its wait runs out,
    /// so `None` is the ordinary answer of an idle model and the caller asks
    /// again. The second value is the job's state, which is how a first stage
    /// with nothing to do learns that it was cancelled.
    pub fn next_request(&self, job_id: &str) -> Result<(Option<serde_json::Value>, String), String> {
        let resp = self
            .authed(
                self.http()
                    .get(self.url(&format!("/jobs/{job_id}/requests")))
                    .query(&[("node_id", self.node_id.as_str())])
                    .timeout(REQUEST_TIMEOUT),
            )
            .send()
            .map_err(|e| format!("asking for a request failed: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("asking for a request was refused with {}", resp.status()));
        }
        let v = resp.capped_json::<serde_json::Value>().map_err(|e| format!("bad reply: {e}"))?;
        let state = v["state"].as_str().unwrap_or_default().to_string();
        Ok((v.get("request").filter(|r| r.is_object()).cloned(), state))
    }

    /// Heartbeat forever on a background thread.
    ///
    /// A failed beat is logged and retried rather than fatal: D13 treats a gap
    /// as rising suspicion, not death, and a worker that exits on one missed
    /// request would turn a two-second Wi-Fi spike into a group drain.
    pub fn spawn_heartbeat(
        self,
        guard: Arc<guard::Guard>,
        replica: std::path::PathBuf,
        mut watch: Option<crate::vote::Watch>,
    ) -> thread::JoinHandle<()> {
        let mut kept = Kept::default();
        let mut keep = move |c: &Client, beaten: bool| keep_standby(c, &replica, beaten, &mut kept);
        // On a thread of its own. Keeping the copy fetches files, and over a
        // slow tunnel one of them takes minutes; on the heartbeat's thread that
        // was minutes of silence, the machine marked draining and its group
        // dropped (2026-10-12, Tailscale). A beat that reaches the pool wakes
        // it; beats that arrive while it is still fetching are one wake, not a
        // queue of them.
        let this = Arc::new(self);
        let (wake, woken) = std::sync::mpsc::sync_channel::<()>(1);
        let keeper = Arc::clone(&this);
        thread::spawn(move || {
            // Now, and not a heartbeat from now: a machine that has just joined
            // is a standby from the moment it holds a copy.
            keep(&keeper, false);
            while woken.recv().is_ok() {
                keep(&keeper, true);
            }
        });
        thread::spawn(move || loop {
            // Sleep first. Registration already counts as a heartbeat, so
            // beating immediately after it records an interval of a fraction of
            // a second, and the detector then reads every real 30 s beat as
            // catastrophically late. It declared four healthy workers draining
            // twenty seconds after they joined. Sooner when another request
            // was told this machine is not known (W33).
            WAKE.until_next_beat(HEARTBEAT_INTERVAL);
            // The steady state. An *edge* does not wait for this: the guard
            // thread heartbeats the moment it fires, because a yield the
            // orchestrator hears about twenty-eight seconds late is a stage
            // that vanished before anybody knew why.
            // A cable plugged in or pulled out since the last registration. Told
            // now rather than after the next job: a pool that learns about a
            // cable only when it next re-plans has planned without it.
            let now = netif::endpoints();
            if ADVERTISED.read().map(|a| netif::changed(&a, &now)).unwrap_or(false) {
                println!("  interfaces changed; registering again");
                if let Err(e) = this.register() {
                    error!("  re-register failed: {e}");
                }
            }
            let result = this.heartbeat(guard.verdict().as_ref());
            // "Unregistered" is an answer: the orchestrator was reached, and
            // registering again is the next line, not an outage.
            let reached = match &result {
                Ok(()) => true,
                Err(e) => e == "unregistered",
            };
            crate::status::update(|s| {
                s.connected = reached;
                if reached {
                    s.last_contact = crate::status::now();
                }
                s.interfaces = now.clone();
            });
            if reached {
                status::clear("pool-unreachable");
                let _ = wake.try_send(());
            } else {
                status::raise(problems::say("pool-unreachable", &[]));
            }
            // After three of these unanswered the machines of the pool choose
            // one of themselves to coordinate it (`vote.rs`).
            if let Some(watch) = watch.as_mut() {
                watch.pool = this.base();
                watch.beat(reached);
            }
            match result {
                Ok(()) => {}
                Err(e) if e == "unregistered" => {
                    warn!("  orchestrator forgot us; registering again");
                    if let Err(e) = this.register() {
                        error!("  re-register failed: {e}");
                    }
                }
                Err(e) => warn!("  heartbeat: {e}"),
            }
        })
    }
}

/// What the trainer reads beside a sync's weights: which outer step they are,
/// whether they re-seed the group (D33), its rate (D35), and a renewed lease
/// (D25). Each written and renamed *before* the weights, since the trainer
/// polls for the weights and must never see them without these.
pub fn write_served(
    into: &std::path::Path,
    served: u32,
    reseed: bool,
    rate: Option<f64>,
    span: Option<(i64, i64, u64)>,
) {
    let stem = into.file_stem().and_then(|s| s.to_str()).unwrap_or("sync");
    // Which outer step these weights are, and whether they re-seed the
    // group (D33). A group that fell behind is served a later step than it
    // asked for, and has to label its next upload by what it started from.
    // Written before the weights, like the lease, so the trainer never sees
    // weights without it.
    let served_path = into.parent().unwrap_or(std::path::Path::new("")).join(format!("{stem}.served.json"));
    let staging_served = into.with_extension(format!("part-served-{}", std::process::id()));
    let mut served_json = serde_json::json!({"outer_step": served, "reseed": reseed});
    if let Some(r) = rate {
        served_json["rate"] = serde_json::json!(r);
    }
    if let Ok(()) = std::fs::write(&staging_served, served_json.to_string()) {
        let _ = std::fs::rename(&staging_served, &served_path);
    }

    // If the orchestrator carried a renewed lease (D25), write it beside
    // the weights so the trainer updates its span without restarting.
    // Written and renamed *before* the weights file so the trainer, which
    // polls for the weights, cannot read the weights before the lease exists.
    if let Some((start, end, epoch)) = span {
        if end > start && start >= 0 {
            let lease_path = into.parent().unwrap_or(std::path::Path::new("")).join(format!("{stem}.lease.json"));
            let lease_json = serde_json::json!({
                "span_start": start,
                "span_end": end,
                "span_epoch": epoch,
            });
            let staging_lease = into.with_extension(format!("part-lease-{}", std::process::id()));
            if let Ok(text) = serde_json::to_string(&lease_json) {
                if let Ok(()) = std::fs::write(&staging_lease, text) {
                    let _ = std::fs::rename(&staging_lease, &lease_path);
                }
            }
        }
    }
}

/// `uplink-slow` from a sync reply, when the coordinator judged this machine's
/// share of a pre-training sync longer than the other groups can cover by
/// training on while they wait (D35, RELAYED_MACHINE 3.2).
/// None when it judged it fast enough or did not judge it at all: a LoRA job,
/// or nothing measured yet, which the caller takes as the condition gone.
fn uplink_said(reply: &serde_json::Value) -> Option<problems::Problem> {
    let u = &reply["uplink"];
    if u["slow"].as_bool() != Some(true) {
        return None;
    }
    let span = |s: f64| if s >= 120.0 { format!("{:.0} minutes", s / 60.0) } else { format!("{s:.0} s") };
    Some(problems::say(
        "uplink-slow",
        &[
            ("rate", &format!("{:.2}", u["mb_s"].as_f64()?)),
            ("sync", &span(u["sync_s"].as_f64()?)),
            ("covered", &span(u["covered_s"].as_f64()?)),
        ],
    ))
}

#[cfg(test)]
mod uplink_tests {
    use super::uplink_said;

    #[test]
    fn a_sync_judged_slower_than_the_interval_says_so_in_the_catalogue_s_words() {
        let reply = serde_json::json!({"closed": false, "uplink": {"mb_s": 0.27, "sync_s": 1834.2, "covered_s": 61.0, "slow": true}});
        let p = uplink_said(&reply).unwrap();
        assert_eq!(p.code, "uplink-slow");
        assert!(p.sentence.contains("0.27 MB/s"), "{}", p.sentence);
        assert!(p.sentence.contains("31 minutes") && p.sentence.contains("61 s"), "{}", p.sentence);
        assert!(!p.sentence.contains('{') && !p.remedy.contains('{'));
    }

    #[test]
    fn a_sync_judged_fast_enough_or_not_judged_raises_nothing() {
        let fast = serde_json::json!({"uplink": {"mb_s": 9.0, "sync_s": 4.0, "covered_s": 61.0, "slow": false}});
        assert!(uplink_said(&fast).is_none());
        // A LoRA job's reply carries no reading, nor a coordinator older than it.
        assert!(uplink_said(&serde_json::json!({"closed": true})).is_none());
    }
}

#[cfg(test)]
mod bulk_tests {
    use super::*;

    fn local(name: &str, kind: netif::Kind, addrs: &[&str]) -> netif::Local {
        netif::Local {
            name: name.into(),
            index: 5,
            kind,
            usable: true,
            mbps: 0,
            addrs: addrs.iter().map(|a| a.parse().unwrap()).collect(),
        }
    }

    #[test]
    fn a_link_local_orchestrator_is_reached_through_every_local_cable() {
        let locals = [local("enp3s0", netif::Kind::Wired, &["fe80::1"])];
        let got = wired_routes(&["fe80::9".into(), "192.168.1.5".into()], 8000, &locals);
        assert_eq!(got, vec!["[fe80::9%5]:8000".parse::<SocketAddr>().unwrap()]);
    }

    #[test]
    fn an_orchestrator_on_this_machine_needs_no_cable() {
        let locals = [local("enp3s0", netif::Kind::Wired, &["fe80::1", "10.42.0.1"])];
        assert!(wired_routes(&["fe80::1".into(), "10.42.0.1".into()], 8000, &locals).is_empty());
    }

    #[test]
    fn without_a_cable_nothing_is_a_bulk_route() {
        let locals = [local("wlp4s0", netif::Kind::Wireless, &["192.168.1.2"])];
        assert!(wired_routes(&["fe80::9".into(), "192.168.1.5".into()], 8000, &locals).is_empty());
    }
}

#[cfg(test)]
mod pool_tests {
    use super::POOL_IDLE_TIMEOUT;

    #[test]
    fn the_connection_pool_lets_go_before_the_orchestrator_does() {
        // Read from the orchestrator rather than restated here: the whole bug
        // was that the two numbers lived in different languages and neither
        // mentioned the other, so reqwest's 90 s default sat opposite uvicorn's
        // 5 s and every request slower than five seconds - which is every
        // assignment poll - was handed an already-closed socket.
        let src =
            std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../daemon/coordinator.py"))
                .expect("daemon/coordinator.py");
        let keepalive: u64 = src
            .lines()
            .find_map(|l| l.trim().strip_prefix("KEEPALIVE_S = "))
            .and_then(|v| v.trim().parse().ok())
            .expect("daemon/coordinator.py no longer states KEEPALIVE_S");
        assert!(
            POOL_IDLE_TIMEOUT.as_secs() < keepalive,
            "a pooled connection held for {}s outlives the orchestrator's {}s \
             keep-alive; every request slower than that is handed a closed socket",
            POOL_IDLE_TIMEOUT.as_secs(),
            keepalive,
        );
    }
}

#[cfg(test)]
mod wake_tests {
    use super::*;

    #[test]
    fn a_request_the_coordinator_does_not_know_wakes_the_heartbeat() {
        let w = Arc::new(Wake::new());
        let asleep = Arc::clone(&w);
        let started = Instant::now();
        let beat = thread::spawn(move || asleep.until_next_beat(Duration::from_secs(20)));
        thread::sleep(Duration::from_millis(100));
        w.forgotten();
        assert!(beat.join().unwrap(), "woken early");
        assert!(started.elapsed() < Duration::from_secs(5));
        // Once: the next sleep is the whole interval again.
        assert!(!w.until_next_beat(Duration::from_millis(50)));
    }

    #[test]
    fn a_401_is_asked_again_until_the_pool_refuses_the_device() {
        let unknown = reqwest::StatusCode::UNAUTHORIZED;
        assert!(outage(unknown, false), "a new coordinator: register and send again");
        assert!(!outage(unknown, true), "a refused device: the answer");
        assert!(outage(reqwest::StatusCode::SERVICE_UNAVAILABLE, true));
        assert!(!outage(reqwest::StatusCode::CONFLICT, false));
    }

    #[test]
    fn a_pool_that_keeps_refusing_is_not_asked_every_second() {
        // Progress goes every second; each 401 woke the beat, and a beat that
        // could not register left the next 401 to wake it again.
        let w = Wake::new();
        w.forgotten();
        assert!(w.until_next_beat(Duration::from_secs(5)), "the first 401 wakes it");
        w.forgotten();
        assert!(!w.until_next_beat(Duration::from_millis(100)), "a 401 a moment after a beat does not");
    }

    #[test]
    fn a_401_just_after_registering_is_a_request_sent_with_the_old_token() {
        let w = Wake::new();
        w.registered();
        w.forgotten();
        assert!(!w.until_next_beat(Duration::from_millis(100)), "no beat just after a registration");
    }
}

#[cfg(test)]
mod corpus_tests;

#[cfg(test)]
mod address_tests {
    use super::{local_address_towards, pool_ip};
    use std::net::IpAddr;

    #[test]
    fn a_pool_at_an_ipv6_address_is_found_and_routed_to() {
        // An IPv6 host is bracketed in a URL, and splitting at the first colon
        // left "[", which names nothing: the reach check and the address this
        // machine advertises were both empty for such a pool (S24).
        let ip: IpAddr = "::1".parse().unwrap();
        assert_eq!(pool_ip("http://[::1]:8000"), Some(ip));
        assert_eq!(pool_ip("https://[::1]/api/v1"), Some(ip));
        assert_eq!(pool_ip("http://127.0.0.1:8000/"), Some("127.0.0.1".parse().unwrap()));
        assert_eq!(local_address_towards("http://[::1]:8000"), "::1");
        assert_eq!(local_address_towards("http://127.0.0.1:8000"), "127.0.0.1");
    }
}
