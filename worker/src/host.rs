//! What this machine has, as measured rather than assumed: the card, its
//! driver and memory, and why a machine with no usable card offers none
//! (split out of `client.rs`, W25).

use std::process::Command;
use std::thread;
use std::time::Duration;

use crate::{problems, status};

/// What this machine has, as measured rather than assumed.
#[derive(Debug, Clone, Default)]
pub struct HostFacts {
    pub gpu_name: String,
    pub vram_free_gb: f64,
    pub vram_total_gb: f64,
    pub compute_capability: String,
    pub runtime: String,
    /// D24. Part of the hardware fingerprint, and the one component of it that
    /// survives a reinstall of the operating system.
    pub gpu_uuid: String,
    /// The NVIDIA driver, `(major, minor)`, when nvidia-smi says (S5).
    pub driver: Option<(u32, u32)>,
}

/// The oldest NVIDIA driver CUDA 12 runs on. Below it a machine gets CPU torch.
pub const MIN_DRIVER: (u32, u32) = (525, 60);

/// `"525.105.17"` as `(525, 105)`. A version, not a number: read as a float,
/// 525.105 is less than 525.60, and a driver newer than the floor was given
/// CPU torch (S5).
pub fn parse_driver(text: &str) -> Option<(u32, u32)> {
    let mut it = text.trim().split('.');
    let major = it.next()?.trim().parse().ok()?;
    let minor = it.next().map_or(Some(0), |m| m.trim().parse().ok())?;
    Some((major, minor))
}

/// `(525, 105)` as a person writes it.
pub fn driver_words((major, minor): (u32, u32)) -> String {
    format!("{major}.{minor:02}")
}

/// The card this worker uses, when a person chose one (`DSCP_GPU`): its index
/// as `nvidia-smi` numbers them, or its UUID. O15's first step: on a machine
/// with several cards, one worker per card, each told which. Unset is the
/// first card, as it always was.
pub fn card() -> Option<String> {
    std::env::var("DSCP_GPU").ok().map(|c| c.trim().to_string()).filter(|c| !c.is_empty())
}

/// Which card this is by `nvidia-smi`'s index: 0 when none was chosen, or when
/// the one that was cannot be found (which `card_missing` says, at start).
/// The first card keeps every port, folder and name it always had; each card
/// after it moves to a block of its own (O15, step two).
pub fn card_index() -> u16 {
    static INDEX: std::sync::OnceLock<u16> = std::sync::OnceLock::new();
    *INDEX.get_or_init(|| {
        index_of(card().as_deref(), |c| {
            let mut cmd = smi_on(Some(c.to_string()));
            cmd.args(["--query-gpu=index", "--format=csv,noheader"]);
            output_within(cmd, PROBE_TIMEOUT)
                .ok()
                .filter(|o| o.status.success())
                .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        })
    })
}

/// A card's index from what a person wrote: the index itself, or what
/// `nvidia-smi` says it is for a UUID or a bus id.
fn index_of(card: Option<&str>, ask: impl FnOnce(&str) -> Option<String>) -> u16 {
    let Some(card) = card else { return 0 };
    card.parse().ok().or_else(|| ask(card).and_then(|i| i.lines().next()?.trim().parse().ok())).unwrap_or(0)
}

/// How long a look at the card or the session may take.
pub const PROBE_TIMEOUT: Duration = Duration::from_secs(10);

/// `cmd`'s status and stdout, or an error once it has run past `limit`, when
/// it is killed.
///
/// `nvidia-smi` on a wedged driver does not come back, and it ran with no
/// limit from the guard's thread every 2 s and from every heartbeat and
/// registration: each of those threads stopped without a word (W20).
pub fn output_within(mut cmd: Command, limit: Duration) -> std::io::Result<std::process::Output> {
    use std::io::Read;
    use std::process::Stdio;

    let mut child = cmd.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::null()).spawn()?;
    // Read beside, so that a child filling its pipe is not waited on forever.
    let mut out = child.stdout.take().ok_or_else(|| std::io::Error::other("no stdout"))?;
    let reader = thread::spawn(move || {
        let mut got = Vec::new();
        let _ = out.read_to_end(&mut got);
        got
    });
    let deadline = std::time::Instant::now() + limit;
    loop {
        if let Some(status) = child.try_wait()? {
            let stdout = reader.join().unwrap_or_default();
            return Ok(std::process::Output { status, stdout, stderr: Vec::new() });
        }
        if std::time::Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            return Err(std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                format!("{:?} ran longer than {limit:?}", cmd.get_program()),
            ));
        }
        thread::sleep(Duration::from_millis(20));
    }
}

/// `nvidia-smi`, asking about this worker's card only when one was chosen.
pub fn smi() -> Command {
    smi_on(card())
}

/// Where `nvidia-smi` is: on PATH, else where each OS's driver puts it when
/// PATH does not say. A Windows driver installs it in System32 (older ones in
/// the NVSMI folder), and WSL in `/usr/lib/wsl/lib`, which a service's PATH
/// leaves out: asked by name alone, those machines read as having no card.
pub fn smi_program() -> &'static std::path::Path {
    static AT: std::sync::OnceLock<std::path::PathBuf> = std::sync::OnceLock::new();
    AT.get_or_init(|| find_smi(std::env::var_os("PATH"), &smi_places()))
}

fn smi_places() -> Vec<std::path::PathBuf> {
    use std::path::PathBuf;
    if cfg!(windows) {
        let under = |var: &str, rest: &str| std::env::var_os(var).map(|v| PathBuf::from(v).join(rest));
        [
            under("SystemRoot", "System32\\nvidia-smi.exe"),
            under("ProgramFiles", "NVIDIA Corporation\\NVSMI\\nvidia-smi.exe"),
        ]
        .into_iter()
        .flatten()
        .collect()
    } else {
        ["/usr/lib/wsl/lib/nvidia-smi", "/usr/bin/nvidia-smi", "/usr/local/bin/nvidia-smi"].map(PathBuf::from).to_vec()
    }
}

fn find_smi(path: Option<std::ffi::OsString>, places: &[std::path::PathBuf]) -> std::path::PathBuf {
    let name = if cfg!(windows) { "nvidia-smi.exe" } else { "nvidia-smi" };
    path.iter()
        .flat_map(std::env::split_paths)
        .map(|dir| dir.join(name))
        .chain(places.iter().cloned())
        .find(|p| p.is_file())
        .unwrap_or_else(|| std::path::PathBuf::from(name))
}

fn smi_on(card: Option<String>) -> Command {
    let mut cmd = Command::new(smi_program());
    if let Some(c) = card {
        cmd.arg("-i").arg(c);
    }
    cmd
}

/// Make the chosen card the only one every program this worker starts can see.
///
/// Set in this process's environment at its start, before any thread, so the
/// trainer, a provision's check and a verification all inherit it.
/// `PCI_BUS_ID` because CUDA otherwise numbers the fastest card first and
/// `nvidia-smi` by bus, and index 1 would be two different cards.
/// Why the card a person chose is not one this worker can use, or None.
///
/// Said rather than run on the CPU: a worker told to use card 5 on a machine
/// with two is a mistake in its unit, and contributing CPU in silence would
/// hide it for as long as nobody looked at the pool's list.
pub fn card_missing() -> Option<String> {
    let c = card()?;
    let mut cmd = smi();
    cmd.args(["--query-gpu=index", "--format=csv,noheader"]);
    let ok = output_within(cmd, PROBE_TIMEOUT).is_ok_and(|o| o.status.success());
    if ok {
        return None;
    }
    let mut cmd = Command::new(smi_program());
    cmd.arg("-L");
    let listed = output_within(cmd, PROBE_TIMEOUT)
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|l| !l.is_empty())
        .unwrap_or_else(|| "nvidia-smi lists no card".to_string());
    Some(format!("DSCP_GPU={c} names no card on this machine. Use an index or a UUID of these:\n{listed}"))
}

pub fn confine_to_card() {
    if let Some(c) = card() {
        std::env::set_var("CUDA_DEVICE_ORDER", "PCI_BUS_ID");
        std::env::set_var("CUDA_VISIBLE_DEVICES", c);
    }
}

pub fn probe_host() -> HostFacts {
    let mut facts = HostFacts::default();
    let mut cmd = smi();
    cmd.args([
        "--query-gpu=name,memory.free,memory.total,compute_cap,uuid,driver_version",
        "--format=csv,noheader,nounits",
    ]);
    if let Ok(out) = output_within(cmd, PROBE_TIMEOUT) {
        if out.status.success() {
            let text = String::from_utf8_lossy(&out.stdout);
            if let Some(line) = text.lines().next() {
                let f: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
                if f.len() >= 4 {
                    facts.gpu_name = f[0].to_string();
                    // nvidia-smi reports MiB; the orchestrator plans in GB.
                    facts.vram_free_gb = f[1].parse::<f64>().unwrap_or(0.0) * 1.048576 / 1000.0;
                    facts.vram_total_gb = f[2].parse::<f64>().unwrap_or(0.0) * 1.048576 / 1000.0;
                    // "8.6" becomes "sm_86", which is how everything else names it.
                    facts.compute_capability = format!("sm_{}", f[3].replace('.', ""));
                    // Absent on an older driver, which is the empty string
                    // rather than a guess: a fingerprint that varied with the
                    // driver version would identify a driver, not a laptop.
                    facts.gpu_uuid = f.get(4).map(|s| s.to_string()).unwrap_or_default();
                    facts.driver = f.get(5).and_then(|v| parse_driver(v));
                }
            }
        }
    }
    // What this machine *offers*, when that is less than it has: a lab machine
    // whose owner keeps half the card, or two workers sharing one GPU. Only free
    // VRAM is capped, because that is what the planner places stages against;
    // the total stays a fact about the hardware.
    if let Some(cap) = std::env::var("DSCP_VRAM_LIMIT_GB").ok().and_then(|v| v.parse::<f64>().ok()) {
        if cap > 0.0 {
            facts.vram_free_gb = facts.vram_free_gb.min(cap);
        }
    }
    offer_only_what_trains(&mut facts);
    say_why_no_card(&facts);
    facts
}

/// Why a machine with no NVIDIA card nvidia-smi can read is not given work (S6).
///
/// It registered, idled and was never told: an AMD or Intel GPU, or an NVIDIA
/// one with no driver, reads here as no GPU at all. From the PCI vendor of
/// each display device, so a machine with an NVIDIA card beside an integrated
/// one (node-a) is not told its card is unsupported.
fn say_why_no_card(facts: &HostFacts) {
    let why = if facts.gpu_name.is_empty() { no_card_reason(&display_vendors()) } else { None };
    for code in ["gpu-unsupported", "driver-missing", "no-nvidia-here"] {
        if why.as_ref().is_none_or(|p| p.code != code) {
            status::clear(code);
        }
    }
    if let Some(p) = why {
        status::raise(p);
    }
}

/// Why this machine has no card a pool can use (D40), as the agent says it:
/// for `doctor`, on a machine `nvidia-smi` found nothing on. `None` for a
/// headless server with no display device at all.
pub fn why_no_card() -> Option<problems::Problem> {
    no_card_reason(&display_vendors())
}

/// What a machine's display devices are, as PCI vendor ids (`0x10de`).
///
/// Linux from `/sys/class/drm`; Windows from its video controllers' PnP ids
/// (`PCI\\VEN_10DE&...`), since it has no `/sys`; a Mac has no NVIDIA card
/// to find, which `Vendors::Mac` says.
enum Vendors {
    Pci(Vec<String>),
    Mac,
    Jetson,
}

fn display_vendors() -> Vendors {
    if cfg!(target_os = "macos") {
        return Vendors::Mac;
    }
    // A Jetson's GPU is on the SoC, not on PCI, and its PyTorch is NVIDIA's
    // own build: it is named rather than read as a machine with no card.
    if std::path::Path::new("/etc/nv_tegra_release").exists() {
        return Vendors::Jetson;
    }
    if cfg!(windows) {
        let mut cmd = Command::new("powershell");
        cmd.args(["-NoProfile", "-NonInteractive", "-Command", "(Get-CimInstance Win32_VideoController).PNPDeviceID"]);
        let said = output_within(cmd, PROBE_TIMEOUT).map(|o| String::from_utf8_lossy(&o.stdout).to_string());
        return Vendors::Pci(vendors_from_pnp(&said.unwrap_or_default()));
    }
    Vendors::Pci(drm_vendors(std::path::Path::new("/sys/class/drm")))
}

fn drm_vendors(drm: &std::path::Path) -> Vec<String> {
    std::fs::read_dir(drm)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| std::fs::read_to_string(e.path().join("device").join("vendor")).ok())
        .map(|v| v.trim().to_ascii_lowercase())
        .collect()
}

/// `0x10de` from each `PCI\\VEN_10DE&DEV_...` line Windows gives.
fn vendors_from_pnp(text: &str) -> Vec<String> {
    text.lines()
        .filter_map(|l| {
            let at = l.to_ascii_uppercase().find("VEN_")?;
            let id = l.get(at + 4..at + 8)?;
            id.chars().all(|c| c.is_ascii_hexdigit()).then(|| format!("0x{}", id.to_ascii_lowercase()))
        })
        .collect()
}

fn no_card_reason(found: &Vendors) -> Option<problems::Problem> {
    let vendors = match found {
        Vendors::Mac => return Some(problems::say("no-nvidia-here", &[])),
        Vendors::Jetson => {
            return Some(problems::say(
                "gpu-unsupported",
                &[("vendor", "an NVIDIA Jetson, whose PyTorch is not yet one a pool installs")],
            ))
        }
        Vendors::Pci(v) => v,
    };
    if vendors.iter().any(|v| v == "0x10de") {
        return Some(problems::say("driver-missing", &[]));
    }
    // Microsoft's basic display adapter is no card at all.
    let named = vendors.iter().find_map(|v| match v.as_str() {
        "0x1002" => Some("AMD"),
        "0x8086" => Some("Intel"),
        "0x5143" => Some("Qualcomm"),
        "0x106b" => Some("Apple"),
        _ => None,
    });
    match named {
        Some(other) => Some(problems::say("gpu-unsupported", &[("vendor", other)])),
        // A Linux server with no display device has nothing to be told: it
        // is a coordinator, or a machine whose card a person passed through.
        None if vendors.iter().all(|v| v == "0x1414") && !cfg!(windows) => None,
        None => Some(problems::say("no-nvidia-here", &[])),
    }
}

/// A card this machine's torch cannot use is offered as no memory at all (S5).
///
/// Below `MIN_DRIVER` provisioning installs CPU torch, and the card went on
/// being advertised: the planner put GPU-sized stages on it and every job it
/// took failed. The card stays named, and the total stays a fact about it.
fn offer_only_what_trains(facts: &mut HostFacts) {
    match facts.driver {
        Some(v) if v < MIN_DRIVER => {
            facts.vram_free_gb = 0.0;
            status::raise(problems::say("driver-too-old", &[("version", &driver_words(v))]));
        }
        _ => status::clear("driver-too-old"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_chosen_card_is_the_only_one_nvidia_smi_is_asked_about() {
        let args = |c: Option<&str>| {
            smi_on(c.map(str::to_string)).get_args().map(|a| a.to_string_lossy().into_owned()).collect::<Vec<_>>()
        };
        assert!(args(None).is_empty());
        assert_eq!(args(Some("1")), ["-i", "1"]);
        assert_eq!(args(Some("GPU-8f2c")), ["-i", "GPU-8f2c"]);
    }

    #[cfg(unix)]
    #[test]
    fn a_probe_that_does_not_come_back_is_stopped_at_its_limit() {
        // `nvidia-smi` on a wedged driver ran with no limit, from the guard's
        // thread every 2 s and from every heartbeat (W20).
        let began = std::time::Instant::now();
        let mut hung = Command::new("sleep");
        hung.arg("30");
        let err = output_within(hung, Duration::from_millis(300)).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::TimedOut);
        assert!(began.elapsed() < Duration::from_secs(5), "{:?}", began.elapsed());
        let mut fine = Command::new("echo");
        fine.arg("card");
        let out = output_within(fine, PROBE_TIMEOUT).unwrap();
        assert!(out.status.success() && out.stdout == b"card\n");
    }

    #[test]
    fn a_card_is_its_index_whether_it_was_named_by_index_or_by_uuid() {
        assert_eq!(index_of(None, |_| panic!("asked with no card")), 0);
        assert_eq!(index_of(Some("3"), |_| panic!("asked for an index")), 3);
        assert_eq!(
            index_of(Some("GPU-1a2b"), |c| {
                assert_eq!(c, "GPU-1a2b");
                Some("2\n".into())
            }),
            2
        );
        // A card nvidia-smi does not know is the first, and `card_missing`
        // is what tells the person at start.
        assert_eq!(index_of(Some("GPU-nope"), |_| None), 0);
        assert_eq!(index_of(Some("GPU-nope"), |_| Some("not a number".into())), 0);
    }

    #[test]
    fn a_machine_with_no_usable_nvidia_card_is_told_why() {
        let drm = std::env::temp_dir().join(format!("dscp-drm-{}", std::process::id()));
        let card = |name: &str, vendor: &str| {
            std::fs::create_dir_all(drm.join(name).join("device")).unwrap();
            std::fs::write(drm.join(name).join("device").join("vendor"), format!("{vendor}\n")).unwrap();
        };
        let reason = || no_card_reason(&Vendors::Pci(drm_vendors(&drm)));
        let _ = std::fs::remove_dir_all(&drm);
        std::fs::create_dir_all(&drm).unwrap();
        // Connectors are entries too, with no device under them.
        std::fs::create_dir_all(drm.join("card0-eDP-1")).unwrap();
        if !cfg!(windows) {
            assert!(reason().is_none(), "a headless Linux machine has nothing to be told");
        }
        card("card0", "0x8086");
        let p = reason().unwrap();
        assert_eq!(p.code, "gpu-unsupported");
        assert!(p.sentence.contains("Intel") && p.sentence.contains("hold a pool"), "{}", p.sentence);
        assert!(!p.sentence.contains("yet"), "D40: not a later version's job");
        card("card1", "0x1002");
        assert!(reason().unwrap().sentence.contains("AMD") || reason().unwrap().sentence.contains("Intel"));
        // An NVIDIA card beside them that nvidia-smi cannot read has no driver.
        card("card2", "0x10de");
        assert_eq!(reason().unwrap().code, "driver-missing");
        std::fs::remove_dir_all(&drm).unwrap();
        // A server's management chip (ASPEED) is no card that trains.
        assert_eq!(no_card_reason(&Vendors::Pci(vec!["0x1a03".into()])).unwrap().code, "no-nvidia-here");
        // Every Mac, Intel ones too: not "Apple", which an Intel Mac's GPU is not.
        let mac = no_card_reason(&Vendors::Mac).unwrap();
        assert_eq!((mac.code.as_str(), mac.kind.as_str()), ("no-nvidia-here", "cannot-run"));
        assert!(mac.sentence.contains("chat with the pool's models"), "{}", mac.sentence);
        assert!(no_card_reason(&Vendors::Jetson).unwrap().sentence.contains("Jetson"));
    }

    #[test]
    fn windows_names_its_cards_by_their_pnp_ids() {
        let said = "PCI\\VEN_10DE&DEV_2520&SUBSYS_0A8D1028&REV_A1\\4&1A2B3C4D&0&0008\r\n\
                    PCI\\VEN_8086&DEV_9A49&SUBSYS_0A8D1028&REV_01\\3&11583659&0&10\r\n\
                    ROOT\\BasicDisplay\\0000\r\n";
        assert_eq!(vendors_from_pnp(said), ["0x10de", "0x8086"]);
        assert_eq!(no_card_reason(&Vendors::Pci(vendors_from_pnp(said))).unwrap().code, "driver-missing");
        // Windows on Arm with a Snapdragon, and a VM with only Microsoft's adapter.
        let arm = vendors_from_pnp("ACPI\\VEN_QCOM&DEV_0C36\r\nPCI\\VEN_5143&DEV_0C36\r\n");
        assert!(no_card_reason(&Vendors::Pci(arm)).unwrap().sentence.contains("Qualcomm"));
        if cfg!(windows) {
            assert_eq!(no_card_reason(&Vendors::Pci(vec![])).unwrap().code, "no-nvidia-here");
        }
    }

    #[test]
    fn nvidia_smi_is_found_where_the_driver_put_it_when_path_does_not_say() {
        let root = std::env::temp_dir().join(format!("dscp-smi-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let name = if cfg!(windows) { "nvidia-smi.exe" } else { "nvidia-smi" };
        let (on_path, wsl) = (root.join("bin"), root.join("wsl"));
        std::fs::create_dir_all(&on_path).unwrap();
        std::fs::create_dir_all(&wsl).unwrap();
        std::fs::write(wsl.join(name), b"").unwrap();
        let path = std::env::join_paths([&on_path]).unwrap();
        // Not on PATH: where the driver keeps it.
        assert_eq!(find_smi(Some(path.clone()), &[wsl.join(name)]), wsl.join(name));
        // On PATH first.
        std::fs::write(on_path.join(name), b"").unwrap();
        assert_eq!(find_smi(Some(path), &[wsl.join(name)]), on_path.join(name));
        // Nowhere: by name, for the error to say what was looked for.
        assert_eq!(find_smi(None, &[]), std::path::PathBuf::from(name));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_driver_is_a_version_and_one_too_old_offers_no_memory() {
        // Read as a float, 525.105 was less than 525.60 (S5).
        assert_eq!(parse_driver("525.105.17"), Some((525, 105)));
        assert!(parse_driver("525.105.17").unwrap() >= MIN_DRIVER);
        assert!(parse_driver("525.60.13").unwrap() >= MIN_DRIVER);
        assert!(parse_driver("470.256.02").unwrap() < MIN_DRIVER);
        assert_eq!(parse_driver("610"), Some((610, 0)));
        assert_eq!(parse_driver("[N/A]"), None);
        assert_eq!(driver_words((525, 60)), "525.60");

        let card = |driver| HostFacts {
            gpu_name: "NVIDIA GeForce GTX 1060".into(),
            vram_free_gb: 6.0,
            vram_total_gb: 6.0,
            driver,
            ..HostFacts::default()
        };
        let mut old = card(Some((470, 256)));
        offer_only_what_trains(&mut old);
        assert_eq!((old.vram_free_gb, old.vram_total_gb), (0.0, 6.0), "the card stays named, offering nothing");
        let mut new = card(Some((535, 183)));
        offer_only_what_trains(&mut new);
        assert_eq!(new.vram_free_gb, 6.0);
    }
}
