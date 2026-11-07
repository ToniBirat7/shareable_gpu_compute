//! Every interface that could carry the data plane, and what kind each is.
//!
//! The worker used to report one address: the one its kernel picks to reach the
//! orchestrator, which on a laptop is Wi-Fi. A cable plugged in beside it was
//! invisible to the pool, so a pipeline across a cable ran over the air.
//!
//! Now the worker advertises every usable interface, labelled `wired`,
//! `wireless`, `tunnel` or `other`, and the orchestrator orders a peer's
//! addresses cable-first (`daemon/net/endpoints.py`). What only this machine can
//! do is the last step: an IPv6 link-local address is meaningless without a
//! **zone** - the index of the local interface the cable is plugged into - so
//! when a candidate is link-local, this module expands it into one candidate
//! per local wired interface, and the handshake decides which one is right.
//!
//! Link-local is the zero-configuration path. Two laptops joined by a bare
//! cable with no DHCP server both get an `fe80::` address on it, on Windows,
//! macOS and Linux, with nothing typed by anyone.
//!
//! Classification is `netdev`'s, with three overrides from the environment for
//! the cases a heuristic cannot know: `DSCP_WIRED_IFACES` (a USB adapter or a
//! Thunderbolt bridge the OS labels oddly), `DSCP_SKIP_IFACES` (an interface
//! that must never carry the data plane), and nothing else.

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, UdpSocket};

use serde::{Deserialize, Serialize};

/// What the orchestrator is told about one address. Mirrors `Endpoint` in
/// `daemon/net/endpoints.py`, which validates it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Endpoint {
    pub addr: String,
    pub kind: &'static str,
    pub iface: String,
    /// Negotiated link speed in megabits, 0 when the OS does not say.
    pub mbps: u64,
}

/// One entry in the list the orchestrator sends for a dialling stage.
#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Candidate {
    pub addr: String,
    pub port: u16,
    #[serde(default)]
    pub kind: String,
    #[serde(default)]
    pub link_local: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Wired,
    Wireless,
    Tunnel,
    Other,
    /// Loopback, container bridges, hypervisor host-only networks: addresses no
    /// peer can use, which would only lengthen every dialler's list.
    Skip,
}

impl Kind {
    pub fn label(self) -> &'static str {
        match self {
            Kind::Wired => "wired",
            Kind::Wireless => "wireless",
            Kind::Tunnel => "tunnel",
            Kind::Other | Kind::Skip => "other",
        }
    }
}

/// A local interface as this module needs it: enough to classify, advertise
/// and supply zones, and nothing platform-specific.
#[derive(Debug, Clone)]
pub struct Local {
    pub name: String,
    pub index: u32,
    pub kind: Kind,
    /// Up and carrying: a cable plugged in at both ends, an associated Wi-Fi.
    pub usable: bool,
    pub mbps: u64,
    pub addrs: Vec<IpAddr>,
}

/// Names that are virtual whatever the OS says about them. Docker bridges and
/// veth pairs report as Ethernet, and advertising them sends a peer dialling
/// into a container network it cannot reach. The join link skips the same
/// ones, from the same list (S17).
fn virtual_prefixes() -> &'static [String] {
    static LIST: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    LIST.get_or_init(|| {
        #[derive(serde::Deserialize)]
        struct Shared {
            r#virtual: Vec<String>,
        }
        let shared: Shared =
            serde_json::from_str(include_str!("../../daemon/interfaces.json")).expect("valid interfaces.json");
        shared.r#virtual
    })
}
const TUNNEL_PREFIXES: &[&str] = &["tailscale", "wg", "tun", "utun", "zt", "ppp", "ipsec", "nordlynx"];

fn listed(env: &str, name: &str) -> bool {
    std::env::var(env).map(|v| v.split(',').any(|n| n.trim() == name)).unwrap_or(false)
}

/// The rule, separated from `netdev` so it can be tested against the cases that
/// matter without the machine that has them.
pub fn classify(
    name: &str,
    loopback: bool,
    wireless: bool,
    ethernet: bool,
    tunnel: bool,
    physical: bool,
    default_route: bool,
) -> Kind {
    let lower = name.to_ascii_lowercase();
    if listed("DSCP_SKIP_IFACES", name) || loopback {
        return Kind::Skip;
    }
    if listed("DSCP_WIRED_IFACES", name) {
        return Kind::Wired;
    }
    // Thunderbolt and USB4 host-to-host networking: the fastest cable there is,
    // and on Windows an inbox adapter the OS itself calls virtual.
    if lower.contains("thunderbolt") || lower.starts_with("usb4") {
        return Kind::Wired;
    }
    if wireless {
        return Kind::Wireless;
    }
    if tunnel || TUNNEL_PREFIXES.iter().any(|p| lower.starts_with(p)) {
        return Kind::Tunnel;
    }
    if virtual_prefixes().iter().any(|p| lower.starts_with(p.as_str())) {
        return Kind::Skip;
    }
    if ethernet && physical {
        return Kind::Wired;
    }
    // The interface that reaches the orchestrator is never dropped, whatever it
    // looks like: a VM's NIC fails every "physical" test and is still the only
    // way to reach that machine.
    if default_route || physical {
        return Kind::Other;
    }
    Kind::Skip
}

/// A Mac's Wi-Fi devices (`en0` on a MacBook), from `networksetup`.
///
/// macOS reports its Wi-Fi as an Ethernet interface, so a MacBook on Wi-Fi
/// read as wired (2026-11-07): no Wi-Fi warning, and its link-local address
/// advertised as though a cable carried it. Read once; empty elsewhere.
fn mac_wifi() -> &'static [String] {
    static LIST: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    LIST.get_or_init(|| {
        if !cfg!(target_os = "macos") {
            return Vec::new();
        }
        std::process::Command::new("networksetup")
            .arg("-listallhardwareports")
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| wifi_devices(&String::from_utf8_lossy(&o.stdout)))
            .unwrap_or_default()
    })
}

/// The devices `networksetup -listallhardwareports` names under a Wi-Fi port.
fn wifi_devices(listing: &str) -> Vec<String> {
    let mut found = Vec::new();
    let mut wifi = false;
    for line in listing.lines() {
        if let Some(port) = line.strip_prefix("Hardware Port:") {
            let port = port.trim().to_ascii_lowercase();
            wifi = port == "wi-fi" || port == "airport";
        } else if let Some(device) = line.strip_prefix("Device:").filter(|_| wifi) {
            found.push(device.trim().to_string());
            wifi = false;
        }
    }
    found
}

/// This machine's interfaces, classified.
pub fn locals() -> Vec<Local> {
    use netdev::interface::types::InterfaceType as T;
    netdev::get_interfaces()
        .into_iter()
        .map(|i| {
            let ethernet = matches!(
                i.if_type,
                T::Ethernet | T::GigabitEthernet | T::FastEthernetT | T::FastEthernetFx | T::Ethernet3Megabit
            );
            let kind = classify(
                &i.name,
                i.is_loopback(),
                i.if_type == T::Wireless80211 || mac_wifi().contains(&i.name),
                ethernet,
                i.is_tun() || matches!(i.if_type, T::Tunnel | T::Ppp),
                i.is_physical(),
                i.default,
            );
            let mut addrs: Vec<IpAddr> = i.ipv4.iter().map(|n| IpAddr::V4(n.addr())).collect();
            addrs.extend(i.ipv6.iter().map(|n| IpAddr::V6(n.addr())));
            // Up *and* carrying. A wired port with no cable is up and not
            // running, and advertising it sends every peer to a dead address
            // first. macOS marks an idle port running all the same (a MacBook
            // Air's en1 to en4 and anpi0/1, 2026-11-07, read as wired), and
            // such a port holds no address, not even a link-local one.
            let usable =
                i.is_up() && (i.is_running() || i.is_oper_up()) && (!cfg!(target_os = "macos") || !addrs.is_empty());
            Local {
                name: i.friendly_name.clone().filter(|_| cfg!(windows)).unwrap_or(i.name.clone()),
                index: i.index,
                kind,
                usable,
                mbps: i.transmit_speed.unwrap_or(0) / 1_000_000,
                addrs,
            }
        })
        .collect()
}

pub fn is_link_local(ip: &IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => v4.is_link_local(),
        IpAddr::V6(v6) => (v6.segments()[0] & 0xffc0) == 0xfe80,
    }
}

/// What to advertise, from a list of locals. Pure, for the tests.
///
/// IPv6 link-local only on wired interfaces: on Wi-Fi it duplicates the
/// routed address and, under campus AP isolation, does not work at all. Capped,
/// because `daemon/net/endpoints.py` refuses a list longer than 16 whole.
pub fn endpoints_from(locals: &[Local]) -> Vec<Endpoint> {
    let mut out: Vec<Endpoint> = Vec::new();
    let mut ordered: Vec<&Local> = locals.iter().filter(|l| l.usable && l.kind != Kind::Skip).collect();
    ordered.sort_by_key(|l| match l.kind {
        Kind::Wired => 0,
        Kind::Other => 1,
        Kind::Wireless => 2,
        Kind::Tunnel => 3,
        Kind::Skip => 4,
    });
    for l in ordered {
        for ip in &l.addrs {
            if ip.is_loopback() || ip.is_unspecified() || ip.is_multicast() {
                continue;
            }
            if ip.is_ipv6() && is_link_local(ip) && l.kind != Kind::Wired {
                continue;
            }
            let addr = ip.to_string();
            if out.iter().any(|e| e.addr == addr) {
                continue;
            }
            out.push(Endpoint { addr, kind: l.kind.label(), iface: l.name.clone(), mbps: l.mbps });
        }
    }
    out.truncate(16);
    out
}

pub fn endpoints() -> Vec<Endpoint> {
    endpoints_from(&locals())
}

/// Whether `now` says something the orchestrator has not been told in `told`.
///
/// A wired speed is what was negotiated, and a change is a different cable or
/// port the planner should know of. A wireless one is the radio's rate of the
/// moment on macOS (and likely Windows), which moves every few seconds: read
/// as a change, the machine registered again at nearly every beat.
pub fn changed(told: &[Endpoint], now: &[Endpoint]) -> bool {
    told.len() != now.len()
        || told.iter().zip(now).any(|(a, b)| {
            (&a.addr, a.kind, &a.iface) != (&b.addr, b.kind, &b.iface)
                || (a.kind != Kind::Wireless.label() && a.mbps != b.mbps)
        })
}

/// The zones a link-local peer might be behind: every usable wired interface
/// here that has a link-local IPv6 address of its own.
pub fn zones_from(locals: &[Local]) -> Vec<(u32, String)> {
    locals
        .iter()
        .filter(|l| l.usable && l.kind == Kind::Wired)
        .filter(|l| l.addrs.iter().any(|a| matches!(a, IpAddr::V6(_)) && is_link_local(a)))
        .map(|l| (l.index, l.name.clone()))
        .collect()
}

/// The kind of the local interface the kernel would send to `ip` through. A UDP
/// connect, which sends nothing. `None` when there is no route, or the route
/// leaves through an address this list does not hold.
pub fn egress_kind(ip: IpAddr, locals: &[Local]) -> Option<Kind> {
    let bind: SocketAddr =
        if ip.is_ipv4() { (Ipv4Addr::UNSPECIFIED, 0).into() } else { (Ipv6Addr::UNSPECIFIED, 0).into() };
    let s = UdpSocket::bind(bind).ok()?;
    s.connect((ip, 9)).ok()?;
    let here = s.local_addr().ok()?.ip();
    locals.iter().find(|l| l.addrs.contains(&here)).map(|l| l.kind)
}

/// What a routed path is, from both ends: the peer's interface, as it
/// advertised it, and the one this machine's route to it leaves through. The
/// worse of the two, in `daemon/net/endpoints.py`'s order - a wired peer
/// reached from Wi-Fi is Wi-Fi. Labelling by the peer alone reported a lab
/// desktop on the switch talking to a laptop on the air, and node-c's VM NIC
/// talking to node-a's radio, as `cable: true`.
pub fn path_kind(remote: &str, local: Option<Kind>) -> String {
    fn rank(kind: &str) -> u8 {
        match kind {
            "wired" => 0,
            "wireless" => 2,
            "tunnel" => 3,
            _ => 1,
        }
    }
    let remote = if remote.is_empty() { "other" } else { remote };
    match local {
        Some(k) if k != Kind::Skip && rank(k.label()) > rank(remote) => k.label().to_string(),
        _ => remote.to_string(),
    }
}

/// The trainer's `--*-dial` value: every candidate, in order, as
/// `label=host:port`, with link-local IPv6 expanded into one entry per local
/// wired zone. Returns `None` when nothing is dialable from here, so the caller
/// falls back to the orchestrator's legacy `dial` string. `egress` is
/// `egress_kind` outside the tests.
pub fn dial_list(
    candidates: &[Candidate],
    zones: &[(u32, String)],
    egress: impl Fn(IpAddr) -> Option<Kind>,
) -> Option<String> {
    let mut parts: Vec<String> = Vec::new();
    for c in candidates {
        let Ok(ip) = c.addr.parse::<IpAddr>() else { continue };
        match ip {
            IpAddr::V6(_) if is_link_local(&ip) => {
                // Every wired zone, because only the handshake can say which
                // cable this peer is on the other end of.
                for (index, name) in zones {
                    parts.push(format!("wired:{}=[{}%{}]:{}", sanitise(name), c.addr, index, c.port));
                }
            }
            IpAddr::V6(_) => parts.push(format!("{}=[{}]:{}", path_kind(&c.kind, egress(ip)), c.addr, c.port)),
            IpAddr::V4(_) => parts.push(format!("{}={}:{}", path_kind(&c.kind, egress(ip)), c.addr, c.port)),
        }
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join(","))
    }
}

/// A label goes on a command line inside a comma-separated list, so an
/// interface name with a comma, `=` or space in it (Windows friendly names have
/// spaces) is reduced to something the parser cannot misread.
fn sanitise(name: &str) -> String {
    name.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.' { c } else { '_' }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn local(name: &str, kind: Kind, usable: bool, addrs: &[&str]) -> Local {
        Local {
            name: name.into(),
            index: 7,
            kind,
            usable,
            mbps: if kind == Kind::Wired { 1000 } else { 0 },
            addrs: addrs.iter().map(|a| a.parse().unwrap()).collect(),
        }
    }

    #[test]
    fn a_radio_changing_its_rate_is_not_a_new_interface() {
        // The heartbeat compared whole endpoints, speed included, so a Mac on
        // Wi-Fi registered again almost every thirty seconds (W24).
        let at =
            |kind: Kind, mbps: u64| Endpoint { addr: "10.0.0.5".into(), kind: kind.label(), iface: "en0".into(), mbps };
        assert!(!changed(&[at(Kind::Wireless, 866)], &[at(Kind::Wireless, 702)]));
        assert!(changed(&[at(Kind::Wired, 100)], &[at(Kind::Wired, 1000)]), "a faster cable is news");
        assert!(changed(&[at(Kind::Wireless, 866)], &[at(Kind::Wired, 1000)]));
        assert!(changed(&[at(Kind::Wireless, 866)], &[]));
        let moved = Endpoint { addr: "10.0.0.9".into(), ..at(Kind::Wireless, 866) };
        assert!(changed(&[at(Kind::Wireless, 866)], &[moved]));
    }

    #[test]
    fn a_physical_ethernet_port_is_wired_and_a_docker_bridge_is_not() {
        assert_eq!(classify("enp3s0", false, false, true, false, true, false), Kind::Wired);
        assert_eq!(classify("br-4c8c6593", false, false, true, false, false, false), Kind::Skip);
        assert_eq!(classify("docker0", false, false, true, false, false, false), Kind::Skip);
        assert_eq!(classify("veth96a3bc5", false, false, true, false, false, false), Kind::Skip);
        // The shared list (S17): the join link skips these too.
        assert_eq!(classify("vboxnet0", false, false, true, false, false, false), Kind::Skip);
        assert_eq!(classify("lxdbr0", false, false, true, false, false, false), Kind::Skip);
        assert_eq!(classify("lo", true, false, false, false, false, false), Kind::Skip);
    }

    #[test]
    fn wifi_and_tunnels_are_labelled_as_what_they_are() {
        assert_eq!(classify("wlp4s0", false, true, false, false, true, true), Kind::Wireless);
        assert_eq!(classify("tailscale0", false, false, false, true, false, false), Kind::Tunnel);
        assert_eq!(classify("wg0", false, false, false, false, false, false), Kind::Tunnel);
    }

    #[test]
    fn a_macs_wifi_is_found_by_its_hardware_port_not_its_name() {
        // A MacBook Air, 2026-11-07: its Wi-Fi is en0, and so are cables elsewhere.
        let listing = "Hardware Port: Ethernet Adapter (en3)\nDevice: en3\nEthernet Address: 72:cc:c2:ae:25:a7\n\n\
                       Hardware Port: Thunderbolt Bridge\nDevice: bridge0\n\n\
                       Hardware Port: Wi-Fi\nDevice: en0\nEthernet Address: 36:b4:e3:84:f6:01\n";
        assert_eq!(wifi_devices(listing), ["en0"]);
        assert!(wifi_devices("Hardware Port: Ethernet\nDevice: en0\n").is_empty());
    }

    #[test]
    fn a_thunderbolt_bridge_is_the_fastest_cable_there_is() {
        assert_eq!(classify("thunderbolt0", false, false, false, false, false, false), Kind::Wired);
    }

    #[test]
    fn a_vm_nic_is_kept_because_it_is_the_only_way_in() {
        // A VM NIC that fails every "physical" test. Dropping it would drop the
        // machine. (node-c's virtio `enp6s18` passes netdev's test and reads as
        // wired; `path_kind` is what keeps a Wi-Fi peer's label honest.)
        assert_eq!(classify("ens18", false, false, true, false, false, true), Kind::Other);
    }

    #[test]
    fn link_local_is_advertised_on_the_cable_only() {
        let eps = endpoints_from(&[
            local("wlp4s0", Kind::Wireless, true, &["192.168.1.23", "fe80::aaaa"]),
            local("enp3s0", Kind::Wired, true, &["fe80::1c2d"]),
        ]);
        let got: Vec<(&str, &str)> = eps.iter().map(|e| (e.addr.as_str(), e.kind)).collect();
        assert_eq!(got, vec![("fe80::1c2d", "wired"), ("192.168.1.23", "wireless")]);
    }

    #[test]
    fn a_port_with_no_cable_in_it_is_not_advertised() {
        let eps = endpoints_from(&[local("enp3s0", Kind::Wired, false, &["fe80::1c2d"])]);
        assert!(eps.is_empty());
    }

    #[test]
    fn a_link_local_candidate_is_tried_through_every_local_cable() {
        let locals = [
            local("enp3s0", Kind::Wired, true, &["fe80::1"]),
            local("wlp4s0", Kind::Wireless, true, &["192.168.1.2", "fe80::2"]),
        ];
        let zones = zones_from(&locals);
        assert_eq!(zones, vec![(7, "enp3s0".to_string())]);
        let cands = vec![
            Candidate { addr: "fe80::b".into(), port: 47600, kind: "wired".into(), link_local: true },
            Candidate { addr: "192.168.1.9".into(), port: 47600, kind: "wireless".into(), link_local: false },
        ];
        assert_eq!(
            dial_list(&cands, &zones, |_| None).unwrap(),
            "wired:enp3s0=[fe80::b%7]:47600,wireless=192.168.1.9:47600"
        );
    }

    #[test]
    fn with_no_cable_here_a_link_local_peer_is_simply_not_a_candidate() {
        let cands = vec![Candidate { addr: "fe80::b".into(), port: 1, kind: "wired".into(), link_local: true }];
        assert_eq!(dial_list(&cands, &[], |_| None), None);
    }

    #[test]
    fn a_wired_peer_reached_from_wifi_is_wifi() {
        // node-c's VM NIC advertises as wired; node-a reaches it over its radio.
        // That boundary was reported as a cable (2026-09-29).
        let cands =
            vec![Candidate { addr: "192.168.10.233".into(), port: 47600, kind: "wired".into(), link_local: false }];
        assert_eq!(dial_list(&cands, &[], |_| Some(Kind::Wireless)).unwrap(), "wireless=192.168.10.233:47600");
        assert_eq!(dial_list(&cands, &[], |_| Some(Kind::Wired)).unwrap(), "wired=192.168.10.233:47600");
    }

    #[test]
    fn a_path_is_the_worse_of_its_two_ends() {
        assert_eq!(path_kind("wired", Some(Kind::Wired)), "wired");
        assert_eq!(path_kind("wired", Some(Kind::Wireless)), "wireless");
        assert_eq!(path_kind("wireless", Some(Kind::Wired)), "wireless");
        assert_eq!(path_kind("wired", Some(Kind::Tunnel)), "tunnel");
        assert_eq!(path_kind("wired", Some(Kind::Other)), "other");
        // Unknown here (no route, or loopback): the peer's word is all there is.
        assert_eq!(path_kind("wired", None), "wired");
        assert_eq!(path_kind("wired", Some(Kind::Skip)), "wired");
        assert_eq!(path_kind("", None), "other");
    }

    #[test]
    fn a_windows_friendly_name_cannot_break_the_list() {
        assert_eq!(sanitise("Ethernet 2"), "Ethernet_2");
        assert_eq!(sanitise("a,b=c"), "a_b_c");
    }

    #[test]
    fn this_machine_enumerates_without_panicking() {
        // Whatever it has. The release is static, and an enumeration that
        // needed a dynamic library would fail here rather than on a laptop.
        let _ = endpoints();
    }
}
