//! First-contact multicast probes. A reply is only a candidate address; `pool`
//! still proves the pool key and asks the person before sending an invitation.

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, SocketAddrV4, SocketAddrV6, UdpSocket};
use std::sync::RwLock;
use std::time::{Duration, Instant};

use socket2::{Domain, Protocol, Socket, Type};

use crate::netif::{self, Kind};

/// The coordinator's own port, over UDP: inside the block firewalls are told to open.
pub const PORT: u16 = crate::coordinator::PORT;
/// RFC 6762's port. A query from any other port is a one-shot query, answered
/// to the asker directly.
const MDNS_PORT: u16 = 5353;
const CABLE_QUERY: &[u8] = b"DSCP-DISCOVER/1 cable";
const CABLE_REPLY: &[u8] = b"DSCP-COORDINATOR/1";
const MDNS_NAME: &str = "_dscp._tcp.local";
const PROBE_WAIT: Duration = Duration::from_millis(350);

/// The name a coordinator found here is dialled by. A link-local address
/// needs its interface, and a URL cannot carry one (WHATWG drops the zone), so
/// `pool::http` resolves this reserved name to the scoped address instead.
pub const FIRST_CONTACT_HOST: &str = "first-contact.dscp.invalid";
/// The scoped address `FIRST_CONTACT_HOST` stands for: what the last rung
/// found, or the cable an agent reached a link-local coordinator through (S3).
static FOUND: RwLock<Option<SocketAddr>> = RwLock::new(None);

/// The scoped address the last rung found, for `pool::http`.
pub fn found() -> Option<SocketAddr> {
    FOUND.read().ok().and_then(|f| *f)
}

/// Dial `FIRST_CONTACT_HOST` at `addr` from now on, in every client built after.
pub fn set_found(addr: SocketAddr) {
    if let Ok(mut f) = FOUND.write() {
        *f = Some(addr);
    }
}

/// `builder`, resolving `FIRST_CONTACT_HOST` to the scoped address when there
/// is one. Every client that talks to the pool is built through this, so a
/// coordinator reached over a cable alone is reached by all of them.
pub fn resolving(builder: reqwest::blocking::ClientBuilder) -> reqwest::blocking::ClientBuilder {
    match found() {
        Some(addr) => builder.resolve(FIRST_CONTACT_HOST, addr),
        None => builder,
    }
}

/// The scoped address `host` stands for on `port`, when it is the first-contact
/// name and something was found: a `SocketAddr` keeps the zone an `IpAddr` loses.
pub fn scoped(host: &str, port: u16) -> Option<SocketAddr> {
    let mut addr = (host == FIRST_CONTACT_HOST).then(found).flatten()?;
    addr.set_port(port);
    Some(addr)
}

fn query_socket() -> Option<UdpSocket> {
    let socket = Socket::new(Domain::IPV6, Type::DGRAM, Some(Protocol::UDP)).ok()?;
    socket.set_multicast_loop_v6(false).ok()?;
    socket.set_multicast_hops_v6(1).ok()?;
    socket.set_read_timeout(Some(PROBE_WAIT)).ok()?;
    socket.bind(&SocketAddrV6::new(Ipv6Addr::UNSPECIFIED, 0, 0, 0).into()).ok()?;
    Some(socket.into())
}

fn probe(
    group: Ipv6Addr,
    interfaces: &[(u32, String)],
    port: u16,
    query: &[u8],
    port_in_reply: impl Fn(&[u8]) -> Option<u16>,
) -> Option<String> {
    let socket = query_socket()?;
    let raw = socket2::SockRef::from(&socket);
    for (index, _) in interfaces {
        if raw.set_multicast_if_v6(*index).is_ok() {
            let target = SocketAddr::V6(SocketAddrV6::new(group, port, 0, *index));
            let _ = socket.send_to(query, target);
        }
    }
    let deadline = Instant::now() + PROBE_WAIT;
    let mut buf = [0u8; 1500];
    while Instant::now() < deadline {
        match socket.recv_from(&mut buf) {
            Ok((n, SocketAddr::V6(from))) if from.ip().is_unicast_link_local() => {
                let Some(port) = port_in_reply(&buf[..n]) else { continue };
                set_found(SocketAddr::V6(SocketAddrV6::new(*from.ip(), port, 0, from.scope_id())));
                return Some(format!("{FIRST_CONTACT_HOST}:{port}"));
            }
            Ok(_) => {}
            Err(e) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) => break,
            Err(_) => break,
        }
    }
    None
}

/// Ask only interfaces already classified as wired, and only link-local peers.
pub fn cable() -> Option<String> {
    let interfaces = netif::zones_from(&netif::locals());
    probe("ff02::1".parse().ok()?, &interfaces, PORT, CABLE_QUERY, cable_port)
}

/// Ask DNS-SD for `_dscp._tcp.local` on usable local interfaces: over IPv6,
/// and then over IPv4 for a network with IPv6 off, or an access point that
/// forwards only IPv4 multicast (S16).
pub fn mdns() -> Option<String> {
    let locals = netif::locals();
    let usable = || locals.iter().filter(|l| l.usable && matches!(l.kind, Kind::Wired | Kind::Wireless | Kind::Other));
    let interfaces: Vec<_> = usable()
        .filter(|l| l.addrs.iter().any(|a| a.is_ipv6() && netif::is_link_local(a)))
        .map(|l| (l.index, l.name.clone()))
        .collect();
    let query = mdns_query(MDNS_NAME)?;
    if let Some(found) = probe("ff02::fb".parse().ok()?, &interfaces, MDNS_PORT, &query, mdns_port) {
        return Some(found);
    }
    let v4: Vec<Ipv4Addr> = usable()
        .flat_map(|l| l.addrs.iter())
        .filter_map(|a| match a {
            IpAddr::V4(v4) if !v4.is_loopback() => Some(*v4),
            _ => None,
        })
        .collect();
    probe_v4(&v4, &query)
}

/// The IPv4 half of `mdns`: RFC 6762's 224.0.0.251, asked from each address.
/// The answer names a plain address, so it needs no scope as a link-local
/// IPv6 one does.
fn probe_v4(addrs: &[Ipv4Addr], query: &[u8]) -> Option<String> {
    if addrs.is_empty() {
        return None;
    }
    let socket = Socket::new(Domain::IPV4, Type::DGRAM, Some(Protocol::UDP)).ok()?;
    socket.set_multicast_loop_v4(false).ok()?;
    socket.set_multicast_ttl_v4(1).ok()?;
    socket.set_read_timeout(Some(PROBE_WAIT)).ok()?;
    socket.bind(&SocketAddrV4::new(Ipv4Addr::UNSPECIFIED, 0).into()).ok()?;
    let target = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::new(224, 0, 0, 251), MDNS_PORT));
    for addr in addrs {
        if socket.set_multicast_if_v4(addr).is_ok() {
            let _ = socket.send_to(query, &target.into());
        }
    }
    let socket: UdpSocket = socket.into();
    let deadline = Instant::now() + PROBE_WAIT;
    let mut buf = [0u8; 1500];
    while Instant::now() < deadline {
        match socket.recv_from(&mut buf) {
            Ok((n, SocketAddr::V4(from))) => {
                let Some(port) = mdns_port(&buf[..n]) else { continue };
                return Some(format!("{}:{port}", from.ip()));
            }
            Ok(_) => {}
            Err(_) => break,
        }
    }
    None
}

fn cable_port(data: &[u8]) -> Option<u16> {
    let port = data.strip_prefix(CABLE_REPLY)?.strip_prefix(b" ").unwrap_or_default();
    std::str::from_utf8(port).ok()?.trim().parse().ok().filter(|p| *p > 0)
}

fn mdns_query(name: &str) -> Option<Vec<u8>> {
    let mut out = vec![0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0];
    for part in name.split('.') {
        let bytes = part.as_bytes();
        out.push(u8::try_from(bytes.len()).ok()?);
        out.extend_from_slice(bytes);
    }
    // The root label, then type PTR and class IN with the unicast-response bit.
    out.extend_from_slice(&[0, 0, 12, 0x80, 1]);
    Some(out)
}

fn mdns_port(packet: &[u8]) -> Option<u16> {
    if packet.len() < 12 || packet[2] & 0x80 == 0 {
        return None;
    }
    let answers = u16::from_be_bytes([packet[6], packet[7]]);
    if answers == 0 {
        return None;
    }
    let mut offset = 12;
    let questions = u16::from_be_bytes([packet[4], packet[5]]);
    for _ in 0..questions {
        offset = skip_name(packet, offset)? + 4;
    }
    let records = usize::from(u16::from_be_bytes([packet[6], packet[7]]))
        + usize::from(u16::from_be_bytes([packet[8], packet[9]]))
        + usize::from(u16::from_be_bytes([packet[10], packet[11]]));
    for _ in 0..records {
        offset = skip_name(packet, offset)?;
        if packet.get(offset..offset + 2)? == [0, 33] {
            let len = usize::from(u16::from_be_bytes([*packet.get(offset + 8)?, *packet.get(offset + 9)?]));
            if len >= 6 {
                return Some(u16::from_be_bytes([*packet.get(offset + 14)?, *packet.get(offset + 15)?]));
            }
        }
        let len = usize::from(u16::from_be_bytes([*packet.get(offset + 8)?, *packet.get(offset + 9)?]));
        offset = offset.checked_add(10 + len)?;
    }
    None
}

fn skip_name(packet: &[u8], mut offset: usize) -> Option<usize> {
    loop {
        let len = *packet.get(offset)?;
        if len & 0xc0 == 0xc0 {
            return Some(offset + 2);
        }
        offset += 1;
        if len == 0 {
            return Some(offset);
        }
        offset = offset.checked_add(usize::from(len))?;
        if offset > packet.len() {
            return None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cable_messages_are_fixed_and_do_not_carry_an_invitation() {
        assert_eq!(CABLE_QUERY, b"DSCP-DISCOVER/1 cable");
        assert_eq!(CABLE_REPLY, b"DSCP-COORDINATOR/1");
        assert!(!CABLE_QUERY.windows(6).any(|w| w == b"GPU-"));
    }

    #[test]
    fn mdns_query_names_the_dscp_service_and_only_accepts_dns_answers() {
        let query = mdns_query(MDNS_NAME).unwrap();
        // Byte for byte what `daemon/first_contact.py` decodes: one question,
        // the name ending in the root label, PTR, IN with the unicast bit.
        let mut expected = vec![0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0];
        expected.extend_from_slice(b"\x05_dscp\x04_tcp\x05local\x00");
        expected.extend_from_slice(&[0, 12, 0x80, 1]);
        assert_eq!(query, expected);
        assert_eq!(mdns_port(&query), None);
        let mut answer = vec![0, 0, 0x84, 0, 0, 0, 0, 1, 0, 0, 0, 0];
        answer.extend_from_slice(&[0xc0, 0x0c, 0, 33, 0, 1, 0, 0, 0, 0, 0, 7, 0, 0, 0, 0, 0, 1, 0]);
        assert_eq!(mdns_port(&answer), Some(1));
    }
}
