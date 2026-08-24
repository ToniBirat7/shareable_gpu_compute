#!/usr/bin/env python3
"""Spike 1: can two machines on this network actually talk, and how well?

Answers the questions that gate D7 (QUIC vs TCP) and D8 (relay-first mesh):

  1. Can peers open a TCP socket to each other at all, or does the access point
     enforce client isolation? This is the go/no-go for direct peer-to-peer.
  2. Does UDP get through? QUIC rides UDP/443, so if UDP is blocked or heavily
     throttled, the QUIC control plane needs a tunnel.
  3. Does UDP broadcast reach the other machine? If not, mDNS-style discovery is
     dead here, which is what we already assume in D8.
  4. What is the round-trip latency and, more importantly, its jitter? Pipeline
     bubbles are driven by the tail, not the median.
  5. What is real throughput at our actual payload sizes: 8 KB (decode
     activation) up to 33.6 MB (training forward+backward at seq=2048)?

Stdlib only. No pip install. Python 3.8+.

    machine A:   python3 spike1_netcheck.py server
    machine B:   python3 spike1_netcheck.py client <A-ip>

Writes spike1-result-<role>.json next to itself. Send both files back.
"""

from __future__ import annotations

import contextlib
import json
import platform
import socket
import statistics
import struct
import sys
import time

PORT_TCP = 47600
PORT_UDP = 47601
PORT_BCAST = 47602

# Payload sizes that matter, from docs/research/FEASIBILITY_REALITY_CHECK.md
PAYLOADS = [
    ("decode activation (seq=1)", 8 * 1024),
    ("small", 1 * 1024 * 1024),
    ("training fwd (seq=2048, h=4096, bf16)", 16_777_216),
    ("training fwd+bwd", 33_554_432),
]
LATENCY_SAMPLES = 200
SUSTAINED_SECONDS = 20


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(min(65536, n - len(buf)))
        if not chunk:
            raise ConnectionError(f"peer closed after {len(buf)}/{n} bytes")
        buf.extend(chunk)
    return bytes(buf)


def _host_info() -> dict:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        local_ip = s.getsockname()[0]
        s.close()
    except Exception:
        local_ip = "unknown"
    return {
        "hostname": socket.gethostname(),
        "local_ip": local_ip,
        "os": platform.system(),
        "os_release": platform.release(),
        "python": platform.python_version(),
    }


# ─────────────────────────── server ───────────────────────────


def run_server() -> dict:
    info = _host_info()
    print("=" * 62)
    print("SPIKE 1 — SERVER")
    print("=" * 62)
    print(f"  host   : {info['hostname']}  ({info['os']})")
    print(f"  address: {info['local_ip']}")
    print()
    print("  Tell your friend to run, on the OTHER machine:")
    print(f"      python3 spike1_netcheck.py client {info['local_ip']}")
    print()
    print("  Waiting... (ctrl-c to stop)")
    print()

    udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    udp.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    udp.bind(("0.0.0.0", PORT_UDP))
    udp.setblocking(False)

    bcast = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    bcast.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    bcast.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
    bcast.bind(("0.0.0.0", PORT_BCAST))
    bcast.setblocking(False)

    tcp = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    tcp.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    tcp.bind(("0.0.0.0", PORT_TCP))
    tcp.listen(4)
    tcp.settimeout(1.0)

    udp_seen = 0
    bcast_seen = 0
    result = {"role": "server", "host": info, "udp_datagrams_received": 0,
              "broadcast_datagrams_received": 0}

    try:
        while True:
            # drain UDP / broadcast probes
            for s, counter_name in ((udp, "udp"), (bcast, "bcast")):
                while True:
                    try:
                        data, addr = s.recvfrom(2048)
                    except (BlockingIOError, OSError):
                        break
                    if counter_name == "udp":
                        udp_seen += 1
                        with contextlib.suppress(OSError):
                            s.sendto(b"pong" + data[4:], addr)
                    else:
                        bcast_seen += 1
                        print(f"  [broadcast] datagram from {addr[0]}")

            try:
                conn, addr = tcp.accept()
            except TimeoutError:
                continue

            print(f"  [tcp] connection from {addr[0]}:{addr[1]}")
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            try:
                _serve_session(conn)
            except Exception as exc:
                print(f"  [tcp] session ended: {exc}")
            finally:
                conn.close()
            print("  [tcp] session complete\n  Waiting for more... (ctrl-c to stop)\n")
            result["udp_datagrams_received"] = udp_seen
            result["broadcast_datagrams_received"] = bcast_seen
            _write(result, "server")
    except KeyboardInterrupt:
        print("\n  stopped.")
    finally:
        result["udp_datagrams_received"] = udp_seen
        result["broadcast_datagrams_received"] = bcast_seen
        tcp.close()
        udp.close()
        bcast.close()
    return result


def _serve_session(conn: socket.socket) -> None:
    """Echo protocol. Each request: 1-byte op, then payload."""
    while True:
        head = conn.recv(1)
        if not head:
            return
        op = head[0]
        if op == 0:  # ping: echo 8 bytes
            conn.sendall(_recv_exact(conn, 8))
        elif op == 1:  # upload: receive N bytes, ack
            n = struct.unpack("!Q", _recv_exact(conn, 8))[0]
            _recv_exact(conn, n)
            conn.sendall(b"\x01")
        elif op == 2:  # download: send N bytes
            n = struct.unpack("!Q", _recv_exact(conn, 8))[0]
            block = b"\xa5" * 65536
            sent = 0
            while sent < n:
                m = min(65536, n - sent)
                conn.sendall(block[:m])
                sent += m
        elif op == 3:  # done
            return


# ─────────────────────────── client ───────────────────────────


def run_client(server_ip: str) -> dict:
    info = _host_info()
    print("=" * 62)
    print("SPIKE 1 — CLIENT")
    print("=" * 62)
    print(f"  host   : {info['hostname']}  ({info['os']})")
    print(f"  address: {info['local_ip']}")
    print(f"  target : {server_ip}")
    print()

    result: dict = {"role": "client", "host": info, "server_ip": server_ip}

    same_subnet = _same_24(info["local_ip"], server_ip)
    is_private = _is_private(server_ip)
    result["same_/24_subnet"] = same_subnet
    result["target_is_private_ip"] = is_private
    print(f"  same /24 subnet: {same_subnet}")
    if not is_private:
        print()
        print("  " + "!" * 58)
        print("  WARNING: the target is a PUBLIC internet address, not a local peer.")
        print("  Spike 1 measures whether two machines on the SAME Wi-Fi can reach")
        print("  each other. A result against a public host does not answer that,")
        print("  and must not be recorded as an AP-isolation finding.")
        print("  Use your friend's local address instead (192.168.x.x / 10.x.x.x).")
        print("  " + "!" * 58)
    elif not same_subnet:
        print("  NOTE: private address but a different /24. Confirm you are both on")
        print("        the same SSID and not on a guest network or hotspot.")
    print()

    # ---- 1. TCP reachability: THE question ----
    print("  [1/5] TCP reachability (the AP-isolation test)")
    t0 = time.time()
    try:
        sock = socket.create_connection((server_ip, PORT_TCP), timeout=10)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        result["tcp_connect"] = True
        result["tcp_connect_ms"] = round((time.time() - t0) * 1000, 2)
        print(f"        CONNECTED in {result['tcp_connect_ms']} ms")
    except Exception as exc:
        result["tcp_connect"] = False
        result["tcp_connect_error"] = str(exc)
        print(f"        FAILED: {exc}")
        print()
        print("  Could not connect. There are FOUR causes and they are NOT equivalent.")
        print("  Rule them out in this order before concluding anything:")
        print()
        print("    1. No server running on the target. Most common by far.")
        print("       On the other machine: python3 spike1_netcheck.py server")
        print("       It must print 'SPIKE 1 - SERVER' and sit waiting.")
        print("    2. Host firewall on the server machine dropping inbound.")
        print("       Windows Defender does this silently. See docs/spikes/SPIKE1_RUNBOOK.md.")
        print("    3. Target is not on your local network (see the subnet warning above).")
        print("    4. AP / client isolation - the network blocks peer traffic.")
        print()
        print("  >>> Only conclude (4) after the SAME test fails in BOTH directions")
        print("  >>> with a confirmed-running server and the firewall allowed.")
        _udp_probe(server_ip, result)
        _broadcast_probe(result)
        _write(result, "client")
        return result
    print()

    # ---- 2. latency + jitter ----
    print(f"  [2/5] Round-trip latency, {LATENCY_SAMPLES} samples")
    rtts = []
    for _ in range(LATENCY_SAMPLES):
        payload = struct.pack("!Q", time.perf_counter_ns() & 0xFFFFFFFFFFFFFFFF)
        t = time.perf_counter()
        sock.sendall(b"\x00" + payload)
        _recv_exact(sock, 8)
        rtts.append((time.perf_counter() - t) * 1000)
        time.sleep(0.005)
    rtts.sort()
    lat = {
        "min_ms": round(rtts[0], 3),
        "p50_ms": round(statistics.median(rtts), 3),
        "p95_ms": round(rtts[int(len(rtts) * 0.95)], 3),
        "p99_ms": round(rtts[int(len(rtts) * 0.99)], 3),
        "max_ms": round(rtts[-1], 3),
        "stdev_ms": round(statistics.stdev(rtts), 3),
    }
    result["latency"] = lat
    print(f"        p50 {lat['p50_ms']:.2f} ms | p95 {lat['p95_ms']:.2f} | "
          f"p99 {lat['p99_ms']:.2f} | max {lat['max_ms']:.2f} | sd {lat['stdev_ms']:.2f}")
    print(f"        jitter ratio (max/p50): {lat['max_ms']/max(lat['p50_ms'],0.001):.1f}x")
    print()

    # ---- 3. throughput at real payload sizes ----
    print("  [3/5] Throughput at real activation sizes")
    tput = {}
    for label, nbytes in PAYLOADS:
        up = _timed_upload(sock, nbytes)
        down = _timed_download(sock, nbytes)
        tput[label] = {
            "bytes": nbytes,
            "upload_s": round(up, 4), "upload_MBps": round(nbytes / up / 1e6, 2),
            "download_s": round(down, 4), "download_MBps": round(nbytes / down / 1e6, 2),
        }
        print(f"        {label:42s} up {nbytes/up/1e6:7.2f} MB/s ({up:.3f}s)  "
              f"down {nbytes/down/1e6:7.2f} MB/s ({down:.3f}s)")
    result["throughput"] = tput
    print()

    # ---- 4. sustained stability ----
    print(f"  [4/5] Sustained transfer, {SUSTAINED_SECONDS}s (does Wi-Fi degrade?)")
    chunk = 4 * 1024 * 1024
    samples, t_end = [], time.time() + SUSTAINED_SECONDS
    while time.time() < t_end:
        samples.append(chunk / _timed_upload(sock, chunk) / 1e6)
    if samples:
        result["sustained"] = {
            "samples": len(samples),
            "first_MBps": round(samples[0], 2),
            "last_MBps": round(samples[-1], 2),
            "min_MBps": round(min(samples), 2),
            "max_MBps": round(max(samples), 2),
            "mean_MBps": round(statistics.mean(samples), 2),
            "stdev_MBps": round(statistics.stdev(samples), 2) if len(samples) > 1 else 0.0,
        }
        su = result["sustained"]
        print(f"        mean {su['mean_MBps']:.2f} MB/s | min {su['min_MBps']:.2f} | "
              f"max {su['max_MBps']:.2f} | sd {su['stdev_MBps']:.2f}")
    print()

    try:
        sock.sendall(b"\x03")
        sock.close()
    except Exception:
        pass

    # ---- 5. UDP + broadcast ----
    print("  [5/5] UDP reachability (QUIC precondition) and broadcast discovery")
    _udp_probe(server_ip, result)
    _broadcast_probe(result)
    print()

    _summarise(result)
    _write(result, "client")
    return result


def _timed_upload(sock: socket.socket, n: int) -> float:
    block = b"\x5a" * 65536
    t = time.perf_counter()
    sock.sendall(b"\x01" + struct.pack("!Q", n))
    sent = 0
    while sent < n:
        m = min(65536, n - sent)
        sock.sendall(block[:m])
        sent += m
    _recv_exact(sock, 1)
    return max(time.perf_counter() - t, 1e-9)


def _timed_download(sock: socket.socket, n: int) -> float:
    t = time.perf_counter()
    sock.sendall(b"\x02" + struct.pack("!Q", n))
    _recv_exact(sock, n)
    return max(time.perf_counter() - t, 1e-9)


def _udp_probe(server_ip: str, result: dict) -> None:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.settimeout(3.0)
    got = 0
    for i in range(20):
        try:
            s.sendto(b"ping" + struct.pack("!I", i), (server_ip, PORT_UDP))
        except OSError:
            break
    t_end = time.time() + 3.0
    while time.time() < t_end:
        try:
            s.recvfrom(2048)
            got += 1
        except (TimeoutError, OSError):
            break
    s.close()
    result["udp_sent"] = 20
    result["udp_replies"] = got
    result["udp_works"] = got > 0
    print(f"        UDP: {got}/20 replies -> {'works' if got else 'BLOCKED or filtered'}")


def _broadcast_probe(result: dict) -> None:
    """Send to both the global and subnet-directed broadcast addresses.

    Many networks drop 255.255.255.255 but forward subnet-directed broadcast, so
    trying only the former would understate what discovery could do here.
    """
    local = result.get("host", {}).get("local_ip", "")
    targets = ["255.255.255.255"]
    if local and local != "unknown" and "." in local:
        targets.append(local.rsplit(".", 1)[0] + ".255")

    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
    sent, errs = 0, []
    for tgt in targets:
        for _ in range(5):
            try:
                s.sendto(b"dscp-discover", (tgt, PORT_BCAST))
                sent += 1
            except OSError as exc:
                errs.append(f"{tgt}: {exc}")
                break
    s.close()
    result["broadcast_sent"] = sent
    result["broadcast_targets"] = targets
    if errs:
        result["broadcast_errors"] = errs
    print(f"        broadcast: {sent} datagrams sent to {', '.join(targets)}")
    print("                   -> check the SERVER window for '[broadcast] datagram from ...'")


def _is_private(ip: str) -> bool:
    """RFC1918 / loopback / link-local. Spike 1 is a local-network test."""
    try:
        o = [int(x) for x in ip.split(".")]
    except Exception:
        return False
    if len(o) != 4:
        return False
    return (o[0] == 10 or o[0] == 127 or (o[0] == 172 and 16 <= o[1] <= 31)
            or (o[0] == 192 and o[1] == 168) or (o[0] == 169 and o[1] == 254))


def _same_24(a: str, b: str) -> bool:
    try:
        return a.rsplit(".", 1)[0] == b.rsplit(".", 1)[0]
    except Exception:
        return False


def _summarise(r: dict) -> None:
    print("=" * 62)
    print("VERDICT")
    print("=" * 62)
    lat = r.get("latency", {})
    tp = r.get("throughput", {}).get("training fwd+bwd", {})
    print(f"  Direct TCP peer-to-peer : {'YES' if r.get('tcp_connect') else 'NO'}")
    print(f"  UDP (QUIC precondition) : {'YES' if r.get('udp_works') else 'NO / filtered'}")
    if lat:
        jr = lat["max_ms"] / max(lat["p50_ms"], 0.001)
        print(f"  Latency p50 / p99 / max : {lat['p50_ms']:.1f} / {lat['p99_ms']:.1f} / {lat['max_ms']:.1f} ms")
        print(f"  Jitter ratio            : {jr:.1f}x  ({'concerning' if jr > 10 else 'acceptable'})")
    if tp:
        up = tp["upload_MBps"]
        print(f"  33.6 MB activation      : {tp['upload_s']:.2f} s up ({up:.1f} MB/s)")
        print("  Doc estimate was 0.67 s at ~400 Mbps effective.")
        print(f"    -> {'FASTER than' if tp['upload_s'] < 0.67 else 'SLOWER than'} the planning assumption.")
    print()
    print("  Send both spike1-result-*.json files back for analysis.")


def _write(result: dict, role: str) -> None:
    path = f"spike1-result-{role}.json"
    with open(path, "w") as fh:
        json.dump(result, fh, indent=2)
    print(f"  wrote {path}")


def main() -> None:
    # unbuffered output: the server operator must see events as they happen
    with contextlib.suppress(Exception):
        sys.stdout.reconfigure(line_buffering=True)
    if len(sys.argv) < 2 or sys.argv[1] not in ("server", "client"):
        print(__doc__)
        print("ERROR: no mode given. This script does nothing without 'server' or 'client'.")
        print()
        print("  On the machine that HOSTS:    python3 spike1_netcheck.py server")
        print("  On the machine that TESTS:    python3 spike1_netcheck.py client <ip>")
        print()
        print("  Note: piping over ssh ('python3 -') passes NO arguments, so it lands")
        print("  here and exits without ever starting a server. Copy the file across")
        print("  and run it with an explicit mode instead.")
        sys.exit(1)
    if sys.argv[1] == "server":
        run_server()
    else:
        if len(sys.argv) < 3:
            print("usage: python3 spike1_netcheck.py client <server-ip>")
            sys.exit(1)
        run_client(sys.argv[2])


if __name__ == "__main__":
    main()
