"""Which of the coordinator's addresses a join link carries (S17)."""

from __future__ import annotations

import json
import re
import socket
from pathlib import Path
from types import SimpleNamespace

import psutil

from daemon.models import pool

ROOT = Path(__file__).resolve().parents[2]


def nic(*v4: str) -> list[SimpleNamespace]:
    return [SimpleNamespace(family=socket.AF_INET, address=a) for a in v4]


def test_a_coordinator_running_vms_or_containers_keeps_its_lan_address_on_the_link(monkeypatch):
    """The link carries six addresses, and skipped fewer virtual interfaces
    than the worker does: on a coordinator running VirtualBox, VMware, LXD or
    podman the LAN address fell off the link behind theirs, each dead one
    costing a joining machine 4 s (S17)."""
    monkeypatch.setattr(psutil, "net_if_addrs", lambda: {
        "vboxnet0": nic("192.168.56.1"), "vmnet8": nic("172.16.10.1"),
        "lxdbr0": nic("10.10.0.1"), "lxcbr0": nic("10.0.3.1"),
        "podman0": nic("10.88.0.1"), "cali1234": nic("10.244.0.1"),
        "kube-bridge": nic("10.32.0.1"), "tap0": nic("10.8.0.1"),
        "docker0": nic("172.17.0.1"), "enp3s0": nic("192.168.1.20"),
        "tailscale0": nic("100.64.0.7"),
    })
    assert pool.dialable_addresses() == ["192.168.1.20", "100.64.0.7"]


def test_the_link_and_the_worker_skip_the_same_interfaces():
    """One list, read by both: kept in two places, it had drifted."""
    shared = json.loads((ROOT / "daemon" / "interfaces.json").read_text())["virtual"]
    netif = (ROOT / "worker" / "src" / "netif.rs").read_text()
    assert 'include_str!("../../daemon/interfaces.json")' in netif
    assert not re.search(r'"vboxnet"', netif.split("#[cfg(test)]")[0]), "no second copy in Rust"
    assert set(shared) <= set(pool._LOCAL_ONLY)
