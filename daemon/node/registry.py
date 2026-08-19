"""DHT peer discovery and capability advertisement via Hivemind."""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

from daemon.node.hardware import HardwareProfile, get_hardware_profile

logger = logging.getLogger(__name__)

_CAPABILITY_TTL = 60  # seconds
_DIRECTORY_TTL = 90  # seconds — outlives capability TTL to tolerate missed heartbeats
_HEARTBEAT_INTERVAL = 30  # seconds
_DEFAULT_NETWORK_ID = "dscp-mainnet"


def _caps_key(node_id: str, network_id: str = _DEFAULT_NETWORK_ID) -> str:
    """DHT key for a node's capability record. Scoped by network_id for isolation."""
    return f"{network_id}:node:{node_id}:caps"


def _directory_key(network_id: str = _DEFAULT_NETWORK_ID) -> str:
    """Well-known DHT key listing all active node_ids in this network."""
    return f"{network_id}:directory"


def filter_trusted(
    peers: list[dict[str, Any]],
    trusted_peers: list[str],
) -> list[dict[str, Any]]:
    """Return only peers whose node_id appears in trusted_peers.

    When trusted_peers is empty every peer is allowed (open network).
    """
    if not trusted_peers:
        return peers
    allowed = set(trusted_peers)
    return [p for p in peers if p.get("node_id") in allowed]


async def create_dht_node(
    initial_peers: list[str],
    port: int = 31337,
    role: str = "bootstrap",
    identity_path: str | None = None,
) -> Any:
    import hivemind  # lazy: only needed when GPU stack is installed

    host_maddrs = [
        f"/ip4/0.0.0.0/tcp/{port}",
        f"/ip4/0.0.0.0/udp/{port}/quic",
    ]
    # A persisted identity keeps PeerID stable across restarts so a
    # /p2p/<PeerID> bootstrap multiaddr stays valid.
    extra: dict[str, Any] = {}
    if identity_path:
        extra["identity_path"] = identity_path
    dht = hivemind.DHT(
        initial_peers=initial_peers or [],
        host_maddrs=host_maddrs,
        use_auto_relay=True,
        client_mode=(role == "peer"),
        start=True,
        **extra,
    )
    logger.info("DHT started. Peer ID: %s", dht.peer_id)
    logger.info("Visible multiaddrs: %s", dht.get_visible_maddrs())
    return dht


async def advertise_capabilities(
    dht: Any,
    node_id: str,
    profile: HardwareProfile,
    network_id: str = _DEFAULT_NETWORK_ID,
    api_url: str = "",
) -> None:
    import hivemind  # lazy

    loop = asyncio.get_event_loop()
    now = hivemind.get_dht_time()

    # Write per-node capability record
    payload: dict[str, Any] = {
        "node_id": node_id,
        "api_url": api_url,
        **profile.model_dump(),
    }
    caps_key = _caps_key(node_id, network_id)
    caps_expiry = now + _CAPABILITY_TTL
    await loop.run_in_executor(
        None,
        lambda: dht.store(key=caps_key, value=json.dumps(payload), expiration_time=caps_expiry),
    )

    # Update network directory (best-effort; races are benign for Phase 1)
    dir_key = _directory_key(network_id)
    dir_expiry = now + _DIRECTORY_TTL
    dir_result = await loop.run_in_executor(None, lambda: dht.get(dir_key))
    entries: list[dict[str, str]] = []
    if dir_result is not None:
        try:
            entries = json.loads(dir_result[0])
        except Exception:
            entries = []
    entries = [e for e in entries if e.get("node_id") != node_id]
    entries.append({"node_id": node_id, "api_url": api_url})
    await loop.run_in_executor(
        None,
        lambda: dht.store(key=dir_key, value=json.dumps(entries), expiration_time=dir_expiry),
    )


async def discover_peers(
    dht: Any,
    trusted_peers: list[str] | None = None,
    network_id: str = _DEFAULT_NETWORK_ID,
) -> list[dict[str, Any]]:
    """Return capability records for peers in this network (best-effort).

    Reads the DHT directory to enumerate node_ids, then fetches each
    node's capability record (node_id, api_url, vram_free_gb, ...).
    Falls back to raw multiaddrs if the directory is empty.
    """
    loop = asyncio.get_event_loop()
    results: list[dict[str, Any]] = []

    # Try directory-based discovery
    try:
        dir_key = _directory_key(network_id)
        dir_result = await loop.run_in_executor(None, lambda: dht.get(dir_key))
        if dir_result is not None:
            entries: list[dict[str, str]] = json.loads(dir_result[0])
            for entry in entries:
                nid = entry.get("node_id", "")
                caps = await get_peer_capabilities(dht, nid, network_id)
                if caps:
                    results.append(caps)
                elif entry.get("api_url"):
                    results.append(entry)
    except Exception as exc:
        logger.warning("discover_peers (directory) error: %s", exc)

    # Fallback: visible multiaddrs (no capability data, useful for /peers display)
    if not results:
        try:
            for addr in dht.get_visible_maddrs():
                results.append({"multiaddr": str(addr)})
        except Exception as exc:
            logger.warning("discover_peers (maddrs fallback) error: %s", exc)

    if trusted_peers is not None:
        results = filter_trusted(results, trusted_peers)
    return results


async def get_peer_capabilities(
    dht: Any,
    node_id: str,
    network_id: str = _DEFAULT_NETWORK_ID,
) -> dict[str, Any] | None:
    """Fetch a specific peer's capability record by DSCP node_id."""
    try:
        key = _caps_key(node_id, network_id)
        result = await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: dht.get(key),
        )
        if result is not None:
            value, _ = result
            return dict(json.loads(value))
    except Exception as exc:
        logger.warning("get_peer_capabilities(%s) error: %s", node_id, exc)
    return None


async def heartbeat_loop(
    dht: Any,
    node_id: str,
    network_id: str = _DEFAULT_NETWORK_ID,
    api_url: str = "",
) -> None:
    profile = get_hardware_profile()
    while True:
        try:
            await advertise_capabilities(
                dht, node_id, profile, network_id=network_id, api_url=api_url
            )
            logger.debug("Capability heartbeat sent for node %s", node_id)
        except Exception as exc:
            logger.warning("Heartbeat failed: %s", exc)
        await asyncio.sleep(_HEARTBEAT_INTERVAL)
