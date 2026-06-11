"""DHT peer discovery and capability advertisement via Hivemind."""
from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

from daemon.node.hardware import HardwareProfile, get_hardware_profile

logger = logging.getLogger(__name__)

_CAPABILITY_TTL = 60  # seconds
_HEARTBEAT_INTERVAL = 30  # seconds
_DEFAULT_NETWORK_ID = "dscp-mainnet"


def _caps_key(node_id: str, network_id: str = _DEFAULT_NETWORK_ID) -> str:
    """DHT key for a node's capability record. Scoped by network_id for isolation."""
    return f"{network_id}:node:{node_id}:caps"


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
) -> Any:
    import hivemind  # lazy: only needed when GPU stack is installed

    host_maddrs = [
        f"/ip4/0.0.0.0/tcp/{port}",
        f"/ip4/0.0.0.0/udp/{port}/quic",
    ]
    dht = hivemind.DHT(
        initial_peers=initial_peers or [],
        host_maddrs=host_maddrs,
        use_auto_relay=True,
        client_mode=(role == "peer"),
        start=True,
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

    payload: dict[str, Any] = {
        "node_id": node_id,
        "api_url": api_url,
        **profile.model_dump(),
    }
    key = _caps_key(node_id, network_id)
    expiry = hivemind.get_dht_time() + _CAPABILITY_TTL
    await asyncio.get_event_loop().run_in_executor(
        None,
        lambda: dht.store(key=key, value=json.dumps(payload), expiration_time=expiry),
    )


async def discover_peers(
    dht: Any,
    trusted_peers: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Return capability records visible in the DHT (best-effort).

    Returns raw multiaddrs for now; capability records (node_id, api_url,
    vram_free_gb) require knowing the peer's DSCP node_id in advance.
    Sprint 7 will add proper DHT directory-based discovery.
    """
    results: list[dict[str, Any]] = []
    try:
        peers_info = dht.get_visible_maddrs()
        for addr in peers_info:
            results.append({"multiaddr": str(addr)})
    except Exception as exc:
        logger.warning("discover_peers error: %s", exc)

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
            return json.loads(value)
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
