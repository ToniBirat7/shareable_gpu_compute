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
) -> None:
    import hivemind  # lazy

    payload: dict[str, Any] = {
        "node_id": node_id,
        **profile.model_dump(),
    }
    key = f"dscp:node:{node_id}:caps"
    expiry = hivemind.get_dht_time() + _CAPABILITY_TTL
    await asyncio.get_event_loop().run_in_executor(
        None,
        lambda: dht.store(key=key, value=json.dumps(payload), expiration_time=expiry),
    )


async def discover_peers(dht: hivemind.DHT) -> list[dict[str, Any]]:
    """Return all capability records visible in the DHT (best-effort)."""
    results: list[dict[str, Any]] = []
    try:
        # Hivemind DHT does not expose a global scan; we collect from routing table.
        peers_info = dht.get_visible_maddrs()
        for addr in peers_info:
            results.append({"multiaddr": str(addr)})
    except Exception as exc:
        logger.warning("discover_peers error: %s", exc)
    return results


async def heartbeat_loop(dht: hivemind.DHT, node_id: str) -> None:
    profile = get_hardware_profile()
    while True:
        try:
            await advertise_capabilities(dht, node_id, profile)
            logger.debug("Capability heartbeat sent for node %s", node_id)
        except Exception as exc:
            logger.warning("Heartbeat failed: %s", exc)
        await asyncio.sleep(_HEARTBEAT_INTERVAL)
