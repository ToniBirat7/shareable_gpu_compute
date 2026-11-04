"""Pipeline parallelism: allocate model layers across available nodes."""

from __future__ import annotations

from dataclasses import dataclass

from daemon.utils.plural import counted


@dataclass
class LayerAllocation:
    node_id: str
    layer_start: int
    layer_end: int
    vram_required_gb: float


def allocate_layers(
    total_layers: int,
    nodes: list[dict[str, object]],
    bytes_per_layer_gb: float,
) -> list[LayerAllocation]:
    """Greedy VRAM-aware layer allocation.

    Nodes with more free VRAM receive more layers. Raises ValueError if
    the cluster lacks sufficient VRAM to cover all layers.
    """
    nodes_sorted = sorted(nodes, key=lambda n: float(str(n["vram_free_gb"])), reverse=True)
    allocations: list[LayerAllocation] = []
    cursor = 0

    for node in nodes_sorted:
        if cursor >= total_layers:
            break
        free_gb = float(str(node["vram_free_gb"]))
        max_layers = int(free_gb / bytes_per_layer_gb) if bytes_per_layer_gb > 0 else total_layers
        end = min(cursor + max_layers, total_layers)
        if end <= cursor:
            continue
        allocations.append(
            LayerAllocation(
                node_id=str(node["node_id"]),
                layer_start=cursor,
                layer_end=end,
                vram_required_gb=round((end - cursor) * bytes_per_layer_gb, 3),
            )
        )
        cursor = end

    if cursor < total_layers:
        raise ValueError(
            f"Insufficient VRAM across {counted(len(nodes), 'node')}: "
            f"covered {cursor}/{total_layers} layers."
        )

    return allocations


def build_pipeline(allocations: list[LayerAllocation]) -> list[tuple[str, tuple[int, int]]]:
    """Return ordered (node_id, (layer_start, layer_end)) for sequential inference routing."""
    return [(a.node_id, (a.layer_start, a.layer_end)) for a in allocations]
