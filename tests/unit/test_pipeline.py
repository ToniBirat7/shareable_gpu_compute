"""Tests for daemon/scheduler/pipeline.py."""

import pytest

from daemon.scheduler.pipeline import LayerAllocation, allocate_layers, build_pipeline


def _node(node_id: str, vram_gb: float) -> dict:
    return {"node_id": node_id, "vram_free_gb": vram_gb}


def test_two_node_allocation():
    # 0.6 GB each, 0.05 GB/layer → max 12 layers per node; 22 total forces both nodes
    nodes = [_node("A", 0.6), _node("B", 0.6)]
    allocs = allocate_layers(22, nodes, bytes_per_layer_gb=0.05)
    assert sum(a.layer_end - a.layer_start for a in allocs) == 22
    assert {a.node_id for a in allocs} == {"A", "B"}


def test_single_node_fallback():
    nodes = [_node("A", 5.5)]
    allocs = allocate_layers(22, nodes, bytes_per_layer_gb=0.05)
    assert len(allocs) == 1
    assert allocs[0].layer_end == 22


def test_insufficient_vram_raises():
    nodes = [_node("A", 0.2)]
    with pytest.raises(ValueError, match="Insufficient VRAM"):
        allocate_layers(22, nodes, bytes_per_layer_gb=0.5)


def test_layers_contiguous():
    nodes = [_node("A", 3.0), _node("B", 3.0), _node("C", 3.0)]
    allocs = allocate_layers(30, nodes, bytes_per_layer_gb=0.1)
    cursor = 0
    for a in allocs:
        assert a.layer_start == cursor
        cursor = a.layer_end
    assert cursor == 30


def test_build_pipeline_ordering():
    allocs = [
        LayerAllocation("A", 0, 11, 0.55),
        LayerAllocation("B", 11, 22, 0.55),
    ]
    pipeline = build_pipeline(allocs)
    assert pipeline[0] == ("A", (0, 11))
    assert pipeline[1] == ("B", (11, 22))
