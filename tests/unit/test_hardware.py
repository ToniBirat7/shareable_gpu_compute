"""Tests for daemon/node/hardware.py."""

from daemon.node.hardware import HardwareProfile, get_hardware_profile


def test_profile_has_required_fields():
    profile = get_hardware_profile()
    assert isinstance(profile, HardwareProfile)
    assert profile.gpu_name  # non-empty string
    assert isinstance(profile.vram_total_gb, float)
    assert isinstance(profile.vram_free_gb, float)
    assert isinstance(profile.cpu_cores, int)
    assert profile.cpu_cores >= 1
    assert isinstance(profile.ram_total_gb, float)
    assert profile.ram_total_gb > 0


def test_vram_free_lte_total():
    profile = get_hardware_profile()
    assert profile.vram_free_gb <= profile.vram_total_gb


def test_gpu_utilization_range():
    profile = get_hardware_profile()
    assert 0.0 <= profile.gpu_utilization_pct <= 100.0


def test_cpu_only_node_graceful():
    """If GPUtil returns no GPUs and torch is absent, profile is CPU-only."""
    import sys
    import types
    import unittest.mock as mock

    # Stub out torch so this test runs in the CPU-only test image (no torch installed).
    fake_cuda = types.SimpleNamespace(is_available=lambda: False)
    fake_torch = types.SimpleNamespace(cuda=fake_cuda, version=types.SimpleNamespace(cuda=None))
    # GPUtil stubbed as a module rather than patched as an attribute: it imports
    # `distutils`, which Python 3.12 removed, so on a current interpreter the
    # real module cannot be imported for `mock.patch` to reach into.
    fake_gputil = types.SimpleNamespace(getGPUs=lambda: [])
    with (
        mock.patch.dict(sys.modules, {"torch": fake_torch, "GPUtil": fake_gputil}),
        mock.patch("daemon.node.hardware.psutil") as mp,
    ):
        mp.cpu_count.return_value = 4
        mp.virtual_memory.return_value = mock.MagicMock(
            total=16_000_000_000, available=8_000_000_000
        )
        profile = get_hardware_profile()
        assert profile.gpu_name == "CPU-only"
        assert profile.vram_total_gb == 0.0
        assert profile.vram_free_gb == 0.0
