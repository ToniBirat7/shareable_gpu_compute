"""What `netns_switch --train` leaves behind, without the namespaces."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "ops"))

import netns_switch  # noqa: E402


def test_a_finished_run_keeps_its_logs_and_loses_its_shards_but_not_what_it_links(tmp_path):
    shared = tmp_path / "shared"
    shared.mkdir()
    (shared / "model.safetensors").write_bytes(b"w" * 100)
    run = tmp_path / "run"
    (run / "home-g0" / "adapters").mkdir(parents=True)
    (run / "home-g0" / "adapters" / "j-resume.safetensors").write_bytes(b"x" * 40)
    (run / "shards").mkdir()
    (run / "shards" / "sync-g0.safetensors").write_bytes(b"y" * 60)
    (run / "worker-g0.log").write_text("applied among 2 in 1.0s")
    (run / "home-g0" / "runtime").symlink_to(shared)
    (run / "linked.safetensors").symlink_to(shared / "model.safetensors")

    assert netns_switch.shed(run) == 100
    assert not (run / "shards" / "sync-g0.safetensors").exists()
    assert not (run / "home-g0" / "adapters" / "j-resume.safetensors").exists()
    assert (run / "worker-g0.log").exists()
    assert (shared / "model.safetensors").stat().st_size == 100
    assert (run / "linked.safetensors").is_symlink()
