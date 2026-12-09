"""O16 (3.3): the simulated SparseLoCo arm in the trainer (arXiv:2508.15706)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch", reason="run with ./scripts/ops/test.sh --torch")
pytest.importorskip("safetensors")

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "worker"))

import trainer  # noqa: E402


def test_each_chunk_sends_its_top_k_at_two_magnitudes_with_their_signs():
    torch.manual_seed(0)
    e = torch.randn(3 * trainer.SLOCO_CHUNK + 100)
    sent = trainer._sloco_compress(e, 128)
    for c in range(4):
        part = sent[c * trainer.SLOCO_CHUNK:(c + 1) * trainer.SLOCO_CHUNK]
        nz = part != 0
        assert int(nz.sum()) == min(128, part.numel())
        assert len(set(part[nz].abs().tolist())) <= 2
        assert torch.equal(torch.sign(part[nz]), torch.sign(e[c * trainer.SLOCO_CHUNK:][: part.numel()][nz]))


def test_what_is_held_back_is_sent_later(tmp_path, monkeypatch):
    """Error feedback: a change too small to be picked at first goes out once it
    has accumulated, and the base plus everything sent approaches the weights."""
    from safetensors.torch import save_file

    monkeypatch.setenv("DSCP_SIM_SPARSELOCO", "0.0312")
    monkeypatch.setattr(trainer, "_sloco", {"base": {}, "err": {}})
    monkeypatch.setattr(trainer, "SLOCO_BETA", 1.0)
    torch.manual_seed(1)
    n = trainer.SLOCO_CHUNK
    base = torch.randn(n)
    step = torch.randn(n) * 1e-2         # the same change every interval
    theirs = tmp_path / "theirs.safetensors"
    mine = tmp_path / "mine.safetensors"
    save_file({"w": base.clone()}, str(theirs))
    trainer._sloco_base(theirs, reseed=False)

    total = torch.zeros(n)
    for _ in range(40):
        current = trainer._sloco["base"]["w"]
        save_file({"w": current - step}, str(mine))
        wire = trainer._sloco_upload(mine)
        from safetensors.torch import load_file
        up = load_file(str(mine))["w"]
        total += current - up
        assert wire < n * 4 * 0.05                 # about 2.8% of the float32 bytes
        # A coordinator with one group serves back what it was sent.
        save_file({"w": up}, str(theirs))
        trainer._sloco_base(theirs, reseed=False)
    want = step * 40
    # Most of what was withheld has gone out: the residual is the buffer.
    assert (total - want).norm() < 0.35 * want.norm()
    assert torch.allclose(total + trainer._sloco["err"]["w"], want, atol=1e-4)


def test_the_first_sync_goes_whole_and_a_reseed_drops_the_buffer(tmp_path, monkeypatch):
    from safetensors.torch import load_file, save_file

    monkeypatch.setenv("DSCP_SIM_SPARSELOCO", "0.0312")
    monkeypatch.setattr(trainer, "_sloco", {"base": {}, "err": {}})
    mine = tmp_path / "mine.safetensors"
    w = torch.randn(100)
    save_file({"w": w}, str(mine))
    assert trainer._sloco_upload(mine) is None
    assert torch.equal(load_file(str(mine))["w"], w)
    trainer._sloco["err"] = {"w": torch.ones(100)}
    save_file({"w": w}, str(mine))
    trainer._sloco_base(mine, reseed=True)
    assert trainer._sloco["err"] == {}
