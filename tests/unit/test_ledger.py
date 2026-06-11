"""Tests for ledger spot-check fields and dispatcher hash helper."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

import daemon.accounting.ledger as ledger_mod
from daemon.accounting.ledger import get_total_credits, record_task
from daemon.scheduler.dispatcher import _hash_output


@pytest.fixture(autouse=True)
def reset_ledger_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reset the module-level engine cache so each test gets a fresh DB."""
    monkeypatch.setattr(ledger_mod, "_engine", None)


@pytest.fixture
def tmp_db(tmp_path: Path) -> Path:
    return tmp_path / "test_ledger.db"


# ── _hash_output ─────────────────────────────────────────────────────────────


def test_hash_output_deterministic():
    assert _hash_output("hello") == _hash_output("hello")


def test_hash_output_distinct():
    assert _hash_output("hello") != _hash_output("world")


def test_hash_output_length():
    assert len(_hash_output("any text")) == 16


def test_hash_output_matches_sha256_prefix():
    expected = hashlib.sha256(b"test").hexdigest()[:16]
    assert _hash_output("test") == expected


# ── record_task spot-check fields ────────────────────────────────────────────


def test_record_task_no_spot_check(tmp_db: Path):
    rec = record_task("inference", "TinyLlama", 1.0, tmp_db)
    assert rec.output_hash is None
    assert rec.spot_check_passed is None


def test_record_task_with_hash(tmp_db: Path):
    h = _hash_output("some output text")
    rec = record_task("inference", "TinyLlama", 1.0, tmp_db, output_hash=h)
    assert rec.output_hash == h
    assert rec.spot_check_passed is None


def test_record_task_spot_check_passed(tmp_db: Path):
    h = _hash_output("output")
    rec = record_task("inference", "TinyLlama", 1.0, tmp_db, output_hash=h, spot_check_passed=True)
    assert rec.spot_check_passed is True


def test_record_task_spot_check_failed(tmp_db: Path):
    h = _hash_output("output")
    rec = record_task("inference", "TinyLlama", 1.0, tmp_db, output_hash=h, spot_check_passed=False)
    assert rec.spot_check_passed is False


def test_credits_accumulate(tmp_db: Path):
    record_task("inference", "TinyLlama", 10.0, tmp_db)
    record_task("inference", "TinyLlama", 20.0, tmp_db)
    total = get_total_credits(tmp_db)
    assert total == pytest.approx(0.03, rel=1e-5)
