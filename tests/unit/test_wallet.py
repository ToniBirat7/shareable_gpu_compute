"""Tests for wallet/incentive accounting — credit statement, per-caller, configurable rate."""
from __future__ import annotations

from pathlib import Path

import pytest

import daemon.accounting.ledger as ledger_mod
from daemon.accounting.ledger import (
    get_credit_statement,
    get_credits_by_caller,
    get_total_credits,
    record_task,
)


@pytest.fixture(autouse=True)
def reset_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ledger_mod, "_engine", None)


@pytest.fixture
def db(tmp_path: Path) -> Path:
    return tmp_path / "wallet_test.db"


# ── Configurable price ────────────────────────────────────────────────────────

def test_custom_price_applied(db: Path):
    rec = record_task("inference", "TinyLlama", 10.0, db, price_per_gpu_second=0.005)
    assert rec.credits_earned == pytest.approx(0.05)


def test_default_price(db: Path):
    rec = record_task("inference", "TinyLlama", 10.0, db)
    assert rec.credits_earned == pytest.approx(0.01)


# ── caller_node_id stored ─────────────────────────────────────────────────────

def test_caller_node_id_stored(db: Path):
    rec = record_task("inference", "TinyLlama", 1.0, db, caller_node_id="node-alice")
    assert rec.caller_node_id == "node-alice"


def test_anonymous_caller_stored_as_none(db: Path):
    rec = record_task("inference", "TinyLlama", 1.0, db)
    assert rec.caller_node_id is None


# ── get_credit_statement ──────────────────────────────────────────────────────

def test_credit_statement_empty(db: Path):
    assert get_credit_statement(db) == []


def test_credit_statement_single_day(db: Path):
    record_task("inference", "TinyLlama", 5.0, db)
    record_task("inference", "TinyLlama", 10.0, db)
    stmt = get_credit_statement(db)
    assert len(stmt) == 1
    assert stmt[0]["task_count"] == 2
    assert stmt[0]["gpu_seconds"] == pytest.approx(15.0)
    assert stmt[0]["credits_earned"] == pytest.approx(0.015)


def test_credit_statement_has_date_key(db: Path):
    record_task("inference", "TinyLlama", 1.0, db)
    stmt = get_credit_statement(db)
    assert "date" in stmt[0]
    assert len(stmt[0]["date"]) == 10  # YYYY-MM-DD


# ── get_credits_by_caller ─────────────────────────────────────────────────────

def test_credits_by_caller_empty(db: Path):
    assert get_credits_by_caller(db) == []


def test_credits_by_caller_groups_correctly(db: Path):
    record_task("inference", "TinyLlama", 10.0, db, caller_node_id="alice")
    record_task("inference", "TinyLlama", 5.0, db, caller_node_id="alice")
    record_task("inference", "TinyLlama", 20.0, db, caller_node_id="bob")
    result = get_credits_by_caller(db)
    by_id = {r["caller_node_id"]: r for r in result}
    assert by_id["alice"]["task_count"] == 2
    assert by_id["alice"]["credits_earned"] == pytest.approx(0.015)
    assert by_id["bob"]["task_count"] == 1
    assert by_id["bob"]["credits_earned"] == pytest.approx(0.020)


def test_credits_by_caller_sorted_descending(db: Path):
    record_task("inference", "TinyLlama", 5.0, db, caller_node_id="small")
    record_task("inference", "TinyLlama", 100.0, db, caller_node_id="big")
    result = get_credits_by_caller(db)
    assert result[0]["caller_node_id"] == "big"


def test_anonymous_grouped_under_anonymous(db: Path):
    record_task("inference", "TinyLlama", 1.0, db)  # no caller_node_id
    result = get_credits_by_caller(db)
    assert result[0]["caller_node_id"] == "anonymous"
