"""Task ledger — SQLite-backed credit accounting via SQLModel."""

from __future__ import annotations

import logging
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from sqlmodel import Field, Session, SQLModel, col, create_engine, select

logger = logging.getLogger(__name__)

_DEFAULT_PRICE_PER_GPU_SECOND = 0.001

_engine = None


def _get_engine(db_path: Path) -> Any:
    global _engine
    if _engine is None:
        _engine = create_engine(f"sqlite:///{db_path}", echo=False)
        SQLModel.metadata.create_all(_engine)
    return _engine


class TaskRecord(SQLModel, table=True):
    id: str | None = Field(default_factory=lambda: str(uuid4()), primary_key=True)
    task_type: str  # "inference" | "training"
    model_name: str
    gpu_seconds: float
    credits_earned: float
    # Aware UTC. sqlmodel >= 0.0.38 refuses a naive datetime on write, and
    # `datetime.utcnow` is deprecated for returning one.
    completed_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    validated: bool = False
    # Spot-check fields (null when no spot-check was performed for this task)
    output_hash: str | None = Field(default=None)
    spot_check_passed: bool | None = Field(default=None)
    # Caller identity for per-node accounting
    caller_node_id: str | None = Field(default=None)


def init_ledger(db_path: Path) -> None:
    _get_engine(db_path)
    logger.info("Ledger initialized at %s", db_path)


def record_task(
    task_type: str,
    model_name: str,
    gpu_seconds: float,
    db_path: Path,
    output_hash: str | None = None,
    spot_check_passed: bool | None = None,
    caller_node_id: str | None = None,
    price_per_gpu_second: float = _DEFAULT_PRICE_PER_GPU_SECOND,
) -> TaskRecord:
    record = TaskRecord(
        task_type=task_type,
        model_name=model_name,
        gpu_seconds=gpu_seconds,
        credits_earned=round(gpu_seconds * price_per_gpu_second, 6),
        output_hash=output_hash,
        spot_check_passed=spot_check_passed,
        caller_node_id=caller_node_id,
    )
    with Session(_get_engine(db_path)) as session:
        session.add(record)
        session.commit()
        session.refresh(record)
    return record


def get_total_credits(db_path: Path) -> float:
    with Session(_get_engine(db_path)) as session:
        records = session.exec(select(TaskRecord)).all()
        return round(sum(r.credits_earned for r in records), 6)


def get_task_count(db_path: Path) -> int:
    with Session(_get_engine(db_path)) as session:
        return len(session.exec(select(TaskRecord)).all())


def get_task_history(db_path: Path, limit: int = 50) -> list[TaskRecord]:
    with Session(_get_engine(db_path)) as session:
        statement = select(TaskRecord).order_by(col(TaskRecord.completed_at).desc()).limit(limit)
        return list(session.exec(statement).all())


def get_credit_statement(db_path: Path, limit_days: int = 30) -> list[dict[str, Any]]:
    """Daily credit summary: date, task_count, gpu_seconds, credits_earned."""
    records = get_task_history(db_path, limit=10_000)
    daily: dict[date, dict[str, Any]] = {}
    for r in records:
        d = r.completed_at.date()
        if d not in daily:
            daily[d] = {
                "date": d.isoformat(),
                "task_count": 0,
                "gpu_seconds": 0.0,
                "credits_earned": 0.0,
            }
        daily[d]["task_count"] += 1
        daily[d]["gpu_seconds"] = round(daily[d]["gpu_seconds"] + r.gpu_seconds, 4)
        daily[d]["credits_earned"] = round(daily[d]["credits_earned"] + r.credits_earned, 6)
    sorted_days = sorted(daily.values(), key=lambda x: x["date"], reverse=True)
    return sorted_days[:limit_days]


def get_credits_by_caller(db_path: Path) -> list[dict[str, Any]]:
    """Per-caller credit totals, sorted descending by credits earned."""
    records = get_task_history(db_path, limit=10_000)
    by_caller: dict[str, dict[str, Any]] = {}
    for r in records:
        key = r.caller_node_id or "anonymous"
        if key not in by_caller:
            by_caller[key] = {"caller_node_id": key, "task_count": 0, "credits_earned": 0.0}
        by_caller[key]["task_count"] += 1
        by_caller[key]["credits_earned"] = round(
            by_caller[key]["credits_earned"] + r.credits_earned, 6
        )
    return sorted(by_caller.values(), key=lambda x: x["credits_earned"], reverse=True)
