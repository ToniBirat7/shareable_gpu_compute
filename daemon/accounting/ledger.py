"""Task ledger — SQLite-backed credit accounting via SQLModel."""
from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Optional
from uuid import uuid4

from sqlmodel import Field, Session, SQLModel, create_engine, select

logger = logging.getLogger(__name__)

_CREDITS_PER_GPU_SECOND = 0.001  # placeholder pricing

_engine = None


def _get_engine(db_path: Path):  # type: ignore[return]
    global _engine
    if _engine is None:
        _engine = create_engine(f"sqlite:///{db_path}", echo=False)
        SQLModel.metadata.create_all(_engine)
    return _engine


class TaskRecord(SQLModel, table=True):
    id: Optional[str] = Field(default_factory=lambda: str(uuid4()), primary_key=True)
    task_type: str  # "inference" | "training"
    model_name: str
    gpu_seconds: float
    credits_earned: float
    completed_at: datetime = Field(default_factory=datetime.utcnow)
    validated: bool = False


def init_ledger(db_path: Path) -> None:
    _get_engine(db_path)
    logger.info("Ledger initialized at %s", db_path)


def record_task(
    task_type: str,
    model_name: str,
    gpu_seconds: float,
    db_path: Path,
) -> TaskRecord:
    record = TaskRecord(
        task_type=task_type,
        model_name=model_name,
        gpu_seconds=gpu_seconds,
        credits_earned=round(gpu_seconds * _CREDITS_PER_GPU_SECOND, 6),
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


def get_task_history(db_path: Path, limit: int = 50) -> list[TaskRecord]:
    with Session(_get_engine(db_path)) as session:
        statement = select(TaskRecord).order_by(TaskRecord.completed_at.desc()).limit(limit)  # type: ignore[arg-type]
        return list(session.exec(statement).all())
