"""Audit log backed by SQLAlchemy.

Default URL: `sqlite:///watchtower_audit.db` for local dev.
For prod, set WATCHTOWER_DB_URL=postgresql+psycopg://user:pw@host/db
"""

from __future__ import annotations

import json
import logging
from contextlib import contextmanager

from sqlalchemy import (
    JSON,
    DateTime,
    Float,
    Integer,
    String,
    Text,
    create_engine,
    func,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from watchtower.types import ToolCall, TriageResult

logger = logging.getLogger(__name__)


class Base(DeclarativeBase):
    pass


class TriageRow(Base):
    __tablename__ = "triage_events"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    camera_id: Mapped[str] = mapped_column(String(64))
    frame_id: Mapped[int] = mapped_column(Integer)
    timestamp: Mapped[float] = mapped_column(Float)
    verdict_label: Mapped[str | None] = mapped_column(String(64), nullable=True)
    verdict_severity: Mapped[str | None] = mapped_column(String(16), nullable=True)
    verdict_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    n_detections: Mapped[int] = mapped_column(Integer, default=0)
    payload: Mapped[dict] = mapped_column(JSON)
    created_at: Mapped[str] = mapped_column(DateTime, server_default=func.now())


class ToolCallRow(Base):
    __tablename__ = "tool_calls"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    triage_event_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    name: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(16))
    requires_hitl: Mapped[bool] = mapped_column(default=False)
    args: Mapped[str] = mapped_column(Text)
    result: Mapped[str | None] = mapped_column(Text, nullable=True)
    timestamp: Mapped[float] = mapped_column(Float)
    created_at: Mapped[str] = mapped_column(DateTime, server_default=func.now())


class AuditLogger:
    def __init__(self, db_url: str = "sqlite:///watchtower_audit.db", echo: bool = False):
        self.engine = create_engine(db_url, echo=echo, future=True)
        Base.metadata.create_all(self.engine)
        self.Session = sessionmaker(self.engine, expire_on_commit=False)

    @contextmanager
    def session(self):
        s: Session = self.Session()
        try:
            yield s
            s.commit()
        except Exception:
            s.rollback()
            raise
        finally:
            s.close()

    def log_triage(self, result: TriageResult) -> int:
        payload = result.to_dict()
        with self.session() as s:
            row = TriageRow(
                camera_id=result.camera_id,
                frame_id=result.frame_id,
                timestamp=result.timestamp,
                verdict_label=result.verdict.label if result.verdict else None,
                verdict_severity=result.verdict.severity if result.verdict else None,
                verdict_confidence=result.verdict.confidence if result.verdict else None,
                n_detections=len(result.detections),
                payload=payload,
            )
            s.add(row)
            s.flush()
            triage_id = row.id

            for tc in result.tool_calls:
                s.add(
                    ToolCallRow(
                        triage_event_id=triage_id,
                        name=tc.name,
                        status=tc.status,
                        requires_hitl=tc.requires_hitl,
                        args=json.dumps(tc.args),
                        result=json.dumps(tc.result) if tc.result else None,
                        timestamp=tc.timestamp,
                    )
                )
        return triage_id

    def log_tool_call(self, call: ToolCall, triage_event_id: int | None = None) -> None:
        with self.session() as s:
            s.add(
                ToolCallRow(
                    triage_event_id=triage_event_id,
                    name=call.name,
                    status=call.status,
                    requires_hitl=call.requires_hitl,
                    args=json.dumps(call.args),
                    result=json.dumps(call.result) if call.result else None,
                    timestamp=call.timestamp,
                )
            )

    def count_events(self) -> int:
        with self.session() as s:
            return s.query(TriageRow).count()
