"""SQLAlchemy ORM models for the First Sentier Connectivity Fund predictor."""

from __future__ import annotations

import contextlib
import uuid
from datetime import datetime
from pathlib import Path

from sqlalchemy import JSON, Boolean, Float, ForeignKey, String, create_engine, inspect, text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, sessionmaker

from first_sentier_bridge_predictor.config import Settings, get_settings


class Base(DeclarativeBase):
    pass


class PredictionRecord(Base):
    """Persisted prediction with full JSON payload."""

    __tablename__ = "predictions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    prediction_for_date: Mapped[datetime] = mapped_column(nullable=False)
    generated_at: Mapped[datetime] = mapped_column(default=datetime.utcnow, nullable=False)
    data_as_of: Mapped[datetime | None] = mapped_column(nullable=True)
    primary_rule_score: Mapped[float] = mapped_column(Float, default=0.0)
    ml_available: Mapped[bool] = mapped_column(Boolean, default=False)
    degraded: Mapped[bool] = mapped_column(Boolean, default=False)
    payload_json: Mapped[dict] = mapped_column(JSON, default=dict)

    actual: Mapped[ActualRecord] = relationship(back_populates="prediction", uselist=False)


class ActualRecord(Base):
    """Outcome for a prior prediction."""

    __tablename__ = "actuals"

    id: Mapped[int] = mapped_column(primary_key=True)
    prediction_id: Mapped[str] = mapped_column(String(36), ForeignKey("predictions.id"), unique=True, nullable=False)
    fund_return_1d_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    fund_return_2d_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    fund_return_3d_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    fund_return_5d_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    fund_return_10d_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    fund_return_20d_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    fund_return_60d_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    recorded_at: Mapped[datetime] = mapped_column(default=datetime.utcnow, nullable=False)

    prediction: Mapped[PredictionRecord] = relationship(back_populates="actual")


class DataSnapshotRecord(Base):
    """Optional raw snapshot cache in the DB."""

    __tablename__ = "data_snapshots"

    id: Mapped[int] = mapped_column(primary_key=True)
    timestamp: Mapped[datetime] = mapped_column(nullable=False)
    source: Mapped[str] = mapped_column(String(50), nullable=False)
    data_json: Mapped[dict] = mapped_column(JSON, default=dict)


def get_engine(settings: Settings | None = None):
    settings = settings or get_settings()
    url = settings.database_url
    kwargs = {}
    if settings.is_sqlite:
        kwargs["connect_args"] = {"check_same_thread": False}
    return create_engine(url, **kwargs)


def get_session_maker(engine=None):
    engine = engine or get_engine()
    return sessionmaker(autocommit=False, autoflush=False, bind=engine)


def _add_missing_columns(engine) -> None:
    inspector = inspect(engine)
    for table, additions in {
        "predictions": [
            ("data_as_of", "DATETIME"),
            ("payload_json", "JSON"),
            ("primary_rule_score", "FLOAT"),
            ("ml_available", "BOOLEAN"),
            ("degraded", "BOOLEAN"),
        ],
        "actuals": [
            ("fund_return_1d_pct", "FLOAT"),
            ("fund_return_2d_pct", "FLOAT"),
            ("fund_return_3d_pct", "FLOAT"),
            ("fund_return_5d_pct", "FLOAT"),
            ("fund_return_10d_pct", "FLOAT"),
            ("fund_return_20d_pct", "FLOAT"),
            ("fund_return_60d_pct", "FLOAT"),
            ("recorded_at", "DATETIME"),
        ],
    }.items():
        if table not in inspector.get_table_names():
            continue
        columns = {c["name"] for c in inspector.get_columns(table)}
        with engine.begin() as conn:
            for col, dtype in additions:
                if col not in columns:
                    conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {col} {dtype}"))


def init_db(settings: Settings | None = None):
    """Create tables if they do not exist and add any missing columns."""
    settings = settings or get_settings()
    engine = get_engine(settings)
    db_path = settings.database_url.replace("sqlite:///", "")
    if db_path and db_path.startswith("."):
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    Base.metadata.create_all(bind=engine)
    with contextlib.suppress(Exception):
        _add_missing_columns(engine)
    return engine
