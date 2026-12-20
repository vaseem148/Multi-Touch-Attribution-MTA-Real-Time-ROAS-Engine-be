import uuid
from datetime import date, datetime
from typing import Any

from sqlalchemy import Boolean, Date, Float, ForeignKey, Index, String, Text, text, true
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.core.db import Base
from app.core.orm import created_at, tz_datetime, user_ref, uuid_pk


class Experiment(Base):
    """A geo holdout: a channel is switched off in some regions and the others act as control."""

    __tablename__ = "experiments"

    id: Mapped[uuid.UUID] = uuid_pk()
    workspace_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("workspaces.id", ondelete="CASCADE"), index=True
    )
    name: Mapped[str] = mapped_column(String(120))
    hypothesis: Mapped[str] = mapped_column(Text, default="", server_default="")
    channel: Mapped[str] = mapped_column(String(24))
    regions: Mapped[list[str]] = mapped_column(ARRAY(String(24)))
    status: Mapped[str] = mapped_column(String(10), default="draft", server_default="draft")
    start_day: Mapped[date | None] = mapped_column(Date)
    end_day: Mapped[date | None] = mapped_column(Date)  # not included
    design: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict, server_default="{}")
    result: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    created_by: Mapped[uuid.UUID | None] = user_ref()
    created_at: Mapped[datetime] = created_at()
    analyzed_at: Mapped[datetime | None] = tz_datetime()


class Calibration(Base):
    """What an experiment taught: the channel's credit is multiplied by `factor`."""

    __tablename__ = "calibrations"

    id: Mapped[uuid.UUID] = uuid_pk()
    workspace_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("workspaces.id", ondelete="CASCADE"))
    channel: Mapped[str] = mapped_column(String(24))
    experiment_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("experiments.id", ondelete="SET NULL")
    )
    factor: Mapped[float] = mapped_column(Float)
    low: Mapped[float] = mapped_column(Float)
    high: Mapped[float] = mapped_column(Float)
    active: Mapped[bool] = mapped_column(Boolean, default=True, server_default=true())
    applied_by: Mapped[uuid.UUID | None] = user_ref()
    created_at: Mapped[datetime] = created_at()

    __table_args__ = (
        Index(
            "uq_calibrations_active",
            "workspace_id",
            "channel",
            unique=True,
            postgresql_where=text("active"),
        ),
    )
