import uuid
from datetime import date, datetime
from typing import Any

from sqlalchemy import Boolean, Date, DateTime, ForeignKey, Integer, LargeBinary, String, true
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.core.db import Base
from app.core.orm import tz_datetime


class SimState(Base):
    """The demo market: where its clock stands, what people decided, and the shoppers' hidden state."""

    __tablename__ = "sim_state"

    workspace_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("workspaces.id", ondelete="CASCADE"), primary_key=True
    )
    seed: Mapped[int] = mapped_column(Integer)
    persons: Mapped[int] = mapped_column(Integer)
    start_day: Mapped[date] = mapped_column(Date)  # local date of simulated day 0, a Monday
    day: Mapped[int] = mapped_column(Integer)  # the day `world` is about to live through
    world: Mapped[bytes] = mapped_column(LargeBinary)  # state at the start of `day`
    schedule: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict, server_default="{}")
    # What every channel really caused, per day. Only the evaluation reads it.
    truth: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict, server_default="{}")
    running: Mapped[bool] = mapped_column(Boolean, default=True, server_default=true())
    ticked_at: Mapped[datetime | None] = tz_datetime()  # real time of the last tick


class DemoOrder(Base):
    """An order placed in the public demo shop. The random token is the only way to see it."""

    __tablename__ = "demo_orders"

    token: Mapped[str] = mapped_column(String(40), primary_key=True)
    workspace_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("workspaces.id", ondelete="CASCADE"))
    external_id: Mapped[str] = mapped_column(String(80))
    lines: Mapped[list[dict[str, Any]]] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
