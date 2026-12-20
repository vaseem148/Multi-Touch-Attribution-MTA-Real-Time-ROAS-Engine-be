import uuid
from datetime import datetime
from enum import StrEnum

from sqlalchemy import Boolean, Float, ForeignKey, Integer, String, false
from sqlalchemy.orm import Mapped, mapped_column

from app.core.db import Base
from app.core.orm import created_at, str_enum, tz_datetime, uuid_pk


class Role(StrEnum):
    OWNER = "owner"
    ANALYST = "analyst"
    VIEWER = "viewer"


ROLE_RANK = {Role.VIEWER: 0, Role.ANALYST: 1, Role.OWNER: 2}


class Workspace(Base):
    __tablename__ = "workspaces"

    id: Mapped[uuid.UUID] = uuid_pk()
    name: Mapped[str] = mapped_column(String(120))
    site_url: Mapped[str | None] = mapped_column(String(300))
    currency: Mapped[str] = mapped_column(String(3), default="AED", server_default="AED")
    utc_offset_minutes: Mapped[int] = mapped_column(Integer, default=240, server_default="240")
    # How far back a visit can earn credit for an order, and how fast its influence fades.
    lookback_days: Mapped[int] = mapped_column(Integer, default=30, server_default="30")
    half_life_days: Mapped[float] = mapped_column(Float, default=7.0, server_default="7")
    default_model: Mapped[str] = mapped_column(
        String(16), default="shapley", server_default="shapley"
    )
    target_roas: Mapped[float] = mapped_column(Float, default=3.0, server_default="3")
    # Key of the HMAC that turns emails, phones and cookies into opaque identifiers (encrypted).
    identity_key_encrypted: Mapped[str] = mapped_column(String(300))
    # Simulated workspaces run on the clock of the demo market.
    is_simulated: Mapped[bool] = mapped_column(Boolean, default=False, server_default=false())
    clock_at: Mapped[datetime | None] = tz_datetime()
    created_at: Mapped[datetime] = created_at()


class Membership(Base):
    __tablename__ = "memberships"

    workspace_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("workspaces.id", ondelete="CASCADE"), primary_key=True
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), primary_key=True, index=True
    )
    role: Mapped[Role] = mapped_column(str_enum(Role, "role"))
    created_at: Mapped[datetime] = created_at()
