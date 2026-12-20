import uuid
from datetime import datetime

from sqlalchemy import ForeignKey, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from app.core.db import Base
from app.core.orm import created_at, tz_datetime, user_ref, uuid_pk


class ApiKey(Base):
    """`public` keys sit in the shop's web page and may only add events. `secret` keys sign orders
    sent by the shop's server; the secret is encrypted at rest and shown once."""

    __tablename__ = "api_keys"

    id: Mapped[uuid.UUID] = uuid_pk()
    workspace_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("workspaces.id", ondelete="CASCADE"), index=True
    )
    kind: Mapped[str] = mapped_column(String(8))
    name: Mapped[str] = mapped_column(String(80))
    public_id: Mapped[str] = mapped_column(String(40), unique=True)
    secret_encrypted: Mapped[str | None] = mapped_column(String(300))
    last4: Mapped[str | None] = mapped_column(String(4))
    created_by: Mapped[uuid.UUID | None] = user_ref()
    created_at: Mapped[datetime] = created_at()
    last_used_at: Mapped[datetime | None] = tz_datetime()
    revoked_at: Mapped[datetime | None] = tz_datetime()


class ChannelRule(Base):
    """The shop's own rules for naming channels. They run before the built-in ones."""

    __tablename__ = "channel_rules"

    id: Mapped[uuid.UUID] = uuid_pk()
    workspace_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("workspaces.id", ondelete="CASCADE"), index=True
    )
    position: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    field: Mapped[str] = mapped_column(String(16))
    op: Mapped[str] = mapped_column(String(10))
    value: Mapped[str] = mapped_column(String(120))
    channel: Mapped[str] = mapped_column(String(24))
    created_at: Mapped[datetime] = created_at()
