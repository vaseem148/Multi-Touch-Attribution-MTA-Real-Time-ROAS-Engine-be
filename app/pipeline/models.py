"""Tables of the measurement pipeline: who visited, who ordered, and who gets the credit.

Raw personal data never reaches these tables. Cookies, emails, phone numbers and customer numbers
are keyed hashes (HMAC-SHA256 with a key of the workspace), so a leaked table cannot be joined to
another shop's data or reversed with a dictionary of phone numbers.

People are plain numbers from one sequence (`people_seq`). A device starts as its own person; when
somebody signs in on it, its visits move to that person (see `identity.py`).
"""

import uuid
from datetime import date, datetime
from typing import Any

from sqlalchemy import (
    BigInteger,
    Boolean,
    Date,
    DateTime,
    ForeignKey,
    Identity,
    Index,
    Integer,
    Sequence,
    SmallInteger,
    String,
    Text,
    UniqueConstraint,
    false,
    text,
    true,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.core.db import Base
from app.core.orm import created_at, uuid_pk

NO_CAMPAIGN = uuid.UUID(int=0)  # rollups need a value in their key where there is no campaign
PEOPLE = Sequence("people_seq", metadata=Base.metadata)


def workspace_fk(**kwargs: Any) -> Mapped[uuid.UUID]:
    return mapped_column(ForeignKey("workspaces.id", ondelete="CASCADE"), **kwargs)


class Device(Base):
    """A browser, known by its first-party cookie."""

    __tablename__ = "devices"

    id: Mapped[int] = mapped_column(
        BigInteger, PEOPLE, server_default=PEOPLE.next_value(), primary_key=True
    )
    workspace_id: Mapped[uuid.UUID] = workspace_fk()
    hash: Mapped[str] = mapped_column(String(32))

    __table_args__ = (UniqueConstraint("workspace_id", "hash"),)


class PersonIdentity(Base):
    """An email, phone or customer number that belongs to a person."""

    __tablename__ = "identities"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    workspace_id: Mapped[uuid.UUID] = workspace_fk()
    kind: Mapped[str] = mapped_column(String(8))
    hash: Mapped[str] = mapped_column(String(32))
    person_id: Mapped[int] = mapped_column(BigInteger, index=True)

    __table_args__ = (UniqueConstraint("workspace_id", "kind", "hash"),)


class DeviceLogin(Base):
    """A moment at which a known person used a device."""

    __tablename__ = "device_logins"

    device_id: Mapped[int] = mapped_column(
        ForeignKey("devices.id", ondelete="CASCADE"), primary_key=True
    )
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True), primary_key=True)
    identity_id: Mapped[int] = mapped_column(
        ForeignKey("identities.id", ondelete="CASCADE"), primary_key=True, index=True
    )


class Touchpoint(Base):
    """One visit (session) and the channel that brought it."""

    __tablename__ = "touchpoints"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    workspace_id: Mapped[uuid.UUID] = workspace_fk()
    session_hash: Mapped[str] = mapped_column(String(32))
    device_id: Mapped[int] = mapped_column(ForeignKey("devices.id", ondelete="CASCADE"))
    person_id: Mapped[int] = mapped_column(BigInteger)
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    channel: Mapped[str] = mapped_column(String(24))
    campaign_id: Mapped[uuid.UUID | None] = mapped_column()
    region: Mapped[str | None] = mapped_column(String(24))
    form: Mapped[str] = mapped_column(String(8), default="mobile", server_default="mobile")
    engaged: Mapped[bool] = mapped_column(Boolean, default=False, server_default=false())

    __table_args__ = (
        UniqueConstraint("workspace_id", "session_hash"),
        Index("ix_touchpoints_person_at", "person_id", "at"),
        Index("ix_touchpoints_device_at", "device_id", "at"),
        Index("ix_touchpoints_workspace_at", "workspace_id", "at"),
    )


class Order(Base):
    """An order, in the workspace's currency. `gross - refunded` is what gets attributed."""

    __tablename__ = "orders"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    workspace_id: Mapped[uuid.UUID] = workspace_fk()
    external_id: Mapped[str] = mapped_column(String(80))
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    device_id: Mapped[int | None] = mapped_column(ForeignKey("devices.id", ondelete="SET NULL"))
    identity_id: Mapped[int | None] = mapped_column(
        ForeignKey("identities.id", ondelete="SET NULL"), index=True
    )
    person_id: Mapped[int | None] = mapped_column(BigInteger)
    gross_minor: Mapped[int] = mapped_column(BigInteger)
    refunded_minor: Mapped[int] = mapped_column(BigInteger, default=0, server_default="0")
    region: Mapped[str | None] = mapped_column(String(24))
    is_new: Mapped[bool] = mapped_column(Boolean, default=True, server_default=true())
    # What the shop itself says about "first order"; it knows customers from before the tracking.
    shop_says_new: Mapped[bool | None] = mapped_column(Boolean)
    # Which version of the order this is; empty when the shop never changed it.
    changed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    source: Mapped[str] = mapped_column(String(8))
    consent: Mapped[bool] = mapped_column(Boolean, default=True, server_default=true())
    # How the credit of this order was last booked into the rollups, to take it back exactly.
    credited_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    credited_new: Mapped[bool | None] = mapped_column(Boolean)
    created_at: Mapped[datetime] = created_at()

    __table_args__ = (
        UniqueConstraint("workspace_id", "external_id"),
        Index("ix_orders_person_at", "person_id", "at"),
        Index("ix_orders_workspace_at", "workspace_id", "at"),
    )


class Refund(Base):
    """Kept apart from the order, because a refund may arrive before the order it belongs to."""

    __tablename__ = "refunds"

    workspace_id: Mapped[uuid.UUID] = workspace_fk(primary_key=True)
    refund_id: Mapped[str] = mapped_column(String(80), primary_key=True)
    external_order_id: Mapped[str] = mapped_column(String(80))
    amount_minor: Mapped[int] = mapped_column(BigInteger)
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True))

    __table_args__ = (Index("ix_refunds_order", "workspace_id", "external_order_id"),)


class OrderTouch(Base):
    """The journey of an order: one row per visit, with the credit every model gives it.

    `revenue` and `orders` are arrays in the order of `credit.MODELS`. For every order and model
    they add up to exactly the net value of the order, and to one order (1,000,000 millionths).
    """

    __tablename__ = "order_touches"

    order_id: Mapped[int] = mapped_column(
        ForeignKey("orders.id", ondelete="CASCADE"), primary_key=True
    )
    seq: Mapped[int] = mapped_column(SmallInteger, primary_key=True, autoincrement=False)
    touch_id: Mapped[int | None] = mapped_column(BigInteger)
    channel: Mapped[str] = mapped_column(String(24))
    campaign_id: Mapped[uuid.UUID | None] = mapped_column()
    touched_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    revenue: Mapped[list[int]] = mapped_column(ARRAY(BigInteger))
    orders: Mapped[list[int]] = mapped_column(ARRAY(BigInteger))


class RollupDaily(Base):
    """Credited revenue per day. `basis` says whose day: the order's, or the visit's that earned it.

    Maintained with the differences of every change, in the same transaction as the credit rows.
    """

    __tablename__ = "rollup_daily"

    workspace_id: Mapped[uuid.UUID] = workspace_fk(primary_key=True)
    basis: Mapped[str] = mapped_column(String(5), primary_key=True)
    model: Mapped[str] = mapped_column(String(16), primary_key=True)
    day: Mapped[date] = mapped_column(Date, primary_key=True)
    channel: Mapped[str] = mapped_column(String(24), primary_key=True)
    campaign_id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=NO_CAMPAIGN)
    revenue_minor: Mapped[int] = mapped_column(BigInteger, default=0, server_default="0")
    orders_micro: Mapped[int] = mapped_column(BigInteger, default=0, server_default="0")
    new_revenue_minor: Mapped[int] = mapped_column(BigInteger, default=0, server_default="0")
    new_orders_micro: Mapped[int] = mapped_column(BigInteger, default=0, server_default="0")


class TrafficHourly(Base):
    __tablename__ = "traffic_hourly"

    workspace_id: Mapped[uuid.UUID] = workspace_fk(primary_key=True)
    hour: Mapped[datetime] = mapped_column(DateTime(timezone=True), primary_key=True)
    channel: Mapped[str] = mapped_column(String(24), primary_key=True)
    campaign_id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=NO_CAMPAIGN)
    sessions: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    engaged: Mapped[int] = mapped_column(Integer, default=0, server_default="0")


class Event(Base):
    """The inbox: every event is stored before it is processed, so a crash loses nothing.

    Finished events stay for a few days: they are the live debugger, and their unique key makes a
    repeated delivery harmless. Payloads hold hashed identifiers only.
    """

    __tablename__ = "events"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    workspace_id: Mapped[uuid.UUID] = workspace_fk()
    event_key: Mapped[str] = mapped_column(String(80))
    type: Mapped[str] = mapped_column(String(10))
    source: Mapped[str] = mapped_column(String(10))
    payload: Mapped[dict[str, Any]] = mapped_column(JSONB)
    status: Mapped[str] = mapped_column(String(10), default="queued", server_default="queued")
    note: Mapped[str | None] = mapped_column(Text)
    result: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    received_at: Mapped[datetime] = created_at()

    __table_args__ = (
        UniqueConstraint("workspace_id", "event_key"),
        Index("ix_events_queue", "workspace_id", "id", postgresql_where=text("status = 'queued'")),
        Index("ix_events_received", "workspace_id", "received_at"),
    )


class ModelRun(Base):
    """A trained version of the data-driven models, with everything needed to apply it again."""

    __tablename__ = "model_runs"

    id: Mapped[uuid.UUID] = uuid_pk()
    workspace_id: Mapped[uuid.UUID] = workspace_fk(index=True)
    trained_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))  # on the workspace clock
    window_from: Mapped[date] = mapped_column(Date)
    window_to: Mapped[date] = mapped_column(Date)
    active: Mapped[bool] = mapped_column(Boolean, default=True, server_default=true())
    params: Mapped[dict[str, Any]] = mapped_column(JSONB)
    metrics: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict, server_default="{}")
    seconds: Mapped[float] = mapped_column(default=0.0, server_default="0")
    created_at: Mapped[datetime] = created_at()

    __table_args__ = (
        Index(
            "uq_model_runs_active",
            "workspace_id",
            unique=True,
            postgresql_where=text("active"),
        ),
    )
