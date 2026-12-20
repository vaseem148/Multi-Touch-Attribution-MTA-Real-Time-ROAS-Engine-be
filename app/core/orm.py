"""Small helpers that keep the model definitions short and consistent."""

import uuid
from datetime import datetime
from enum import StrEnum
from typing import Any

from sqlalchemy import DateTime, Enum, ForeignKey, func, text
from sqlalchemy.orm import Mapped, mapped_column


def str_enum(enum_cls: type[StrEnum], name: str) -> Enum:
    """VARCHAR + CHECK constraint instead of a native PG enum: new values are a plain migration."""
    return Enum(
        enum_cls,
        name=name,
        native_enum=False,
        create_constraint=True,
        length=24,
        values_callable=lambda members: [m.value for m in members],
        validate_strings=True,
    )


def uuid_pk() -> Mapped[uuid.UUID]:
    return mapped_column(
        primary_key=True, default=uuid.uuid4, server_default=text("gen_random_uuid()")
    )


def created_at() -> Mapped[datetime]:
    return mapped_column(DateTime(timezone=True), server_default=func.now())


def tz_datetime(**kwargs: Any) -> Mapped[datetime | None]:
    return mapped_column(DateTime(timezone=True), nullable=True, **kwargs)


def user_ref() -> Mapped[uuid.UUID | None]:
    """Who did something; the record survives the user being deleted."""
    return mapped_column(ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
