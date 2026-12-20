"""Time helpers. Everything is stored as UTC `timestamptz`; clients format for display.

Workspaces carry a fixed UTC offset. The GCC has no daylight saving time, so local days are right
without a time zone database (the embedded dev Postgres ships none).
"""

from datetime import UTC, date, datetime, time, timedelta


def utcnow() -> datetime:
    return datetime.now(UTC)


def day_start(d: date) -> datetime:
    return datetime.combine(d, time(0, 0), tzinfo=UTC)


def week_start(d: date) -> date:
    """Monday of the ISO week containing `d`."""
    return d - timedelta(days=d.weekday())
