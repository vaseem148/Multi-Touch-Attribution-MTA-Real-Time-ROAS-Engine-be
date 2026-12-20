"""Ad spend from the CSV exports of any ad platform.

Column names differ between platforms and languages, so headers are found by a list of known names.
Days are spread over their hours like shop traffic, with exact totals.
"""

import csv
import io
import re
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal, InvalidOperation

from app.content.channels import BY_KEY
from app.content.currency import to_minor
from app.core.errors import AppError
from app.engine.credit import split_exact
from app.modules.spend.service import SpendRow, channel_for, split_day
from app.modules.workspaces.models import Workspace
from app.pipeline.classify import clean

MAX_ROWS, MAX_ERRORS = 20_000, 50
COLUMNS: dict[str, tuple[str, ...]] = {
    "day": ("date", "day", "reporting starts", "by day", "start date", "التاريخ", "اليوم"),
    "campaign": ("campaign", "campaign name", "الحملة", "اسم الحملة"),
    "campaign_id": ("campaign id",),
    "spend": ("cost", "spend", "amount spent", "total cost", "التكلفة", "الإنفاق"),
    "impressions": ("impressions", "impr", "paid impressions", "مرات الظهور"),
    "clicks": ("clicks", "link clicks", "clicks (destination)", "swipes", "swipe ups", "النقرات"),
    "orders": ("conversions", "purchases", "results", "complete payment", "التحويلات"),
    "value": (
        "conv value",
        "conversion value",
        "purchase value",
        "total purchase value",
        "revenue",
    ),
}
# A currency may stand next to an amount: "AED 5", "5 USD", "US$5", "د.إ 5". One letter is a typo.
CURRENCY = r"(?:[A-Za-z]{2,4}\.?|[A-Za-z]{0,3}\$|(?!\d)[^\x00-\x7F][^\d\s-]{0,4})?"
AMOUNT = re.compile(rf"{CURRENCY}\s*(-?(?:\d+(?:\.\d*)?|\.\d+))\s*{CURRENCY}")


@dataclass
class Parsed:
    rows: list[SpendRow] = field(default_factory=list)
    days: int = 0
    errors: list[tuple[int, str]] = field(default_factory=list)  # line, what is wrong
    skipped: int = 0
    channels: dict[str, str] = field(default_factory=dict)  # campaign -> channel
    spend: dict[str, int] = field(default_factory=dict)  # campaign -> minor units


def _header(cell: str) -> str:
    """ "Amount spent (AED)" and "Impr." become "amount spent" and "impr"."""
    text = clean(cell).lower().strip().lstrip("\ufeff").replace(".", "")
    if text != "clicks (destination)":
        text = re.sub(r"\([^)]*\)", "", text)
    return " ".join(text.split())


def _find_columns(lines: list[list[str]]) -> tuple[int, dict[str, int]]:
    """Some exports start with a title. The header is the first line with the three columns that
    matter."""
    for number, line in enumerate(lines[:15]):
        names = [_header(c) for c in line]
        found = {
            key: next(i for i, n in enumerate(names) if n in known)
            for key, known in COLUMNS.items()
            if any(n in known for n in names)
        }
        if {"day", "campaign", "spend"} <= found.keys():
            return number, found
    raise AppError(
        "NO_HEADER", "The file needs a header line with a date, a campaign and a cost column", 422
    )


def _number(cell: str, decimal_comma: bool = False) -> Decimal:
    """ "AED 1,234.50" -> 1234.50; empty cells and "--" are zero. Nothing is guessed."""
    text = re.sub(r"(?<=\d)\s(?=\d)", "", cell.strip())
    if decimal_comma:  # 1.234,50
        text = text.replace(".", "").replace(",", ".")
    text = text.replace(",", "")
    if text in ("", "-", "--", "—"):
        return Decimal(0)
    match = AMOUNT.fullmatch(text)
    if match is None:
        raise ValueError(f"not a number: {cell[:30]}")
    value = Decimal(match.group(1))
    if not 0 <= value <= Decimal(10) ** 12:
        raise ValueError(f"out of range: {cell[:30]}")
    return value


def _money(line: list[str], at: dict[str, int]) -> list[str]:
    return [line[at[k]] for k in ("spend", "value") if k in at and at[k] < len(line)]


def _day(cell: str, month_first: bool) -> date:
    text = cell.strip()[:10]
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        return date.fromisoformat(text)
    match = re.fullmatch(r"(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})", text)
    if match is None:
        raise ValueError(f"not a date: {cell[:30]}")
    a, b, year = (int(v) for v in match.groups())
    return date(year, a, b) if month_first else date(year, b, a)


def parse(
    content: str,
    ws: Workspace,
    *,
    platform: str,
    currency: str,
    month_first: bool,
    channels: dict[str, str],
    today: date,
) -> Parsed:
    try:
        sample = content[:4000]
        delimiter = max(",;\t", key=sample.count)
        lines = list(csv.reader(io.StringIO(content), delimiter=delimiter))
    except csv.Error as exc:
        raise AppError("BAD_CSV", f"The file cannot be read as CSV: {exc}"[:200], 422) from exc
    if len(lines) > MAX_ROWS + 15:
        raise AppError("TOO_MANY_ROWS", f"At most {MAX_ROWS:,} lines per file", 413)
    start, at = _find_columns(lines)
    out = Parsed()
    seen_days: set[date] = set()
    totals: dict[tuple[str, date], list[int | float]] = {}
    external: dict[str, str] = {}
    money = (c.strip() for line in lines[start + 1 :] for c in _money(line, at))
    comma = any(re.search(r",\d{1,2}$", c) for c in money)
    for number, line in enumerate(lines[start + 1 :], start + 2):
        cells = {k: line[i].strip() if i < len(line) else "" for k, i in at.items()}
        name = " ".join(clean(cells["campaign"]).split())[:200]
        if not any(c.strip() for c in line) or line[0].strip().lower().startswith("total"):
            out.skipped += 1
            continue
        try:
            if not name:
                raise ValueError("the campaign is empty")
            day = _day(cells["day"], month_first)
            if not date(2015, 1, 1) <= day <= today:
                raise ValueError(f"the date is out of range: {day}")
            spend = to_minor(_number(cells["spend"], comma), currency, ws.currency)
            value = to_minor(_number(cells.get("value", ""), comma), currency, ws.currency)
            numbers: list[int | float] = [
                spend,
                int(_number(cells.get("impressions", ""), comma)),
                int(_number(cells.get("clicks", ""), comma)),
                float(_number(cells.get("orders", ""), comma)),
                value,
            ]
            if max(numbers[1:3]) > 2**31 - 1:
                raise ValueError("too many impressions or clicks for one day")
        except (ValueError, InvalidOperation) as exc:
            if len(out.errors) < MAX_ERRORS:
                out.errors.append((number, str(exc)[:200]))
            continue
        seen_days.add(day)
        if identifier := re.sub(r"\D", "", cells.get("campaign_id", ""))[:64]:
            external[name] = identifier
        cell = totals.setdefault((name, day), [0, 0, 0, 0.0, 0])
        for i, amount in enumerate(numbers):  # exports may split a day by device or ad group
            cell[i] += amount

    weights = split_day(1.0)
    for (name, day), (cost, seen, clicked, sales, earned) in totals.items():
        channel = channels.get(name) or channel_for(platform, name)
        if channel not in BY_KEY or BY_KEY[channel].kind not in ("paid", "owned"):
            raise AppError("UNKNOWN_CHANNEL", f"Choose a paid channel for {name}"[:200], 422)
        out.channels[name] = channel
        out.spend[name] = out.spend.get(name, 0) + int(cost)
        midnight = datetime.combine(day, time(0), tzinfo=UTC)
        midnight -= timedelta(minutes=ws.utc_offset_minutes)
        parts = [split_exact(int(v), weights) for v in (cost, seen, clicked, earned)]
        out.rows += [
            SpendRow(
                campaign=name,
                external_id=external.get(name),
                channel=channel,
                hour=midnight + timedelta(hours=h),
                spend_minor=parts[0][h],
                impressions=parts[1][h],
                clicks=parts[2][h],
                platform_orders=float(sales) * weights[h],
                platform_revenue_minor=parts[3][h],
            )
            for h in range(24)
        ]
    out.days = len(seen_days)
    return out
