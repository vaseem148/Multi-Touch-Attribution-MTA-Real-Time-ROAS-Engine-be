"""Numbers for the reports. Everything comes from rollups, so a report costs the same for a small
shop and a big one."""

import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any

import numpy as np
import numpy.typing as npt
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.content.channels import MARKETING, UNATTRIBUTED
from app.content.currency import decimals
from app.core.errors import AppError
from app.engine import maturity
from app.engine.credit import MODELS
from app.modules.experiments.models import Calibration
from app.modules.workspaces.access import workspace_now
from app.modules.workspaces.models import Workspace
from app.pipeline.models import NO_CAMPAIGN
from app.sim.models import SimState

F64 = npt.NDArray[np.float64]
ALL_MODELS = (*MODELS, "calibrated")
BASELINE = "baseline"


@dataclass(frozen=True)
class Period:
    first: date
    last: date  # included

    @property
    def days(self) -> int:
        return (self.last - self.first).days + 1

    def before(self) -> "Period":
        return Period(self.first - timedelta(days=self.days), self.first - timedelta(days=1))

    def index(self, day: date) -> int:
        return (day - self.first).days


def today_of(ws: Workspace) -> date:
    return (workspace_now(ws) + timedelta(minutes=ws.utc_offset_minutes)).date()


def period_of(ws: Workspace, first: date | None, last: date | None, days: int = 28) -> Period:
    """The requested days, or the last `days` complete ones."""
    today = today_of(ws)
    last = min(last or today - timedelta(days=1), today)
    first = first or last - timedelta(days=days - 1)
    if first > last:
        raise AppError("BAD_PERIOD", "The first day must not come after the last day", 422)
    if (last - first).days > 400:
        raise AppError("BAD_PERIOD", "A report covers at most 400 days", 422)
    return Period(first, last)


def check_model(model: str | None, ws: Workspace) -> str:
    model = model or ws.default_model
    if model not in ALL_MODELS:
        raise AppError("UNKNOWN_MODEL", f"Unknown model: {model}", 422)
    return model


def local_midnight(ws: Workspace, day: date) -> datetime:
    from app.core.timeutil import day_start

    return day_start(day) - timedelta(minutes=ws.utc_offset_minutes)


@dataclass
class Cell:
    spend: float = 0.0
    impressions: int = 0
    clicks: int = 0
    platform_orders: float = 0.0
    platform_revenue: float = 0.0
    sessions: int = 0
    engaged: int = 0
    revenue: float = 0.0
    orders: float = 0.0
    new_revenue: float = 0.0
    new_orders: float = 0.0
    channel: str = ""
    daily_spend: F64 = field(default_factory=lambda: np.zeros(0))
    daily_revenue: F64 = field(default_factory=lambda: np.zeros(0))

    @property
    def roas(self) -> float | None:
        return self.revenue / self.spend if self.spend > 0 else None


Key = tuple[str, uuid.UUID]  # channel, campaign (or NO_CAMPAIGN)


async def factors(session: AsyncSession, ws: Workspace) -> dict[str, Calibration]:
    found = await session.scalars(
        select(Calibration).where(Calibration.workspace_id == ws.id, Calibration.active.is_(True))
    )
    return {c.channel: c for c in found}


class Report:
    """Spend, traffic and credited revenue of a period, per channel or campaign."""

    def __init__(self, session: AsyncSession, ws: Workspace, period: Period) -> None:
        self.session, self.ws, self.period = session, ws, period
        self.scale = 10.0 ** decimals(ws.currency)
        self.cells: dict[Key, Cell] = {}

    def cell(self, channel: str, campaign: uuid.UUID) -> Cell:
        cell = self.cells.get((channel, campaign))
        if cell is None:
            cell = self.cells[channel, campaign] = Cell(
                channel=channel,
                daily_spend=np.zeros(self.period.days),
                daily_revenue=np.zeros(self.period.days),
            )
        return cell

    @property
    def _hours(self) -> dict[str, Any]:
        return {
            "w": self.ws.id,
            "a": local_midnight(self.ws, self.period.first),
            "b": local_midnight(self.ws, self.period.last + timedelta(days=1)),
            "o": self.ws.utc_offset_minutes,
        }

    async def load(
        self, model: str, basis: str = "order", *, by_campaign: bool = False
    ) -> "Report":
        group = "campaign_id" if by_campaign else "CAST(:none AS uuid)"
        local = "CAST((hour + make_interval(mins => :o)) AT TIME ZONE 'UTC' AS date)"
        spend = await self.session.execute(
            text(
                f"""SELECT c.channel, {group.replace("campaign_id", "a.campaign_id")} AS k,
                           {local} AS day, sum(a.spend_minor) AS spend,
                           sum(a.impressions) AS impressions, sum(a.clicks) AS clicks,
                           sum(a.platform_orders) AS orders,
                           sum(a.platform_revenue_minor) AS revenue
                      FROM ad_stats a JOIN campaigns c ON c.id = a.campaign_id
                     WHERE a.workspace_id = :w AND a.hour >= :a AND a.hour < :b
                     GROUP BY 1, 2, 3"""  # noqa: S608
            ),
            {**self._hours, "none": NO_CAMPAIGN} if not by_campaign else self._hours,
        )
        for row in spend:
            cell = self.cell(row.channel, row.k)
            cell.spend += float(row.spend) / self.scale
            cell.impressions += int(row.impressions)
            cell.clicks += int(row.clicks)
            cell.platform_orders += float(row.orders)
            cell.platform_revenue += float(row.revenue) / self.scale
            cell.daily_spend[self.period.index(row.day)] += float(row.spend) / self.scale
        hours = {k: v for k, v in self._hours.items() if k != "o"}
        traffic = await self.session.execute(
            text(
                f"""SELECT channel, {group} AS k, sum(sessions) AS sessions, sum(engaged) AS engaged
                      FROM traffic_hourly WHERE workspace_id = :w AND hour >= :a AND hour < :b
                     GROUP BY 1, 2"""  # noqa: S608
            ),
            {**hours, "none": NO_CAMPAIGN} if not by_campaign else hours,
        )
        for row in traffic:
            cell = self.cell(row.channel, row.k)
            cell.sessions += int(row.sessions)
            cell.engaged += int(row.engaged)
        params: dict[str, Any] = {
            "w": self.ws.id,
            "m": "shapley" if model == "calibrated" else model,
            "basis": basis,
            "a": self.period.first,
            "b": self.period.last,
        }
        if not by_campaign:
            params["none"] = NO_CAMPAIGN
        credit = await self.session.execute(
            text(
                f"""SELECT channel, {group} AS k, day, sum(revenue_minor) AS revenue,
                           sum(orders_micro) AS orders, sum(new_revenue_minor) AS new_revenue,
                           sum(new_orders_micro) AS new_orders
                      FROM rollup_daily WHERE workspace_id = :w AND basis = :basis AND model = :m
                       AND day BETWEEN :a AND :b GROUP BY 1, 2, 3"""  # noqa: S608
            ),
            params,
        )
        scale = await factors(self.session, self.ws) if model == "calibrated" else {}
        for row in credit:
            factor = scale[row.channel].factor if row.channel in scale else 1.0
            cell = self.cell(row.channel, row.k)
            revenue = float(row.revenue) / self.scale
            cell.revenue += revenue * factor
            cell.orders += float(row.orders) / 1e6 * factor
            cell.new_revenue += float(row.new_revenue) / self.scale * factor
            cell.new_orders += float(row.new_orders) / 1e6 * factor
            cell.daily_revenue[self.period.index(row.day)] += revenue * factor
            if factor != 1.0:  # what the experiment took away would have been bought anyway
                rest = self.cell(BASELINE, NO_CAMPAIGN)
                rest.revenue += revenue * (1 - factor)
                rest.orders += float(row.orders) / 1e6 * (1 - factor)
                rest.daily_revenue[self.period.index(row.day)] += revenue * (1 - factor)
        return self

    @property
    def spend(self) -> float:
        return sum(c.spend for c in self.cells.values())


@dataclass
class Sales:
    revenue: float = 0.0
    orders: int = 0
    new_orders: int = 0
    new_revenue: float = 0.0
    refunded: float = 0.0
    unattributed: int = 0


async def sales(session: AsyncSession, ws: Workspace, start: datetime, end: datetime) -> Sales:
    """Real orders, independent of any model."""
    scale = 10.0 ** decimals(ws.currency)
    row = (
        await session.execute(
            text(
                """SELECT COALESCE(sum(GREATEST(gross_minor - refunded_minor, 0)), 0) AS net,
                          count(*) FILTER (WHERE gross_minor > refunded_minor) AS n,
                          count(*) FILTER (WHERE is_new AND gross_minor > refunded_minor) AS fresh,
                          COALESCE(sum(GREATEST(gross_minor - refunded_minor, 0))
                            FILTER (WHERE is_new), 0) AS fresh_net,
                          COALESCE(sum(LEAST(refunded_minor, gross_minor)), 0) AS refunded,
                          count(*) FILTER (WHERE person_id IS NULL) AS alone
                     FROM orders WHERE workspace_id = :w AND at >= :a AND at < :b"""
            ),
            {"w": ws.id, "a": start, "b": end},
        )
    ).one()
    return Sales(
        revenue=float(row.net) / scale,
        orders=row.n,
        new_orders=row.fresh,
        new_revenue=float(row.fresh_net) / scale,
        refunded=float(row.refunded) / scale,
        unattributed=row.alone,
    )


async def period_sales(session: AsyncSession, ws: Workspace, period: Period) -> Sales:
    return await sales(
        session,
        ws,
        local_midnight(ws, period.first),
        local_midnight(ws, period.last + timedelta(days=1)),
    )


# -- truth (demo market only) ------------------------------------------------------------------


@dataclass(frozen=True)
class Truth:
    """Revenue that every channel really caused, net of refunds, in a period."""

    revenue: dict[str, float]
    total: float


async def truth(session: AsyncSession, ws: Workspace, period: Period) -> Truth | None:
    state: SimState | None = await session.get(SimState, ws.id) if ws.is_simulated else None
    if state is None or not state.truth:
        return None
    first = (period.first - state.start_day).days
    last = (period.last - state.start_day).days
    total = state.truth["total"]
    if first < 0 or last >= len(total):
        return None
    gross = sum(total[first : last + 1])
    net = (await period_sales(session, ws, period)).revenue
    ratio = net / gross if gross else 1.0
    caused = {c: sum(v[first : last + 1]) * ratio for c, v in state.truth["channels"].items()}
    return Truth(caused, net)


async def truth_period(session: AsyncSession, ws: Workspace) -> Period | None:
    state: SimState | None = await session.get(SimState, ws.id) if ws.is_simulated else None
    if state is None or not state.truth:
        return None
    days = len(state.truth["total"])
    return Period(state.start_day, state.start_day + timedelta(days=days - 1))


# -- late orders ---------------------------------------------------------------------------------


@dataclass
class Development:
    """Credited revenue by visit day and days until the order, for every paid channel."""

    first: date
    today: int  # last complete day, counted from `first`
    revenue: dict[str, F64]
    spend: dict[str, F64]
    orders: dict[str, float]

    def curve(self, channel: str) -> F64:
        pooled = maturity.completeness(maturity.triangle(self.total, self.today))
        if channel not in self.revenue:
            return pooled
        own = maturity.completeness(maturity.triangle(self.revenue[channel], self.today))
        return maturity.blend(own, pooled, self.orders.get(channel, 0.0))

    @property
    def total(self) -> F64:
        return np.asarray(sum(self.revenue.values()), dtype=np.float64)

    def seen(self, channel: str, days: npt.NDArray[np.int64]) -> F64:
        """Revenue so far of the given visit days."""
        matrix = self.revenue.get(channel)
        if matrix is None:
            return np.zeros(len(days))
        return np.array([matrix[d, : self.today - d + 1].sum() for d in days])


async def development(
    session: AsyncSession, ws: Workspace, model: str, *, history: int = 119
) -> Development:
    position = MODELS.index("shapley" if model == "calibrated" else model) + 1
    scale = await factors(session, ws) if model == "calibrated" else {}
    last = today_of(ws) - timedelta(days=1)
    first = last - timedelta(days=history - 1)
    lags = ws.lookback_days + 1
    unit = 10.0 ** decimals(ws.currency)
    local = "CAST(({} + make_interval(mins => :o)) AT TIME ZONE 'UTC' AS date)"
    rows = await session.execute(
        text(
            f"""SELECT t.channel, {local.format("t.touched_at")} AS day,
                       {local.format("o.at")} - {local.format("t.touched_at")} AS lag,
                       sum(t.revenue[{position}]) AS revenue, sum(t.orders[{position}]) AS orders
                  FROM orders o JOIN order_touches t ON t.order_id = o.id
                 WHERE o.workspace_id = :w AND o.at >= :a AND o.at < :b
                 GROUP BY 1, 2, 3"""  # noqa: S608
        ),
        {
            "w": ws.id,
            "a": local_midnight(ws, first),
            "b": local_midnight(ws, last + timedelta(days=1)),
            "o": ws.utc_offset_minutes,
        },
    )
    out = Development(first, history - 1, {}, {}, defaultdict(float))
    for row in rows:
        day = (row.day - first).days
        if day < 0 or not 0 <= row.lag < lags:
            continue
        factor = scale[row.channel].factor if row.channel in scale else 1.0
        matrix = out.revenue.setdefault(row.channel, np.zeros((history, lags)))
        matrix[day, row.lag] += float(row.revenue) / unit * factor
        out.orders[row.channel] += float(row.orders) / 1e6
    report = Report(session, ws, Period(first, last))
    spend = await session.execute(
        text(
            f"""SELECT c.channel, {local.format("a.hour")} AS day, sum(a.spend_minor) AS spend
                  FROM ad_stats a JOIN campaigns c ON c.id = a.campaign_id
                 WHERE a.workspace_id = :w AND a.hour >= :a AND a.hour < :b GROUP BY 1, 2"""  # noqa: S608
        ),
        report._hours,
    )
    for row in spend:
        series = out.spend.setdefault(row.channel, np.zeros(history))
        series[(row.day - first).days] += float(row.spend) / unit
    paid = {c: m for c, m in out.revenue.items() if c in out.spend and c != UNATTRIBUTED}
    out.revenue = paid or {UNATTRIBUTED: np.zeros((history, lags))}
    return out


def forecast_days(
    dev: Development, channel: str, period: Period, *, error: float | None = None
) -> maturity.Forecast | None:
    """The mature ROAS of a channel ("" for all paid channels) in a period."""
    a = max(0, (period.first - dev.first).days)
    b = min(dev.today, (period.last - dev.first).days)
    if a > b:
        return None
    days = np.arange(a, b + 1)
    ages = (dev.today + 1 - days).astype(np.float64)
    if channel:
        if channel not in dev.spend:
            return None
        spend, revenue = dev.spend[channel][days], dev.seen(channel, days)
    else:
        spend = np.asarray(sum(dev.spend.values()))[days] if dev.spend else np.zeros(len(days))
        revenue = np.asarray(sum(dev.seen(c, days) for c in dev.revenue))
    return maturity.forecast(spend, revenue, ages, dev.curve(channel), error=error)


# -- how close is a model to the truth? ----------------------------------------------------------


def accuracy(credited: dict[str, float], known: Truth) -> float:
    """The share of revenue that a model puts in the right place.

    Compares how revenue splits over the marketing channels and "would have come anyway". 1 means
    that every dirham is where it belongs, 0 that none is.
    """
    total = sum(credited.values())
    if total <= 0 or known.total <= 0:
        return 0.0
    wrong = 0.0
    rest_model, rest_truth = 1.0, 1.0
    for channel in MARKETING:
        model = credited.get(channel, 0.0) / total
        real = known.revenue.get(channel, 0.0) / known.total
        rest_model -= model
        rest_truth -= real
        wrong += abs(model - real)
    return 1 - (wrong + abs(rest_model - rest_truth)) / 2


def by_channel(report: Report) -> dict[str, float]:
    out: dict[str, float] = defaultdict(float)
    for (channel, _), cell in report.cells.items():
        out[channel] += cell.revenue
    return dict(out)
