"""The reports behind the analytics endpoints."""

import uuid
from collections.abc import Callable, Sequence
from datetime import timedelta
from typing import Any, Literal

import numpy as np
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.content.channels import BY_KEY, MARKETING, PAID, UNATTRIBUTED
from app.content.currency import decimals
from app.core.errors import NotFound
from app.engine import maturity
from app.engine.credit import MODELS
from app.engine.decompose import lmdi
from app.modules.analytics import schemas as out
from app.modules.analytics.service import (
    ALL_MODELS,
    BASELINE,
    Cell,
    Development,
    Period,
    Report,
    accuracy,
    by_channel,
    development,
    factors,
    forecast_days,
    local_midnight,
    period_sales,
    sales,
    today_of,
    truth,
    truth_period,
)
from app.modules.workspaces.access import workspace_now
from app.modules.workspaces.models import Workspace
from app.pipeline.models import NO_CAMPAIGN
from app.pipeline.workspace import active_run

EMPTY = Cell()
# Journeys of one order as "a>b>c", with repeated channels written once.
PATHS = """
    SELECT s.order_id, string_agg(s.channel, '>' ORDER BY s.seq) AS path, max(s.visits) AS visits,
           min(s.first_at) AS first_at
      FROM (SELECT t.order_id, t.seq, t.channel,
                   min(t.touched_at) OVER (PARTITION BY t.order_id) AS first_at,
                   count(*) OVER (PARTITION BY t.order_id) AS visits,
                   lag(t.channel) OVER (PARTITION BY t.order_id ORDER BY t.seq) AS before
              FROM order_touches t JOIN orders o ON o.id = t.order_id
             WHERE {where}) s
     WHERE s.before IS DISTINCT FROM s.channel GROUP BY s.order_id"""


def ratio(a: float, b: float) -> float | None:
    return a / b if b > 0 else None


def period_out(period: Period) -> out.PeriodOut:
    return out.PeriodOut(first=period.first, last=period.last)


def numbers(cell: Cell) -> out.Numbers:
    return out.Numbers(
        spend=cell.spend,
        revenue=cell.revenue,
        orders=cell.orders,
        new_orders=cell.new_orders,
        roas=cell.roas,
        cost_per_order=ratio(cell.spend, cell.orders) if cell.spend else None,
        cost_per_new_order=ratio(cell.spend, cell.new_orders) if cell.spend else None,
    )


async def calibrations(session: AsyncSession, ws: Workspace) -> list[out.CalibrationOut]:
    found = await factors(session, ws)
    return [out.CalibrationOut.model_validate(found[c]) for c in sorted(found)]


async def performance(
    session: AsyncSession,
    ws: Workspace,
    period: Period,
    model: str,
    basis: Literal["order", "touch"],
    *,
    by_campaign: bool,
    channel: str | None = None,
) -> out.PerformanceOut:
    now = await Report(session, ws, period).load(model, basis, by_campaign=by_campaign)
    old = await Report(session, ws, period.before()).load(model, basis, by_campaign=by_campaign)
    names: dict[uuid.UUID, str] = {}
    if by_campaign:
        found = await session.execute(
            text("SELECT id, name FROM campaigns WHERE workspace_id = :w"), {"w": ws.id}
        )
        names = {row.id: row.name for row in found}
    blank = [0.0] * period.days
    rows = []
    for key in now.cells.keys() | old.cells.keys():
        if channel and key[0] != channel:
            continue
        cell, before = now.cells.get(key, EMPTY), old.cells.get(key, EMPTY)
        claims = cell.platform_revenue > 0 and cell.spend > 0
        rows.append(
            out.PerformanceRow(
                **numbers(cell).model_dump(),
                channel=key[0],
                campaign_id=key[1] if key[1] != NO_CAMPAIGN else None,
                campaign=names.get(key[1]),
                impressions=cell.impressions,
                clicks=cell.clicks,
                visits=cell.sessions,
                click_price=ratio(cell.spend, cell.clicks) if cell.spend else None,
                conversion_rate=ratio(cell.orders, cell.sessions),
                platform_orders=cell.platform_orders,
                platform_revenue=cell.platform_revenue,
                platform_roas=cell.platform_revenue / cell.spend if claims else None,
                previous=numbers(before),
                daily_spend=[round(float(v), 2) for v in cell.daily_spend] or blank,
                daily_revenue=[round(float(v), 2) for v in cell.daily_revenue] or blank,
            )
        )
    rows.sort(key=lambda r: (-r.revenue, -r.spend, r.channel, r.campaign or ""))
    return out.PerformanceOut(
        period=period_out(period),
        previous=period_out(period.before()),
        model=model,
        basis=basis,
        rows=rows,
        calibrations=await calibrations(session, ws),
    )


def _paid(report: Report) -> Cell:
    """All spend, with the revenue that is credited to paid channels."""
    days = report.period.days
    total = Cell(daily_spend=np.zeros(days), daily_revenue=np.zeros(days))
    for (channel, _), cell in report.cells.items():
        if channel not in BY_KEY or BY_KEY[channel].kind != "paid":
            continue
        total.spend += cell.spend
        total.daily_spend += cell.daily_spend
        total.revenue += cell.revenue
        total.orders += cell.orders
        total.platform_orders += cell.platform_orders
        total.platform_revenue += cell.platform_revenue
        total.daily_revenue += cell.daily_revenue
    return total


def _forecast_out(
    dev: Development, channel: str, period: Period, error: float | None
) -> out.ForecastOut | None:
    found = forecast_days(dev, channel, period, error=error)
    if found is None:
        return None
    return out.ForecastOut(
        channel=channel or None,
        roas_now=found.roas_now,
        roas_mature=found.roas_mature,
        low=found.low,
        high=found.high,
        complete=found.complete,
    )


def _backtests(dev: Development) -> maturity.Backtests:
    if not dev.spend:
        return maturity.Backtests()
    spend = np.asarray(sum(dev.spend.values()), dtype=np.float64)
    return maturity.backtest(dev.total, spend, dev.today)


async def overview(
    session: AsyncSession, ws: Workspace, period: Period, model: str
) -> out.OverviewOut:
    now = await Report(session, ws, period).load(model)
    old = await Report(session, ws, period.before()).load(model)
    paid, before = _paid(now), _paid(old)
    sold = await period_sales(session, ws, period)
    sold_before = await period_sales(session, ws, period.before())
    dev = await development(session, ws, model)
    daily = sum((c.daily_revenue for c in now.cells.values()), np.zeros(period.days))

    def kpi(a: float | None, b: float | None) -> out.Kpi:
        return out.Kpi(value=a, previous=b)

    return out.OverviewOut(
        period=period_out(period),
        previous=period_out(period.before()),
        model=model,
        kpis={
            "revenue": kpi(sold.revenue, sold_before.revenue),
            "orders": kpi(sold.orders, sold_before.orders),
            "spend": kpi(paid.spend, before.spend),
            "roas": kpi(paid.roas, before.roas),
            "mer": kpi(ratio(sold.revenue, paid.spend), ratio(sold_before.revenue, before.spend)),
            "costPerNewOrder": kpi(
                ratio(paid.spend, sold.new_orders), ratio(before.spend, sold_before.new_orders)
            ),
            "orderValue": kpi(
                ratio(sold.revenue, sold.orders), ratio(sold_before.revenue, sold_before.orders)
            ),
            "refunds": kpi(sold.refunded, sold_before.refunded),
        },
        platform_orders=paid.platform_orders,
        platform_revenue=paid.platform_revenue,
        credited_orders=paid.orders,
        forecast=_forecast_out(dev, "", period, _backtests(dev).error),
        days=[
            out.DayOut(
                day=period.first + timedelta(days=i),
                spend=round(float(paid.daily_spend[i]), 2),
                revenue=round(float(daily[i]), 2),
                credited=round(float(paid.daily_revenue[i]), 2),
            )
            for i in range(period.days)
        ],
    )


async def live(session: AsyncSession, ws: Workspace, model: str) -> out.LiveOut:
    now = workspace_now(ws)
    midnight = local_midnight(ws, today_of(ws))
    scale = 10.0 ** decimals(ws.currency)

    async def totals(shift: timedelta) -> out.LiveTotals:
        start, end = midnight - shift, now - shift + timedelta(microseconds=1)
        sold = await sales(session, ws, start, end)
        row = (
            await session.execute(
                text(
                    """SELECT (SELECT count(*) FROM touchpoints WHERE workspace_id = :w
                                  AND at >= :a AND at < :b) AS visits,
                              (SELECT COALESCE(sum(spend_minor), 0) FROM ad_stats
                                WHERE workspace_id = :w AND hour >= :a
                                  AND hour + interval '1 hour' <= :b) AS spend"""
                ),
                {"w": ws.id, "a": start, "b": end},
            )
        ).one()
        return out.LiveTotals(
            revenue=sold.revenue,
            orders=sold.orders,
            visits=row.visits,
            spend=float(row.spend) / scale,
        )

    visits = await session.execute(
        text(
            """SELECT channel, count(*) AS n FROM touchpoints WHERE workspace_id = :w
                  AND at > :a AND at <= :b GROUP BY 1 ORDER BY 2 DESC"""
        ),
        {"w": ws.id, "a": now - timedelta(hours=1), "b": now},
    )
    recent = "o.id IN (SELECT id FROM orders WHERE workspace_id = :w ORDER BY at DESC LIMIT 12)"
    position = MODELS.index("shapley" if model == "calibrated" else model) + 1
    orders = await session.execute(
        text(
            f"""SELECT o.id, o.external_id, o.at, o.region, o.is_new, p.path,
                       GREATEST(o.gross_minor - o.refunded_minor, 0) AS net,
                       (SELECT t.channel FROM order_touches t WHERE t.order_id = o.id
                         GROUP BY t.channel ORDER BY sum(t.revenue[{position}]) DESC, t.channel
                         LIMIT 1) AS winner
                  FROM orders o LEFT JOIN ({PATHS.format(where=recent)}) p ON p.order_id = o.id
                 WHERE {recent} ORDER BY o.at DESC, o.id DESC"""  # noqa: S608
        ),
        {"w": ws.id},
    )
    return out.LiveOut(
        clock=now,
        today=await totals(timedelta(0)),
        yesterday=await totals(timedelta(days=1)),
        visits_by_channel={row.channel: row.n for row in visits},
        orders=[
            out.LiveOrder(
                id=row.id,
                external_id=row.external_id,
                at=row.at,
                revenue=float(row.net) / scale,
                region=row.region,
                is_new=row.is_new,
                path=_steps(row.path),
                winner=row.winner,
            )
            for row in orders
        ],
    )


def _steps(path: str | None) -> list[str]:
    return [s for s in (path or "").split(">") if s and s != UNATTRIBUTED]


async def compare_models(session: AsyncSession, ws: Workspace, period: Period) -> out.ModelsOut:
    known = await truth(session, ws, period)
    credited: dict[str, dict[str, float]] = {}
    spend, platform = dict.fromkeys(MARKETING, 0.0), dict.fromkeys(MARKETING, 0.0)
    for model in ALL_MODELS:
        report = await Report(session, ws, period).load(model)
        credited[model] = by_channel(report)
        if model != ALL_MODELS[0]:
            continue
        for (channel, _), cell in report.cells.items():
            if cell.spend:
                spend[channel] = spend.get(channel, 0.0) + cell.spend
                platform[channel] = platform.get(channel, 0.0) + cell.platform_revenue
    run = await active_run(session, ws.id)
    all_days = await truth_period(session, ws)
    seen = {c for by in credited.values() for c in by}
    real = None
    if known:
        real = {**known.revenue, BASELINE: known.total - sum(known.revenue.values())}
    return out.ModelsOut(
        period=period_out(period),
        channels=[*(c for c in BY_KEY if c in seen or c in MARKETING), BASELINE],
        spend=spend,
        revenue=credited,
        platform_revenue=platform,
        truth=real,
        accuracy={m: accuracy(by, known) for m, by in credited.items()} if known else None,
        truth_period=period_out(all_days) if all_days else None,
        training=out.TrainingOut(
            id=run.id,
            trained_at=run.trained_at,
            window_from=run.window_from,
            window_to=run.window_to,
            journeys=int(run.metrics.get("journeys", 0)),
            orders=int(run.metrics.get("orders", 0)),
            auc=run.metrics.get("auc"),
            markov_order=run.metrics.get("markovOrder"),
            seconds=run.seconds,
        )
        if run
        else None,
        calibrations=await calibrations(session, ws),
    )


IN_PERIOD = "o.workspace_id = :w AND o.at >= :a AND o.at < :b"


def _window(ws: Workspace, period: Period) -> dict[str, Any]:
    return {
        "w": ws.id,
        "a": local_midnight(ws, period.first),
        "b": local_midnight(ws, period.last + timedelta(days=1)),
    }


async def journeys(session: AsyncSession, ws: Workspace, period: Period) -> out.JourneysOut:
    scale, window = 10.0 ** decimals(ws.currency), _window(ws, period)
    base = f"""WITH p AS ({PATHS.format(where=IN_PERIOD)}),
                    j AS (SELECT p.*, GREATEST(o.gross_minor - o.refunded_minor, 0) AS net,
                                 EXTRACT(EPOCH FROM o.at - p.first_at) / 86400 AS days
                            FROM p JOIN orders o ON o.id = p.order_id
                           WHERE p.path <> '{UNATTRIBUTED}')"""  # noqa: S608

    async def grouped(key: str) -> list[Any]:
        statement = f"""{base} SELECT {key} AS k, count(*) AS n, sum(net) AS net
                                 FROM j GROUP BY 1 ORDER BY 1"""  # noqa: S608
        return list(await session.execute(text(statement), window))

    paths = await session.execute(
        text(
            f"""{base} SELECT path, count(*) AS n, sum(net) AS net, avg(visits) AS visits,
                       avg(days) AS days FROM j GROUP BY path ORDER BY n DESC, net DESC LIMIT 40"""  # noqa: S608
        ),
        window,
    )
    roles = await session.execute(
        text(
            f"""WITH t AS (SELECT t.channel, t.seq, max(t.seq) OVER (PARTITION BY t.order_id) AS top
                             FROM order_touches t JOIN orders o ON o.id = t.order_id
                            WHERE {IN_PERIOD} AND t.channel <> :none)
                SELECT channel, count(*) FILTER (WHERE seq = 0 AND top > 0) AS first,
                       count(*) FILTER (WHERE seq > 0 AND seq < top) AS middle,
                       count(*) FILTER (WHERE seq = top AND top > 0) AS last,
                       count(*) FILTER (WHERE top = 0) AS alone
                  FROM t GROUP BY 1 ORDER BY count(*) DESC"""  # noqa: S608
        ),
        {**window, "none": UNATTRIBUTED},
    )
    names = ["0-1", "1-3", "3-7", "7-14", "14-21", "21+"]
    lengths = [
        out.BucketOut(
            key=f"{r.k}+" if r.k == 8 else str(r.k), orders=r.n, revenue=float(r.net) / scale
        )
        for r in await grouped("LEAST(visits, 8)")
    ]
    return out.JourneysOut(
        period=period_out(period),
        orders=sum(b.orders for b in lengths),
        paths=[
            out.PathOut(
                steps=_steps(r.path),
                orders=r.n,
                revenue=float(r.net) / scale,
                visits=float(r.visits),
                days=float(r.days),
            )
            for r in paths
        ],
        visits=lengths,
        days=[
            out.BucketOut(key=names[r.k], orders=r.n, revenue=float(r.net) / scale)
            for r in await grouped("width_bucket(days, ARRAY[1, 3, 7, 14, 21])")
        ],
        roles=[out.RoleOut.model_validate(r) for r in roles],
    )


async def orders(
    session: AsyncSession,
    ws: Workspace,
    period: Period,
    *,
    channel: str | None,
    search: str | None,
    page: int,
    page_size: int,
) -> out.OrdersOut:
    scale = 10.0 ** decimals(ws.currency)
    where, params = IN_PERIOD, _window(ws, period)
    if channel:
        where += (
            " AND EXISTS (SELECT 1 FROM order_touches x WHERE x.order_id = o.id AND x.channel = :c)"
        )
        params["c"] = channel
    if search:  # in the whole history
        where = "o.workspace_id = :w AND o.external_id ILIKE :s"
        escaped = search.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        params = {"w": ws.id, "s": f"{escaped}%"}
    total = await session.scalar(
        text(f"SELECT count(*) FROM orders o WHERE {where}"),  # noqa: S608
        params,
    )
    some = f"""SELECT o.id FROM orders o WHERE {where} ORDER BY o.at DESC, o.id DESC
                LIMIT :n OFFSET :skip"""  # noqa: S608
    rows = await session.execute(
        text(
            f"""WITH page AS MATERIALIZED ({some})
                SELECT o.id, o.external_id, o.at, o.region, o.is_new, o.source, p.path,
                       GREATEST(o.gross_minor - o.refunded_minor, 0) AS net, o.refunded_minor
                  FROM orders o
                  LEFT JOIN ({PATHS.format(where="o.id IN (SELECT id FROM page)")}) p
                         ON p.order_id = o.id
                 WHERE o.id IN (SELECT id FROM page) ORDER BY o.at DESC, o.id DESC"""  # noqa: S608
        ),
        {**params, "n": page_size, "skip": (page - 1) * page_size},
    )
    return out.OrdersOut(
        items=[
            out.OrderRow(
                id=r.id,
                external_id=r.external_id,
                at=r.at,
                revenue=float(r.net) / scale,
                refunded=float(r.refunded_minor) / scale,
                region=r.region,
                is_new=r.is_new,
                source=r.source,
                path=_steps(r.path),
            )
            for r in rows
        ],
        total=total or 0,
        page=page,
        page_size=page_size,
    )


async def _credits(
    session: AsyncSession, ws: Workspace
) -> Callable[[str, Sequence[int]], dict[str, float]]:
    """Turns the stored credit of a touch into revenue per model."""
    scale, known = 10.0 ** decimals(ws.currency), await factors(session, ws)

    def read(channel: str, revenue: Sequence[int]) -> dict[str, float]:
        credit = {m: round(v / scale, 3) for m, v in zip(MODELS, revenue, strict=True)}
        factor = known[channel].factor if channel in known else 1.0
        return {**credit, "calibrated": round(credit["shapley"] * factor, 3)}

    return read


async def own_journey(
    session: AsyncSession, ws: Workspace, external_id: str
) -> out.OwnJourneyOut | None:
    """For the buyer, who has no account. Anybody could enter another person's email at the
    checkout, so visits from devices other than the buyer's are counted but not shown."""
    order = (
        await session.execute(
            text(
                """SELECT id, device_id FROM orders
                    WHERE workspace_id = :w AND external_id = :x AND credited_at IS NOT NULL"""
            ),
            {"w": ws.id, "x": external_id},
        )
    ).one_or_none()
    if order is None:
        return None
    rows = (
        await session.execute(
            text(
                """SELECT t.touched_at, t.channel, c.name AS campaign, t.revenue,
                          v.device_id IS NOT DISTINCT FROM :d AS own
                     FROM order_touches t JOIN touchpoints v ON v.id = t.touch_id
                     LEFT JOIN campaigns c ON c.id = t.campaign_id
                    WHERE t.order_id = :i ORDER BY t.seq"""
            ),
            {"i": order.id, "d": order.device_id},
        )
    ).all()
    read = await _credits(session, ws)
    return out.OwnJourneyOut(
        steps=[
            out.StepOut(
                at=r.touched_at,
                channel=r.channel,
                campaign=r.campaign,
                credit=read(r.channel, r.revenue),
            )
            for r in rows
            if r.own
        ],
        other_devices=sum(not r.own for r in rows),
    )


async def order_detail(session: AsyncSession, ws: Workspace, order_id: int) -> out.OrderOut:
    scale = 10.0 ** decimals(ws.currency)
    order = (
        await session.execute(
            text("SELECT * FROM orders WHERE id = :i AND workspace_id = :w"),
            {"i": order_id, "w": ws.id},
        )
    ).one_or_none()
    if order is None:
        raise NotFound("Order")
    rows = (
        await session.execute(
            text(
                """SELECT t.touched_at, t.channel, c.name AS campaign, v.region, v.form,
                          v.device_id, t.revenue
                     FROM order_touches t LEFT JOIN touchpoints v ON v.id = t.touch_id
                     LEFT JOIN campaigns c ON c.id = t.campaign_id
                    WHERE t.order_id = :i ORDER BY t.seq"""
            ),
            {"i": order_id},
        )
    ).all()
    earlier = await session.scalar(
        text("SELECT count(*) FROM orders WHERE person_id = :p AND at < :at AND workspace_id = :w"),
        {"p": order.person_id, "at": order.at, "w": ws.id},
    )
    read = await _credits(session, ws)
    device_numbers: dict[int, int] = {}
    touches: list[out.TouchOut] = []
    path: list[str] = []
    for r in rows:
        if r.device_id is not None:
            device_numbers.setdefault(r.device_id, len(device_numbers) + 1)
        touches.append(
            out.TouchOut(
                at=r.touched_at,
                channel=r.channel,
                campaign=r.campaign,
                region=r.region,
                form=r.form,
                device=device_numbers.get(r.device_id),
                credit=read(r.channel, r.revenue),
            )
        )
        if not path or path[-1] != r.channel:
            path.append(r.channel)
    return out.OrderOut(
        id=order.id,
        external_id=order.external_id,
        at=order.at,
        revenue=max(order.gross_minor - order.refunded_minor, 0) / scale,
        refunded=order.refunded_minor / scale,
        gross=order.gross_minor / scale,
        region=order.region,
        is_new=order.is_new,
        source=order.source,
        consent=order.consent,
        path=[c for c in path if c != UNATTRIBUTED],
        devices=len(device_numbers),
        earlier_orders=earlier or 0,
        touches=touches,
    )


async def maturity_report(session: AsyncSession, ws: Workspace, model: str) -> out.MaturityOut:
    dev = await development(session, ws, model)
    tests = _backtests(dev)
    last = today_of(ws) - timedelta(days=1)
    week = Period(last - timedelta(days=6), last)
    channels = [c for c in PAID if c in dev.spend]
    found = [_forecast_out(dev, c, week, tests.error) for c in ("", *channels)]
    return out.MaturityOut(
        model=model,
        week=period_out(week),
        forecasts=[f for f in found if f is not None],
        curves=[
            out.CurveOut(channel=c or None, share=[round(float(v), 4) for v in dev.curve(c)])
            for c in ("", *channels)
        ],
        backtests=[
            out.BacktestOut(
                day=dev.first + timedelta(days=b.cutoff),
                predicted=b.predicted,
                naive=b.naive,
                actual=b.actual,
            )
            for b in tests.runs
        ],
        error_predicted=tests.mean_error("predicted"),
        error_naive=tests.mean_error("naive"),
    )


async def explain(
    session: AsyncSession, ws: Workspace, period: Period, model: str
) -> out.ExplainOut:
    """ROAS is the sum over channels of budget share x clicks per dirham x orders per click x order
    value. Each channel's part is split exactly between these four."""
    now = await Report(session, ws, period).load(model)
    old = await Report(session, ws, period.before()).load(model)
    after, before = _paid(now), _paid(old)

    def part(report: Report, channel: str, total: float) -> float:
        cell = report.cells.get((channel, NO_CAMPAIGN))
        return cell.revenue / total if cell and total > 0 else 0.0

    def split(report: Report, channel: str, total: float) -> dict[str, float] | None:
        cell = report.cells.get((channel, NO_CAMPAIGN))
        if cell is None or min(cell.spend, cell.clicks, cell.orders, cell.revenue, total) <= 0:
            return None
        return {
            "budget_mix": cell.spend / total,
            "conversion_rate": cell.orders / cell.clicks,
            "order_value": cell.revenue / cell.orders,
            "click_price": cell.clicks / cell.spend,
        }

    effects = []
    for channel in BY_KEY:
        if BY_KEY[channel].kind != "paid":
            continue
        change = part(now, channel, after.spend) - part(old, channel, before.spend)
        a, b = split(old, channel, before.spend), split(now, channel, after.spend)
        found = lmdi(a, b) if a and b else {}
        if not change and not found:
            continue
        rest = change - sum(found.values())
        effects.append(
            out.EffectOut(
                channel=channel,
                budget_mix=found.get("budget_mix", 0.0),
                conversion_rate=found.get("conversion_rate", 0.0),
                order_value=found.get("order_value", 0.0),
                click_price=found.get("click_price", 0.0),
                other=rest if abs(rest) > 1e-9 else 0.0,
                total=change,
            )
        )
    effects.sort(key=lambda e: -abs(e.total))
    return out.ExplainOut(
        period=period_out(period),
        previous=period_out(period.before()),
        model=model,
        roas_before=before.roas,
        roas_after=after.roas,
        effects=effects,
    )
