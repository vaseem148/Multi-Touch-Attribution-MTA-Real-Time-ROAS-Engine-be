"""Geo experiments: plan, read and apply."""

import uuid
from dataclasses import asdict
from datetime import date, timedelta
from typing import Any

import numpy as np
import structlog
from sqlalchemy import select, text, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.content.channels import BY_KEY
from app.content.currency import decimals
from app.content.regions import REGION_INDEX, REGION_KEYS
from app.core.errors import AppError, Conflict
from app.core.realtime import publish
from app.core.timeutil import utcnow
from app.engine import geo
from app.modules.analytics.service import F64, Period, Report, local_midnight, today_of, truth
from app.modules.experiments.models import Calibration, Experiment
from app.modules.workspaces.models import Workspace

log = structlog.get_logger("experiments")

COOLDOWN = 7  # days after the test in which the missing ads are still felt
MAX_ORDINARY, MIN_PRE = 84, 14
LOOK_BACK = 150


async def regional_sales(
    session: AsyncSession, ws: Workspace, first: date, days: int
) -> tuple[F64, F64]:
    """Net revenue and orders per local day and region."""
    rows = await session.execute(
        text(
            """SELECT CAST((at + make_interval(mins => :o)) AT TIME ZONE 'UTC' AS date) AS day,
                      region, sum(GREATEST(gross_minor - refunded_minor, 0)) AS net, count(*) AS n
                 FROM orders WHERE workspace_id = :w AND at >= :a AND at < :b
                GROUP BY 1, 2"""
        ),
        {
            "w": ws.id,
            "o": ws.utc_offset_minutes,
            "a": local_midnight(ws, first),
            "b": local_midnight(ws, first + timedelta(days=days)),
        },
    )
    revenue, orders = np.zeros((days, len(REGION_KEYS))), np.zeros((days, len(REGION_KEYS)))
    for row in rows:
        if row.region in REGION_INDEX:
            at = (row.day - first).days, REGION_INDEX[row.region]
            revenue[at] += float(row.net) / 10 ** decimals(ws.currency)
            orders[at] += row.n
    return revenue, orders


async def first_order_day(session: AsyncSession, ws: Workspace) -> date | None:
    found = await session.scalar(
        text("SELECT min(at) FROM orders WHERE workspace_id = :w"), {"w": ws.id}
    )
    return (found + timedelta(minutes=ws.utc_offset_minutes)).date() if found else None


async def plan(
    session: AsyncSession, ws: Workspace, channel: str, weeks: int
) -> list[dict[str, Any]]:
    """Region groups that would show the smallest effects, best first."""
    if channel not in BY_KEY or BY_KEY[channel].kind not in ("paid", "owned"):
        raise AppError("UNKNOWN_CHANNEL", "Choose a channel that can be switched off", 422)
    first = await first_order_day(session, ws)
    today = today_of(ws)
    history = min(84, (today - first).days) if first else 0
    test, pre = weeks * 7, 28
    if history < test + pre:
        raise AppError(
            "NOT_ENOUGH_HISTORY",
            f"Planning needs {test + pre} days of orders with a region; there are {history}",
            409,
        )
    sales, orders = await regional_sales(session, ws, today - timedelta(days=history), history)
    found = geo.design(sales, test=test, pre=pre, daily_orders=float(orders.sum()) / history)
    period = Period(today - timedelta(days=28), today - timedelta(days=1))
    report = await Report(session, ws, period).load("shapley")
    cell = next((c for (name, _), c in report.cells.items() if name == channel), None)
    spend = cell.spend / 28 if cell else 0.0
    out = []
    for d in found:
        daily = float(sales[-28:].sum()) / 28 * d.share
        out.append(
            {
                "regions": [REGION_KEYS[r] for r in d.regions],
                "share": round(d.share, 4),
                "mde": round(d.mde, 4),
                "noise": round(d.noise, 4),
                "revenueAtRisk": round(daily * test, 2),
                "spendSaved": round(spend * d.share * test, 2),
                # The smallest ROAS that the test can tell from zero.
                "detectableRoas": round(d.mde * daily / (spend * d.share), 2) if spend else None,
            }
        )
    return out


async def ordinary_days(
    session: AsyncSession, ws: Workspace, test: Experiment, start: date, end: date, today: date
) -> list[date]:
    """The days closest to the test on which no experiment was running or echoing.

    Days after the test count as well. A region that slowly drifts away from the others is then
    judged from both sides, so a result gets sharper when it is read again some weeks later.
    """
    first = await first_order_day(session, ws)
    if first is None:
        return []
    others = await session.execute(
        select(Experiment.start_day, Experiment.end_day).where(
            Experiment.workspace_id == ws.id,
            Experiment.id != test.id,
            Experiment.status.in_(("running", "done", "stopped")),
        )
    )
    busy = [(a, b + timedelta(days=COOLDOWN)) for a, b in others if a and b]
    back = end + timedelta(days=COOLDOWN)
    near = [(i, start - timedelta(days=i)) for i in range(1, LOOK_BACK + 1)]
    near += [(i + 1, back + timedelta(days=i)) for i in range((today - back).days)]
    free = [d for _, d in sorted(near) if d >= first and not any(a <= d < b for a, b in busy)]
    return sorted(free[:MAX_ORDINARY])


async def analyze(session: AsyncSession, ws: Workspace, test: Experiment) -> dict[str, Any]:
    if test.start_day is None or test.end_day is None:
        raise Conflict("NOT_STARTED", "The experiment has not started")
    today = today_of(ws)
    end = min(test.end_day, today)
    test_days = (end - test.start_day).days
    if test_days < 7:
        raise Conflict("TOO_EARLY", "Read the result after at least 7 full days")
    ordinary = await ordinary_days(session, ws, test, test.start_day, test.end_day, today)
    before = [d for d in ordinary if d < test.start_day]
    if len(before) < MIN_PRE:
        raise Conflict("NOT_ENOUGH_HISTORY", f"The test needs {MIN_PRE} days of orders before it")
    tail = min(COOLDOWN, (today - test.end_day).days) if today > test.end_day else 0
    during = [test.start_day + timedelta(days=i) for i in range(test_days + tail)]
    days, pre = ordinary + during, len(ordinary)
    sales, orders = await regional_sales(session, ws, days[0], (max(days) - days[0]).days + 1)
    rows = [(d - days[0]).days for d in days]
    treated = [REGION_INDEX[r] for r in test.regions]
    try:
        effect = geo.analyze(sales, treated, rows, pre)
    except ValueError as exc:
        raise Conflict("NOT_ENOUGH_HISTORY", str(exc)) from exc

    # Ad platforms were paused in the treated regions, so the rest shows what they would have spent.
    usual = orders[rows[:pre]]
    share = float(usual[:, treated].sum() / max(1.0, usual.sum()))
    elsewhere = await Report(session, ws, Period(test.start_day, end - timedelta(days=1))).load(
        "shapley", "touch"
    )
    paused = sum(c.spend for (name, _), c in elsewhere.cells.items() if name == test.channel)
    saved = paused * share / (1 - share)
    window = Period(test.start_day - timedelta(days=28), end - timedelta(days=1))
    around = await Report(session, ws, window).load("shapley", "touch")
    mine = next((c for (name, _), c in around.cells.items() if name == test.channel), None)
    attributed = mine.roas if mine else None
    platform = mine.platform_revenue / mine.spend if mine and mine.spend > 0 else None

    shown = [*range(len(before)), *range(pre, len(days))]
    result: dict[str, Any] = {
        "lift": effect.lift,
        "low": effect.low,
        "high": effect.high,
        "pValue": effect.p_value,
        "missingRevenue": effect.missing,
        "savedSpend": saved,
        "testDays": test_days,
        "preDays": len(before),
        "daysAfter": pre - len(before),
        "cooldownDays": tail,
        "fitError": effect.fit_error,
        "series": {  # the days before, then the test
            "days": [days[i].isoformat() for i in shown],
            "actual": [round(effect.actual[i], 2) for i in shown],
            "expected": [round(effect.expected[i], 2) for i in shown],
        },
        "weights": {REGION_KEYS[r]: round(w, 4) for r, w in effect.weights.items()},
        # How much the regions with ads moved on the same days, compared with each other.
        "placebos": {REGION_KEYS[r]: round(v, 4) for r, v in effect.placebos.items()},
        "attributedRoas": attributed,
        "platformRoas": platform if platform else None,
        "verdict": "effect" if effect.p_value <= 0.10 and effect.lift < 0 else "unclear",
        "final": today >= test.end_day,
    }
    if saved > 0:
        iroas = effect.missing / saved
        low, high = (-v * effect.base / saved for v in (effect.high, effect.low))
        # The interval is wider than 1.64 standard errors, because few regions are compared.
        error = max((high - low) / (2 * geo.Z_ALPHA), 1e-6)
        result.update(iroas=iroas, iroasLow=low, iroasHigh=high)
        if attributed:
            result["calibration"] = asdict(geo.calibrate(iroas, error, attributed))
        # Claims that lie above everything the experiment allows.
        result["platformRuledOut"] = bool(platform and high < platform)
        result["modelRuledOut"] = bool(attributed and not low <= attributed <= high)
    known = await truth(session, ws, window)
    if known and mine and mine.spend > 0:
        result["trueRoas"] = known.revenue.get(test.channel, 0.0) / mine.spend
    return result


async def analyze_and_store(session: AsyncSession, ws: Workspace, test: Experiment) -> None:
    test.result = await analyze(session, ws, test)
    test.analyzed_at = utcnow()
    if test.status == "running" and test.result["final"]:
        test.status = "done"
    await publish(
        session, ws.id, {"type": "experiment.updated", "id": str(test.id), "status": test.status}
    )


async def read_in_background(session: AsyncSession, ws: Workspace, test: Experiment) -> None:
    """A test that cannot be read (yet) must not stop the rest of the background work."""
    try:
        await analyze_and_store(session, ws, test)
    except AppError as exc:
        log.warning("experiment_not_read", experiment_id=str(test.id), code=exc.code)


async def apply_calibration(
    session: AsyncSession, ws: Workspace, test: Experiment, user_id: uuid.UUID | None
) -> Calibration:
    """Teach the model: from now on the channel's credit is scaled by what the test measured."""
    found = (test.result or {}).get("calibration")
    if not found:
        raise Conflict("NO_RESULT", "Read the result of the experiment first")
    await session.execute(
        update(Calibration)
        .where(
            Calibration.workspace_id == ws.id,
            Calibration.channel == test.channel,
            Calibration.active.is_(True),
        )
        .values(active=False)
    )
    row = Calibration(
        workspace_id=ws.id,
        channel=test.channel,
        experiment_id=test.id,
        factor=found["factor"],
        low=found["low"],
        high=found["high"],
        applied_by=user_id,
    )
    session.add(row)
    await session.flush()
    return row
