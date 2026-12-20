"""Response curves from past days, and the plan they suggest."""

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import timedelta

import numpy as np
from sqlalchemy.ext.asyncio import AsyncSession

from app.content.channels import PAID
from app.core.errors import Conflict
from app.engine import budget, geo
from app.modules.analytics.service import Period, Report, factors, today_of
from app.modules.experiments.models import Calibration
from app.modules.workspaces.models import Workspace

LEARN_DAYS = 112
OPEN_DAYS = 14  # orders of the last two weeks' visits are still arriving
TYPICAL_DAYS = 14


@dataclass(frozen=True)
class Planner:
    curves: dict[str, budget.Curve]
    now: dict[str, float]  # spend a day
    doubt: dict[str, float]  # how far the credit of a channel may be off, as a log
    tested: frozenset[str]  # channels whose credit an experiment has corrected
    ceiling: float  # what the whole shop sells a day
    period: Period


def doubts(channels: Iterable[str], tests: Mapping[str, Calibration]) -> dict[str, float]:
    """Experiments also show how wrong the credit of clicks is in this shop, and so how much to
    trust the channels that were never tested. Two imaginary tests with the usual error keep the
    first real one from deciding alone."""
    logs = [math.log(t.factor) for t in tests.values()]
    untested = math.sqrt((2 * geo.PRIOR_SPREAD**2 + sum(x * x for x in logs)) / (2 + len(logs)))
    return {
        c: math.log(tests[c].high / tests[c].low) / (2 * 1.645) if c in tests else untested
        for c in channels
    }


async def load_planner(session: AsyncSession, ws: Workspace, model: str) -> Planner:
    """Fit the curves on days whose orders have arrived. Revenue counts on the day of the visit,
    because that is when the money was spent."""
    last = today_of(ws) - timedelta(days=1)
    period = Period(last - timedelta(days=LEARN_DAYS + OPEN_DAYS - 1), last)
    report = await Report(session, ws, period).load(model, "touch")
    curves: dict[str, budget.Curve] = {}
    now: dict[str, float] = {}
    sold = np.zeros(period.days)
    for (channel, _), cell in sorted(report.cells.items()):
        sold += cell.daily_revenue
        if channel not in PAID or cell.spend <= 0:
            continue
        # The median ignores days with a typing mistake or an experiment.
        current = float(np.median(cell.daily_spend[-TYPICAL_DAYS:]))
        curve = budget.fit_curve(cell.daily_spend[:-OPEN_DAYS], cell.daily_revenue[:-OPEN_DAYS])
        if curve is None or current <= 0:
            continue
        curves[channel], now[channel] = curve, current
    if not curves:
        raise Conflict(
            "NOT_ENOUGH_HISTORY",
            "Planning needs at least two weeks of spend and orders per channel",
        )
    tests = await factors(session, ws) if model == "calibrated" else {}
    selling = sold[:-OPEN_DAYS][sold[:-OPEN_DAYS] > 0]
    return Planner(
        curves=curves,
        now=now,
        doubt=doubts(curves, tests),
        tested=frozenset(curves.keys() & tests.keys()),
        ceiling=float(selling.mean()) if len(selling) else math.inf,
        period=period,
    )


async def load_judge(session: AsyncSession, ws: Workspace, model: str, planner: Planner) -> Planner:
    """Whichever model makes a plan, what the experiments found decides how good it is."""
    if model == "calibrated" or not await factors(session, ws):
        return planner
    return await load_planner(session, ws, "calibrated")


@dataclass(frozen=True)
class Plan:
    spend: dict[str, float]
    claimed: float  # extra revenue a day, if the model that made the plan is right
    revenue: budget.Range
    gain: budget.Range
    chance: float


def make_plan(
    planner: Planner, judge: Planner, total: float | None, limits: dict[str, tuple[float, float]]
) -> Plan:
    """Without limits a channel may at most halve or grow by 80%: far away from the days that the
    curve has seen, it is only a guess."""
    low, high = {}, {}
    for channel, spend in planner.now.items():
        low[channel], high[channel] = limits.get(channel, (spend * 0.5, spend * 1.8))
    wanted = total if total is not None else sum(planner.now.values())
    plan = budget.optimize(planner.curves, wanted, low, high)
    claimed = sum(
        planner.curves[c].revenue(s) - planner.curves[c].revenue(planner.now[c])
        for c, s in plan.items()
    )
    revenue, gain, chance = budget.compare_plans(
        judge.curves, planner.now, plan, judge.doubt, judge.ceiling
    )
    return Plan(plan, claimed, revenue, gain, chance)
