"""Budget planner: response curves, the best split, and a test of it in the simulated market."""

import asyncio
import uuid
from datetime import date, timedelta
from typing import Annotated

from fastapi import APIRouter, Depends, Query
from pydantic import Field, model_validator

from app.content.channels import PAID
from app.core.errors import AppError
from app.core.realtime import publish
from app.core.schemas import ERROR_RESPONSES, ApiModel
from app.deps import ServicesDep, SessionDep
from app.engine.budget import Range
from app.modules.analytics.service import check_model, today_of
from app.modules.auth.deps import AuthUser, LimiterDep
from app.modules.budget.service import Plan, Planner, load_judge, load_planner, make_plan
from app.modules.workspaces.access import require_workspace
from app.modules.workspaces.models import Role, Workspace
from app.sim.live import compare_budgets
from app.sim.models import SimState
from app.sim.scenario import change_schedule
from app.sim.world import BudgetChange

router = APIRouter(tags=["budget"], responses=ERROR_RESPONSES)
CURVE_POINTS = 25


class PointOut(ApiModel):
    spend: float
    revenue: float


class CurveOut(ApiModel):
    channel: str
    spend: float = Field(description="A normal day now")
    revenue: float = Field(description="Revenue a day that the curve expects for it")
    marginal: float = Field(description="Revenue of one more unit of spend a day")
    average: float
    elasticity: float = Field(description="1% more spend brings this many percent more revenue")
    elasticity_error: float
    days: int
    fit: float = Field(description="Share of the day-to-day changes that the curve explains")
    points: list[PointOut]


class CurvesOut(ApiModel):
    model: str
    first: date
    last: date
    total: float
    curves: list[CurveOut]


class Limit(ApiModel):
    low: float = Field(ge=0, le=10_000_000)
    high: float = Field(ge=0, le=10_000_000)

    @model_validator(mode="after")
    def _ordered(self) -> "Limit":
        if self.low > self.high:
            raise ValueError("The lowest budget must not be above the highest")
        return self


class OptimizeIn(ApiModel):
    total: float | None = Field(default=None, gt=0, le=10_000_000, description="Spend a day")
    limits: dict[str, Limit] = Field(default_factory=dict, max_length=20)
    model: str | None = None


class RangeOut(ApiModel):
    expected: float
    low: float
    high: float


class PlanRow(ApiModel):
    channel: str
    now: float
    plan: float
    change: float = Field(description="0.2 = 20% more")
    revenue_now: float
    revenue_plan: float
    marginal_plan: float
    tested: bool = Field(description="An experiment has checked the credit of this channel")


class PlanOut(ApiModel):
    model: str
    total_now: float
    total_plan: float
    rows: list[PlanRow]
    claimed_gain: float = Field(description="Extra revenue a day, if this model is right")
    checked: bool = Field(description="Experiments, not this model, judged the plan")
    revenue: RangeOut = Field(description="Revenue a day of the paid channels, 80% range")
    gain: RangeOut
    chance: float = Field(description="Probability that the plan beats today's split")


class BudgetIn(ApiModel):
    spend: dict[str, float] = Field(min_length=1, max_length=20, description="Channel -> a day")

    @model_validator(mode="after")
    def _known(self) -> "BudgetIn":
        for channel, value in self.spend.items():
            if channel not in PAID:
                raise ValueError(f"Not a paid channel: {channel}"[:100])
            if not 0 <= value <= 10_000_000:
                raise ValueError("A budget must be between 0 and 10,000,000")
        return self


class WeekOut(ApiModel):
    week: int
    now: float
    plan: float


class SimulationOut(ApiModel):
    days: int
    revenue_now: float
    revenue_plan: float
    spend_now: float
    spend_plan: float
    gain: float = Field(description="Extra revenue, minus extra spend")
    weeks: list[WeekOut]


class AppliedOut(ApiModel):
    start: date
    factors: dict[str, float]


def _range(value: Range) -> RangeOut:
    return RangeOut(expected=value.expected, low=value.low, high=value.high)


def plan_out(planner: Planner, plan: Plan, model: str, *, checked: bool) -> PlanOut:
    rows = []
    for channel, now in planner.now.items():
        curve, then = planner.curves[channel], plan.spend.get(channel, 0.0)
        rows.append(
            PlanRow(
                channel=channel,
                now=round(now, 2),
                plan=round(then, 2),
                change=then / now - 1,
                revenue_now=curve.revenue(now),
                revenue_plan=curve.revenue(then),
                marginal_plan=curve.marginal(then) if then > 0 else 0.0,
                tested=channel in planner.tested,
            )
        )
    return PlanOut(
        model=model,
        total_now=sum(planner.now.values()),
        total_plan=sum(plan.spend.values()),
        rows=rows,
        claimed_gain=plan.claimed,
        checked=checked,
        revenue=_range(plan.revenue),
        gain=_range(plan.gain),
        chance=plan.chance,
    )


@router.get("/workspaces/{workspace_id}/budget/curves", response_model=CurvesOut)
async def curves(
    workspace_id: uuid.UUID,
    user: AuthUser,
    session: SessionDep,
    model: Annotated[str | None, Query(max_length=16)] = None,
) -> CurvesOut:
    ws, _ = await require_workspace(session, workspace_id, user.id)
    model = check_model(model, ws)
    planner = await load_planner(session, ws, model)
    out = []
    for channel, curve in planner.curves.items():
        now = planner.now[channel]
        top = now * 2.2
        out.append(
            CurveOut(
                channel=channel,
                spend=now,
                revenue=curve.revenue(now),
                marginal=curve.marginal(now),
                average=curve.revenue(now) / now,
                elasticity=curve.b,
                elasticity_error=curve.b_error,
                days=curve.days,
                fit=curve.fit,
                points=[
                    PointOut(
                        spend=top * i / CURVE_POINTS, revenue=curve.revenue(top * i / CURVE_POINTS)
                    )
                    for i in range(CURVE_POINTS + 1)
                ],
            )
        )
    return CurvesOut(
        model=model,
        first=planner.period.first,
        last=planner.period.last,
        total=sum(planner.now.values()),
        curves=out,
    )


@router.post("/workspaces/{workspace_id}/budget/optimize", response_model=PlanOut)
async def optimize(
    workspace_id: uuid.UUID, data: OptimizeIn, user: AuthUser, session: SessionDep
) -> PlanOut:
    """The split with the highest expected revenue for the same (or another) total."""
    ws, _ = await require_workspace(session, workspace_id, user.id)
    model = check_model(data.model, ws)
    planner = await load_planner(session, ws, model)
    unknown = data.limits.keys() - planner.now.keys()
    if unknown:
        raise AppError("UNKNOWN_CHANNEL", f"No curve for {', '.join(sorted(unknown))}"[:200], 422)
    limits = {c: (limit.low, limit.high) for c, limit in data.limits.items()}
    judge = await load_judge(session, ws, model, planner)
    plan = make_plan(planner, judge, data.total, limits)
    return plan_out(planner, plan, model, checked=bool(judge.tested))


async def _factors(session: SessionDep, ws: Workspace, data: BudgetIn) -> dict[str, float]:
    """Budgets as multiples of what is spent now, which is how the market takes them."""
    if not ws.is_simulated:
        raise AppError(
            "DEMO_ONLY",
            "Only the demo market can be changed from here. Set these budgets in the ad platforms.",
            409,
        )
    planner = await load_planner(session, ws, "shapley")
    return {
        c: round(min(5.0, v / planner.now[c]), 4) for c, v in data.spend.items() if c in planner.now
    }


def _limit(user: AuthUser, limiter: LimiterDep) -> None:
    limiter.hit(f"simulate:{user.id}", capacity=10, per_seconds=300)


@router.post(
    "/workspaces/{workspace_id}/budget/simulate",
    response_model=SimulationOut,
    dependencies=[Depends(_limit)],
)
async def simulate(
    workspace_id: uuid.UUID, data: BudgetIn, user: AuthUser, services: ServicesDep
) -> SimulationOut:
    """Does the plan hold? Lives through the next 28 days twice, with the old and the new budgets
    and the same random numbers. The result is not an estimate of the model that made the plan."""
    async with services.db.session() as session:
        ws, _ = await require_workspace(session, workspace_id, user.id, Role.ANALYST)
        factors = await _factors(session, ws, data)
        state = await session.get_one(SimState, ws.id)
    async with services.heavy:  # one at a time: it needs a whole processor for seconds
        now, plan = await asyncio.to_thread(compare_budgets, state, factors, 28)
    weeks = [
        WeekOut(
            week=w + 1,
            now=round(float(now.revenue[w * 7 : w * 7 + 7].sum()), 2),
            plan=round(float(plan.revenue[w * 7 : w * 7 + 7].sum()), 2),
        )
        for w in range(4)
    ]
    extra = float(plan.revenue.sum() - now.revenue.sum())
    return SimulationOut(
        days=28,
        revenue_now=round(float(now.revenue.sum()), 2),
        revenue_plan=round(float(plan.revenue.sum()), 2),
        spend_now=round(now.spend, 2),
        spend_plan=round(plan.spend, 2),
        gain=round(extra - (plan.spend - now.spend), 2),
        weeks=weeks,
    )


@router.post("/workspaces/{workspace_id}/budget/apply", response_model=AppliedOut)
async def apply(
    workspace_id: uuid.UUID, data: BudgetIn, user: AuthUser, session: SessionDep
) -> AppliedOut:
    """Change the budgets of the demo market from tomorrow on."""
    async with session.begin():
        ws, _ = await require_workspace(session, workspace_id, user.id, Role.ANALYST, lock=True)
        factors = await _factors(session, ws, data)
        state = await session.get_one(SimState, ws.id, with_for_update=True)
        tomorrow = today_of(ws) + timedelta(days=1)
        change_schedule(state, add=BudgetChange((tomorrow - state.start_day).days, factors))
        await publish(session, ws.id, {"type": "budget.applied", "start": tomorrow.isoformat()})
    return AppliedOut(start=tomorrow, factors=factors)
