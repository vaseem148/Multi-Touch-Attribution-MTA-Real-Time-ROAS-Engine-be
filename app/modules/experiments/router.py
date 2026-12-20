"""Geo experiments: find regions, switch a channel off there, measure, teach the model."""

import uuid
from datetime import date, datetime, timedelta
from typing import Annotated, Any, Literal

from fastapi import APIRouter
from pydantic import Field, field_validator
from sqlalchemy import select, update

from app.content.channels import BY_KEY
from app.content.regions import REGION_INDEX, REGION_KEYS
from app.core.errors import AppError, Conflict
from app.core.realtime import publish
from app.core.schemas import ERROR_RESPONSES, ApiModel, OkResponse
from app.deps import SessionDep
from app.engine.geo import MIN_CONTROL
from app.modules.analytics.reports import calibrations
from app.modules.analytics.schemas import CalibrationOut
from app.modules.analytics.service import today_of
from app.modules.auth.deps import AuthUser
from app.modules.experiments import service
from app.modules.experiments.models import Calibration, Experiment
from app.modules.workspaces.access import require_in_workspace, require_workspace
from app.modules.workspaces.models import Role
from app.sim.models import SimState
from app.sim.scenario import change_schedule
from app.sim.world import Pause

router = APIRouter(tags=["experiments"], responses=ERROR_RESPONSES)
Weeks = Annotated[int, Field(ge=1, le=6)]


class PlanIn(ApiModel):
    channel: str
    weeks: Weeks = 4


class DesignOut(ApiModel):
    regions: list[str]
    share: float = Field(description="Share of revenue that these regions bring")
    mde: float = Field(description="Smallest change of sales that is found 4 times out of 5")
    noise: float
    revenue_at_risk: float = Field(description="Normal revenue of the regions during the test")
    spend_saved: float
    detectable_roas: float | None


class SeriesOut(ApiModel):
    days: list[date]
    actual: list[float]
    expected: list[float]


class FactorOut(ApiModel):
    factor: float
    low: float
    high: float


class ResultOut(ApiModel):
    lift: float = Field(description="Change of sales while the channel was off")
    low: float
    high: float
    p_value: float
    missing_revenue: float
    saved_spend: float
    iroas: float | None = Field(default=None, description="Revenue that one unit of spend caused")
    iroas_low: float | None = None
    iroas_high: float | None = None
    test_days: int
    pre_days: int
    days_after: int = Field(
        default=0, description="Ordinary days after the test that were compared as well"
    )
    cooldown_days: int
    fit_error: float
    series: SeriesOut
    weights: dict[str, float] = Field(description="The mix of regions that stands for 'no test'")
    placebos: dict[str, float] = Field(
        description="Regions that kept their ads: how much each moved on the same days"
    )
    attributed_roas: float | None
    platform_roas: float | None
    true_roas: float | None = Field(default=None, description="Only known in a simulated market")
    verdict: Literal["effect", "unclear"]
    platform_ruled_out: bool = False
    model_ruled_out: bool = False
    final: bool
    calibration: FactorOut | None = None


class ExperimentOut(ApiModel):
    id: uuid.UUID
    name: str
    hypothesis: str
    channel: str
    regions: list[str]
    status: Literal["draft", "running", "done", "stopped"]
    start_day: date | None
    end_day: date | None = Field(description="The first day with ads again")
    design: dict[str, Any]
    result: ResultOut | None
    calibrated: bool = Field(description="Its result is used by the calibrated model")
    created_at: datetime
    analyzed_at: datetime | None


class ExperimentIn(ApiModel):
    name: str = Field(min_length=2, max_length=120)
    hypothesis: str = Field(default="", max_length=1000)
    channel: str
    regions: list[str] = Field(min_length=1, max_length=12)
    weeks: Weeks = 4

    @field_validator("channel")
    @classmethod
    def _channel(cls, value: str) -> str:
        if value not in BY_KEY or BY_KEY[value].kind not in ("paid", "owned"):
            raise ValueError("Choose a channel that can be switched off")
        return value

    @field_validator("regions")
    @classmethod
    def _regions(cls, value: list[str]) -> list[str]:
        unknown = [r for r in value if r not in REGION_INDEX]
        if unknown:
            raise ValueError(f"Unknown regions: {', '.join(unknown)}"[:200])
        if len(REGION_KEYS) - len(set(value)) < MIN_CONTROL:
            raise ValueError(f"At least {MIN_CONTROL} regions must keep the ads, to compare with")
        return sorted(set(value), key=REGION_KEYS.index)


async def _out(session: SessionDep, test: Experiment) -> ExperimentOut:
    used = await session.scalar(
        select(Calibration.id).where(
            Calibration.experiment_id == test.id, Calibration.active.is_(True)
        )
    )
    return _build(test, used is not None)


def _build(test: Experiment, calibrated: bool) -> ExperimentOut:
    return ExperimentOut(
        id=test.id,
        name=test.name,
        hypothesis=test.hypothesis,
        channel=test.channel,
        regions=test.regions,
        status=test.status,  # type: ignore[arg-type]
        start_day=test.start_day,
        end_day=test.end_day,
        design=test.design,
        result=ResultOut.model_validate(test.result) if test.result else None,
        calibrated=calibrated,
        created_at=test.created_at,
        analyzed_at=test.analyzed_at,
    )


@router.get("/workspaces/{workspace_id}/experiments", response_model=list[ExperimentOut])
async def list_experiments(
    workspace_id: uuid.UUID, user: AuthUser, session: SessionDep
) -> list[ExperimentOut]:
    await require_workspace(session, workspace_id, user.id)
    used = set(
        await session.scalars(
            select(Calibration.experiment_id).where(
                Calibration.workspace_id == workspace_id, Calibration.active.is_(True)
            )
        )
    )
    tests = await session.scalars(
        select(Experiment)
        .where(Experiment.workspace_id == workspace_id)
        .order_by(Experiment.created_at.desc())
    )
    return [_build(t, t.id in used) for t in tests]


@router.post("/workspaces/{workspace_id}/experiments/plan", response_model=list[DesignOut])
async def plan_experiment(
    workspace_id: uuid.UUID, data: PlanIn, user: AuthUser, session: SessionDep
) -> list[DesignOut]:
    """The best groups of regions to switch off, with the smallest effect each could prove."""
    ws, _ = await require_workspace(session, workspace_id, user.id)
    return [
        DesignOut.model_validate(d)
        for d in await service.plan(session, ws, data.channel, data.weeks)
    ]


@router.post(
    "/workspaces/{workspace_id}/experiments", response_model=ExperimentOut, status_code=201
)
async def create_experiment(
    workspace_id: uuid.UUID, data: ExperimentIn, user: AuthUser, session: SessionDep
) -> ExperimentOut:
    async with session.begin():
        await require_workspace(session, workspace_id, user.id, Role.ANALYST)
        test = Experiment(
            workspace_id=workspace_id,
            name=data.name,
            hypothesis=data.hypothesis,
            channel=data.channel,
            regions=data.regions,
            design={"weeks": data.weeks},
            created_by=user.id,
        )
        session.add(test)
        await session.flush()
        await session.refresh(test)
        return _build(test, False)


@router.get("/experiments/{experiment_id}", response_model=ExperimentOut)
async def get_experiment(
    experiment_id: uuid.UUID, user: AuthUser, session: SessionDep
) -> ExperimentOut:
    test, _, _ = await require_in_workspace(
        session, Experiment, experiment_id, user.id, what="Experiment"
    )
    return await _out(session, test)


@router.post("/experiments/{experiment_id}/start", response_model=ExperimentOut)
async def start_experiment(
    experiment_id: uuid.UUID, user: AuthUser, session: SessionDep
) -> ExperimentOut:
    """Starts tomorrow, so that every test day is a whole day. In the demo market the ads really
    stop in these regions. In a real shop, pause them in the ad platform tonight."""
    async with session.begin():
        test, ws, _ = await require_in_workspace(
            session, Experiment, experiment_id, user.id, Role.ANALYST, what="Experiment"
        )
        await require_workspace(session, ws.id, user.id, Role.ANALYST, lock=True)
        await session.refresh(test, with_for_update=True)
        if test.status != "draft":
            raise Conflict("ALREADY_STARTED", "This experiment has already started")
        start = today_of(ws) + timedelta(days=1)
        busy = await session.scalar(
            select(Experiment.name).where(
                Experiment.workspace_id == ws.id,
                Experiment.status.in_(("running", "done", "stopped")),
                Experiment.end_day > start - timedelta(days=service.COOLDOWN),
            )
        )
        if busy:
            raise Conflict(
                "ANOTHER_TEST",
                f'Wait until "{busy}" has been over for {service.COOLDOWN} days: '
                "two tests at once would disturb each other",
            )
        end = start + timedelta(weeks=int(test.design.get("weeks", 4)))
        before = await service.ordinary_days(session, ws, test, start, end, today_of(ws))
        if len(before) < service.MIN_PRE:
            raise Conflict(
                "NOT_ENOUGH_HISTORY", f"The test needs {service.MIN_PRE} days of orders before it"
            )
        test.start_day, test.end_day = start, end
        test.status = "running"
        if ws.is_simulated:
            state = await session.get_one(SimState, ws.id, with_for_update=True)
            first = (start - state.start_day).days
            last = (test.end_day - state.start_day).days
            change_schedule(state, add=Pause(test.channel, tuple(test.regions), first, last))
        await publish(
            session, ws.id, {"type": "experiment.updated", "id": str(test.id), "status": "running"}
        )
        return _build(test, False)


@router.post("/experiments/{experiment_id}/stop", response_model=ExperimentOut)
async def stop_experiment(
    experiment_id: uuid.UUID, user: AuthUser, session: SessionDep
) -> ExperimentOut:
    """Ends the test tonight. With at least 7 whole test days there is still a result."""
    async with session.begin():
        test, ws, _ = await require_in_workspace(
            session, Experiment, experiment_id, user.id, Role.ANALYST, what="Experiment"
        )
        await require_workspace(session, ws.id, user.id, Role.ANALYST, lock=True)
        await session.refresh(test, with_for_update=True)
        if test.status != "running" or test.start_day is None or test.end_day is None:
            raise Conflict("NOT_RUNNING", "Only a running experiment can be stopped")
        tomorrow = today_of(ws) + timedelta(days=1)
        if ws.is_simulated:
            state = await session.get_one(SimState, ws.id, with_for_update=True)
            change_schedule(
                state,
                cut=(
                    test.channel,
                    (test.start_day - state.start_day).days,
                    (tomorrow - state.start_day).days,
                ),
            )
        test.end_day = max(test.start_day, min(test.end_day, tomorrow))
        test.status = "stopped"
        if (today_of(ws) - test.start_day).days >= 7:
            await service.analyze_and_store(session, ws, test)
        await publish(
            session, ws.id, {"type": "experiment.updated", "id": str(test.id), "status": "stopped"}
        )
        return _build(test, False)


@router.post("/experiments/{experiment_id}/analyze", response_model=ExperimentOut)
async def analyze_experiment(
    experiment_id: uuid.UUID, user: AuthUser, session: SessionDep
) -> ExperimentOut:
    async with session.begin():
        test, ws, _ = await require_in_workspace(
            session, Experiment, experiment_id, user.id, Role.ANALYST, what="Experiment"
        )
        await service.analyze_and_store(session, ws, test)
        return await _out(session, test)


@router.post("/experiments/{experiment_id}/calibrate", response_model=ExperimentOut)
async def calibrate_experiment(
    experiment_id: uuid.UUID, user: AuthUser, session: SessionDep
) -> ExperimentOut:
    """Use the result: the calibrated model scales the channel's credit by what was measured."""
    async with session.begin():
        test, ws, _ = await require_in_workspace(
            session, Experiment, experiment_id, user.id, Role.ANALYST, what="Experiment"
        )
        if not (test.result or {}).get("final") and test.status != "stopped":
            raise Conflict("NOT_FINISHED", "Wait for the end of the test: early results change")
        await require_workspace(session, ws.id, user.id, Role.ANALYST, lock=True)
        await service.apply_calibration(session, ws, test, user.id)
        await publish(session, ws.id, {"type": "calibration.updated", "channel": test.channel})
        return _build(test, True)


@router.delete("/experiments/{experiment_id}", response_model=OkResponse)
async def delete_experiment(
    experiment_id: uuid.UUID, user: AuthUser, session: SessionDep
) -> OkResponse:
    async with session.begin():
        test, _, _ = await require_in_workspace(
            session, Experiment, experiment_id, user.id, Role.ANALYST, what="Experiment"
        )
        if test.status != "draft":
            raise Conflict("ALREADY_STARTED", "Only a draft can be deleted: results are kept")
        await session.delete(test)
    return OkResponse()


@router.get("/workspaces/{workspace_id}/calibrations", response_model=list[CalibrationOut])
async def list_calibrations(
    workspace_id: uuid.UUID, user: AuthUser, session: SessionDep
) -> list[CalibrationOut]:
    ws, _ = await require_workspace(session, workspace_id, user.id)
    return await calibrations(session, ws)


@router.delete("/workspaces/{workspace_id}/calibrations/{channel}", response_model=OkResponse)
async def remove_calibration(
    workspace_id: uuid.UUID, channel: str, user: AuthUser, session: SessionDep
) -> OkResponse:
    """Stop using an experiment, for example after the ads have changed completely."""
    if channel not in BY_KEY:
        raise AppError("UNKNOWN_CHANNEL", "Unknown channel", 422)
    async with session.begin():
        await require_workspace(session, workspace_id, user.id, Role.ANALYST, lock=True)
        await session.execute(
            update(Calibration)
            .where(Calibration.workspace_id == workspace_id, Calibration.channel == channel)
            .values(active=False)
        )
        await publish(session, workspace_id, {"type": "calibration.updated", "channel": channel})
    return OkResponse()
