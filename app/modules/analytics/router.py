"""Reports. Every number comes from the same rollups, whatever the screen."""

import uuid
from datetime import date
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Path, Query, Response

from app.content.channels import BY_KEY, channel_name
from app.core.csvsafe import to_csv
from app.core.errors import AppError, Conflict
from app.core.jobs import enqueue
from app.core.schemas import ERROR_RESPONSES, ApiModel, OkResponse
from app.deps import SessionDep
from app.modules.analytics import reports
from app.modules.analytics import schemas as out
from app.modules.analytics.service import check_model, period_of, today_of, truth_period
from app.modules.auth.deps import AuthUser
from app.modules.workspaces.access import require_workspace
from app.modules.workspaces.models import Role

router = APIRouter(tags=["analytics"], responses=ERROR_RESPONSES)
TRAIN_JOB = "models.train"


class Filter(ApiModel):
    first: date | None = None
    last: date | None = None
    days: int = 28
    model: str | None = None


def read_filter(
    first: Annotated[date | None, Query(alias="from")] = None,
    last: Annotated[date | None, Query(alias="to", description="Included")] = None,
    days: Annotated[int, Query(ge=1, le=400)] = 28,
    model: Annotated[str | None, Query(max_length=16)] = None,
) -> Filter:
    return Filter(first=first, last=last, days=days, model=model)


FilterDep = Annotated[Filter, Depends(read_filter)]


@router.get("/workspaces/{workspace_id}/overview", response_model=out.OverviewOut)
async def overview(
    workspace_id: uuid.UUID, f: FilterDep, user: AuthUser, session: SessionDep
) -> out.OverviewOut:
    ws, _ = await require_workspace(session, workspace_id, user.id)
    period = period_of(ws, f.first, f.last, f.days)
    return await reports.overview(session, ws, period, check_model(f.model, ws))


@router.get("/workspaces/{workspace_id}/live", response_model=out.LiveOut)
async def live(
    workspace_id: uuid.UUID, f: FilterDep, user: AuthUser, session: SessionDep
) -> out.LiveOut:
    """Today so far. Cheap enough to be read again with every realtime event."""
    ws, _ = await require_workspace(session, workspace_id, user.id)
    return await reports.live(session, ws, check_model(f.model, ws))


@router.get("/workspaces/{workspace_id}/performance", response_model=out.PerformanceOut)
async def performance(
    workspace_id: uuid.UUID,
    f: FilterDep,
    user: AuthUser,
    session: SessionDep,
    level: Literal["channel", "campaign"] = "channel",
    basis: Annotated[
        Literal["order", "touch"],
        Query(description="Count revenue on the day of the order, or of the visit that earned it"),
    ] = "order",
    channel: Annotated[str | None, Query(max_length=24)] = None,
) -> out.PerformanceOut:
    ws, _ = await require_workspace(session, workspace_id, user.id)
    return await reports.performance(
        session,
        ws,
        period_of(ws, f.first, f.last, f.days),
        check_model(f.model, ws),
        basis,
        by_campaign=level == "campaign",
        channel=channel,
    )


@router.get("/workspaces/{workspace_id}/performance.csv")
async def performance_csv(
    workspace_id: uuid.UUID,
    f: FilterDep,
    user: AuthUser,
    session: SessionDep,
    locale: Literal["en", "ar"] = "en",
) -> Response:
    ws, _ = await require_workspace(session, workspace_id, user.id)
    period = period_of(ws, f.first, f.last, f.days)
    model = check_model(f.model, ws)
    report = await reports.performance(session, ws, period, model, "order", by_campaign=True)

    def number(value: float | None) -> float | str:
        return "" if value is None else round(value, 2)

    header = (
        *("channel", "campaign", f"spend_{ws.currency}", "impressions", "clicks", "visits"),
        *(f"revenue_{ws.currency}", "orders", "new_orders", "roas", "cost_per_order"),
        *("platform_orders", "platform_roas", "model", "from", "to"),
    )
    rows = (
        (
            channel_name(r.channel, locale) if r.channel in BY_KEY else r.channel,
            r.campaign or "",
            number(r.spend),
            r.impressions,
            r.clicks,
            r.visits,
            number(r.revenue),
            number(r.orders),
            number(r.new_orders),
            number(r.roas),
            number(r.cost_per_order),
            number(r.platform_orders),
            number(r.platform_roas),
            model,
            period.first.isoformat(),
            period.last.isoformat(),
        )
        for r in report.rows
    )
    name = f"nisba-{model}-{period.first}-{period.last}.csv"
    return Response(
        "\ufeff" + to_csv(header, rows),  # Excel needs the mark to read Arabic
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{name}"'},
    )


@router.get("/workspaces/{workspace_id}/models", response_model=out.ModelsOut)
async def models(
    workspace_id: uuid.UUID, f: FilterDep, user: AuthUser, session: SessionDep
) -> out.ModelsOut:
    """All models side by side. A simulated market also shows what really happened: without dates
    the comparison covers all days for which that is known."""
    ws, _ = await require_workspace(session, workspace_id, user.id)
    period = None
    if f.first is None and f.last is None:
        period = await truth_period(session, ws)
    return await reports.compare_models(
        session, ws, period or period_of(ws, f.first, f.last, f.days)
    )


@router.post("/workspaces/{workspace_id}/models/train", response_model=OkResponse, status_code=202)
async def train_models(workspace_id: uuid.UUID, user: AuthUser, session: SessionDep) -> OkResponse:
    async with session.begin():
        await require_workspace(session, workspace_id, user.id, Role.ANALYST)
        queued = await enqueue(
            session,
            TRAIN_JOB,
            {"workspaceId": str(workspace_id)},
            dedupe_key=f"train:{workspace_id}",
        )
        if not queued:
            raise Conflict("ALREADY_TRAINING", "The models are being trained right now")
    return OkResponse()


@router.get("/workspaces/{workspace_id}/journeys", response_model=out.JourneysOut)
async def journeys(
    workspace_id: uuid.UUID, f: FilterDep, user: AuthUser, session: SessionDep
) -> out.JourneysOut:
    ws, _ = await require_workspace(session, workspace_id, user.id)
    return await reports.journeys(session, ws, period_of(ws, f.first, f.last, f.days))


@router.get("/workspaces/{workspace_id}/orders", response_model=out.OrdersOut)
async def orders(
    workspace_id: uuid.UUID,
    f: FilterDep,
    user: AuthUser,
    session: SessionDep,
    channel: Annotated[str | None, Query(max_length=24)] = None,
    search: Annotated[str | None, Query(max_length=80, description="Order number")] = None,
    page: Annotated[int, Query(ge=1, le=10_000)] = 1,
    page_size: Annotated[int, Query(alias="pageSize", ge=1, le=100)] = 25,
) -> out.OrdersOut:
    """Orders, newest first. Unlike in the reports, the period includes today if `to` is missing."""
    ws, _ = await require_workspace(session, workspace_id, user.id)
    if not f"{channel or ''}{search or ''}".isprintable():
        raise AppError("BAD_SEARCH", "The search contains characters that cannot be stored", 422)
    return await reports.orders(
        session,
        ws,
        period_of(ws, f.first, f.last or today_of(ws), f.days),
        channel=channel,
        search=search,
        page=page,
        page_size=page_size,
    )


@router.get("/workspaces/{workspace_id}/orders/{order_id}", response_model=out.OrderOut)
async def order(
    workspace_id: uuid.UUID,
    order_id: Annotated[int, Path(ge=1, le=2**62)],
    user: AuthUser,
    session: SessionDep,
) -> out.OrderOut:
    """One order, its journey, and what every model gives to each visit."""
    ws, _ = await require_workspace(session, workspace_id, user.id)
    return await reports.order_detail(session, ws, order_id)


@router.get("/workspaces/{workspace_id}/maturity", response_model=out.MaturityOut)
async def maturity(
    workspace_id: uuid.UUID, f: FilterDep, user: AuthUser, session: SessionDep
) -> out.MaturityOut:
    """How much of the last days' revenue is still to come, and how well past forecasts did."""
    ws, _ = await require_workspace(session, workspace_id, user.id)
    return await reports.maturity_report(session, ws, check_model(f.model, ws))


@router.get("/workspaces/{workspace_id}/explain", response_model=out.ExplainOut)
async def explain(
    workspace_id: uuid.UUID, f: FilterDep, user: AuthUser, session: SessionDep
) -> out.ExplainOut:
    """Why ROAS changed against the period before."""
    ws, _ = await require_workspace(session, workspace_id, user.id)
    return await reports.explain(
        session, ws, period_of(ws, f.first, f.last, f.days), check_model(f.model, ws)
    )
