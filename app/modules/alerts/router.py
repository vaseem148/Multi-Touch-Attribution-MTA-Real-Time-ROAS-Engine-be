import uuid
from datetime import datetime
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Query
from pydantic import Field
from sqlalchemy import func, select, update

from app.core.errors import NotFound
from app.core.schemas import ERROR_RESPONSES, ApiModel, OkResponse
from app.core.timeutil import utcnow
from app.deps import SessionDep
from app.modules.alerts.models import Alert, AlertRule
from app.modules.alerts.service import DEFAULT_RULES
from app.modules.auth.deps import AuthUser
from app.modules.workspaces.access import require_in_workspace, require_workspace, workspace_now
from app.modules.workspaces.models import Role

router = APIRouter(tags=["alerts"], responses=ERROR_RESPONSES)
AlertKind = Literal["tracking_gap", "spend_spike", "roas_drop", "bot_traffic", "utm_missing"]


class AlertOut(ApiModel):
    id: uuid.UUID
    kind: AlertKind
    severity: Literal["critical", "warning"]
    subject: str = Field(description="A channel key or a campaign name")
    at: datetime
    until: datetime | None
    data: dict[str, Any]
    read_at: datetime | None


class AlertsOut(ApiModel):
    items: list[AlertOut]
    unread: int


class RuleOut(ApiModel):
    kind: AlertKind
    enabled: bool
    params: dict[str, float]


class RulePatch(ApiModel):
    enabled: bool | None = None
    factor: float | None = Field(default=None, ge=1.5, le=20, description="spend_spike")
    drop: float | None = Field(default=None, ge=0.1, le=0.9, description="roas_drop")


@router.get("/workspaces/{workspace_id}/alerts", response_model=AlertsOut)
async def list_alerts(
    workspace_id: uuid.UUID,
    user: AuthUser,
    session: SessionDep,
    unread: bool = False,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> AlertsOut:
    await require_workspace(session, workspace_id, user.id)
    query = select(Alert).where(Alert.workspace_id == workspace_id)
    if unread:
        query = query.where(Alert.read_at.is_(None))
    rows = await session.scalars(query.order_by(Alert.at.desc(), Alert.id).limit(limit))
    waiting = await session.scalar(
        select(func.count()).where(Alert.workspace_id == workspace_id, Alert.read_at.is_(None))
    )
    return AlertsOut(items=[AlertOut.model_validate(a) for a in rows], unread=waiting or 0)


@router.post("/workspaces/{workspace_id}/alerts/read", response_model=OkResponse)
async def read_all(workspace_id: uuid.UUID, user: AuthUser, session: SessionDep) -> OkResponse:
    async with session.begin():
        await require_workspace(session, workspace_id, user.id, Role.ANALYST)
        await session.execute(
            update(Alert)
            .where(Alert.workspace_id == workspace_id, Alert.read_at.is_(None))
            .values(read_at=utcnow())
        )
    return OkResponse()


@router.post("/alerts/{alert_id}/read", response_model=OkResponse)
async def read_one(alert_id: uuid.UUID, user: AuthUser, session: SessionDep) -> OkResponse:
    async with session.begin():
        alert, _, _ = await require_in_workspace(
            session, Alert, alert_id, user.id, Role.ANALYST, what="Alert"
        )
        alert.read_at = alert.read_at or utcnow()
    return OkResponse()


@router.get("/workspaces/{workspace_id}/alert-rules", response_model=list[RuleOut])
async def list_rules(workspace_id: uuid.UUID, user: AuthUser, session: SessionDep) -> list[RuleOut]:
    await require_workspace(session, workspace_id, user.id)
    rows = await session.scalars(select(AlertRule).where(AlertRule.workspace_id == workspace_id))
    order = list(DEFAULT_RULES)
    return [RuleOut.model_validate(r) for r in sorted(rows, key=lambda r: order.index(r.kind))]


@router.patch("/workspaces/{workspace_id}/alert-rules/{kind}", response_model=RuleOut)
async def patch_rule(
    workspace_id: uuid.UUID, kind: AlertKind, data: RulePatch, user: AuthUser, session: SessionDep
) -> RuleOut:
    async with session.begin():
        ws, _ = await require_workspace(session, workspace_id, user.id, Role.ANALYST)
        rule = await session.get(AlertRule, (workspace_id, kind), with_for_update=True)
        if rule is None:
            raise NotFound("Rule")
        if data.enabled is not None:
            if data.enabled and not rule.enabled:
                rule.checked_until = workspace_now(ws)  # no alerts about old news
            rule.enabled = data.enabled
        for name in DEFAULT_RULES[kind]:
            value = getattr(data, name, None)
            if value is not None:
                rule.params = {**rule.params, name: value}
        return RuleOut.model_validate(rule)
