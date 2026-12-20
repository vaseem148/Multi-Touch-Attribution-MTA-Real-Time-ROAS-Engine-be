"""Workspace settings and members (roles enforced in `access.py`)."""

import uuid
from datetime import datetime
from typing import Any

from fastapi import APIRouter
from pydantic import EmailStr, Field, field_validator
from sqlalchemy import delete, func, select

from app.content.channels import CHANNELS
from app.content.currency import decimals
from app.content.regions import REGIONS
from app.core.errors import AppError, Conflict, NotFound
from app.core.schemas import ERROR_RESPONSES, ApiModel, OkResponse
from app.deps import SessionDep
from app.engine.credit import MODELS
from app.modules.auth.deps import AuthUser
from app.modules.auth.models import User
from app.modules.workspaces.access import require_workspace, workspace_now
from app.modules.workspaces.models import Membership, Role, Workspace

router = APIRouter(tags=["workspaces"], responses=ERROR_RESPONSES)
DEMO_DOMAIN = "@nisba.demo"  # the accounts of app/seed/runner.py


class WorkspaceOut(ApiModel):
    id: uuid.UUID
    name: str
    site_url: str | None
    currency: str
    currency_decimals: int
    utc_offset_minutes: int
    lookback_days: int
    half_life_days: float
    default_model: str
    target_roas: float
    is_simulated: bool
    clock_at: datetime
    role: Role


class WorkspacePatch(ApiModel):
    name: str | None = Field(default=None, min_length=2, max_length=120)
    site_url: str | None = Field(default=None, max_length=300)
    default_model: str | None = None
    target_roas: float | None = Field(default=None, ge=0.1, le=100)

    @field_validator("site_url")
    @classmethod
    def _http_only(cls, value: str | None) -> str | None:
        """The address is shown as a link, so only http(s) is accepted (never javascript:)."""
        if value and not value.lower().startswith(("http://", "https://")):
            raise ValueError("The address must start with http:// or https://")
        return value


class NamedOut(ApiModel):
    key: str
    name_en: str
    name_ar: str


class ChannelOut(NamedOut):
    kind: str
    platform: str | None


class CatalogOut(ApiModel):
    """Names that every screen needs, so that the web app keeps no copy of them."""

    channels: list[ChannelOut]
    regions: list[NamedOut]
    models: list[str]


def workspace_out(ws: Workspace, role: Role) -> WorkspaceOut:
    return WorkspaceOut(
        id=ws.id,
        name=ws.name,
        site_url=ws.site_url,
        currency=ws.currency,
        currency_decimals=decimals(ws.currency),
        utc_offset_minutes=ws.utc_offset_minutes,
        lookback_days=ws.lookback_days,
        half_life_days=ws.half_life_days,
        default_model=ws.default_model,
        target_roas=ws.target_roas,
        is_simulated=ws.is_simulated,
        clock_at=workspace_now(ws),
        role=role,
    )


@router.get("/catalog", response_model=CatalogOut)
async def catalog() -> CatalogOut:
    return CatalogOut(
        channels=[ChannelOut.model_validate(c) for c in CHANNELS],
        regions=[NamedOut.model_validate(r) for r in REGIONS],
        models=[*MODELS, "calibrated"],
    )


@router.get("/workspaces/{workspace_id}", response_model=WorkspaceOut)
async def get_workspace(
    workspace_id: uuid.UUID, user: AuthUser, session: SessionDep
) -> WorkspaceOut:
    ws, role = await require_workspace(session, workspace_id, user.id)
    return workspace_out(ws, role)


@router.patch("/workspaces/{workspace_id}", response_model=WorkspaceOut)
async def patch_workspace(
    workspace_id: uuid.UUID, data: WorkspacePatch, user: AuthUser, session: SessionDep
) -> WorkspaceOut:
    async with session.begin():
        ws, role = await require_workspace(session, workspace_id, user.id, Role.OWNER, lock=True)
        if data.default_model is not None and data.default_model not in (*MODELS, "calibrated"):
            raise AppError("UNKNOWN_MODEL", f"Unknown model: {data.default_model}", 422)
        for name in ("name", "site_url", "default_model", "target_roas"):
            value = getattr(data, name)
            if value is not None:
                setattr(ws, name, value)
    return workspace_out(ws, role)


# -- members --------------------------------------------------------------------------------------


class MemberOut(ApiModel):
    user_id: uuid.UUID
    email: str
    name: str
    color: str
    role: Role
    joined_at: datetime


class MemberIn(ApiModel):
    email: EmailStr
    role: Role = Role.VIEWER


class MemberPatch(ApiModel):
    role: Role


@router.get("/workspaces/{workspace_id}/members", response_model=list[MemberOut])
async def list_members(
    workspace_id: uuid.UUID, user: AuthUser, session: SessionDep
) -> list[MemberOut]:
    await require_workspace(session, workspace_id, user.id)
    rows = (
        await session.execute(
            select(User, Membership)
            .join(Membership, Membership.user_id == User.id)
            .where(Membership.workspace_id == workspace_id)
            .order_by(Membership.created_at)
        )
    ).all()
    return [
        MemberOut(
            user_id=u.id,
            email=u.email,
            name=u.name,
            color=u.color,
            role=m.role,
            joined_at=m.created_at,
        )
        for u, m in rows
    ]


@router.post("/workspaces/{workspace_id}/members", response_model=MemberOut, status_code=201)
async def add_member(
    workspace_id: uuid.UUID, data: MemberIn, user: AuthUser, session: SessionDep
) -> MemberOut:
    async with session.begin():
        await require_workspace(session, workspace_id, user.id, Role.OWNER)
        target = await session.scalar(
            select(User).where(func.lower(User.email) == data.email.lower())
        )
        if target is None:
            raise AppError(
                "USER_NOT_FOUND", "No account uses that email yet. Ask them to sign up first.", 404
            )
        exists = await session.scalar(
            select(Membership).where(
                Membership.workspace_id == workspace_id, Membership.user_id == target.id
            )
        )
        if exists is not None:
            raise Conflict("ALREADY_MEMBER", "That person is already a member of this workspace.")
        membership = Membership(workspace_id=workspace_id, user_id=target.id, role=data.role)
        session.add(membership)
        await session.flush()
        return MemberOut(
            user_id=target.id,
            email=target.email,
            name=target.name,
            color=target.color,
            role=data.role,
            joined_at=membership.created_at,
        )


async def _owner_count(session: Any, workspace_id: uuid.UUID) -> int:
    return int(
        await session.scalar(
            select(func.count()).where(
                Membership.workspace_id == workspace_id, Membership.role == Role.OWNER
            )
        )
        or 0
    )


async def _keep_demo_account(session: Any, ws: Workspace, user_id: uuid.UUID) -> None:
    """Everybody can sign in as the owner of the demo, and the next visitor wants to as well."""
    if ws.is_simulated and (await session.get_one(User, user_id)).email.endswith(DEMO_DOMAIN):
        raise AppError("DEMO_ONLY", "The demo accounts cannot be changed", 409)


@router.patch("/workspaces/{workspace_id}/members/{user_id}", response_model=OkResponse)
async def change_role(
    workspace_id: uuid.UUID,
    user_id: uuid.UUID,
    data: MemberPatch,
    user: AuthUser,
    session: SessionDep,
) -> OkResponse:
    async with session.begin():
        ws, _ = await require_workspace(session, workspace_id, user.id, Role.OWNER, lock=True)
        membership = await session.scalar(
            select(Membership).where(
                Membership.workspace_id == workspace_id, Membership.user_id == user_id
            )
        )
        if membership is None:
            raise NotFound("Member")
        await _keep_demo_account(session, ws, user_id)
        if (
            membership.role == Role.OWNER
            and data.role != Role.OWNER
            and await _owner_count(session, workspace_id) <= 1
        ):
            raise Conflict("LAST_OWNER", "A workspace needs at least one owner.")
        membership.role = data.role
    return OkResponse()


@router.delete("/workspaces/{workspace_id}/members/{user_id}", response_model=OkResponse)
async def remove_member(
    workspace_id: uuid.UUID, user_id: uuid.UUID, user: AuthUser, session: SessionDep
) -> OkResponse:
    async with session.begin():
        ws, _ = await require_workspace(session, workspace_id, user.id, Role.OWNER, lock=True)
        membership = await session.scalar(
            select(Membership).where(
                Membership.workspace_id == workspace_id, Membership.user_id == user_id
            )
        )
        if membership is None:
            raise NotFound("Member")
        await _keep_demo_account(session, ws, user_id)
        if membership.role == Role.OWNER and await _owner_count(session, workspace_id) <= 1:
            raise Conflict("LAST_OWNER", "A workspace needs at least one owner.")
        await session.execute(
            delete(Membership).where(
                Membership.workspace_id == workspace_id, Membership.user_id == user_id
            )
        )
    return OkResponse()
