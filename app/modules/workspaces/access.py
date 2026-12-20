"""Role checks, enforced in the service layer (routers only authenticate).

viewer: read every report of the workspace.
analyst: also design experiments, train models, import and sync spend, apply budgets, handle alerts.
owner: also keys, ad accounts, channel rules, settings, privacy requests and members.

Non-members get 404 rather than 403, so ids from other workspaces leak nothing.
"""

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.errors import Forbidden, NotFound
from app.core.timeutil import utcnow
from app.modules.workspaces.models import ROLE_RANK, Membership, Role, Workspace


def check_role(role: Role, minimum: Role) -> None:
    if ROLE_RANK[role] < ROLE_RANK[minimum]:
        raise Forbidden(f"This action needs the {minimum.value} role (you are {role.value})")


async def role_in(
    session: AsyncSession, workspace_id: uuid.UUID, user_id: uuid.UUID
) -> Role | None:
    role: Role | None = await session.scalar(
        select(Membership.role).where(
            Membership.workspace_id == workspace_id, Membership.user_id == user_id
        )
    )
    return role


async def require_workspace(
    session: AsyncSession,
    workspace_id: uuid.UUID,
    user_id: uuid.UUID,
    minimum: Role = Role.VIEWER,
    *,
    lock: bool = False,
) -> tuple[Workspace, Role]:
    stmt = (
        select(Workspace, Membership.role)
        .join(Membership, Membership.workspace_id == Workspace.id)
        .where(Workspace.id == workspace_id, Membership.user_id == user_id)
    )
    if lock:
        stmt = stmt.with_for_update(of=Workspace)
    row = (await session.execute(stmt)).one_or_none()
    if row is None:
        raise NotFound("Workspace")
    workspace, role = row
    check_role(role, minimum)
    return workspace, role


async def require_in_workspace[T](
    session: AsyncSession,
    model: type[T],
    object_id: uuid.UUID,
    user_id: uuid.UUID,
    minimum: Role = Role.VIEWER,
    *,
    what: str = "Resource",
) -> tuple[T, Workspace, Role]:
    """Load any workspace-scoped row (it must have `workspace_id`) and check the caller's role."""
    obj: Any = await session.get(model, object_id)
    if obj is None:
        raise NotFound(what)
    role = await role_in(session, obj.workspace_id, user_id)
    if role is None:
        raise NotFound(what)
    check_role(role, minimum)
    workspace = await session.get(Workspace, obj.workspace_id)
    assert workspace is not None
    return obj, workspace, role


def workspace_now(workspace: Workspace) -> datetime:
    """Simulated workspaces run on the clock of the demo market, real ones on wall time."""
    if workspace.is_simulated and workspace.clock_at is not None:
        return workspace.clock_at
    return utcnow()
