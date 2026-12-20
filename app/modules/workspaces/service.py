"""Creating a workspace: everything a new shop needs to send its first event."""

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.modules.alerts.service import ensure_default_rules
from app.modules.tracking.keys import create_public_key
from app.modules.workspaces.models import Workspace
from app.pipeline.workspace import new_identity_key


async def create_workspace(
    session: AsyncSession, settings: Settings, *, name: str, **values: object
) -> Workspace:
    workspace = Workspace(name=name, identity_key_encrypted=new_identity_key(settings), **values)
    session.add(workspace)
    await session.flush()
    await ensure_default_rules(session, workspace.id)
    create_public_key(session, workspace.id, name="Website")
    return workspace
