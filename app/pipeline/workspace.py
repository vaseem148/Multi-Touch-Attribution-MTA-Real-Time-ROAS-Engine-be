"""What the pipeline needs to know about a workspace."""

import secrets
import uuid
from functools import lru_cache

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.core.crypto import decrypt_secret, encrypt_secret
from app.modules.workspaces.models import Workspace
from app.pipeline.apply import Scope
from app.pipeline.credits import scorer_from_params
from app.pipeline.models import ModelRun


def new_identity_key(settings: Settings) -> str:
    return encrypt_secret(secrets.token_hex(32), settings.secrets_key)


@lru_cache(maxsize=256)
def _decrypt(token: str, secrets_key: str) -> bytes:
    return bytes.fromhex(decrypt_secret(token, secrets_key))


def identity_key(workspace: Workspace, settings: Settings) -> bytes:
    return _decrypt(workspace.identity_key_encrypted, settings.secrets_key)


async def active_run(session: AsyncSession, workspace_id: uuid.UUID) -> ModelRun | None:
    run: ModelRun | None = await session.scalar(
        select(ModelRun).where(ModelRun.workspace_id == workspace_id, ModelRun.active.is_(True))
    )
    return run


async def load_scope(session: AsyncSession, workspace: Workspace) -> Scope:
    run = await active_run(session, workspace.id)
    return Scope(
        workspace_id=workspace.id,
        utc_offset_minutes=workspace.utc_offset_minutes,
        scorer=scorer_from_params(
            run.params if run else None, workspace.lookback_days, workspace.half_life_days
        ),
    )
