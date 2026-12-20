"""Authentication dependencies. Authorisation (workspace roles) lives in the service layer."""

import uuid
from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, Request

from app.core.config import Settings
from app.core.db import Database, get_db
from app.core.errors import Unauthorized
from app.core.ratelimit import RateLimiter, get_limiter
from app.core.security import decode_access_token
from app.modules.auth.models import User


@dataclass(frozen=True)
class CurrentUser:
    id: uuid.UUID
    email: str
    name: str
    color: str


def get_settings_dep(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


def _bearer(request: Request) -> str | None:
    header = request.headers.get("authorization", "")
    scheme, _, token = header.partition(" ")
    if scheme.lower() != "bearer" or not token:
        return None
    return token.strip()


async def get_current_user(request: Request) -> CurrentUser:
    token = _bearer(request)
    if token is None:
        raise Unauthorized()
    claims = decode_access_token(token, get_settings_dep(request))
    if claims is None:
        raise Unauthorized("Access token is invalid or expired", code="TOKEN_INVALID")
    async with get_db(request).session() as session:
        user = await session.get(User, claims.user_id)
    if user is None:
        raise Unauthorized("Account no longer exists", code="TOKEN_INVALID")
    return CurrentUser(id=user.id, email=user.email, name=user.name, color=user.color)


AuthUser = Annotated[CurrentUser, Depends(get_current_user)]
SettingsDep = Annotated[Settings, Depends(get_settings_dep)]
DbDep = Annotated[Database, Depends(get_db)]
LimiterDep = Annotated[RateLimiter, Depends(get_limiter)]
