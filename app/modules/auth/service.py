"""Registration, login, refresh-token rotation (with reuse detection) and WebSocket tickets."""

import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.core.db import Database
from app.core.errors import Conflict, Unauthorized
from app.core.security import (
    create_access_token,
    hash_password,
    needs_rehash,
    new_opaque_token,
    token_hash,
    verify_password,
)
from app.modules.auth.models import RefreshToken, User, WsTicket
from app.modules.auth.schemas import AuthSession, MembershipOut, MeOut, RegisterIn, UserOut
from app.modules.workspaces.models import Membership, Role, Workspace
from app.modules.workspaces.service import create_workspace

AVATAR_COLORS = ("#6366f1", "#0ea5e9", "#10b981", "#f59e0b", "#ef4444", "#ec4899", "#8b5cf6")

# Verifying against a real hash for unknown emails keeps login timing uniform (no user enumeration).
_DUMMY_HASH_CACHE: dict[str, str] = {}


@dataclass
class IssuedSession:
    body: AuthSession
    refresh_token: str


def color_for(email: str) -> str:
    return AVATAR_COLORS[sum(email.encode()) % len(AVATAR_COLORS)]


def _session_body(user: User, settings: Settings) -> AuthSession:
    return AuthSession(
        access_token=create_access_token(user.id, "user", settings),
        expires_in=settings.access_token_ttl_seconds,
        user=UserOut.model_validate(user),
    )


async def _issue(
    session: AsyncSession,
    user: User,
    settings: Settings,
    *,
    family_id: uuid.UUID | None = None,
    user_agent: str | None = None,
) -> IssuedSession:
    raw = new_opaque_token()
    session.add(
        RefreshToken(
            user_id=user.id,
            family_id=family_id or uuid.uuid4(),
            token_hash=token_hash(raw),
            expires_at=datetime.now(UTC) + timedelta(days=settings.refresh_token_ttl_days),
            user_agent=(user_agent or "")[:200] or None,
        )
    )
    return IssuedSession(body=_session_body(user, settings), refresh_token=raw)


async def register(
    db: Database, data: RegisterIn, settings: Settings, user_agent: str | None
) -> IssuedSession:
    """Create the account and its own workspace, ready to receive events (the user owns it)."""
    email = data.email.lower()
    async with db.session() as session, session.begin():
        exists = await session.scalar(
            select(func.count()).select_from(User).where(User.email == email)
        )
        if exists:
            raise Conflict("EMAIL_TAKEN", "An account with this email already exists")
        user = User(
            email=email,
            name=data.name.strip(),
            password_hash=hash_password(data.password, settings),
            color=color_for(email),
            last_login_at=datetime.now(UTC),
        )
        session.add(user)
        await session.flush()
        workspace = await create_workspace(
            session, settings, name=data.workspace_name or f"{data.name.strip()}'s shop"
        )
        session.add(Membership(workspace_id=workspace.id, user_id=user.id, role=Role.OWNER))
        return await _issue(session, user, settings, user_agent=user_agent)


async def login(
    db: Database, email: str, password: str, settings: Settings, user_agent: str | None
) -> IssuedSession:
    async with db.session() as session, session.begin():
        user = (
            await session.execute(select(User).where(User.email == email.lower()))
        ).scalar_one_or_none()
        if user is None:
            dummy = _DUMMY_HASH_CACHE.setdefault(
                "h", hash_password("not-a-real-password-1", settings)
            )
            verify_password(dummy, password, settings)
            raise Unauthorized("Email or password is incorrect", code="INVALID_CREDENTIALS")
        if not verify_password(user.password_hash, password, settings):
            raise Unauthorized("Email or password is incorrect", code="INVALID_CREDENTIALS")
        if needs_rehash(user.password_hash, settings):
            user.password_hash = hash_password(password, settings)
        user.last_login_at = datetime.now(UTC)
        return await _issue(session, user, settings, user_agent=user_agent)


async def refresh(
    db: Database, raw_token: str | None, settings: Settings, user_agent: str | None
) -> IssuedSession:
    if not raw_token:
        raise Unauthorized("No refresh token", code="REFRESH_MISSING")
    now = datetime.now(UTC)
    revoke_family: uuid.UUID | None = None
    async with db.session() as session, session.begin():
        token = (
            await session.execute(
                select(RefreshToken)
                .where(RefreshToken.token_hash == token_hash(raw_token))
                .with_for_update()
            )
        ).scalar_one_or_none()
        if token is None or token.revoked_at is not None or token.expires_at <= now:
            raise Unauthorized("Session expired, please sign in again", code="REFRESH_INVALID")
        # For a moment a used token still works: the answer that carried its successor is lost when
        # a page is reloaded while it loads, and two tabs can refresh at the same time.
        grace = timedelta(seconds=settings.refresh_reuse_grace_seconds)
        if token.rotated_at is not None and now - token.rotated_at > grace:
            revoke_family = token.family_id
        else:
            user = await session.get(User, token.user_id)
            if user is None:
                raise Unauthorized("Session expired, please sign in again", code="REFRESH_INVALID")
            token.rotated_at = token.rotated_at or now
            return await _issue(
                session, user, settings, family_id=token.family_id, user_agent=user_agent
            )

    # An old token after the grace period: assume theft and end every session of that login.
    async with db.session() as session, session.begin():
        await session.execute(
            update(RefreshToken)
            .where(RefreshToken.family_id == revoke_family, RefreshToken.revoked_at.is_(None))
            .values(revoked_at=now)
        )
    raise Unauthorized(
        "Session was revoked for your safety, please sign in again", code="REFRESH_REUSED"
    )


async def logout(db: Database, raw_token: str | None) -> None:
    if not raw_token:
        return
    async with db.session() as session, session.begin():
        token = (
            await session.execute(
                select(RefreshToken).where(RefreshToken.token_hash == token_hash(raw_token))
            )
        ).scalar_one_or_none()
        if token is not None:
            await session.execute(
                update(RefreshToken)
                .where(RefreshToken.family_id == token.family_id, RefreshToken.revoked_at.is_(None))
                .values(revoked_at=datetime.now(UTC))
            )


async def me(db: Database, user_id: uuid.UUID) -> MeOut:
    async with db.session() as session:
        user = await session.get(User, user_id)
        if user is None:
            raise Unauthorized("Account no longer exists", code="TOKEN_INVALID")
        rows = (
            await session.execute(
                select(Membership.workspace_id, Workspace.name, Membership.role)
                .join(Workspace, Workspace.id == Membership.workspace_id)
                .where(Membership.user_id == user_id)
                .order_by(Workspace.created_at)
            )
        ).all()
    return MeOut(
        **UserOut.model_validate(user).model_dump(),
        workspaces=[
            MembershipOut(workspace_id=r.workspace_id, workspace_name=r.name, role=r.role)
            for r in rows
        ],
    )


async def issue_ws_ticket(
    db: Database, user_id: uuid.UUID, settings: Settings
) -> tuple[str, datetime]:
    raw = new_opaque_token()
    expires_at = datetime.now(UTC) + timedelta(seconds=settings.ws_ticket_ttl_seconds)
    async with db.session() as session, session.begin():
        session.add(WsTicket(token_hash=token_hash(raw), user_id=user_id, expires_at=expires_at))
    return raw, expires_at


async def consume_ws_ticket(db: Database, raw: str) -> User | None:
    """Atomically mark the ticket used; a second use (or an expired ticket) returns None."""
    async with db.session() as session, session.begin():
        result = await session.execute(
            update(WsTicket)
            .where(
                WsTicket.token_hash == token_hash(raw),
                WsTicket.used_at.is_(None),
                WsTicket.expires_at > func.now(),
            )
            .values(used_at=func.now())
            .returning(WsTicket.user_id)
        )
        user_id = result.scalar_one_or_none()
        return await session.get(User, user_id) if user_id else None
