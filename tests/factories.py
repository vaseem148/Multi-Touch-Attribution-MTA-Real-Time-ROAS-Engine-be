"""Small builders. They use the app's own services, so a test cannot build an impossible state."""

import hashlib
import hmac
import itertools
import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

import httpx

from app.core.config import Settings
from app.core.db import Database
from app.core.security import create_access_token, hash_password
from app.modules.auth.models import User
from app.modules.tracking.keys import create_secret_key
from app.modules.workspaces.models import Membership, Role, Workspace
from app.modules.workspaces.service import create_workspace

PASSWORD = "Passw0rd!"
_numbers = itertools.count(1)


@dataclass
class Member:
    user: User
    role: Role
    headers: dict[str, str]


@dataclass
class Team:
    workspace: Workspace
    members: list[Member] = field(default_factory=list)

    @property
    def id(self) -> uuid.UUID:
        return self.workspace.id

    @property
    def url(self) -> str:
        return f"/api/workspaces/{self.workspace.id}"

    @property
    def headers(self) -> dict[str, str]:
        return self.members[0].headers


async def make_user(db: Database, settings: Settings) -> User:
    n = next(_numbers)
    async with db.session() as session, session.begin():
        user = User(
            email=f"user{n}@example.com",
            name=f"User {n}",
            password_hash=hash_password(PASSWORD, settings),
        )
        session.add(user)
    return user


def headers_for(user: User, settings: Settings) -> dict[str, str]:
    return {"Authorization": f"Bearer {create_access_token(user.id, 'user', settings)}"}


async def make_team(db: Database, settings: Settings, *roles: Role) -> Team:
    """A real (not simulated) shop in AED with one member per role, by default one owner."""
    users = [await make_user(db, settings) for _ in roles or (Role.OWNER,)]
    async with db.session() as session, session.begin():
        workspace = await create_workspace(session, settings, name="Test shop")
        for user, role in zip(users, roles or (Role.OWNER,), strict=True):
            session.add(Membership(workspace_id=workspace.id, user_id=user.id, role=role))
    return Team(
        workspace,
        [
            Member(user, role, headers_for(user, settings))
            for user, role in zip(users, roles or (Role.OWNER,), strict=True)
        ],
    )


@dataclass
class Server:
    """The shop's own server: it signs its requests with a secret key."""

    client: httpx.AsyncClient
    key_id: str
    secret: str

    async def send(
        self, path: str, body: Any, *, at: float | None = None, secret: str | None = None
    ) -> httpx.Response:
        raw = json.dumps(body).encode()
        stamp = str(int(at if at is not None else time.time()))
        signature = hmac.new(
            (secret or self.secret).encode(), stamp.encode() + b"." + raw, hashlib.sha256
        ).hexdigest()
        return await self.client.post(
            f"/api/s2s/{path}",
            content=raw,
            headers={
                "X-Nisba-Key": self.key_id,
                "X-Nisba-Timestamp": stamp,
                "X-Nisba-Signature": f"sha256={signature}",
            },
        )


async def make_server(
    db: Database, settings: Settings, client: httpx.AsyncClient, team: Team
) -> Server:
    async with db.session() as session, session.begin():
        key, secret = create_secret_key(session, settings, team.id, name="server")
        await session.flush()
        return Server(client, key.public_id, secret)
