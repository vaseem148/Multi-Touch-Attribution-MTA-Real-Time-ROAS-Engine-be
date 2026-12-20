"""WebSocket: single-use tickets, origin check, membership, and events arriving via LISTEN/NOTIFY.

A tiny in-process ASGI WebSocket client keeps everything on the test event loop."""

import asyncio
import json
from datetime import UTC, datetime
from types import TracebackType
from typing import Any, Self

import httpx
from fastapi import FastAPI

from app.core.config import Settings
from app.core.db import Database
from app.modules.workspaces.models import Role
from app.pipeline.inbox import drain

from .conftest import WEB_ORIGIN
from .factories import make_server, make_team


class Socket:
    def __init__(self, app: FastAPI, ticket: str | None, origin: str | None = WEB_ORIGIN) -> None:
        headers = [(b"host", b"testserver")] + ([(b"origin", origin.encode())] if origin else [])
        self.scope: dict[str, Any] = {
            "type": "websocket",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "scheme": "ws",
            "path": "/api/ws",
            "raw_path": b"/api/ws",
            "root_path": "",
            "headers": headers,
            "subprotocols": [],
            "query_string": f"ticket={ticket}".encode() if ticket else b"",
            "client": ("127.0.0.1", 5000),
            "server": ("testserver", 80),
        }
        self.app = app
        self.incoming: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self.outgoing: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self.close_code: int | None = None

    async def __aenter__(self) -> Self:
        await self.incoming.put({"type": "websocket.connect"})
        self.task = asyncio.create_task(self.app(self.scope, self.incoming.get, self.outgoing.put))  # type: ignore[arg-type]
        first = await asyncio.wait_for(self.outgoing.get(), 5)
        if first["type"] == "websocket.close":
            self.close_code = first.get("code")
        return self

    async def __aexit__(
        self, kind: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        await self.incoming.put({"type": "websocket.disconnect", "code": 1000})
        await asyncio.wait_for(asyncio.gather(self.task, return_exceptions=True), 5)

    async def send(self, **message: Any) -> None:
        await self.incoming.put({"type": "websocket.receive", "text": json.dumps(message)})

    async def receive(self, kind: str, seconds: float = 5) -> dict[str, Any]:
        """The next message of one type (others are skipped)."""
        async with asyncio.timeout(seconds):
            while True:
                event = await self.outgoing.get()
                if event["type"] == "websocket.send":
                    message: dict[str, Any] = json.loads(event["text"])
                    if message["type"] == kind:
                        return message


async def _ticket(client: httpx.AsyncClient, headers: dict[str, str]) -> str:
    response = await client.post("/api/ws/ticket", headers=headers)
    return str(response.json()["ticket"])


async def test_handshake_rejects_bad_tickets_and_foreign_origins(
    app: FastAPI, db: Database, settings: Settings, client: httpx.AsyncClient
) -> None:
    team = await make_team(db, settings, Role.VIEWER)
    headers = team.members[0].headers
    async with Socket(app, None) as no_ticket, Socket(app, "nope") as wrong:
        assert no_ticket.close_code == 4401 and wrong.close_code == 4401
    async with Socket(
        app, await _ticket(client, headers), origin="https://evil.example"
    ) as foreign:
        assert foreign.close_code == 4403
    ticket = await _ticket(client, headers)
    async with Socket(app, ticket) as first:
        assert (await first.receive("hello"))["userId"] == str(team.members[0].user.id)
        async with Socket(app, ticket) as replay:
            assert replay.close_code == 4401  # tickets work once


async def test_processed_orders_arrive_live_for_members_only(
    app: FastAPI, db: Database, settings: Settings, client: httpx.AsyncClient
) -> None:
    team = await make_team(db, settings)
    outsider = await make_team(db, settings)
    server = await make_server(db, settings, client, team)
    async with (
        Socket(app, await _ticket(client, team.headers)) as mine,
        Socket(app, await _ticket(client, outsider.headers)) as theirs,
    ):
        await mine.send(type="subscribe", workspaceId=str(team.id))
        assert (await mine.receive("subscribed"))["workspaceId"] == str(team.id)
        await theirs.send(type="subscribe", workspaceId=str(team.id))
        assert (await theirs.receive("error"))["code"] == "NOT_FOUND"

        order = {
            "id": "1001",
            "placedAt": datetime.now(UTC).isoformat(),
            "total": 250,
            "currency": "AED",
            "email": "guest@example.com",
        }
        assert (await server.send("orders", {"orders": [order]})).json()["stored"] == 1
        assert await drain(db) == 1
        message = await mine.receive("events.processed")
        assert message["events"] == 1 and len(message["orders"]) == 1
        assert "guest" not in json.dumps(message)
        await theirs.send(type="ping")
        assert (await theirs.receive("pong"))["type"] == "pong"
        assert theirs.outgoing.empty()  # the outsider saw nothing


async def test_socket_handles_bad_messages(
    app: FastAPI, db: Database, settings: Settings, client: httpx.AsyncClient
) -> None:
    team = await make_team(db, settings, Role.VIEWER)
    async with Socket(app, await _ticket(client, team.members[0].headers)) as socket:
        await socket.incoming.put({"type": "websocket.receive", "text": "{oops"})
        assert (await socket.receive("error"))["code"] == "BAD_MESSAGE"
        await socket.send(type="subscribe", workspaceId="not-a-uuid")
        assert (await socket.receive("error"))["code"] == "BAD_MESSAGE"
        for _ in range(12):
            await socket.send(type="ping")
        assert (await socket.receive("error"))["code"] == "RATE_LIMITED"
