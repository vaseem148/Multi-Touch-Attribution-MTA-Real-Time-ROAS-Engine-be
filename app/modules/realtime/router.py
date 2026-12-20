"""WebSocket endpoint: `/api/ws?ticket=...` (single-use ticket from `POST /api/ws/ticket`).

Client -> server:
    {"type": "subscribe", "workspaceId": "..."}    receive this workspace's events (members only)
    {"type": "unsubscribe", "workspaceId": "..."}
    {"type": "ping"}

Server -> client: hello, subscribed, pong, error, resync (after the listener reconnects: read
everything again), and the workspace's events: live.tick, events.processed, alert.created,
model.trained, experiment.updated, calibration.updated, budget.applied, spend.synced, demo.running,
demo.advanced.
"""

import json
import time
import uuid
from datetime import UTC, datetime
from typing import Any

import structlog
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.core.config import Settings
from app.core.db import Database
from app.core.errors import AppError
from app.core.realtime import Client, RealtimeHub
from app.modules.auth import service as auth_service
from app.modules.workspaces.access import require_workspace

router = APIRouter(tags=["realtime"])
log = structlog.get_logger("ws")

MAX_WORKSPACES_PER_SOCKET = 5
MESSAGES_PER_SECOND = 10
MAX_MESSAGE_BYTES = 2048


def origin_allowed(origin: str | None, settings: Settings) -> bool:
    """Browsers always send Origin; non-browser clients (tests, scripts) may omit it."""
    if origin is None:
        return True
    return origin.rstrip("/") in settings.allowed_origins


class RateWindow:
    def __init__(self) -> None:
        self.start = time.monotonic()
        self.count = 0

    def allow(self) -> bool:
        now = time.monotonic()
        if now - self.start >= 1:
            self.start, self.count = now, 0
        self.count += 1
        return self.count <= MESSAGES_PER_SECOND


@router.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket, ticket: str | None = None) -> None:
    app = websocket.app
    settings: Settings = app.state.settings
    db: Database = app.state.db
    hub: RealtimeHub = app.state.hub

    if not origin_allowed(websocket.headers.get("origin"), settings):
        await websocket.close(code=4403, reason="Origin not allowed")
        return
    user = await auth_service.consume_ws_ticket(db, ticket) if ticket else None
    if user is None:
        await websocket.close(code=4401, reason="Invalid or expired ticket")
        return

    await websocket.accept()
    client = hub.register(websocket, user.id)
    window = RateWindow()
    client.send(
        {"type": "hello", "serverTime": datetime.now(UTC).isoformat(), "userId": str(user.id)}
    )
    try:
        while True:
            raw = await websocket.receive_text()
            if not window.allow():
                client.send({"type": "error", "code": "RATE_LIMITED", "message": "Slow down"})
                continue
            message = _parse(raw)
            if message is None:
                client.send({"type": "error", "code": "BAD_MESSAGE", "message": "Invalid JSON"})
                continue
            await handle_message(message, client, hub, db)
    except WebSocketDisconnect:
        pass
    except Exception:
        log.exception("ws_error")
    finally:
        hub.unregister(client)


def _parse(raw: str) -> dict[str, Any] | None:
    if len(raw) > MAX_MESSAGE_BYTES:
        return None
    try:
        value = json.loads(raw)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def _uuid(value: object) -> uuid.UUID | None:
    if not isinstance(value, str):
        return None
    try:
        return uuid.UUID(value)
    except ValueError:
        return None


async def handle_message(
    message: dict[str, Any], client: Client, hub: RealtimeHub, db: Database
) -> None:
    kind = message.get("type")
    if kind == "ping":
        client.send({"type": "pong", "serverTime": datetime.now(UTC).isoformat()})
        return
    workspace_id = _uuid(message.get("workspaceId"))
    if kind not in ("subscribe", "unsubscribe") or workspace_id is None:
        client.send({"type": "error", "code": "BAD_MESSAGE", "message": "Unknown message"})
        return
    if kind == "unsubscribe":
        hub.leave(client, workspace_id)
        return
    if workspace_id in client.workspaces:
        client.send({"type": "subscribed", "workspaceId": str(workspace_id)})
        return
    if len(client.workspaces) >= MAX_WORKSPACES_PER_SOCKET:
        client.send(
            {"type": "error", "code": "TOO_MANY_WORKSPACES", "message": "Too many subscriptions"}
        )
        return
    try:
        async with db.session() as session:
            await require_workspace(session, workspace_id, client.user_id)
    except AppError as exc:
        client.send({"type": "error", "code": exc.code, "message": exc.message})
        return
    hub.join(client, workspace_id)
    client.send({"type": "subscribed", "workspaceId": str(workspace_id)})
