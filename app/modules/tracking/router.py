"""Collecting events, and everything that shows whether the collection works."""

import hashlib
import re
import uuid
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Header, Query, Request, Response
from pydantic import Field, field_validator
from sqlalchemy import delete, select, text, update

from app.content.channels import BY_KEY, KEYS, UNATTRIBUTED
from app.core.errors import AppError, NotFound
from app.core.ratelimit import client_ip
from app.core.schemas import ERROR_RESPONSES, ApiModel, OkResponse
from app.core.timeutil import utcnow
from app.deps import ServicesDep, SessionDep
from app.modules.auth.deps import AuthUser, LimiterDep, SettingsDep
from app.modules.tracking import collect as parsing
from app.modules.tracking.keys import (
    check_signature,
    create_public_key,
    create_secret_key,
    find_key,
    shop_key,
)
from app.modules.tracking.models import ApiKey, ChannelRule
from app.modules.workspaces.access import require_workspace, workspace_now
from app.modules.workspaces.models import Role, Workspace
from app.pipeline.classify import classify, clean, read_visit
from app.pipeline.inbox import Incoming, load_rules, store
from app.pipeline.models import NO_CAMPAIGN
from app.pipeline.workspace import identity_key

router = APIRouter(tags=["tracking"], responses=ERROR_RESPONSES)
BOTS = re.compile(r"bot|crawl|spider|slurp|headless|lighthouse|preview|monitor|curl|wget", re.I)


@lru_cache
def _tracker() -> tuple[bytes, str]:
    body = (Path(__file__).parent / "tracker.js").read_bytes()
    return body, f'"{hashlib.sha256(body).hexdigest()[:16]}"'


@router.get("/t.js", include_in_schema=False)
async def tracker(if_none_match: Annotated[str | None, Header()] = None) -> Response:
    body, etag = _tracker()
    headers = {
        "ETag": etag,
        "Cache-Control": "public, max-age=3600",
        "Cross-Origin-Resource-Policy": "cross-origin",
    }
    if if_none_match == etag:
        return Response(status_code=304, headers=headers)
    return Response(body, media_type="text/javascript; charset=utf-8", headers=headers)


async def _body(request: Request, limit: int) -> bytes:
    """Read at most `limit` bytes, whatever Content-Length claims."""
    data = bytearray()
    async for chunk in request.stream():
        data += chunk
        if len(data) > limit:
            raise AppError("TOO_LARGE", f"At most {limit // 1024} KB per request", 413)
    return bytes(data)


class StoredOut(ApiModel):
    received: int
    stored: int  # repeated events are not stored again


async def _store(
    session: SessionDep, ws: Workspace, key: ApiKey, events: list[Incoming]
) -> StoredOut:
    stored = await store(session, ws.id, events)
    if key.last_used_at is None or utcnow() - key.last_used_at > timedelta(minutes=1):
        await session.execute(
            update(ApiKey).where(ApiKey.id == key.id).values(last_used_at=utcnow())
        )
    return StoredOut(received=len(events), stored=stored)


@router.post("/collect", response_model=StoredOut, status_code=202)
async def collect(
    request: Request,
    response: Response,
    session: SessionDep,
    settings: SettingsDep,
    limiter: LimiterDep,
    user_agent: Annotated[str, Header()] = "",
) -> StoredOut:
    """Browser events, sent by `t.js` as text/plain. The public key can only add events."""
    response.headers["Access-Control-Allow-Origin"] = "*"
    limiter.hit(f"collect:{client_ip(request)}", capacity=240, per_seconds=60)
    data = parsing.parse_body(parsing.CollectIn, await _body(request, settings.collect_max_bytes))
    if BOTS.search(user_agent):
        return StoredOut(received=len(data.events), stored=0)
    async with session.begin():
        key = await find_key(session, data.key, "public")
        ws = await session.get_one(Workspace, key.workspace_id)
        events = parsing.browser_events(data, ws, identity_key(ws, settings))
        return await _store(session, ws, key, events)


SignedHeaders = Annotated[str, Header(min_length=1, max_length=128)]


async def _signed(
    request: Request,
    session: SessionDep,
    settings: SettingsDep,
    key_id: str,
    timestamp: str,
    signature: str,
) -> tuple[Workspace, ApiKey, bytes]:
    body = await _body(request, 1024 * 1024)
    key = await find_key(session, key_id, "secret")
    check_signature(key, settings, timestamp, signature, body)
    return await session.get_one(Workspace, key.workspace_id), key, body


@router.post(
    "/s2s/orders",
    response_model=StoredOut,
    status_code=202,
    openapi_extra={
        "requestBody": {
            "content": {"application/json": {"schema": {"$ref": "#/components/schemas/OrdersIn"}}},
            "required": True,
        }
    },
)
async def server_orders(
    request: Request,
    session: SessionDep,
    settings: SettingsDep,
    limiter: LimiterDep,
    x_nisba_key: SignedHeaders,
    x_nisba_timestamp: SignedHeaders,
    x_nisba_signature: SignedHeaders,
) -> StoredOut:
    """Orders from the shop's server, signed with HMAC-SHA256 over "timestamp.body"."""
    limiter.hit(f"s2s:{x_nisba_key}", capacity=600, per_seconds=60)
    async with session.begin():
        ws, key, body = await _signed(
            request, session, settings, x_nisba_key, x_nisba_timestamp, x_nisba_signature
        )
        data = parsing.parse_body(parsing.OrdersIn, body)
        events = parsing.server_orders(data, ws, identity_key(ws, settings))
        return await _store(session, ws, key, events)


@router.post(
    "/s2s/refunds",
    response_model=StoredOut,
    status_code=202,
    openapi_extra={
        "requestBody": {
            "content": {"application/json": {"schema": {"$ref": "#/components/schemas/RefundsIn"}}},
            "required": True,
        }
    },
)
async def server_refunds(
    request: Request,
    session: SessionDep,
    settings: SettingsDep,
    limiter: LimiterDep,
    x_nisba_key: SignedHeaders,
    x_nisba_timestamp: SignedHeaders,
    x_nisba_signature: SignedHeaders,
) -> StoredOut:
    """Refunds, signed like orders. A refund may arrive before its order."""
    limiter.hit(f"s2s:{x_nisba_key}", capacity=600, per_seconds=60)
    async with session.begin():
        ws, key, body = await _signed(
            request, session, settings, x_nisba_key, x_nisba_timestamp, x_nisba_signature
        )
        events = parsing.server_refunds(parsing.parse_body(parsing.RefundsIn, body), ws)
        return await _store(session, ws, key, events)


# -- keys ------------------------------------------------------------------------------------------


class KeyOut(ApiModel):
    id: uuid.UUID
    kind: Literal["public", "secret"]
    name: str
    public_id: str
    last4: str | None
    created_at: datetime
    last_used_at: datetime | None
    revoked_at: datetime | None


class KeyIn(ApiModel):
    kind: Literal["public", "secret"]
    name: str = Field(min_length=1, max_length=80)


class KeyCreatedOut(ApiModel):
    key: KeyOut
    secret: str | None = Field(description="Shown once. Only a signature check can read it later.")


@router.get("/workspaces/{workspace_id}/keys", response_model=list[KeyOut])
async def list_keys(workspace_id: uuid.UUID, user: AuthUser, session: SessionDep) -> list[KeyOut]:
    await require_workspace(session, workspace_id, user.id, Role.ANALYST)
    rows = await session.scalars(
        select(ApiKey).where(ApiKey.workspace_id == workspace_id).order_by(ApiKey.created_at)
    )
    return [KeyOut.model_validate(k) for k in rows]


@router.post("/workspaces/{workspace_id}/keys", response_model=KeyCreatedOut, status_code=201)
async def create_key(
    workspace_id: uuid.UUID,
    data: KeyIn,
    user: AuthUser,
    session: SessionDep,
    settings: SettingsDep,
) -> KeyCreatedOut:
    async with session.begin():
        await require_workspace(session, workspace_id, user.id, Role.OWNER, lock=True)
        active = await session.scalars(
            select(ApiKey.id).where(
                ApiKey.workspace_id == workspace_id, ApiKey.revoked_at.is_(None)
            )
        )
        if len(active.all()) >= 20:
            raise AppError("TOO_MANY_KEYS", "Revoke a key before creating another one", 409)
        secret = None
        if data.kind == "public":
            key = create_public_key(session, workspace_id, name=data.name)
        else:
            key, secret = create_secret_key(session, settings, workspace_id, name=data.name)
        key.created_by = user.id
        await session.flush()
        await session.refresh(key)
        return KeyCreatedOut(key=KeyOut.model_validate(key), secret=secret)


@router.delete("/workspaces/{workspace_id}/keys/{key_id}", response_model=OkResponse)
async def revoke_key(
    workspace_id: uuid.UUID, key_id: uuid.UUID, user: AuthUser, session: SessionDep
) -> OkResponse:
    async with session.begin():
        ws, _ = await require_workspace(session, workspace_id, user.id, Role.OWNER, lock=True)
        key = await session.get(ApiKey, key_id)
        if key is None or key.workspace_id != workspace_id:
            raise NotFound("Key")
        if ws.is_simulated and key is await shop_key(session, workspace_id):
            raise AppError("DEMO_ONLY", "The demo shop runs on this key", 409)
        key.revoked_at = key.revoked_at or utcnow()
    return OkResponse()


# -- channel rules ---------------------------------------------------------------------------------


class RuleIn(ApiModel):
    field: Literal["utm_source", "utm_medium", "utm_campaign", "referrer", "landing"]
    op: Literal["equals", "contains", "starts"]
    value: str = Field(min_length=1, max_length=120)
    channel: str

    @field_validator("value")
    @classmethod
    def _value(cls, value: str) -> str:
        value = clean(value).strip()
        if not value:
            raise ValueError("A rule needs a value")
        return value

    @field_validator("channel")
    @classmethod
    def _channel(cls, value: str) -> str:
        if value not in BY_KEY or value == UNATTRIBUTED:
            raise ValueError("Unknown channel")
        return value


class RulesIn(ApiModel):
    rules: list[RuleIn] = Field(max_length=100)


class ClassifyIn(ApiModel):
    url: str = Field(max_length=4000)
    referrer: str = Field(default="", max_length=4000)
    rules: list[RuleIn] | None = Field(
        default=None, max_length=100, description="Try these instead of the saved rules"
    )


class ClassifyOut(ApiModel):
    channel: str
    campaign: str | None
    why: Literal["rule", "utm", "click_id", "referrer", "nothing"]
    source: str
    medium: str
    click_id: str
    referrer: str


@router.get("/workspaces/{workspace_id}/channel-rules", response_model=list[RuleIn])
async def get_rules(workspace_id: uuid.UUID, user: AuthUser, session: SessionDep) -> list[RuleIn]:
    await require_workspace(session, workspace_id, user.id)
    return [RuleIn.model_validate(r) for r in await load_rules(session, workspace_id)]


@router.put("/workspaces/{workspace_id}/channel-rules", response_model=list[RuleIn])
async def put_rules(
    workspace_id: uuid.UUID, data: RulesIn, user: AuthUser, session: SessionDep
) -> list[RuleIn]:
    """Replace the list. Rules decide about new visits; recorded ones keep their channel."""
    async with session.begin():
        await require_workspace(session, workspace_id, user.id, Role.OWNER, lock=True)
        await session.execute(delete(ChannelRule).where(ChannelRule.workspace_id == workspace_id))
        session.add_all(
            ChannelRule(workspace_id=workspace_id, position=i, **rule.model_dump())
            for i, rule in enumerate(data.rules)
        )
    return data.rules


@router.post("/workspaces/{workspace_id}/channel-rules/test", response_model=ClassifyOut)
async def test_rules(
    workspace_id: uuid.UUID, data: ClassifyIn, user: AuthUser, session: SessionDep
) -> ClassifyOut:
    await require_workspace(session, workspace_id, user.id)
    rules = data.rules if data.rules is not None else await load_rules(session, workspace_id)
    seen = read_visit(data.url, data.referrer)
    found = classify(seen, rules)
    return ClassifyOut(
        channel=found.channel,
        campaign=found.campaign,
        why=found.why,  # type: ignore[arg-type]
        source=seen.source,
        medium=seen.medium,
        click_id=seen.click_id,
        referrer=seen.referrer,
    )


# -- health ----------------------------------------------------------------------------------------


class EventOut(ApiModel):
    id: int
    type: Literal["visit", "identify", "order", "refund"]
    source: str
    at: datetime
    received_at: datetime
    status: Literal["queued", "done", "rejected"]
    note: str | None
    payload: dict[str, Any]
    result: dict[str, Any] | None


@router.get("/workspaces/{workspace_id}/events", response_model=list[EventOut])
async def list_events(
    workspace_id: uuid.UUID,
    user: AuthUser,
    session: SessionDep,
    type: Literal["visit", "identify", "order", "refund"] | None = None,
    status: Literal["queued", "done", "rejected"] | None = None,
    before: Annotated[int | None, Query(ge=1)] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> list[EventOut]:
    """The newest events and what was understood. Identifiers are hashes; nobody can read them."""
    await require_workspace(session, workspace_id, user.id)
    rows = await session.execute(
        text(
            """SELECT id, type, source, at, received_at, status, note, payload, result FROM events
                WHERE workspace_id = :w AND (CAST(:t AS text) IS NULL OR type = :t)
                  AND (CAST(:s AS text) IS NULL OR status = :s)
                  AND (CAST(:b AS bigint) IS NULL OR id < :b)
                ORDER BY id DESC LIMIT :n"""
        ),
        {"w": workspace_id, "t": type, "s": status, "b": before, "n": limit},
    )
    return [EventOut.model_validate(r) for r in rows]


class CheckOut(ApiModel):
    key: Literal[
        "events_flowing", "server_orders", "journeys", "tagged_ads", "nothing_rejected", "consent"
    ]
    status: Literal["ok", "warn", "bad", "none"]
    value: float | None = Field(description="A share between 0 and 1; hours for events_flowing")


class HourOut(ApiModel):
    hour: datetime
    visits: int
    orders: int


class TrackingHealthOut(ApiModel):
    checks: list[CheckOut]
    visits: int
    orders: int
    server_orders: int
    browser_orders: int
    orders_with_journey: int
    people_with_several_devices: int
    untagged_ad_visits: int
    waiting: int
    rejected: int
    last_event_at: datetime | None
    hours: list[HourOut]
    days: int


def _grade(value: float | None, good: float, fair: float) -> Literal["ok", "warn", "bad", "none"]:
    if value is None:
        return "none"
    return "ok" if value >= good else "warn" if value >= fair else "bad"


@router.get("/workspaces/{workspace_id}/tracking/health", response_model=TrackingHealthOut)
async def tracking_health(
    workspace_id: uuid.UUID, user: AuthUser, session: SessionDep
) -> TrackingHealthOut:
    ws, _ = await require_workspace(session, workspace_id, user.id)
    now, days = workspace_now(ws), 7
    since = now - timedelta(days=days)
    orders = (
        await session.execute(
            text(
                """SELECT count(*) AS n, count(*) FILTER (WHERE o.source = 'browser') AS browser,
                          count(*) FILTER (WHERE NOT o.consent) AS refused,
                          count(*) FILTER (WHERE EXISTS (SELECT 1 FROM order_touches t
                             WHERE t.order_id = o.id AND t.touch_id IS NOT NULL)) AS journeys
                     FROM orders o WHERE o.workspace_id = :w AND o.at >= :a AND o.at <= :now"""
            ),
            {"w": ws.id, "a": since, "now": now},
        )
    ).one()
    paid = [k for k in KEYS if BY_KEY[k].kind == "paid"]
    traffic = (
        await session.execute(
            text(
                """SELECT COALESCE(sum(sessions), 0) AS n,
                          COALESCE(sum(sessions) FILTER (WHERE channel = ANY(:paid)), 0) AS ads,
                          COALESCE(sum(sessions) FILTER (WHERE channel = ANY(:paid)
                            AND campaign_id = :none), 0) AS untagged
                     FROM traffic_hourly WHERE workspace_id = :w AND hour >= :a"""
            ),
            {"w": ws.id, "a": since, "paid": paid, "none": NO_CAMPAIGN},
        )
    ).one()
    inbox = (
        await session.execute(
            text(
                """SELECT count(*) FILTER (WHERE status = 'queued') AS waiting,
                          count(*) FILTER (WHERE status = 'rejected') AS rejected,
                          count(*) AS n, max(at) AS last
                     FROM events WHERE workspace_id = :w"""
            ),
            {"w": ws.id},
        )
    ).one()
    several = await session.scalar(
        text(
            """SELECT count(*) FROM (SELECT person_id FROM touchpoints
                 WHERE workspace_id = :w AND at >= :a GROUP BY person_id
                HAVING count(DISTINCT device_id) > 1) p"""
        ),
        {"w": ws.id, "a": since},
    )
    hours = await session.execute(
        text(
            """SELECT h.hour, COALESCE(v.n, 0) AS visits, COALESCE(o.n, 0) AS orders
                 FROM generate_series(date_trunc('hour', CAST(:b AS timestamptz))
                        - interval '71 hours', :b, interval '1 hour') AS h(hour)
                 LEFT JOIN (SELECT hour, sum(sessions) AS n FROM traffic_hourly
                        WHERE workspace_id = :w GROUP BY 1) v ON v.hour = h.hour
                 LEFT JOIN (SELECT date_trunc('hour', at) AS hour, count(*) AS n FROM orders
                        WHERE workspace_id = :w AND at > :b - interval '73 hours'
                        GROUP BY 1) o ON o.hour = h.hour ORDER BY 1"""
        ),
        {"w": ws.id, "b": now},
    )
    last = inbox.last
    silent = (now - last).total_seconds() / 3600 if last else None
    known = orders.n - orders.refused

    def share(part: int, whole: int) -> float | None:
        return round(part / whole, 4) if whole else None

    server, journeys = share(orders.n - orders.browser, orders.n), share(orders.journeys, known)
    tagged = share(traffic.ads - traffic.untagged, traffic.ads)
    accepted = share(inbox.n - inbox.rejected, inbox.n)
    consent = share(known, orders.n)
    flowing: Literal["ok", "warn", "bad", "none"] = "none"
    if silent is not None:
        flowing = "ok" if silent < 2 else "warn" if silent < 12 else "bad"
    return TrackingHealthOut(
        checks=[
            CheckOut(
                key="events_flowing",
                status=flowing,
                value=round(silent, 2) if silent is not None else None,
            ),
            CheckOut(key="server_orders", status=_grade(server, 0.95, 0.6), value=server),
            CheckOut(key="journeys", status=_grade(journeys, 0.8, 0.5), value=journeys),
            CheckOut(key="tagged_ads", status=_grade(tagged, 0.95, 0.8), value=tagged),
            CheckOut(key="nothing_rejected", status=_grade(accepted, 0.999, 0.98), value=accepted),
            CheckOut(key="consent", status=_grade(consent, 0.7, 0.4), value=consent),
        ],
        visits=traffic.n,
        orders=orders.n,
        server_orders=orders.n - orders.browser,
        browser_orders=orders.browser,
        orders_with_journey=orders.journeys,
        people_with_several_devices=several or 0,
        untagged_ad_visits=traffic.untagged,
        waiting=inbox.waiting,
        rejected=inbox.rejected,
        last_event_at=last,
        hours=[HourOut.model_validate(h) for h in hours],
        days=days,
    )


# -- privacy ---------------------------------------------------------------------------------------


class PersonIn(ApiModel):
    email: str | None = Field(default=None, max_length=254)
    phone: str | None = Field(default=None, max_length=40)
    customer_id: str | None = Field(default=None, max_length=120)


class ErasedOut(ApiModel):
    found: bool
    visits: int
    orders: int


@router.post("/workspaces/{workspace_id}/privacy/erase", response_model=ErasedOut)
async def erase_person(
    workspace_id: uuid.UUID,
    data: PersonIn,
    user: AuthUser,
    session: SessionDep,
    services: ServicesDep,
) -> ErasedOut:
    """Forget somebody: their identifiers, devices and links between visits are destroyed.

    Orders and their credit stay as anonymous numbers, because they belong to the shop's books.
    """
    from app.modules.tracking.privacy import erase

    async with session.begin():
        ws, _ = await require_workspace(session, workspace_id, user.id, Role.OWNER)
        return ErasedOut.model_validate(
            await erase(
                session,
                ws,
                identity_key(ws, services.settings),
                email=data.email,
                phone=data.phone,
                customer=data.customer_id,
            )
        )
