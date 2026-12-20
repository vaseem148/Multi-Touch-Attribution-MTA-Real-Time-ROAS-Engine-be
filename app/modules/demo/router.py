"""The demo market's clock, and its public shop, where visitors can become a journey themselves."""

import secrets
import uuid
from datetime import datetime, timedelta
from typing import Literal

from fastapi import APIRouter, Request
from pydantic import EmailStr, Field
from sqlalchemy import select

from app.content.products import PRODUCT_BY_KEY, PRODUCTS
from app.content.regions import REGION_INDEX
from app.core.errors import AppError, Conflict, NotFound
from app.core.jobs import enqueue
from app.core.ratelimit import client_ip
from app.core.realtime import publish
from app.core.schemas import ERROR_RESPONSES, ApiModel
from app.deps import ServicesDep, SessionDep
from app.modules.analytics.reports import own_journey
from app.modules.analytics.schemas import OwnJourneyOut
from app.modules.auth.deps import AuthUser, LimiterDep, SettingsDep
from app.modules.tracking.collect import TOKEN
from app.modules.tracking.models import ApiKey
from app.modules.workspaces.access import (
    require_workspace,
    workspace_moment,
    workspace_now,
)
from app.modules.workspaces.models import Role, Workspace
from app.pipeline.ids import hash_id, identifiers
from app.pipeline.inbox import Incoming, store
from app.pipeline.workspace import identity_key
from app.sim.models import DemoOrder, SimState

router = APIRouter(tags=["demo"], responses=ERROR_RESPONSES)
ADVANCE_JOB = "demo.advance"


class MarketOut(ApiModel):
    clock: datetime
    running: bool = Field(description="The clock moves while somebody has a dashboard open")
    speed: int = Field(description="Simulated seconds per second")
    day: int
    last_day: int = Field(description="The demo stops here, to keep the database small")


class AdvanceIn(ApiModel):
    days: Literal[1, 7]


class RunningIn(ApiModel):
    running: bool


async def _market(
    session: SessionDep, settings: SettingsDep, workspace_id: uuid.UUID, user: AuthUser, role: Role
) -> tuple[Workspace, SimState]:
    ws, _ = await require_workspace(session, workspace_id, user.id, role)
    state = await session.get(SimState, ws.id)
    if state is None:
        raise AppError("NOT_A_DEMO", "Only the demo market has a clock to move", 409)
    return ws, state


def _out(ws: Workspace, state: SimState, settings: SettingsDep) -> MarketOut:
    return MarketOut(
        clock=workspace_now(ws),
        running=state.running,
        speed=settings.sim_speed,
        day=state.day,
        last_day=settings.sim_max_days,
    )


@router.get("/workspaces/{workspace_id}/demo", response_model=MarketOut)
async def market(
    workspace_id: uuid.UUID, user: AuthUser, session: SessionDep, settings: SettingsDep
) -> MarketOut:
    return _out(*await _market(session, settings, workspace_id, user, Role.VIEWER), settings)


@router.post("/workspaces/{workspace_id}/demo/advance", response_model=MarketOut, status_code=202)
async def advance(
    workspace_id: uuid.UUID,
    data: AdvanceIn,
    user: AuthUser,
    session: SessionDep,
    settings: SettingsDep,
    limiter: LimiterDep,
) -> MarketOut:
    """Skip a day or a week. It happens in the background; `demo.advanced` says when it is done."""
    limiter.hit(f"advance:{workspace_id}", capacity=12, per_seconds=600)
    async with session.begin():
        ws, state = await _market(session, settings, workspace_id, user, Role.ANALYST)
        if state.day + data.days > settings.sim_max_days:
            raise Conflict("DEMO_END", "The demo market ends here. Seed it again to start over.")
        until = workspace_now(ws) + timedelta(days=data.days)
        queued = await enqueue(
            session,
            ADVANCE_JOB,
            {"workspaceId": str(ws.id), "until": until.isoformat()},  # a retry does not go further
            dedupe_key=f"advance:{ws.id}",
            max_attempts=3,
        )
        if not queued:
            raise Conflict("ALREADY_MOVING", "The clock is being moved right now")
        return _out(ws, state, settings)


@router.post("/workspaces/{workspace_id}/demo/running", response_model=MarketOut)
async def set_running(
    workspace_id: uuid.UUID,
    data: RunningIn,
    user: AuthUser,
    session: SessionDep,
    settings: SettingsDep,
) -> MarketOut:
    async with session.begin():
        ws, state = await _market(session, settings, workspace_id, user, Role.ANALYST)
        await session.refresh(state, with_for_update=True)
        if data.running and state.day >= settings.sim_max_days:
            raise Conflict("DEMO_END", "The demo market ends here. Seed it again to start over.")
        state.running, state.ticked_at = data.running, None
        await publish(session, ws.id, {"type": "demo.running", "running": data.running})
        return _out(ws, state, settings)


# -- the shop --------------------------------------------------------------------------------------


class ProductOut(ApiModel):
    key: str
    name_en: str
    name_ar: str
    about_en: str
    about_ar: str
    price: float
    tone: str


class ShopOut(ApiModel):
    name: str
    currency: str
    public_key: str = Field(description="For `data-key` of t.js")
    products: list[ProductOut]


class LineIn(ApiModel):
    product: str
    quantity: int = Field(ge=1, le=5)


class CheckoutIn(ApiModel):
    lines: list[LineIn] = Field(min_length=1, max_length=10)
    region: str
    email: EmailStr | None = None
    phone: str | None = Field(default=None, max_length=40)
    device: str | None = Field(default=None, pattern=TOKEN)
    consent: bool = True


class OrderLineOut(ApiModel):
    product: str
    quantity: int
    price: float


class ShopOrderOut(ApiModel):
    token: str
    order_id: str
    total: float
    currency: str
    lines: list[OrderLineOut]
    journey: OwnJourneyOut | None = Field(
        default=None, description="Null until the order has been processed, about a second later"
    )


async def _shop(session: SessionDep) -> Workspace:
    ws: Workspace | None = await session.scalar(
        select(Workspace)
        .join(SimState, SimState.workspace_id == Workspace.id)
        .order_by(Workspace.created_at)
        .limit(1)
    )
    if ws is None:
        raise AppError("SHOP_CLOSED", "The demo shop is being set up. Try again in a minute.", 503)
    return ws


@router.get("/shop", response_model=ShopOut)
async def shop(session: SessionDep) -> ShopOut:
    ws = await _shop(session)
    key = await session.scalar(
        select(ApiKey.public_id)
        .where(ApiKey.workspace_id == ws.id, ApiKey.kind == "public", ApiKey.revoked_at.is_(None))
        .order_by(ApiKey.created_at)
        .limit(1)
    )
    return ShopOut(
        name=ws.name,
        currency=ws.currency,
        public_key=key or "",
        products=[
            ProductOut(
                key=p.key,
                name_en=p.name_en,
                name_ar=p.name_ar,
                about_en=p.about_en,
                about_ar=p.about_ar,
                price=p.price_minor / 100,
                tone=p.tone,
            )
            for p in PRODUCTS
        ],
    )


def _order_out(order: DemoOrder, currency: str) -> ShopOrderOut:
    lines = [
        OrderLineOut(
            product=line["product"], quantity=line["quantity"], price=line["priceMinor"] / 100
        )
        for line in order.lines
    ]
    return ShopOrderOut(
        token=order.token,
        order_id=order.external_id,
        total=sum(line.price * line.quantity for line in lines),
        currency=currency,
        lines=lines,
    )


@router.post("/shop/checkout", response_model=ShopOrderOut, status_code=201)
async def checkout(
    data: CheckoutIn,
    request: Request,
    session: SessionDep,
    services: ServicesDep,
    limiter: LimiterDep,
) -> ShopOrderOut:
    """Buy (no payment). Prices come from the server. The order takes the same way as the signed
    orders of a real shop's server; email and phone are hashed and not kept."""
    limiter.hit(f"checkout:{client_ip(request)}", capacity=20, per_seconds=600)
    if data.region not in REGION_INDEX:
        raise AppError("UNKNOWN_REGION", "We do not ship there", 422)
    lines = []
    for line in data.lines:
        product = PRODUCT_BY_KEY.get(line.product)
        if product is None:
            raise NotFound("Product")
        lines.append(
            {
                "product": product.key,
                "quantity": line.quantity,
                "priceMinor": product.price_minor,
            }
        )
    async with session.begin():
        ws = await _shop(session)
        key = identity_key(ws, services.settings)
        order = DemoOrder(
            token=secrets.token_urlsafe(24),
            workspace_id=ws.id,
            external_id=f"WEB-{secrets.token_hex(4).upper()}",
            lines=lines,
            created_at=workspace_moment(ws),
        )
        session.add(order)
        known = data.consent
        payload = {
            "orderId": order.external_id,
            "grossMinor": sum(int(p["priceMinor"]) * int(p["quantity"]) for p in lines),  # type: ignore[call-overload]
            "device": hash_id(key, "device", data.device) if data.device and known else None,
            "ids": identifiers(key, ws.currency, email=data.email, phone=data.phone)
            if known
            else (),
            "region": data.region,
            "consent": known,
        }
        await store(
            session,
            ws.id,
            [Incoming(f"s:{order.external_id}", "order", "server", order.created_at, payload)],
        )
        return _order_out(order, ws.currency)


@router.get("/shop/orders/{token}", response_model=ShopOrderOut)
async def shop_order(token: str, session: SessionDep) -> ShopOrderOut:
    order = await session.get(DemoOrder, token) if token.isprintable() else None
    if order is None:
        raise NotFound("Order")
    ws = await session.get_one(Workspace, order.workspace_id)
    found = _order_out(order, ws.currency)
    found.journey = await own_journey(session, ws, order.external_id)
    return found
