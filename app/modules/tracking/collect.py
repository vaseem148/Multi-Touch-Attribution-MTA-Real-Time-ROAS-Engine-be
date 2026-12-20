"""From what browsers and servers send to inbox events. Personal data is hashed here."""

import hashlib
import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal, InvalidOperation
from typing import Literal

from pydantic import AwareDatetime, Field, ValidationError, field_validator

from app.content.currency import CurrencyError, to_minor
from app.content.regions import REGION_INDEX
from app.core.errors import AppError
from app.core.schemas import ApiModel
from app.modules.workspaces.access import workspace_moment, workspace_now
from app.modules.workspaces.models import Workspace
from app.pipeline.classify import clean, read_visit
from app.pipeline.ids import hash_id, identifiers
from app.pipeline.inbox import Incoming

TOKEN = r"^[A-Za-z0-9_-]{8,64}$"  # noqa: S105
OLDEST_BROWSER_EVENT = timedelta(hours=24)
MAX_AMOUNT = Decimal(10_000_000)


class _Cleaned(ApiModel):
    """Control characters have no meaning in any field and break databases and logs."""

    @field_validator("*", mode="before")
    @classmethod
    def _clean(cls, value: object) -> object:
        return clean(value) if isinstance(value, str) else value


class BrowserOrder(_Cleaned):
    id: str = Field(min_length=1, max_length=80)
    value: Decimal = Field(ge=0, le=MAX_AMOUNT)
    currency: str = Field(min_length=3, max_length=3)


class BrowserEvent(_Cleaned):
    id: str = Field(pattern=TOKEN)
    type: Literal["visit", "identify", "order"]
    at: int = Field(ge=0, le=10**15, description="Milliseconds, on the visitor's clock")
    device: str = Field(pattern=TOKEN)
    session: str | None = Field(default=None, pattern=TOKEN)
    url: str = Field(default="", max_length=4000)
    referrer: str = Field(default="", max_length=4000)
    form: Literal["mobile", "desktop"] = "mobile"
    engaged: bool = False
    region: str | None = Field(default=None, max_length=24)
    email: str | None = Field(default=None, max_length=254)
    phone: str | None = Field(default=None, max_length=40)
    customer_id: str | None = Field(default=None, max_length=120)
    order: BrowserOrder | None = None


class CollectIn(ApiModel):
    key: str = Field(max_length=64)
    sent_at: int = Field(ge=0, le=10**15)
    events: list[BrowserEvent] = Field(min_length=1, max_length=50)


class ServerOrder(_Cleaned):
    id: str = Field(min_length=1, max_length=80, description="Your order number")
    placed_at: AwareDatetime
    updated_at: AwareDatetime | None = Field(
        default=None, description="When the order was last changed. The newest version counts"
    )
    total: Decimal = Field(ge=0, le=MAX_AMOUNT)
    currency: str = Field(min_length=3, max_length=3)
    email: str | None = Field(default=None, max_length=254)
    phone: str | None = Field(default=None, max_length=40)
    customer_id: str | None = Field(default=None, max_length=120)
    device_id: str | None = Field(
        default=None, pattern=TOKEN, description="`nb_d` from the browser's storage, when known"
    )
    region: str | None = Field(default=None, max_length=24, description="Where it is shipped to")
    first_order: bool | None = Field(default=None, description="When the shop knows it")
    consent: bool = Field(default=True, description="False: counted, never linked to a person")


class OrdersIn(ApiModel):
    orders: list[ServerOrder] = Field(min_length=1, max_length=500)


class ServerRefund(_Cleaned):
    id: str = Field(min_length=1, max_length=80)
    order_id: str = Field(min_length=1, max_length=80)
    amount: Decimal = Field(gt=0, le=MAX_AMOUNT)
    currency: str = Field(min_length=3, max_length=3)
    refunded_at: AwareDatetime


class RefundsIn(ApiModel):
    refunds: list[ServerRefund] = Field(min_length=1, max_length=500)


def parse_body[M: ApiModel](model: type[M], body: bytes) -> M:
    """The raw body is needed for the signature (and browsers send text/plain), so FastAPI does not
    parse it. Errors look the same as everywhere else."""
    try:
        return model.model_validate_json(body)
    except ValidationError as exc:
        fields = [
            {"field": ".".join(str(p) for p in e["loc"]), "message": e["msg"]}
            for e in exc.errors(include_url=False, include_input=False, include_context=False)[:10]
        ]
        raise AppError(
            "VALIDATION_ERROR", "The request is not valid", 422, {"fields": fields}
        ) from exc


def _minor(amount: Decimal, currency: str, ws: Workspace) -> int:
    try:
        return to_minor(amount, currency.upper(), ws.currency)
    except (CurrencyError, InvalidOperation) as exc:
        raise AppError("CURRENCY", str(exc) or "Invalid amount", 422) from exc


def _region(value: str | None) -> str | None:
    return value if value in REGION_INDEX else None


def browser_events(data: CollectIn, ws: Workspace, key: bytes) -> list[Incoming]:
    """The visitor's clock may be wrong by years, so only the age of an event is taken from it."""
    out = []
    for e in data.events:
        age = timedelta(milliseconds=max(0, data.sent_at - e.at))
        at = workspace_moment(ws, min(age, OLDEST_BROWSER_EVENT))
        device = hash_id(key, "device", e.device)
        ids = identifiers(key, ws.currency, email=e.email, phone=e.phone, customer=e.customer_id)
        payload: dict[str, object]
        if e.type == "visit":
            if e.session is None:
                raise AppError("VALIDATION_ERROR", "A visit needs a session", 422)
            seen = read_visit(e.url, e.referrer)
            payload = {
                "session": hash_id(key, "session", f"{e.device}/{e.session}"),
                "device": device,
                "source": seen.source,
                "medium": seen.medium,
                "campaign": seen.campaign,
                "clickId": seen.click_id,
                "referrer": seen.referrer,
                "landing": seen.landing,
                "region": _region(e.region),
                "form": e.form,
                "engaged": e.engaged,
                "ids": ids,
            }
        elif e.type == "identify":
            if not ids:
                continue
            payload = {"device": device, "ids": ids}
        else:
            if e.order is None:
                raise AppError("VALIDATION_ERROR", "An order event needs an order", 422)
            payload = {
                "orderId": e.order.id,
                "grossMinor": _minor(e.order.value, e.order.currency, ws),
                "device": device,
                "ids": ids,
                "region": _region(e.region),
            }
        out.append(Incoming(f"b:{e.id}", e.type, "browser", at, payload))
    return out


def _digest(*parts: object) -> str:
    return hashlib.sha256(json.dumps(parts, default=str).encode()).hexdigest()[:32]


def _past(at: datetime, ws: Workspace) -> datetime:
    """Times a little ahead are clock differences; far ahead they are mistakes."""
    now = workspace_now(ws)
    if at > max(now, datetime.now(UTC)) + timedelta(days=1):
        raise AppError("IN_THE_FUTURE", f"{at.isoformat()} is in the future", 422)
    return min(at, now)


def server_orders(data: OrdersIn, ws: Workspace, key: bytes) -> list[Incoming]:
    """Keys are made from the content: a repeated delivery is ignored, a corrected order is not."""
    out = []
    for o in data.orders:
        payload = {
            "orderId": o.id,
            "grossMinor": _minor(o.total, o.currency, ws),
            "device": hash_id(key, "device", o.device_id) if o.device_id and o.consent else None,
            "ids": identifiers(
                key, ws.currency, email=o.email, phone=o.phone, customer=o.customer_id
            )
            if o.consent
            else (),
            "region": _region(o.region),
            "consent": o.consent,
            "new": o.first_order,
            "changedAt": o.updated_at.isoformat() if o.updated_at else None,
        }
        at = _past(o.placed_at, ws)
        out.append(
            Incoming(f"s:{_digest('order', o.placed_at, payload)}", "order", "server", at, payload)
        )
    return out


def server_refunds(data: RefundsIn, ws: Workspace) -> list[Incoming]:
    out = []
    for r in data.refunds:
        payload = {
            "refundId": r.id,
            "orderId": r.order_id,
            "amountMinor": _minor(r.amount, r.currency, ws),
        }
        at = _past(r.refunded_at, ws)
        out.append(Incoming(f"r:{_digest(r.id)}", "refund", "server", at, payload))
    return out
