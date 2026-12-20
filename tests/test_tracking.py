"""From a browser or a server to a credited order: keys, signatures, hostile input, rules, privacy."""

import json
import time
import uuid
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from hypothesis import HealthCheck, given
from hypothesis import settings as hypothesis_settings
from hypothesis import strategies as st
from sqlalchemy import text

from app.core.config import Settings
from app.core.db import Database
from app.modules.tracking.collect import CollectIn, browser_events
from app.modules.workspaces import access
from app.modules.workspaces.models import Workspace
from app.pipeline.classify import classify, read_visit
from app.pipeline.ids import normalize_email, normalize_phone
from app.pipeline.inbox import drain

from .factories import Team, make_server, make_team

SHOP = "https://shop.example"


async def _public_key(client: httpx.AsyncClient, team: Team) -> str:
    keys = (await client.get(f"{team.url}/keys", headers=team.headers)).json()
    return str(next(k["publicId"] for k in keys if k["kind"] == "public"))


def _event(kind: str, device: str, *, minutes_ago: float = 0, **more: Any) -> dict[str, Any]:
    at = int((time.time() - minutes_ago * 60) * 1000)
    return {"id": uuid.uuid4().hex, "type": kind, "at": at, "device": device, **more}


async def _collect(
    client: httpx.AsyncClient, key: str, *events: dict[str, Any], **headers: str
) -> httpx.Response:
    body = {"key": key, "sentAt": int(time.time() * 1000), "events": list(events)}
    return await client.post(
        "/api/collect", content=json.dumps(body), headers={"Content-Type": "text/plain", **headers}
    )


def _order(number: str, total: Any = "250.00", **more: Any) -> dict[str, Any]:
    placed = datetime.now(UTC).isoformat()
    return {"id": number, "placedAt": placed, "total": total, "currency": "AED", **more}


async def test_from_an_ad_on_the_phone_to_an_order_on_the_laptop(
    db: Database, settings: Settings, client: httpx.AsyncClient
) -> None:
    team = await make_team(db, settings)
    key, server = await _public_key(client, team), await make_server(db, settings, client, team)
    phone, laptop = uuid.uuid4().hex, uuid.uuid4().hex
    ad = _event(
        "visit",
        phone,
        session="session-1",
        minutes_ago=90,
        url=f"{SHOP}/?utm_source=tiktok&utm_medium=paid_social&utm_campaign=ramadan_gifts",
        region="dubai",
    )
    sent = [
        ad,
        _event("identify", phone, minutes_ago=85, email="Layla@Example.com "),
        _event("visit", laptop, session="session-2", minutes_ago=5, url=f"{SHOP}/gifts"),
    ]
    first = await _collect(client, key, *sent)
    assert first.status_code == 202 and first.json() == {"received": 3, "stored": 3}
    assert first.headers["access-control-allow-origin"] == "*"
    assert (await _collect(client, key, ad)).json()["stored"] == 0  # the browser tried again

    order = _order("A-1", email="layla@example.com", phone="050 123 4567", deviceId=laptop)
    assert (await server.send("orders", {"orders": [order]})).json()["stored"] == 1
    assert (await server.send("orders", {"orders": [order]})).json()["stored"] == 0
    refund = {
        "id": "R-1",
        "orderId": "A-1",
        "amount": 50,
        "currency": "AED",
        "refundedAt": datetime.now(UTC).isoformat(),
    }
    assert (await server.send("refunds", {"refunds": [refund]})).status_code == 202
    assert await drain(db) == 5

    listed = (await client.get(f"{team.url}/orders", headers=team.headers)).json()
    found = listed["items"][0]
    detail = (await client.get(f"{team.url}/orders/{found['id']}", headers=team.headers)).json()
    assert (detail["gross"], detail["revenue"], detail["devices"]) == (250, 200, 2)
    touches = detail["touches"]
    assert [t["channel"] for t in touches] == ["tiktok", "direct"]
    assert touches[0]["campaign"] == "ramadan_gifts"
    credit = {m: [t["credit"][m] for t in touches] for m in ("last_touch", "last_non_direct")}
    assert credit == {"last_touch": [0, 200], "last_non_direct": [200, 0]}

    # Nobody can read an email, a phone number or a cookie from the event list.
    events = await client.get(f"{team.url}/events", headers=team.headers)
    assert len(events.json()) == 5
    for secret in ("layla", "0501234567", "501234567", phone, laptop, "session-1"):
        assert secret not in events.text.lower()

    erased = await client.post(
        f"{team.url}/privacy/erase", headers=team.headers, json={"phone": "+971 50 123 4567"}
    )
    assert erased.status_code == 200 and erased.json()["orders"] == 1
    again = await client.post(
        f"{team.url}/privacy/erase", headers=team.headers, json={"email": "layla@example.com"}
    )
    assert again.json()["found"] is False


async def test_only_the_shops_server_can_send_orders(
    db: Database, settings: Settings, client: httpx.AsyncClient
) -> None:
    team = await make_team(db, settings)
    server = await make_server(db, settings, client, team)
    body = {"orders": [_order("B-1")]}
    now = time.time()
    for refused in (
        await server.send("orders", body, secret="nsk_wrong"),
        await server.send("orders", body, at=now - 3600),  # recorded and replayed an hour later
        await server.send("orders", body, at=now + 3600),
    ):
        assert refused.status_code == 401, refused.text
    unsigned = await client.post("/api/s2s/orders", json=body)
    assert unsigned.status_code == 422
    server.key_id = await _public_key(client, team)  # the key from the page is not enough
    assert (await server.send("orders", body)).status_code == 401
    async with db.session() as session:
        assert await session.scalar(text("SELECT count(*) FROM events")) == 0


async def test_orders_in_other_currencies_use_the_official_rate(
    db: Database, settings: Settings, client: httpx.AsyncClient
) -> None:
    team = await make_team(db, settings)
    server = await make_server(db, settings, client, team)
    orders = [
        _order("usd", "100.00", currency="USD"),
        _order("sar", "100.00", currency="SAR"),
        _order("omr", "10.000", currency="OMR"),
    ]
    assert (await server.send("orders", {"orders": orders})).status_code == 202
    floating = await server.send("orders", {"orders": [_order("kwd", "1", currency="KWD")]})
    assert floating.status_code == 422 and floating.json()["error"]["code"] == "CURRENCY"
    await drain(db)
    async with db.session() as session:
        rows = await session.execute(text("SELECT external_id, gross_minor FROM orders"))
        found = {row[0]: row[1] for row in rows}
    assert found == {"usd": 36_725, "sar": 9_793, "omr": 9_551}


async def test_a_corrected_order_counts_and_a_refused_consent_is_kept(
    db: Database, settings: Settings, client: httpx.AsyncClient
) -> None:
    team = await make_team(db, settings)
    server = await make_server(db, settings, client, team)
    order = _order("C-1", "100.00", email="sami@example.com")
    later = (datetime.now(UTC) + timedelta(minutes=1)).isoformat()
    await server.send("orders", {"orders": [{**order, "total": "140.00", "updatedAt": later}]})
    await server.send("orders", {"orders": [order]})  # the first version arrives last
    private = _order("C-2", "60.00", email="sami@example.com", deviceId="d" * 20, consent=False)
    await server.send("orders", {"orders": [private]})
    await drain(db)
    async with db.session() as session:
        rows = await session.execute(
            text("SELECT external_id, gross_minor, identity_id, device_id FROM orders ORDER BY 1")
        )
        first, second = rows.all()
    assert (first.external_id, first.gross_minor) == ("C-1", 14_000)
    assert first.identity_id is not None
    assert tuple(second) == ("C-2", 6_000, None, None)


async def test_one_broken_event_does_not_stop_the_others(
    db: Database, settings: Settings, client: httpx.AsyncClient
) -> None:
    team = await make_team(db, settings)
    server = await make_server(db, settings, client, team)
    await server.send("orders", {"orders": [_order(f"D-{n}") for n in range(3)]})
    async with db.session() as session, session.begin():
        await session.execute(
            text(
                "UPDATE events SET payload = payload - 'grossMinor' "
                "WHERE payload ->> 'orderId' = 'D-1'"
            )
        )
    await drain(db)
    health = (await client.get(f"{team.url}/tracking/health", headers=team.headers)).json()
    assert (health["orders"], health["rejected"], health["waiting"]) == (2, 1, 0)
    rejected = await client.get(f"{team.url}/events?status=rejected", headers=team.headers)
    assert "grossMinor" in rejected.json()[0]["note"]


async def test_bots_oversized_and_unknown_senders_store_nothing(
    db: Database, settings: Settings, client: httpx.AsyncClient
) -> None:
    team = await make_team(db, settings)
    key = await _public_key(client, team)
    visit = _event("visit", "d" * 20, session="s" * 10, url=SHOP)
    bot = await _collect(client, key, visit, **{"User-Agent": "Mozilla/5.0 Googlebot/2.1"})
    assert bot.json() == {"received": 1, "stored": 0}
    assert (await _collect(client, "npk_unknown", visit)).status_code in (401, 404)
    huge = await _collect(client, key, *[{**visit, "url": "x" * 4000} for _ in range(20)])
    assert huge.status_code == 413
    revoked = (await client.get(f"{team.url}/keys", headers=team.headers)).json()[0]["id"]
    await client.delete(f"{team.url}/keys/{revoked}", headers=team.headers)
    assert (await _collect(client, key, visit)).status_code in (401, 404)
    script = await client.get("/api/t.js")
    assert script.status_code == 200 and "javascript" in script.headers["content-type"]
    cached = await client.get("/api/t.js", headers={"If-None-Match": script.headers["etag"]})
    assert cached.status_code == 304


odd_text = st.text(
    alphabet=st.characters(codec=None, categories=None), max_size=60
)  # also control characters and halves of emoji
odd = st.one_of(st.none(), st.booleans(), st.integers(), st.floats(), odd_text)


@given(
    fields=st.dictionaries(
        st.sampled_from(("url", "referrer", "region", "email", "phone", "customerId", "form")),
        odd,
        max_size=5,
    ),
    amount=odd,
    number=odd_text,
)
@hypothesis_settings(
    max_examples=80, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
async def test_strange_input_is_stored_or_refused_but_never_breaks(
    db: Database,
    settings: Settings,
    client: httpx.AsyncClient,
    fields: dict[str, Any],
    amount: Any,
    number: str,
) -> None:
    team = await make_team(db, settings)
    key = await _public_key(client, team)
    visit = _event("visit", "d" * 20, session="s" * 10) | fields
    order = _event("order", "d" * 20) | fields
    order["order"] = {"id": number, "value": amount, "currency": "AED"}
    for event in (visit, order):
        answer = await _collect(client, key, event)
        assert answer.status_code in (202, 422), answer.text
    await drain(db)
    async with db.session() as session:
        broken = await session.scalar(
            text("SELECT note FROM events WHERE workspace_id = :w AND status <> 'done' LIMIT 1"),
            {"w": team.id},
        )
    assert broken is None  # what was accepted can also be processed


# -- which channel was it ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("query", "referrer", "channel", "why"),
    [
        (
            "utm_source=facebook&utm_medium=paid_social&utm_campaign=broad",
            "",
            "meta_prospecting",
            "utm",
        ),
        ("utm_source=ig&utm_medium=cpc&utm_campaign=Retargeting 7d", "", "meta_retargeting", "utm"),
        ("utm_source=google&utm_medium=cpc&utm_campaign=brand_en", "", "google_brand", "utm"),
        ("utm_source=google&utm_medium=cpc&utm_campaign=non-brand", "", "google_generic", "utm"),
        ("utm_source=google&utm_campaign=brand&gclid=x", "", "google_brand", "utm"),
        ("gclid=x&utm_campaign=gb_brand", "", "google_brand", "click_id"),
        ("gad_campaignid=1234&gbraid=x", "", "google_generic", "click_id"),
        ("ttclid=x", "", "tiktok", "click_id"),
        ("ScCid=x", "", "snapchat", "click_id"),
        ("fbclid=x", "https://l.facebook.com/", "organic_social", "click_id"),  # not proof of an ad
        ("utm_source=klaviyo&utm_medium=email", "", "email", "utm"),
        ("utm_source=noura&utm_medium=influencer", "", "influencers", "utm"),
        ("utm_source=newsletter-partner&utm_medium=banner", "", "referral", "utm"),
        ("", "https://www.google.ae/", "organic_search", "referrer"),
        ("", "https://chatgpt.com/", "ai_assistants", "referrer"),
        ("utm_source=chatgpt.com", "", "ai_assistants", "utm"),
        ("", "https://t.co/abc", "organic_social", "referrer"),
        ("", "https://blog.example/", "referral", "referrer"),
        ("", "https://pay.shop.example/", "direct", "nothing"),  # came back from the payment page
        ("", "", "direct", "nothing"),
    ],
)
def test_channels(query: str, referrer: str, channel: str, why: str) -> None:
    found = classify(read_visit(f"{SHOP}/oud?{query}", referrer))
    assert (found.channel, found.why) == (channel, why)


def test_the_shops_own_rules_come_first() -> None:
    rule = SimpleNamespace(field="utm_campaign", op="starts", value="NOURA", channel="influencers")
    seen = read_visit(f"{SHOP}/?utm_source=ig&utm_medium=social&utm_campaign=noura_may")
    assert classify(seen).channel == "organic_social"
    assert classify(seen, [rule]) == classify(seen, [rule, rule])
    assert (classify(seen, [rule]).channel, classify(seen, [rule]).why) == ("influencers", "rule")


async def test_rules_are_checked_and_decide_about_new_visits(
    db: Database, settings: Settings, client: httpx.AsyncClient
) -> None:
    team = await make_team(db, settings)
    url = f"{team.url}/channel-rules"
    rule = {"field": "landing", "op": "starts", "value": "/win-back", "channel": "email"}
    for bad in ({**rule, "channel": "billboards"}, {**rule, "op": "regex"}, {**rule, "value": " "}):
        assert (
            await client.put(url, headers=team.headers, json={"rules": [bad]})
        ).status_code == 422
    assert (await client.put(url, headers=team.headers, json={"rules": [rule]})).status_code == 200
    page = {"url": f"{SHOP}/win-back?utm_source=google&utm_medium=cpc"}
    tried = await client.post(f"{url}/test", headers=team.headers, json=page)
    assert (tried.json()["channel"], tried.json()["why"]) == ("email", "rule")
    without = await client.post(f"{url}/test", headers=team.headers, json={**page, "rules": []})
    assert without.json()["channel"] == "google_generic"


def test_visits_keep_their_order_while_the_market_clock_stands(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The browser collects events for a moment: a later visit may have waited for longer."""
    clock = datetime(2026, 8, 3, 12, tzinfo=UTC)
    demo = Workspace(currency="AED", is_simulated=True, clock_at=clock)
    real = datetime(2026, 12, 20, 9, 30, tzinfo=UTC)

    def at(clicked: float, sent: float, shop: Workspace = demo) -> datetime:
        monkeypatch.setattr(access, "utcnow", lambda: real + timedelta(seconds=sent))
        seen = _event("visit", "d" * 32, session="s" * 32, url=SHOP)
        seen["at"], sent_at = int(clicked * 1000) + 10**12, int(sent * 1000) + 10**12
        data = CollectIn.model_validate({"key": "k", "sentAt": sent_at, "events": [seen]})
        return browser_events(data, shop, b"key")[0].at

    visits = [at(0, 0), at(0.4, 2), at(2.5, 2.6), at(9, 10)]
    monkeypatch.setattr(access, "utcnow", lambda: real + timedelta(seconds=11))
    order = access.workspace_moment(demo)
    assert visits == sorted(set(visits)) and visits[-1] < order < at(12, 12) < clock
    assert at(-600, 13) == clock - timedelta(seconds=613) < clock - timedelta(minutes=1) < visits[0]
    assert at(9, 10, Workspace(currency="AED", is_simulated=False)) == real + timedelta(seconds=9)


def test_the_same_person_writes_a_phone_number_in_many_ways() -> None:
    same = ("050 123 4567", "+971501234567", "00971-50-1234567", "501234567", "٠٥٠١٢٣٤٥٦٧")
    assert {normalize_phone(p) for p in same} == {"971501234567"}
    assert normalize_phone("0512345678", "SAR") == "966512345678"
    assert normalize_phone("12") is None and normalize_phone("call me") is None
    assert normalize_email("  Layla@Example.COM ") == "layla@example.com"
    assert normalize_email("layla at example") is None
