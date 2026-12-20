"""Ad spend from CSV exports and from the Meta Marketing API (a scripted transport, no network)."""

import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy import select, text

from app.core.config import Settings
from app.core.db import Database
from app.core.jobs import JobRunner
from app.modules.spend import csvimport
from app.modules.spend.meta import HOURLY
from app.modules.spend.models import Connector
from app.tasks import register_tasks

from .factories import Team, make_team

TOKEN = "EAAGtestTOKEN1234567890abcdWXYZ"
YESTERDAY = (datetime.now(UTC) + timedelta(hours=4)).date() - timedelta(days=1)

GOOGLE = """Campaign report
"1 May 2026 - 2 May 2026"
Day,Campaign ID,Campaign,Currency code,Cost,Impr.,Clicks,Conversions,Conv. value
2026-05-01,111,Brand EN,AED,"1,234.50",10000,400,12.50,"3,100.00"
2026-05-02,111,Brand EN,AED,1000.00,9000,380,11,2900
2026-05-01,222,Shopping - Oud,AED,500,8000,90, --,0
Total: Account,,,AED,"2,734.50",27000,870,23.5,6000
"""
GERMAN = (
    "Tag;Kampagne\n"  # two titles first, like real exports
    "Day;Campaign;Cost (EUR is not used);Impressions;Clicks\n"
    "01.05.2026;Retargeting warm;1.234,50;10.000;1.200\n"
)
ARABIC = "اليوم,اسم الحملة,التكلفة,مرات الظهور,النقرات\n2026-05-01,تيك توك رمضان,750.25,1000,50\n"


async def _import(
    client: httpx.AsyncClient, team: Team, content: str, platform: str, **more: Any
) -> httpx.Response:
    body = {
        "filename": "report.csv",
        "content": content,
        "platform": platform,
        "currency": "AED",
        "dryRun": False,
        **more,
    }
    return await client.post(f"{team.url}/spend/import", headers=team.headers, json=body)


async def test_a_google_export_is_understood_and_can_be_imported_twice(
    db: Database, settings: Settings, client: httpx.AsyncClient
) -> None:
    team = await make_team(db, settings)
    preview = await _import(client, team, GOOGLE, "google", dryRun=True)
    assert preview.status_code == 200, preview.text
    assert preview.json() == {
        "dryRun": True,
        "days": 2,
        "spend": 2734.5,
        "errors": [],
        "campaigns": [
            {"name": "Brand EN", "channel": "google_brand", "spend": 2234.5},
            {"name": "Shopping - Oud", "channel": "google_generic", "spend": 500},
        ],
    }
    async with db.session() as session:
        assert await session.scalar(text("SELECT count(*) FROM ad_stats")) == 0  # only a preview
    for _ in range(2):  # the same days again replace themselves
        assert (await _import(client, team, GOOGLE, "google")).status_code == 200
    async with db.session() as session:
        totals = await session.execute(
            text(
                """SELECT c.name, c.external_id, sum(s.spend_minor), sum(s.impressions),
                          sum(s.clicks), round(CAST(sum(s.platform_orders) AS numeric), 6),
                          sum(s.platform_revenue_minor), count(*), min(s.hour)
                     FROM ad_stats s JOIN campaigns c ON c.id = s.campaign_id
                    GROUP BY 1, 2 ORDER BY 1"""
            )
        )
        brand, shopping = totals.all()
    assert tuple(brand[:8]) == ("Brand EN", "111", 223_450, 19_000, 780, 23.5, 600_000, 48)
    assert brand[8] == datetime(2026, 4, 30, 20, tzinfo=UTC)  # midnight in the Gulf
    assert tuple(shopping[:8]) == ("Shopping - Oud", "222", 50_000, 8_000, 90, 0, 0, 24)
    report = await client.get(
        f"{team.url}/performance?from=2026-05-01&to=2026-05-02", headers=team.headers
    )
    rows = {r["channel"]: r["spend"] for r in report.json()["rows"]}
    assert rows == {"google_brand": 2234.5, "google_generic": 500}


@pytest.mark.parametrize(
    ("content", "platform", "channel", "spend"),
    [
        (GERMAN, "meta", "meta_retargeting", 1234.5),
        (ARABIC, "tiktok", "tiktok", 750.25),
        ("date\tcampaign\tspend\n05/01/2026\tNoura\tAED 99\n", "influencers", "influencers", 99),
    ],
)
async def test_exports_differ_in_language_and_numbers(
    db: Database,
    settings: Settings,
    client: httpx.AsyncClient,
    content: str,
    platform: str,
    channel: str,
    spend: float,
) -> None:
    team = await make_team(db, settings)
    month_first = "05/01" in content
    found = await _import(client, team, content, platform, dryRun=True, monthFirst=month_first)
    assert found.status_code == 200, found.text
    body = found.json()
    assert (body["errors"], body["spend"]) == ([], spend)
    assert body["campaigns"][0]["channel"] == channel


@pytest.mark.parametrize(
    ("cell", "value"),
    [
        ("1234.5", "1234.5"),
        ("AED 1,234.50", "1234.50"),
        ("1,234.50 USD", "1234.50"),
        ("US$12", "12"),
        ("$ .5", "0.5"),
        ("د.إ 90", "90"),
        ("٩٠ د.إ", "90"),
        ("1 234", "1234"),
        (" -- ", "0"),
    ],
)
def test_amounts_are_read_with_their_currency(cell: str, value: str) -> None:
    assert csvimport._number(cell) == Decimal(value)


@pytest.mark.parametrize("cell", ["12x", "x12", "1.5K", "1.2.3", "-5", "(5)", "12 %", "5-6", "n/a"])
def test_an_amount_is_never_guessed(cell: str) -> None:
    with pytest.raises(ValueError, match=r"not a number|out of range"):
        csvimport._number(cell)


async def test_bad_lines_are_listed_and_bad_files_refused(
    db: Database, settings: Settings, client: httpx.AsyncClient
) -> None:
    team = await make_team(db, settings)
    mixed = "Day,Campaign,Cost\n2026-05-01,A,10\nsoon,A,10\n2026-05-01,,10\n2026-05-02,A,-5\n2199-01-01,A,1\n"
    found = (await _import(client, team, mixed, "tiktok", dryRun=True)).json()
    assert found["spend"] == 10 and [e["line"] for e in found["errors"]] == [3, 4, 5, 6]
    for content, code in (
        ("a,b,c\n1,2,3\n", "NO_HEADER"),
        ("\x00\x01\x02", "NO_HEADER"),
        ("Day,Campaign,Cost\nnever,A,1\n", "NOTHING_TO_IMPORT"),
        ("Day,Campaign,Cost\n" + "2026-05-01,A,1\n" * 20_100, "TOO_MANY_ROWS"),
    ):
        refused = await _import(client, team, content, "tiktok")
        assert refused.status_code in (413, 422), refused.text
        assert refused.json()["error"]["code"] == code
    kuwait = await _import(client, team, GOOGLE, "google", currency="KWD")
    assert kuwait.status_code == 422 and kuwait.json()["error"]["code"] == "CURRENCY"


# -- Meta --------------------------------------------------------------------------------------


class Graph:
    """Plays Meta: answers from a list, or with a function of the request."""

    def __init__(self, answers: list[httpx.Response]) -> None:
        self.answers, self.requests = answers, list[httpx.Request]()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.answers.pop(0)


@contextmanager
def meta(app: FastAPI, answers: list[httpx.Response]) -> Iterator[Graph]:
    graph = Graph(answers)
    app.state.services.meta_transport = httpx.MockTransport(graph)
    try:
        yield graph
    finally:
        app.state.services.meta_transport = None


def page(rows: list[dict[str, Any]], after: str | None = None) -> httpx.Response:
    body: dict[str, Any] = {"data": rows}
    if after:
        body["paging"] = {
            "cursors": {"after": after},
            # A hostile or broken reply could name another host. The address is never followed.
            "next": "https://evil.example/steal",
        }
    return httpx.Response(200, json=body)


def failure(code: int, message: str = "Something") -> httpx.Response:
    return httpx.Response(400, json={"error": {"code": code, "message": message}})


def row(campaign: str, spend: str, **more: Any) -> dict[str, Any]:
    return {
        "campaign_id": campaign,
        "campaign_name": {"901": "Broad | prospecting", "902": "DPA remarketing"}[campaign],
        "date_start": YESTERDAY.isoformat(),
        "spend": spend,
        "impressions": "1000",
        "clicks": "40",
        **more,
    }


async def _connect(client: httpx.AsyncClient, team: Team) -> httpx.Response:
    body = {"accountId": "act_1234567890", "token": TOKEN}
    return await client.post(f"{team.url}/connectors", headers=team.headers, json=body)


async def _sync(app: FastAPI, db: Database) -> Connector:
    runner = JobRunner(db)
    register_tasks(runner, app.state.services)
    assert await runner.drain() == 1
    async with db.session() as session:
        return (await session.scalars(select(Connector))).one()


async def test_meta_spend_is_read_page_by_page(
    app: FastAPI, db: Database, settings: Settings, client: httpx.AsyncClient
) -> None:
    team = await make_team(db, settings)
    purchases = [
        {"action_type": "omni_purchase", "value": "4"},
        {"action_type": "offsite_conversion.fb_pixel_purchase", "value": "4"},  # the same orders
        {"action_type": "link_click", "value": "40"},
    ]
    worth = [{"action_type": "omni_purchase", "value": "800.00"}]
    hour = {HOURLY: "21:00:00 - 21:59:59"}
    with meta(
        app,
        [
            page([]),  # the token is tried
            page([row("901", "30.00", **{HOURLY: "09:00:00 - 09:59:59"})], after="two"),
            page([row("901", "90.00", **hour)]),
            page([row("901", "120.00", actions=purchases, action_values=worth)], after="two"),
            page([row("902", "24.00")]),
        ],
    ) as graph:
        connected = await _connect(client, team)
        assert connected.status_code == 201 and connected.json()["tokenLast4"] == "WXYZ"
        assert TOKEN not in connected.text
        stored = await _sync(app, db)
    assert (stored.status, stored.last_error) == ("ok", None)
    assert TOKEN not in stored.token_encrypted
    for request in graph.requests:
        assert request.url.host == "graph.facebook.com" and TOKEN not in str(request.url)
        assert request.url.path == f"/{settings.meta_graph_version}/act_1234567890/insights"
        assert request.headers["authorization"] == f"Bearer {TOKEN}"
    window = json.loads(graph.requests[1].url.params["time_range"])
    assert window["since"] == (YESTERDAY - timedelta(days=27)).isoformat()
    async with db.session() as session:
        rows = await session.execute(
            text(
                """SELECT c.channel, sum(s.spend_minor), sum(s.platform_orders),
                          sum(s.platform_revenue_minor), count(*) FILTER (WHERE s.spend_minor > 0)
                     FROM ad_stats s JOIN campaigns c ON c.id = s.campaign_id GROUP BY 1 ORDER BY 1"""
            )
        )
        found = [(r[0], r[1], round(r[2], 6), r[3], r[4]) for r in rows]
    assert found[0] == ("meta_prospecting", 12_000, 4, 80_000, 2)  # only the hours it really ran
    assert found[1][:2] == ("meta_retargeting", 2_400) and found[1][4] > 12


async def test_a_wrong_token_is_refused_before_it_is_stored(
    app: FastAPI, db: Database, settings: Settings, client: httpx.AsyncClient
) -> None:
    team = await make_team(db, settings)
    with meta(app, [failure(190), failure(200)]):
        for code in ("META_TOKEN", "META_PERMISSION"):
            refused = await _connect(client, team)
            assert refused.status_code == 502 and refused.json()["error"]["code"] == code
    async with db.session() as session:
        assert (await session.scalars(select(Connector))).all() == []


@pytest.mark.parametrize(
    ("answers", "message"),
    [
        ([page([row("901", "1")], after="two"), failure(190)], "token"),
        ([page([]), page([{"campaign_id": "901"}])], "could not be read"),
        ([page([])] + [httpx.Response(200, text="<html>down</html>")] * 9, "unreachable"),
        ([failure(4, "Too many calls")] * 9, "Too many calls"),
    ],
)
async def test_a_sync_that_stops_half_way_writes_nothing(
    app: FastAPI,
    db: Database,
    settings: Settings,
    client: httpx.AsyncClient,
    caplog: pytest.LogCaptureFixture,
    answers: list[httpx.Response],
    message: str,
) -> None:
    team = await make_team(db, settings)
    with meta(app, [page([])]):
        assert (await _connect(client, team)).status_code == 201
    with caplog.at_level(logging.DEBUG), meta(app, list(answers)):
        stored = await _sync(app, db)
    assert stored.status == "error" and message in (stored.last_error or "")
    assert TOKEN not in caplog.text and TOKEN not in (stored.last_error or "")
    async with db.session() as session:
        assert await session.scalar(text("SELECT count(*) FROM ad_stats")) == 0
        assert await session.scalar(text("SELECT count(*) FROM campaigns")) == 0


async def test_meta_is_asked_again_when_it_is_busy(
    app: FastAPI, db: Database, settings: Settings, client: httpx.AsyncClient
) -> None:
    team = await make_team(db, settings)
    with meta(app, [page([])]):
        await _connect(client, team)
    with meta(app, [failure(613), failure(2), page([]), page([row("901", "5")])]) as graph:
        stored = await _sync(app, db)
    assert stored.status == "ok" and len(graph.requests) == 4
    assert stored.last_result is not None and stored.last_result["campaigns"] == 1
