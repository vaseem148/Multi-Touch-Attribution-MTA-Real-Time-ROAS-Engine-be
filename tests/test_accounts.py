"""Accounts and workspace administration: sessions, roles, members, settings, health, errors."""

from datetime import UTC, datetime, timedelta

import httpx
from fastapi import FastAPI
from sqlalchemy import update

from app.core.config import Settings
from app.core.db import Database
from app.modules.alerts.service import DEFAULT_RULES
from app.modules.auth.models import RefreshToken
from app.modules.workspaces.models import Role

from .conftest import WEB_ORIGIN
from .factories import make_team, make_user

NEW = {
    "email": "layla@example.com",
    "password": "Passw0rd!",
    "name": "Layla Haddad",
    "workspaceName": "Layla's shop",
}


async def test_register_login_refresh_rotation_and_logout(
    db: Database, client: httpx.AsyncClient
) -> None:
    registered = await client.post("/api/auth/register", json=NEW)
    assert registered.status_code == 201, registered.text
    assert "nb_refresh" in registered.cookies and "refresh" not in registered.text.lower()
    me = await client.get(
        "/api/auth/me", headers={"Authorization": f"Bearer {registered.json()['accessToken']}"}
    )
    assert [w["role"] for w in me.json()["workspaces"]] == ["owner"]
    assert (await client.post("/api/auth/register", json=NEW)).status_code == 409

    for password, email in (
        ("wrong-password1", NEW["email"]),
        (NEW["password"], "nobody@example.com"),
    ):
        bad = await client.post("/api/auth/login", json={"email": email, "password": password})
        assert (
            bad.status_code == 401 and bad.json()["error"]["code"] == "INVALID_CREDENTIALS"
        )  # same answer for both

    old = client.cookies["nb_refresh"]
    refreshed = await client.post("/api/auth/refresh")
    assert refreshed.status_code == 200 and client.cookies["nb_refresh"] != old
    assert (await client.post("/api/auth/logout")).status_code == 200
    assert "nb_refresh" not in client.cookies
    signed_out = await client.post("/api/auth/refresh")
    assert signed_out.status_code == 204 and signed_out.content == b""
    client.cookies.set("nb_refresh", old, path="/api/auth")  # revoked by the logout
    assert (await client.post("/api/auth/refresh")).status_code == 401


async def test_a_lost_refresh_answer_keeps_the_session_and_a_stolen_token_ends_it(
    db: Database, client: httpx.AsyncClient
) -> None:
    """A page that is reloaded while it loads never stores the new cookie and sends the old one."""

    async def refresh(token: str) -> httpx.Response:
        client.cookies.clear()
        client.cookies.set("nb_refresh", token, path="/api/auth")
        return await client.post("/api/auth/refresh")

    old = (await client.post("/api/auth/register", json=NEW)).cookies["nb_refresh"]
    lost, kept = await refresh(old), await refresh(old)
    assert lost.status_code == kept.status_code == 200
    assert len({old, lost.cookies["nb_refresh"], kept.cookies["nb_refresh"]}) == 3
    newest = await refresh(kept.cookies["nb_refresh"])
    assert newest.status_code == 200

    async with db.session() as session, session.begin():
        await session.execute(
            update(RefreshToken)
            .where(RefreshToken.rotated_at.is_not(None))
            .values(rotated_at=datetime.now(UTC) - timedelta(minutes=5))
        )
    replayed = await refresh(old)
    assert replayed.status_code == 401
    assert replayed.json()["error"]["code"] == "REFRESH_REUSED"
    assert (await refresh(newest.cookies["nb_refresh"])).status_code == 401


async def test_a_new_shop_is_ready_to_collect_and_to_warn(
    db: Database, client: httpx.AsyncClient
) -> None:
    """The way a stranger starts: registration only, without demo data or a test factory."""
    session = (await client.post("/api/auth/register", json=NEW)).json()
    client.headers["Authorization"] = f"Bearer {session['accessToken']}"
    me = (await client.get("/api/auth/me")).json()
    url = f"/api/workspaces/{me['workspaces'][0]['workspaceId']}"
    rules = (await client.get(f"{url}/alert-rules")).json()
    assert [r["kind"] for r in rules] == list(DEFAULT_RULES) and all(r["enabled"] for r in rules)
    keys = (await client.get(f"{url}/keys")).json()
    assert [k["kind"] for k in keys] == ["public"] and keys[0]["publicId"]
    # Every report answers for a shop without any data.
    for page in ("overview", "performance", "live", "maturity", "models", "journeys", "orders"):
        empty = await client.get(f"{url}/{page}")
        assert empty.status_code == 200, (page, empty.text)
    for page in ("explain", "tracking/health", "alerts", "experiments", "events", "spend/imports"):
        assert (await client.get(f"{url}/{page}")).status_code == 200, page
    # Only the budget needs a history, and says so.
    budget = await client.get(f"{url}/budget/curves")
    assert budget.status_code == 409 and budget.json()["error"]["code"] == "NOT_ENOUGH_HISTORY"


async def test_members_are_managed_by_owners_and_one_owner_must_stay(
    db: Database, settings: Settings, client: httpx.AsyncClient
) -> None:
    team = await make_team(db, settings, Role.OWNER, Role.ANALYST)
    owner, analyst = team.members
    url = f"/api/workspaces/{team.id}/members"
    newcomer = await make_user(db, settings)
    payload = {"email": newcomer.email, "role": "viewer"}
    assert (await client.post(url, headers=analyst.headers, json=payload)).status_code == 403
    assert (await client.post(url, headers=owner.headers, json=payload)).status_code == 201
    assert len((await client.get(url, headers=analyst.headers)).json()) == 3
    last = await client.patch(
        f"{url}/{owner.user.id}", headers=owner.headers, json={"role": "viewer"}
    )
    assert last.status_code == 409 and last.json()["error"]["code"] == "LAST_OWNER"
    assert (
        await client.patch(
            f"{url}/{analyst.user.id}", headers=owner.headers, json={"role": "owner"}
        )
    ).status_code == 200
    assert (await client.delete(f"{url}/{owner.user.id}", headers=owner.headers)).status_code == 200


async def test_settings_are_changed_by_owners(
    db: Database, settings: Settings, client: httpx.AsyncClient
) -> None:
    team = await make_team(db, settings, Role.OWNER, Role.ANALYST)
    owner, analyst = team.members
    change = {"name": "Oud House", "defaultModel": "shapley", "targetRoas": 3.5}
    assert (await client.patch(team.url, headers=analyst.headers, json=change)).status_code == 403
    changed = await client.patch(team.url, headers=owner.headers, json=change)
    assert changed.status_code == 200, changed.text
    assert {k: changed.json()[k] for k in change} == change
    for bad in ({"defaultModel": "astrology"}, {"siteUrl": "javascript:alert(1)"}, {"name": "x"}):
        refused = await client.patch(team.url, headers=owner.headers, json=bad)
        assert refused.status_code == 422, bad


async def test_health_metrics_and_request_ids(app: FastAPI, client: httpx.AsyncClient) -> None:
    health = await client.get("/api/health", headers={"X-Request-ID": "abc-123"})
    body = health.json()
    assert health.status_code == 200 and health.headers["x-request-id"] == "abc-123"
    assert (body["database"], body["realtime"], body["migration"]) == ("ok", "listening", "0001")
    assert body["seed"]["state"] in ("idle", "done")
    assert "nisba_" in (await client.get("/metrics")).text
    spec = (await client.get("/api/openapi.json")).json()
    assert len(spec["paths"]) > 45 and (await client.get("/api/docs")).status_code == 200


async def test_errors_share_one_shape_and_cors_is_limited(client: httpx.AsyncClient) -> None:
    missing = await client.get("/api/nope")
    assert missing.status_code == 404 and set(missing.json()["error"]) == {
        "code",
        "message",
        "details",
    }
    invalid = await client.post("/api/auth/login", json={"email": "x"})
    assert invalid.status_code == 422 and invalid.json()["error"]["code"] == "VALIDATION_ERROR"
    preflight = {"Access-Control-Request-Method": "GET"}
    ours = await client.options("/api/auth/me", headers={**preflight, "Origin": WEB_ORIGIN})
    evil = await client.options(
        "/api/auth/me", headers={**preflight, "Origin": "https://evil.example"}
    )
    assert (
        ours.headers["access-control-allow-origin"] == WEB_ORIGIN
        and "access-control-allow-origin" not in evil.headers
    )
