"""Who may see what, secrets at rest, and cells that a spreadsheet would run."""

import re
import uuid
from typing import Any

import httpx
import pytest
from cryptography.fernet import Fernet
from fastapi import FastAPI

from app.core.config import Settings
from app.core.crypto import decrypt_secret, encrypt_secret
from app.core.csvsafe import safe_cell, to_csv
from app.core.db import Database
from app.core.errors import AppError
from app.modules.workspaces.models import Role

from .factories import make_team

BODIES: dict[str, Any] = {
    "/ask": {"question": "How did we do last week?"},
    "/budget/apply": {"spend": {"tiktok": 1000}},
    "/budget/optimize": {"total": 1000},
    "/budget/simulate": {"spend": {"tiktok": 1000}},
    "/channel-rules": {"rules": []},
    "/channel-rules/test": {"url": "https://shop.example/"},
    "/connectors": {"accountId": "123", "token": "x" * 40},
    "/demo/advance": {"days": 1},
    "/demo/running": {"running": True},
    "/experiments": {
        "name": "Test",
        "channel": "tiktok",
        "regions": ["dubai", "sharjah"],
    },
    "/experiments/plan": {"channel": "tiktok"},
    "/keys": {"kind": "public", "name": "site"},
    "/members": {"email": "someone@example.com", "role": "viewer"},
    "/models/train": {},
    "/privacy/erase": {"email": "someone@example.com"},
    "/spend/import": {"filename": "a.csv", "content": "x", "platform": "google", "currency": "AED"},
    "/alerts/read": {},
}


def _endpoints(app: FastAPI) -> list[tuple[str, str]]:
    return [
        (method.upper(), path)
        for path, operations in app.openapi()["paths"].items()
        for method in operations
        if "{" in path and not path.startswith("/api/shop/")
    ]


async def test_nothing_of_a_shop_is_open_to_strangers(
    app: FastAPI, db: Database, settings: Settings, client: httpx.AsyncClient
) -> None:
    """Every endpoint that names something: 401 without a session, 404 with somebody else's."""
    mine, other = await make_team(db, settings), await make_team(db, settings)
    checked = 0
    for method, path in _endpoints(app):
        url = path.replace("{workspace_id}", str(mine.id)).replace("{channel}", "tiktok")
        url = url.replace("{kind}", "roas_drop").replace("{user_id}", str(mine.members[0].user.id))
        url = re.sub(r"\{\w+\}", str(uuid.uuid4()), url.replace("{order_id}", "1"))
        ending = path.split("{workspace_id}")[-1]
        body = None if method in ("GET", "DELETE") else BODIES.get(ending, {"role": "viewer"})
        anonymous = await client.request(method, url, json=body)
        assert anonymous.status_code == 401, (method, path, anonymous.text)
        stranger = await client.request(method, url, json=body, headers=other.headers)
        assert stranger.status_code in (404, 422), (method, path, stranger.text)
        if method == "GET":
            assert stranger.status_code == 404
        checked += 1
    assert checked > 40


async def test_viewers_read_and_do_not_change(
    db: Database, settings: Settings, client: httpx.AsyncClient
) -> None:
    team = await make_team(db, settings, Role.VIEWER, Role.ANALYST)
    viewer, analyst = team.members
    for ending in ("/channel-rules", "/keys", "/members", "/privacy/erase", "/connectors"):
        method = "PUT" if ending == "/channel-rules" else "POST"
        for member in (viewer, analyst):  # only owners touch these
            refused = await client.request(
                method, team.url + ending, json=BODIES[ending], headers=member.headers
            )
            assert refused.status_code == 403, (ending, refused.text)
            assert refused.json()["error"]["code"] == "FORBIDDEN"
    for ending in ("/models/train", "/spend/import", "/experiments", "/budget/apply"):
        refused = await client.post(team.url + ending, json=BODIES[ending], headers=viewer.headers)
        assert refused.status_code == 403, (ending, refused.text)


def test_tokens_are_encrypted_at_rest() -> None:
    key = Fernet.generate_key().decode()
    token = "EAAB-secret-token-1234567890-ABCD"
    encrypted = encrypt_secret(token, key)
    assert token not in encrypted and decrypt_secret(encrypted, key) == token
    with pytest.raises(AppError):
        decrypt_secret(encrypted, Fernet.generate_key().decode())


@pytest.mark.parametrize("missing", ["jwt_secret", "secrets_key"])
def test_production_refuses_the_development_keys(missing: str) -> None:
    good: dict[str, Any] = {
        "env": "production",
        "database_url": "postgresql://user@db.example/nisba",
        "jwt_secret": "a-long-random-production-secret-0123456789",
        "secrets_key": Fernet.generate_key().decode(),
        "cookie_secure": True,
        "web_origin": "https://nisba.example",
    }
    assert Settings(**good).env == "production"
    del good[missing]
    with pytest.raises(ValueError, match=missing.upper()):
        Settings(**good)


@pytest.mark.parametrize(
    "value", ['=HYPERLINK("http://x")', "+1+1", "-2+3", "@SUM(A1)", "\t=1", "\r=1", "  =cmd"]
)
def test_csv_cells_that_start_a_formula_are_neutralised(value: str) -> None:
    assert safe_cell(value).startswith("'")


def test_csv_keeps_normal_values_and_quotes_properly() -> None:
    assert safe_cell("Spring sale, 20% off") == "Spring sale, 20% off"
    assert safe_cell(42) == "42"
    text = to_csv(["a", "b"], [["=1+1", "x,y"]])
    assert text.splitlines()[1] == '\'=1+1,"x,y"'
