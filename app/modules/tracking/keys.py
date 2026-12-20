"""Keys: a public one for the shop's web page, secret ones for its server."""

import hashlib
import hmac
import secrets
import time
import uuid

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.core.crypto import decrypt_secret, encrypt_secret
from app.core.errors import AppError, Unauthorized
from app.modules.tracking.models import ApiKey


def create_public_key(session: AsyncSession, workspace_id: uuid.UUID, *, name: str) -> ApiKey:
    key = ApiKey(
        workspace_id=workspace_id,
        kind="public",
        name=name,
        public_id=f"nb_pub_{secrets.token_urlsafe(18)}",
    )
    session.add(key)
    return key


async def shop_key(session: AsyncSession, workspace_id: uuid.UUID) -> ApiKey | None:
    """The oldest public key: the pages of the demo shop use it."""
    key: ApiKey | None = await session.scalar(
        select(ApiKey)
        .where(
            ApiKey.workspace_id == workspace_id,
            ApiKey.kind == "public",
            ApiKey.revoked_at.is_(None),
        )
        .order_by(ApiKey.created_at)
        .limit(1)
    )
    return key


def create_secret_key(
    session: AsyncSession, settings: Settings, workspace_id: uuid.UUID, *, name: str
) -> tuple[ApiKey, str]:
    """The secret is returned once and stored encrypted: checking a signature needs its value."""
    secret = f"nb_sec_{secrets.token_urlsafe(32)}"
    key = ApiKey(
        workspace_id=workspace_id,
        kind="secret",
        name=name,
        public_id=f"nb_key_{secrets.token_urlsafe(12)}",
        secret_encrypted=encrypt_secret(secret, settings.secrets_key),
        last4=secret[-4:],
    )
    session.add(key)
    return key, secret


async def find_key(session: AsyncSession, public_id: str, kind: str) -> ApiKey:
    key: ApiKey | None = await session.scalar(
        select(ApiKey).where(
            ApiKey.public_id == public_id, ApiKey.kind == kind, ApiKey.revoked_at.is_(None)
        )
    )
    if key is None:
        raise Unauthorized("Unknown or revoked key", code="KEY_INVALID")
    return key


def sign(secret: str, timestamp: str, body: bytes) -> str:
    return hmac.new(secret.encode(), timestamp.encode() + b"." + body, hashlib.sha256).hexdigest()


def check_signature(
    key: ApiKey, settings: Settings, timestamp: str, signature: str, body: bytes
) -> None:
    """HMAC-SHA256 over "timestamp.body". The timestamp stops a recorded request from being
    replayed later, and the comparison takes the same time whatever the first wrong digit is."""
    try:
        age = abs(time.time() - int(timestamp))
    except ValueError as exc:
        raise Unauthorized("X-Nisba-Timestamp must be unix seconds", code="BAD_TIMESTAMP") from exc
    if age > settings.s2s_max_skew_seconds:
        raise Unauthorized("The request is too old; check the server's clock", code="STALE_REQUEST")
    if key.secret_encrypted is None:
        raise AppError("KEY_INVALID", "This key cannot sign", 401)
    expected = sign(decrypt_secret(key.secret_encrypted, settings.secrets_key), timestamp, body)
    if not hmac.compare_digest(expected.encode(), signature.removeprefix("sha256=").encode()):
        raise Unauthorized("The signature does not match the body", code="BAD_SIGNATURE")
