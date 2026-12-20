"""Database engine, session factory and the declarative base."""

from collections.abc import AsyncIterator
from dataclasses import dataclass
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from fastapi import Request
from sqlalchemy import MetaData
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase

from app.core.config import Settings

NAMING_CONVENTION = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING_CONVENTION)


@dataclass(frozen=True)
class DatabaseUrls:
    """The same database addressed by SQLAlchemy (asyncpg dialect) and by raw asyncpg."""

    sqlalchemy: str
    asyncpg: str


def normalize_database_url(url: str) -> DatabaseUrls:
    """Accept postgres://, postgresql:// or postgresql+asyncpg:// URLs (Neon, Render, CI).

    asyncpg understands `sslmode` in a DSN but SQLAlchemy forwards query params as connect()
    keyword arguments, where the name is `ssl`. `channel_binding` (added by Neon) is not supported
    by asyncpg and is dropped.
    """
    parts = urlsplit(url)
    query = [(k, v) for k, v in parse_qsl(parts.query) if k != "channel_binding"]
    raw = urlunsplit(("postgresql", parts.netloc, parts.path, urlencode(query), parts.fragment))
    sa_query = [("ssl", v) if k == "sslmode" else (k, v) for k, v in query]
    sa_url = urlunsplit(
        ("postgresql+asyncpg", parts.netloc, parts.path, urlencode(sa_query), parts.fragment)
    )
    return DatabaseUrls(sqlalchemy=sa_url, asyncpg=raw)


def resolve_database_url(settings: Settings) -> DatabaseUrls:
    if settings.database_url:
        return normalize_database_url(settings.database_url)
    from app.core.embedded_pg import embedded_database_url

    return normalize_database_url(embedded_database_url(settings.embedded_pg_dir))


class Database:
    """Owns the connection pool. One instance per app (tests create several apps side by side)."""

    def __init__(self, urls: DatabaseUrls, *, pool_size: int = 10, max_overflow: int = 10) -> None:
        self.urls = urls
        self.engine: AsyncEngine = create_async_engine(
            urls.sqlalchemy,
            pool_size=pool_size,
            max_overflow=max_overflow,
            pool_pre_ping=True,
            pool_recycle=1800,
        )
        self.sessionmaker = async_sessionmaker(self.engine, expire_on_commit=False)

    def session(self) -> AsyncSession:
        return self.sessionmaker()

    async def dispose(self) -> None:
        await self.engine.dispose()


def get_db(request: Request) -> Database:
    db: Database = request.app.state.db
    return db


async def get_session(request: Request) -> AsyncIterator[AsyncSession]:
    """Request-scoped session. Write endpoints open their own transaction with `session.begin()`."""
    async with get_db(request).session() as session:
        yield session
