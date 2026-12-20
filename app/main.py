"""FastAPI application factory and lifespan.

Startup: resolve the database (embedded Postgres in dev when DATABASE_URL is unset) -> run
migrations (advisory-locked) -> start the realtime listener -> serve. The demo seed (a few minutes)
runs in the background so the port opens at once and health checks pass on slow hosts; the job
runner starts when the seed is done. Shutdown reverses it.
"""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any

import httpx
import structlog
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from sqlalchemy import text

from app.ai.claude import Claude, ClientFactory
from app.core.config import Settings, get_settings
from app.core.db import Database, resolve_database_url
from app.core.errors import install_error_handlers
from app.core.jobs import JobRunner
from app.core.logging import RequestContextMiddleware, configure_logging
from app.core.migrate import upgrade_to_head
from app.core.ratelimit import RateLimiter
from app.core.realtime import RealtimeHub
from app.modules.alerts.router import router as alerts_router
from app.modules.analytics.router import router as analytics_router
from app.modules.ask.router import router as ask_router
from app.modules.auth.router import router as auth_router
from app.modules.budget.router import router as budget_router
from app.modules.demo.router import router as demo_router
from app.modules.experiments.router import router as experiments_router
from app.modules.realtime.router import router as realtime_router
from app.modules.spend.router import router as spend_router
from app.modules.tracking.router import router as tracking_router
from app.modules.workspaces.router import router as workspaces_router
from app.seed.runner import seed_if_empty
from app.services import Services
from app.sim.live import LiveMarket
from app.tasks import register_tasks

log = structlog.get_logger("app")

DESCRIPTION = """
Which ads really bring orders? Nisba (Arabic: share, ratio) collects visits, orders and ad spend and
says what every channel earned, live.

* **Tracking**: `GET /api/t.js` in the shop, `POST /api/collect` for its events, and signed
  `POST /api/s2s/orders` from the shop's server. Personal data is hashed before it is stored.
* **Eight attribution models** over the same journeys, two of them trained on the shop's own data,
  and geo experiments that correct them.
* **Realtime**: `GET /api/ws?ticket=...` (WebSocket, ticket from `POST /api/ws/ticket`), fanned out
  with Postgres LISTEN/NOTIFY.
* Errors look like `{"error": {"code", "message", "details"}}`.
"""


def create_app(
    settings: Settings | None = None,
    *,
    ai_client_factory: ClientFactory | None = None,
    meta_transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level, json=settings.json_logs)
    claude = Claude(settings, ai_client_factory)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        urls = await asyncio.to_thread(resolve_database_url, settings)
        await asyncio.to_thread(upgrade_to_head, urls.sqlalchemy)
        db = Database(urls, pool_size=settings.db_pool_size, max_overflow=settings.db_max_overflow)
        hub = RealtimeHub(urls.asyncpg)
        market = LiveMarket(db, settings, hub)
        services = Services(
            settings=settings,
            db=db,
            claude=claude,
            hub=hub,
            market=market,
            meta_transport=meta_transport,
        )
        app.state.db = db
        app.state.hub = hub
        app.state.services = services
        await hub.start()
        runner: JobRunner | None = None
        if settings.run_jobs:
            runner = JobRunner(
                db,
                poll_seconds=settings.worker_poll_seconds,
                tick_seconds=settings.scheduler_interval_seconds,
            )
            register_tasks(runner, services)
        app.state.runner = runner

        async def seed_then_run_jobs() -> None:
            if settings.seed_on_empty:
                try:
                    await seed_if_empty(db, settings, market, services.seed)
                except Exception:
                    log.exception("seed_failed")
            if runner is not None:
                await runner.start()

        boot = asyncio.create_task(seed_then_run_jobs())
        log.info(
            "startup_complete",
            env=settings.env,
            jobs=runner is not None,
            realtime=hub.listening,
            ai=claude.enabled,
        )
        try:
            yield
        finally:
            boot.cancel()
            await asyncio.gather(boot, return_exceptions=True)
            if runner is not None:
                await runner.stop()
            await hub.stop()
            await db.dispose()

    app = FastAPI(
        title="Nisba API",
        version=settings.app_version,
        description=DESCRIPTION,
        docs_url="/api/docs",
        redoc_url=None,
        openapi_url="/api/openapi.json",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.limiter = RateLimiter(enabled=settings.rate_limit_enabled)
    app.state.claude = claude
    app.state.runner = None
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "If-None-Match", "X-Request-ID"],
        expose_headers=["X-Request-ID", "Retry-After", "ETag", "Content-Disposition"],
    )
    # Added last = outermost: every response (CORS preflights and errors too) gets a request ID.
    app.add_middleware(RequestContextMiddleware)
    install_error_handlers(app)

    for router in (
        auth_router,
        workspaces_router,
        tracking_router,
        analytics_router,
        experiments_router,
        budget_router,
        alerts_router,
        spend_router,
        ask_router,
        demo_router,
        realtime_router,
    ):
        app.include_router(router, prefix="/api")

    @app.get("/api/health", tags=["ops"])
    async def health(request: Request) -> JSONResponse:
        """Liveness + readiness: database reachable, migration revision, realtime listener."""
        body: dict[str, Any] = {
            "status": "ok",
            "version": settings.app_version,
            "env": settings.env,
            "serverTime": datetime.now(UTC).isoformat(),
        }
        try:
            db: Database = request.app.state.db
            async with db.session() as session:
                body["migration"] = await session.scalar(
                    text("SELECT version_num FROM alembic_version")
                )
            body["database"] = "ok"
        except Exception as exc:
            body.update(status="degraded", database="unavailable", error=type(exc).__name__)
            return JSONResponse(body, status_code=503)
        hub: RealtimeHub = request.app.state.hub
        body["realtime"] = "listening" if hub.listening else "reconnecting"
        body["jobs"] = request.app.state.runner is not None
        body["seed"] = request.app.state.services.seed.as_dict()
        body["ai"] = claude.status
        return JSONResponse(body)

    @app.get("/metrics", include_in_schema=False)
    async def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/", include_in_schema=False)
    async def root() -> dict[str, str]:
        return {"name": "Nisba API", "docs": "/api/docs", "health": "/api/health"}

    return app


app = create_app()
