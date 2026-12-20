from typing import Annotated

from fastapi import APIRouter, Cookie, Request, Response

from app.core.config import Settings
from app.core.ratelimit import client_ip
from app.core.schemas import ERROR_RESPONSES, OkResponse
from app.modules.auth import service
from app.modules.auth.deps import AuthUser, DbDep, LimiterDep, SettingsDep
from app.modules.auth.schemas import AuthSession, LoginIn, MeOut, RegisterIn, WsTicketOut

router = APIRouter(tags=["auth"], responses=ERROR_RESPONSES)

REFRESH_COOKIE = "nb_refresh"
COOKIE_PATH = "/api/auth"


def _set_refresh_cookie(response: Response, token: str, settings: Settings) -> None:
    response.set_cookie(
        REFRESH_COOKIE,
        token,
        max_age=settings.refresh_token_ttl_days * 86_400,
        httponly=True,
        secure=settings.cookie_secure,
        samesite="lax",
        path=COOKIE_PATH,
    )


@router.post("/auth/register", response_model=AuthSession, status_code=201)
async def register(
    data: RegisterIn,
    request: Request,
    response: Response,
    db: DbDep,
    settings: SettingsDep,
    limiter: LimiterDep,
) -> AuthSession:
    limiter.hit(f"register:{client_ip(request)}", capacity=5, per_seconds=600)
    issued = await service.register(db, data, settings, request.headers.get("user-agent"))
    _set_refresh_cookie(response, issued.refresh_token, settings)
    return issued.body


@router.post("/auth/login", response_model=AuthSession)
async def login(
    data: LoginIn,
    request: Request,
    response: Response,
    db: DbDep,
    settings: SettingsDep,
    limiter: LimiterDep,
) -> AuthSession:
    limiter.hit(f"login:{client_ip(request)}", capacity=20, per_seconds=60)
    issued = await service.login(
        db, data.email, data.password, settings, request.headers.get("user-agent")
    )
    _set_refresh_cookie(response, issued.refresh_token, settings)
    return issued.body


@router.post(
    "/auth/refresh",
    response_model=AuthSession,
    responses={204: {"description": "No session cookie: a signed-out visitor, not an error"}},
)
async def refresh(
    request: Request,
    response: Response,
    db: DbDep,
    settings: SettingsDep,
    limiter: LimiterDep,
    nb_refresh: Annotated[str | None, Cookie()] = None,
) -> AuthSession | Response:
    if not nb_refresh:
        return Response(status_code=204)
    # Every page load refreshes once and an office shares one address. The token is a 256-bit
    # secret, so this only has to stop runaway clients, not guessing.
    limiter.hit(f"refresh:{client_ip(request)}", capacity=120, per_seconds=60)
    issued = await service.refresh(db, nb_refresh, settings, request.headers.get("user-agent"))
    _set_refresh_cookie(response, issued.refresh_token, settings)
    return issued.body


@router.post("/auth/logout", response_model=OkResponse)
async def logout(
    response: Response,
    db: DbDep,
    settings: SettingsDep,
    nb_refresh: Annotated[str | None, Cookie()] = None,
) -> OkResponse:
    await service.logout(db, nb_refresh)
    response.delete_cookie(
        REFRESH_COOKIE, path=COOKIE_PATH, secure=settings.cookie_secure, httponly=True
    )
    return OkResponse()


@router.get("/auth/me", response_model=MeOut)
async def me(user: AuthUser, db: DbDep) -> MeOut:
    return await service.me(db, user.id)


@router.post("/ws/ticket", response_model=WsTicketOut, tags=["realtime"])
async def ws_ticket(user: AuthUser, db: DbDep, settings: SettingsDep) -> WsTicketOut:
    """Short-lived, single-use ticket for the WebSocket handshake (`/api/ws?ticket=...`).

    Browsers can't attach an Authorization header to a WebSocket, and the refresh cookie is
    first-party to the web app, not the API host, so the socket authenticates with this instead.
    """
    ticket, expires_at = await service.issue_ws_ticket(db, user.id, settings)
    return WsTicketOut(ticket=ticket, expires_at=expires_at)
