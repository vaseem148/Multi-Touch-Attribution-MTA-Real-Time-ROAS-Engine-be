"""Where ad spend comes from: the Meta Marketing API or CSV files."""

import uuid
from datetime import datetime
from typing import Any, Literal

from fastapi import APIRouter
from pydantic import Field, field_validator
from sqlalchemy import select

from app.content.currency import CURRENCIES, decimals
from app.core.crypto import encrypt_secret
from app.core.errors import AppError, Conflict
from app.core.jobs import enqueue
from app.core.schemas import ERROR_RESPONSES, ApiModel, OkResponse
from app.deps import ServicesDep, SessionDep
from app.modules.analytics.service import today_of
from app.modules.auth.deps import AuthUser
from app.modules.spend.csvimport import parse
from app.modules.spend.meta import SYNC_JOB, check_token
from app.modules.spend.models import Connector, SpendImport
from app.modules.spend.service import write_spend
from app.modules.workspaces.access import require_in_workspace, require_workspace
from app.modules.workspaces.models import Role

router = APIRouter(tags=["spend"], responses=ERROR_RESPONSES)
MAX_CSV = 3 * 1024 * 1024


class ConnectorOut(ApiModel):
    id: uuid.UUID
    kind: Literal["meta_ads"]
    account_id: str
    token_last4: str
    status: Literal["new", "ok", "error"]
    last_error: str | None
    last_sync_at: datetime | None
    last_result: dict[str, Any] | None
    created_at: datetime


class ConnectorIn(ApiModel):
    account_id: str = Field(max_length=40, description="1234567890 or act_1234567890")
    token: str = Field(min_length=20, max_length=1000, pattern=r"^[\x21-\x7e]+$")

    @field_validator("account_id")
    @classmethod
    def _digits(cls, value: str) -> str:
        value = value.strip().removeprefix("act_")
        if not (value.isascii() and value.isdigit()):
            raise ValueError("An ad account id is a number, for example act_1234567890")
        return value


@router.get("/workspaces/{workspace_id}/connectors", response_model=list[ConnectorOut])
async def list_connectors(
    workspace_id: uuid.UUID, user: AuthUser, session: SessionDep
) -> list[ConnectorOut]:
    await require_workspace(session, workspace_id, user.id)
    rows = await session.scalars(
        select(Connector)
        .where(Connector.workspace_id == workspace_id)
        .order_by(Connector.created_at)
    )
    return [ConnectorOut.model_validate(c) for c in rows]


@router.post("/workspaces/{workspace_id}/connectors", response_model=ConnectorOut, status_code=201)
async def connect_meta(
    workspace_id: uuid.UUID, data: ConnectorIn, user: AuthUser, services: ServicesDep
) -> ConnectorOut:
    """Connect a Meta ad account. The token is tried before it is stored, encrypted."""
    async with services.db.session() as session:
        ws, _ = await require_workspace(session, workspace_id, user.id, Role.OWNER)
        if ws.is_simulated:
            raise AppError(
                "DEMO_ONLY", "The demo shop has invented ads. Create your own shop.", 409
            )
    await check_token(services, ws, data.account_id, data.token)
    async with services.db.session() as session, session.begin():
        await require_workspace(session, workspace_id, user.id, Role.OWNER, lock=True)
        exists = await session.scalar(
            select(Connector).where(
                Connector.workspace_id == workspace_id, Connector.account_id == data.account_id
            )
        )
        if exists is not None:
            raise Conflict("ALREADY_CONNECTED", "This ad account is connected already")
        row = Connector(
            workspace_id=workspace_id,
            kind="meta_ads",
            account_id=data.account_id,
            token_encrypted=encrypt_secret(data.token, services.settings.secrets_key),
            token_last4=data.token[-4:],
        )
        session.add(row)
        await session.flush()
        await session.refresh(row)
        await enqueue(session, SYNC_JOB, {"connectorId": str(row.id)}, dedupe_key=f"sync:{row.id}")
        return ConnectorOut.model_validate(row)


@router.post("/connectors/{connector_id}/sync", response_model=OkResponse, status_code=202)
async def sync_now(connector_id: uuid.UUID, user: AuthUser, session: SessionDep) -> OkResponse:
    async with session.begin():
        row, _, _ = await require_in_workspace(
            session, Connector, connector_id, user.id, Role.ANALYST, what="Connector"
        )
        queued = await enqueue(
            session, SYNC_JOB, {"connectorId": str(row.id)}, dedupe_key=f"sync:{row.id}"
        )
        if not queued:
            raise Conflict("ALREADY_SYNCING", "A sync is running right now")
    return OkResponse()


@router.delete("/connectors/{connector_id}", response_model=OkResponse)
async def disconnect(connector_id: uuid.UUID, user: AuthUser, session: SessionDep) -> OkResponse:
    """Forget the token. The spend that was read stays."""
    async with session.begin():
        row, _, _ = await require_in_workspace(
            session, Connector, connector_id, user.id, Role.OWNER, what="Connector"
        )
        await session.delete(row)
    return OkResponse()


# -- CSV -------------------------------------------------------------------------------------------


class ImportIn(ApiModel):
    filename: str = Field(min_length=1, max_length=200)
    content: str = Field(min_length=1, max_length=MAX_CSV)
    platform: Literal["google", "tiktok", "snapchat", "meta", "influencers", "other"]
    currency: str = Field(min_length=3, max_length=3)
    month_first: bool = Field(default=False, description="12/31/2026 instead of 31/12/2026")
    channels: dict[str, str] = Field(
        default_factory=dict, max_length=2000, description="Campaign name -> channel, to correct"
    )
    dry_run: bool = True

    @field_validator("currency")
    @classmethod
    def _currency(cls, value: str) -> str:
        if value.upper() not in CURRENCIES:
            raise ValueError("Unknown currency")
        return value.upper()


class ImportedCampaign(ApiModel):
    name: str
    channel: str
    spend: float


class LineError(ApiModel):
    line: int
    message: str


class ImportOut(ApiModel):
    dry_run: bool
    days: int
    campaigns: list[ImportedCampaign]
    spend: float
    errors: list[LineError]


class PastImport(ApiModel):
    id: uuid.UUID
    filename: str
    rows: int
    campaigns: int
    spend: float
    first_at: datetime
    last_at: datetime
    created_at: datetime


@router.post("/workspaces/{workspace_id}/spend/import", response_model=ImportOut)
async def import_spend(
    workspace_id: uuid.UUID, data: ImportIn, user: AuthUser, session: SessionDep
) -> ImportOut:
    """Read a platform's CSV export. With `dryRun` it only shows what it understood. Importing the
    same days again replaces them."""
    async with session.begin():
        ws, _ = await require_workspace(session, workspace_id, user.id, Role.ANALYST)
        if CURRENCIES[data.currency][1] is None and data.currency != ws.currency:
            raise AppError("CURRENCY", f"No fixed rate from {data.currency}", 422)
        found = parse(
            data.content,
            ws,
            platform=data.platform,
            currency=data.currency,
            month_first=data.month_first,
            channels=data.channels,
            today=today_of(ws),
        )
        scale = 10 ** decimals(ws.currency)
        total = sum(found.spend.values())
        if not data.dry_run:
            if ws.is_simulated:
                raise AppError("DEMO_ONLY", "The demo shop's numbers cannot be replaced", 409)
            if not found.rows:
                raise AppError("NOTHING_TO_IMPORT", "No line of the file could be read", 422)
            campaigns = await write_spend(session, ws.id, found.rows, "import")
            hours = [r.hour for r in found.rows]
            session.add(
                SpendImport(
                    workspace_id=ws.id,
                    filename="".join(c for c in data.filename if c.isprintable()) or "file.csv",
                    rows=len(found.rows) // 24,
                    campaigns=campaigns,
                    spend_minor=total,
                    first_at=min(hours),
                    last_at=max(hours),
                )
            )
    return ImportOut(
        dry_run=data.dry_run,
        days=found.days,
        campaigns=[
            ImportedCampaign(name=n, channel=c, spend=found.spend[n] / scale)
            for n, c in sorted(found.channels.items(), key=lambda i: -found.spend[i[0]])
        ],
        spend=total / scale,
        errors=[LineError(line=n, message=m) for n, m in found.errors],
    )


@router.get("/workspaces/{workspace_id}/spend/imports", response_model=list[PastImport])
async def past_imports(
    workspace_id: uuid.UUID, user: AuthUser, session: SessionDep
) -> list[PastImport]:
    ws, _ = await require_workspace(session, workspace_id, user.id)
    rows = await session.scalars(
        select(SpendImport)
        .where(SpendImport.workspace_id == workspace_id)
        .order_by(SpendImport.created_at.desc())
        .limit(50)
    )
    scale = 10 ** decimals(ws.currency)
    return [
        PastImport(
            id=r.id,
            filename=r.filename,
            rows=r.rows,
            campaigns=r.campaigns,
            spend=r.spend_minor / scale,
            first_at=r.first_at,
            last_at=r.last_at,
            created_at=r.created_at,
        )
        for r in rows
    ]
