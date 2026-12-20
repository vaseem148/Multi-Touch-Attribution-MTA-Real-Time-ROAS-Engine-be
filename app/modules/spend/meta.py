"""Ad spend from the Meta Marketing API (`/act_{id}/insights`).

Two reports per sync. The daily one has spend and purchases. The hourly one has spend, impressions
and clicks only, because Meta does not break website purchases down by hour; purchases are spread
over the day like the spend. Where Meta returns no hourly data, the daily numbers are used alone.
Insights may still change for 28 days, so every sync reads that window again.
"""

import asyncio
import json
import uuid
from collections import defaultdict
from collections.abc import AsyncIterator
from datetime import UTC, date, datetime, time, timedelta
from typing import Any

import httpx

from app.content.currency import decimals
from app.core import metrics
from app.core.crypto import decrypt_secret
from app.core.errors import AppError
from app.core.realtime import publish
from app.core.timeutil import utcnow
from app.engine.credit import split_exact
from app.modules.spend.models import Connector
from app.modules.spend.service import SpendRow, channel_for, split_day, write_spend
from app.modules.workspaces.models import Workspace
from app.services import Services

SYNC_JOB = "spend.sync"
WINDOW_DAYS = 28
PURCHASES = ("omni_purchase", "offsite_conversion.fb_pixel_purchase", "purchase")
HOURLY = "hourly_stats_aggregated_by_advertiser_time_zone"
RETRY = {1, 2, 4, 17, 32, 613, 80000}  # Graph API codes: temporary trouble and "too many calls"


class MetaError(AppError):
    def __init__(self, message: str, code: str = "META_ERROR") -> None:
        super().__init__(code, message, 502)


def _explain(error: dict[str, Any]) -> MetaError:
    code = error.get("code")
    if code == 190:
        return MetaError("Meta no longer accepts the token. Create a new one.", "META_TOKEN")
    if code in (10, 200, 272, 294):
        return MetaError("The token may not read this ad account (ads_read).", "META_PERMISSION")
    return MetaError(str(error.get("message", "Meta returned an error"))[:300])


async def _get(services: Services, client: httpx.AsyncClient, path: str, params: Any) -> Any:
    """One page, trying again with growing pauses when Meta is busy."""
    s = services.settings
    for attempt in range(s.meta_max_retries + 1):
        try:
            body = (await client.get(path, params=params)).json()
            error = body.get("error")
        except (httpx.HTTPError, ValueError, AttributeError) as exc:
            body, error = {}, {"code": 2, "message": f"Meta is unreachable ({type(exc).__name__})"}
        if not error:
            return body
        if error.get("code") not in RETRY or attempt == s.meta_max_retries:
            raise _explain(error)
        await asyncio.sleep(min(60, 2**attempt) if s.env != "test" else 0)
    raise AssertionError("unreachable")


async def insights(
    services: Services, account: str, token: str, since: date, until: date, *, hourly: bool
) -> AsyncIterator[dict[str, Any]]:
    """All rows of an insights report, page by page."""
    s = services.settings
    fields = "campaign_id,campaign_name,spend,impressions,clicks"
    params = {
        "level": "campaign",
        "time_increment": "1",
        "time_range": json.dumps({"since": since.isoformat(), "until": until.isoformat()}),
        "fields": fields if hourly else f"{fields},actions,action_values",
        "limit": "500",
    }
    if hourly:
        params["breakdowns"] = HOURLY
    async with httpx.AsyncClient(
        base_url=s.meta_graph_base_url,
        timeout=s.meta_timeout_seconds,
        transport=services.meta_transport,
        headers={"Authorization": f"Bearer {token}"},
    ) as client:
        for _ in range(s.meta_max_pages):
            body = await _get(
                services, client, f"/{s.meta_graph_version}/act_{account}/insights", params
            )
            for row in body.get("data", []):
                yield row
            # Only the cursor is taken from the reply: following its URL would let it pick a host.
            paging = body.get("paging", {})
            after = paging.get("cursors", {}).get("after")
            if not after or not paging.get("next"):
                return
            params["after"] = after
        raise MetaError("The report is too large to read in one sync")


def _purchases(row: dict[str, Any], name: str) -> float:
    """One purchase type only: they overlap, so adding them up would count orders twice."""
    values = {a.get("action_type"): float(a.get("value", 0)) for a in row.get(name) or []}
    return next((values[p] for p in PURCHASES if p in values), 0.0)


def _hourly(
    row: dict[str, Any], hours: dict[int, dict[str, Any]], key: str, unit: int = 1
) -> list[int]:
    """Whole numbers per hour: as Meta reported them, or the exact daily number spread out."""
    if hours:
        return [round(float(hours.get(h, {}).get(key) or 0) * unit) for h in range(24)]
    return split_exact(round(float(row.get(key) or 0) * unit), split_day(1.0))


async def fetch(
    services: Services, ws: Workspace, account: str, token: str, since: date, until: date
) -> list[SpendRow]:
    scale = 10 ** decimals(ws.currency)
    by_hour: dict[tuple[str, str], dict[int, dict[str, Any]]] = defaultdict(dict)
    async for row in insights(services, account, token, since, until, hourly=True):
        hour = int(str(row.get(HOURLY) or "00")[:2])  # "13:00:00 - 13:59:59"
        by_hour[row["campaign_id"], row["date_start"]][hour] = row
    out: list[SpendRow] = []
    async for row in insights(services, account, token, since, until, hourly=False):
        name = str(row.get("campaign_name") or row["campaign_id"])
        day = date.fromisoformat(row["date_start"])
        midnight = datetime.combine(day, time(0), tzinfo=UTC)
        midnight -= timedelta(minutes=ws.utc_offset_minutes)
        hours = by_hour.get((row["campaign_id"], row["date_start"]), {})
        spend = _hourly(row, hours, "spend", scale)
        seen, clicks = _hourly(row, hours, "impressions"), _hourly(row, hours, "clicks")
        weights = [s / sum(spend) for s in spend] if sum(spend) else split_day(1.0)
        orders = _purchases(row, "actions")
        value = split_exact(round(_purchases(row, "action_values") * scale), weights)
        for h in range(24):
            if not (spend[h] or seen[h] or value[h] or orders * weights[h]):
                continue
            out.append(
                SpendRow(
                    campaign=name,
                    external_id=str(row["campaign_id"]),
                    channel=channel_for("meta", name),
                    hour=midnight + timedelta(hours=h),
                    spend_minor=spend[h],
                    impressions=seen[h],
                    clicks=clicks[h],
                    platform_orders=orders * weights[h],
                    platform_revenue_minor=value[h],
                )
            )
    return out


async def check_token(services: Services, ws: Workspace, account: str, token: str) -> None:
    """Ask for yesterday's report, so that a wrong token is refused while the user is looking."""
    day = (utcnow() + timedelta(minutes=ws.utc_offset_minutes)).date() - timedelta(days=1)
    async for _ in insights(services, account, token, day, day, hourly=False):
        break


async def run_sync(services: Services, connector_id: uuid.UUID) -> None:
    """Read the last 28 days. Nothing is written unless every page arrived."""
    async with services.db.session() as session:
        connector = await session.get(Connector, connector_id)
        if connector is None:
            return
        ws = await session.get_one(Workspace, connector.workspace_id)
    today = (utcnow() + timedelta(minutes=ws.utc_offset_minutes)).date()
    rows: list[SpendRow] = []
    failure: AppError | None = None
    try:
        token = decrypt_secret(connector.token_encrypted, services.settings.secrets_key)
        first = today - timedelta(days=WINDOW_DAYS)
        rows = await fetch(services, ws, connector.account_id, token, first, today)
    except AppError as exc:
        failure = exc
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        failure = MetaError(f"Meta's reply could not be read ({type(exc).__name__})")
    async with services.db.session() as session, session.begin():
        stored = await session.get(Connector, connector_id, with_for_update=True)
        if stored is None:
            return
        stored.last_sync_at = utcnow()
        if failure is not None:
            stored.status, stored.last_error = "error", failure.message
        else:
            campaigns = await write_spend(session, ws.id, rows, "sync")
            stored.status, stored.last_error = "ok", None
            stored.last_result = {"rows": len(rows), "campaigns": campaigns}
        await publish(session, ws.id, {"type": "spend.synced", "status": stored.status})
    metrics.SYNCS.labels("meta_ads", "error" if failure else "ok").inc()
