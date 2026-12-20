"""Runs the detectors over the hours that have not been checked yet."""

import json
import uuid
from datetime import datetime, timedelta
from typing import Any

import numpy as np
from sqlalchemy import select, text
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.content.channels import BY_KEY
from app.content.currency import decimals
from app.core import metrics
from app.core.realtime import publish
from app.engine import detect
from app.modules.alerts.models import AlertRule
from app.modules.workspaces.models import Workspace
from app.pipeline.models import NO_CAMPAIGN

DEFAULT_RULES: dict[str, dict[str, float]] = {
    "tracking_gap": {},
    "spend_spike": {"factor": 3.0},
    "roas_drop": {"drop": 0.35},
    "bot_traffic": {},
    "utm_missing": {},
}
HISTORY = timedelta(days=36)
OVERLAP = timedelta(hours=12)  # checked again, so that a running problem grows instead of splitting


async def ensure_default_rules(session: AsyncSession, workspace_id: uuid.UUID) -> None:
    rows = [
        {"workspace_id": workspace_id, "kind": kind, "params": params}
        for kind, params in DEFAULT_RULES.items()
    ]
    await session.execute(insert(AlertRule).values(rows).on_conflict_do_nothing())


class _Series:
    """Hourly numbers of the workspace; hour 0 is a local midnight."""

    def __init__(self, base: datetime, hours: int, offset: timedelta) -> None:
        self.base, self.hours, self.offset = base, hours, offset
        self.visits = np.zeros(hours)
        self.orders = np.zeros(hours)
        self.by_campaign: dict[uuid.UUID, dict[str, Any]] = {}
        self.by_channel: dict[str, dict[str, Any]] = {}

    def index(self, at: datetime) -> int:
        return int((at - self.base) // timedelta(hours=1))

    def zeros(self) -> Any:
        return np.zeros(self.hours)


async def _load(session: AsyncSession, ws: Workspace, start: datetime, until: datetime) -> _Series:
    offset, scale = timedelta(minutes=ws.utc_offset_minutes), 10 ** decimals(ws.currency)
    local = start + offset
    base = local.replace(hour=0, minute=0, second=0, microsecond=0) - offset
    s = _Series(base, int((until - base) // timedelta(hours=1)), offset)
    params = {"w": ws.id, "a": base, "b": base + timedelta(hours=s.hours)}
    rows: Any = await session.execute(
        text(
            """SELECT hour, channel, campaign_id, sessions, engaged FROM traffic_hourly
                WHERE workspace_id = :w AND hour >= :a AND hour < :b"""
        ),
        params,
    )
    for hour, channel, campaign, sessions, engaged in rows:
        i = s.index(hour)
        s.visits[i] += sessions
        cell = s.by_channel.setdefault(
            channel, {"tagged": s.zeros(), "untagged": s.zeros(), "spend": s.zeros()}
        )
        cell["untagged" if campaign == NO_CAMPAIGN else "tagged"][i] += sessions
        if campaign != NO_CAMPAIGN:
            mine = s.by_campaign.setdefault(
                campaign, {"sessions": s.zeros(), "engaged": s.zeros(), "spend": s.zeros()}
            )
            mine["sessions"][i] += sessions
            mine["engaged"][i] += engaged
    rows = await session.execute(
        text(
            """SELECT a.hour, a.campaign_id, c.channel, a.spend_minor FROM ad_stats a
                 JOIN campaigns c ON c.id = a.campaign_id
                WHERE a.workspace_id = :w AND a.hour >= :a AND a.hour < :b"""
        ),
        params,
    )
    for hour, campaign, channel, spend in rows:
        i = s.index(hour)
        mine = s.by_campaign.setdefault(
            campaign, {"sessions": s.zeros(), "engaged": s.zeros(), "spend": s.zeros()}
        )
        mine["spend"][i] += spend / scale
        s.by_channel.setdefault(
            channel, {"tagged": s.zeros(), "untagged": s.zeros(), "spend": s.zeros()}
        )["spend"][i] += spend / scale
    rows = await session.execute(
        text(
            """SELECT date_bin('1 hour', at, :a) AS hour, count(*),
                      sum(GREATEST(gross_minor - refunded_minor, 0))
                 FROM orders WHERE workspace_id = :w AND at >= :a AND at < :b GROUP BY 1"""
        ),
        params,
    )
    s.by_channel[""] = {"revenue": s.zeros()}
    for hour, count, revenue in rows:
        s.orders[s.index(hour)] += count
        s.by_channel[""]["revenue"][s.index(hour)] += float(revenue) / scale
    return s


def _find(
    s: _Series, rules: dict[str, dict[str, Any]], start: int, stop: int, names: dict[uuid.UUID, str]
) -> list[detect.Finding]:
    out: list[detect.Finding] = []
    full = s.hours // 24
    days = [d for d in range(full) if start < (d + 1) * 24 <= stop]
    spend = sum((c["spend"] for k, c in s.by_channel.items() if k), s.zeros())
    daily = spend[: full * 24].reshape(full, 24).sum(axis=1)
    floor = 0.02 * float(np.median(daily[-28:])) if full else 0.0
    if "tracking_gap" in rules:
        out += detect.tracking_gap(s.visits, s.orders, start, stop)
    for campaign, series in s.by_campaign.items():
        name = names.get(campaign, "")
        if "spend_spike" in rules:
            factor = float(rules["spend_spike"].get("factor", 3.0))
            out += detect.spend_spike(
                series["spend"], start, stop, name, factor=factor, floor=floor
            )
        if "bot_traffic" in rules:
            for d in days:
                found = detect.bot_traffic(series["sessions"], series["engaged"], d * 24, name)
                if found:
                    out.append(found)
    if "utm_missing" in rules:
        for channel, series in s.by_channel.items():
            if not channel or BY_KEY[channel].kind != "paid":
                continue
            for d in days:
                found = detect.utm_missing(series["tagged"], series["untagged"], d * 24, channel)
                if found:
                    out.append(found)
    if "roas_drop" in rules:
        revenue = s.by_channel[""]["revenue"][: full * 24].reshape(full, 24).sum(axis=1)
        drop = float(rules["roas_drop"].get("drop", 0.35))
        for d in days:
            found = detect.roas_drop(daily, revenue, d, "", drop=drop)
            if found:
                out.append(found)
    return out


async def evaluate(
    session: AsyncSession, ws: Workspace, until: datetime, *, announce: bool = True
) -> int:
    """Check everything up to `until` (on the workspace clock). Returns the number of new alerts."""
    rules = (
        await session.scalars(
            select(AlertRule).where(AlertRule.workspace_id == ws.id).with_for_update()
        )
    ).all()
    enabled = {r.kind: r.params for r in rules if r.enabled}
    first = await session.scalar(
        text("SELECT min(hour) FROM traffic_hourly WHERE workspace_id = :w"), {"w": ws.id}
    )
    if not enabled or first is None:
        return 0
    checked = min((r.checked_until or first for r in rules if r.enabled), default=first)
    start = max(first, checked - OVERLAP)
    s = await _load(session, ws, max(first, start - HISTORY), until)
    names = {
        row.id: row.name
        for row in await session.execute(
            text("SELECT id, name FROM campaigns WHERE workspace_id = :w"), {"w": ws.id}
        )
    }
    created = 0
    for f in _find(s, enabled, s.index(start), s.hours, names):
        at = s.base + timedelta(hours=f.start)
        day = (at + s.offset).date().isoformat()
        row = (
            await session.execute(
                text(
                    """INSERT INTO alerts
                         (workspace_id, kind, severity, subject, dedupe_key, at, until, data)
                       VALUES (:w, :kind, :severity, :subject, :key, :at, :until,
                               CAST(:data AS jsonb))
                       ON CONFLICT (workspace_id, dedupe_key) DO UPDATE
                         SET until = EXCLUDED.until, data = EXCLUDED.data,
                             severity = EXCLUDED.severity
                       RETURNING id, (xmax = 0) AS is_new"""
                ),
                {
                    "w": ws.id,
                    "kind": f.kind,
                    "severity": f.severity,
                    "subject": f.subject[:80],
                    "key": f"{f.kind}:{f.subject[:80]}:{day}",
                    "at": at,
                    "until": s.base + timedelta(hours=f.end + 1),
                    "data": json.dumps(f.data),
                },
            )
        ).one()
        if not row.is_new:
            continue
        created += 1
        metrics.ALERTS.labels(f.kind).inc()
        if announce:
            await publish(
                session,
                ws.id,
                {
                    "type": "alert.created",
                    "id": str(row.id),
                    "kind": f.kind,
                    "severity": f.severity,
                    "subject": f.subject,
                    "data": f.data,
                },
            )
    for rule in rules:
        rule.checked_until = until
    return created
