"""The inbox: store first, process after.

`store` runs inside the request of the shop's browser or server and only appends rows, so collecting
is fast and nothing is lost when processing fails. `process` takes the oldest waiting events of a
workspace and applies them as one batch. If one event breaks the batch, the events are tried one by
one and the broken one is put aside with the reason.
"""

import json
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal

import structlog
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.content.channels import BY_KEY
from app.core import metrics
from app.core.db import Database
from app.core.realtime import publish
from app.modules.spend.models import Campaign
from app.modules.tracking.models import ChannelRule
from app.modules.workspaces.models import Workspace
from app.pipeline.apply import (
    Batch,
    LoginSeen,
    OrderSeen,
    RefundSeen,
    Visit,
    apply_batch,
    insert_rows,
    lock_workspace,
)
from app.pipeline.classify import Classified, Visited, classify
from app.pipeline.ids import Ident
from app.pipeline.workspace import load_scope

log = structlog.get_logger("inbox")
EventType = Literal["visit", "identify", "order", "refund"]


@dataclass(frozen=True, slots=True)
class Incoming:
    """An event with hashed identifiers, as it is stored in the inbox."""

    key: str
    type: EventType
    source: str  # browser | server | import | demo
    at: datetime
    payload: dict[str, Any]


@dataclass
class Processed:
    events: int = 0
    rejected: int = 0
    visits: int = 0
    orders: list[int] = field(default_factory=list)


async def store(session: AsyncSession, workspace_id: uuid.UUID, events: Sequence[Incoming]) -> int:
    """Append events. Returns how many were new; repeated ones are ignored."""
    unique = {e.key: e for e in events}
    if not unique:
        return 0
    rows = list(unique.values())
    added = await insert_rows(
        session,
        "events",
        {
            "workspace_id": ("uuid", [workspace_id] * len(rows)),
            "event_key": ("text", [e.key for e in rows]),
            "type": ("text", [e.type for e in rows]),
            "source": ("text", [e.source for e in rows]),
            "payload": ("jsonb", [json.dumps(e.payload) for e in rows]),
            "at": ("timestamptz", [e.at for e in rows]),
        },
        "ON CONFLICT (workspace_id, event_key) DO NOTHING RETURNING id",
    )
    stored = len(added.all())
    metrics.EVENTS.labels("all", "stored").inc(stored)
    metrics.EVENTS.labels("all", "duplicate").inc(len(events) - stored)
    return stored


class Campaigns:
    """Finds the campaign of a visit, and creates it when an unknown `utm_campaign` shows up."""

    def __init__(self, session: AsyncSession, workspace_id: uuid.UUID) -> None:
        self.session = session
        self.workspace_id = workspace_id
        self.by_key: dict[str, Campaign] = {}

    async def load(self) -> "Campaigns":
        for campaign in await self.session.scalars(
            select(Campaign).where(Campaign.workspace_id == self.workspace_id)
        ):
            self.add(campaign)
        return self

    def add(self, campaign: Campaign) -> None:
        for key in (campaign.key, campaign.name.lower(), campaign.external_id):
            if key:
                self.by_key.setdefault(key, campaign)

    async def resolve(self, found: Classified) -> tuple[str, uuid.UUID | None]:
        """Channel and campaign of a visit. An ad platform's own campaign knows its channel, also
        when a link names only the campaign."""
        label = (found.campaign or "").strip()
        campaign = self.by_key.get(label.lower()) or self.by_key.get(label) if label else None
        if BY_KEY[found.channel].kind not in ("paid", "owned") and (
            campaign is None or found.why in ("utm", "rule")
        ):
            return found.channel, None
        if not label:
            return found.channel, None
        if campaign is None:
            campaign = Campaign(
                workspace_id=self.workspace_id,
                channel=found.channel,
                key=label.lower()[:200],
                name=label[:200],
                source="utm",
            )
            self.session.add(campaign)
            await self.session.flush()
            self.add(campaign)
        elif found.why == "rule" and campaign.channel != found.channel:
            campaign.channel = found.channel
        return campaign.channel, campaign.id


def _ids(payload: dict[str, Any]) -> tuple[Ident, ...]:
    return tuple((str(kind), str(value)) for kind, value in payload.get("ids") or ())


async def to_batch(
    events: Sequence[Incoming], campaigns: Campaigns, rules: Sequence[ChannelRule]
) -> tuple[Batch, dict[str, dict[str, Any]]]:
    """Typed events for the pipeline, and what was understood about each of them."""
    batch = Batch()
    notes: dict[str, dict[str, Any]] = {}
    known: dict[Visited, tuple[str, uuid.UUID | None, str]] = {}
    for event in events:
        p = event.payload
        if event.type == "visit":
            seen = Visited(
                source=p.get("source", ""),
                medium=p.get("medium", ""),
                campaign=p.get("campaign", ""),
                click_id=p.get("clickId", ""),
                referrer=p.get("referrer", ""),
                landing=p.get("landing", "/"),
            )
            if seen not in known:
                found = classify(seen, rules)
                known[seen] = (*await campaigns.resolve(found), found.why)
            channel, campaign_id, why = known[seen]
            batch.visits.append(
                Visit(
                    session=p["session"],
                    device=p["device"],
                    at=event.at,
                    channel=channel,
                    campaign_id=campaign_id,
                    region=p.get("region"),
                    form=p.get("form", "mobile"),
                    engaged=bool(p.get("engaged")),
                    ids=_ids(p),
                )
            )
            notes[event.key] = {"channel": channel, "why": why, "campaign": seen.campaign or None}
        elif event.type == "identify":
            batch.logins.append(LoginSeen(device=p["device"], at=event.at, ids=_ids(p)))
            notes[event.key] = {"identifiers": [kind for kind, _ in _ids(p)]}
        elif event.type == "order":
            changed = p.get("changedAt")
            batch.orders.append(
                OrderSeen(
                    external_id=p["orderId"],
                    at=event.at,
                    gross_minor=int(p["grossMinor"]),
                    source=event.source if event.source in ("server", "import") else "browser",
                    device=p.get("device"),
                    ids=_ids(p),
                    region=p.get("region"),
                    consent=p.get("consent", True),
                    shop_says_new=p.get("new"),
                    changed_at=datetime.fromisoformat(changed) if changed else None,
                )
            )
            notes[event.key] = {"orderId": p["orderId"], "identifiers": [k for k, _ in _ids(p)]}
        else:
            batch.refunds.append(
                RefundSeen(
                    refund_id=p["refundId"],
                    external_order_id=p["orderId"],
                    amount_minor=int(p["amountMinor"]),
                    at=event.at,
                )
            )
            notes[event.key] = {"orderId": p["orderId"]}
    return batch, notes


async def load_rules(session: AsyncSession, workspace_id: uuid.UUID) -> list[ChannelRule]:
    found = await session.scalars(
        select(ChannelRule)
        .where(ChannelRule.workspace_id == workspace_id)
        .order_by(ChannelRule.position, ChannelRule.created_at)
    )
    return list(found.all())


async def apply_events(
    session: AsyncSession, workspace: Workspace, events: Sequence[Incoming], *, credit: bool = True
) -> tuple[Processed, dict[str, dict[str, Any]]]:
    """Apply events inside the caller's transaction."""
    await lock_workspace(session, workspace.id)
    campaigns = await Campaigns(session, workspace.id).load()
    batch, notes = await to_batch(events, campaigns, await load_rules(session, workspace.id))
    applied = await apply_batch(session, await load_scope(session, workspace), batch, credit=credit)
    for note in notes.values():
        if note.get("orderId") in applied.order_ids:
            note["order"] = applied.order_ids[note["orderId"]]
    for event in events:
        metrics.EVENTS.labels(event.type, "processed").inc()
    return (
        Processed(
            events=len(events),
            visits=applied.new_visits,
            orders=sorted(set(applied.order_ids.values())),
        ),
        notes,
    )


async def _take(session: AsyncSession, workspace_id: uuid.UUID, limit: int) -> list[Any]:
    found = await session.execute(
        text(
            """SELECT id, event_key, type, source, payload, at FROM events
                WHERE workspace_id = :w AND status = 'queued' ORDER BY id LIMIT :n"""
        ),
        {"w": workspace_id, "n": limit},
    )
    return list(found.all())


async def _finish(
    session: AsyncSession, rows: Sequence[Any], notes: dict[str, dict[str, Any]]
) -> None:
    await session.execute(
        text(
            """UPDATE events e SET status = 'done', result = r.result
                 FROM unnest(CAST(:i AS bigint[]), CAST(:r AS jsonb[])) AS r(id, result)
                WHERE e.id = r.id"""
        ),
        {"i": [r.id for r in rows], "r": [json.dumps(notes.get(r.event_key, {})) for r in rows]},
    )


def _incoming(row: Any) -> Incoming:
    return Incoming(row.event_key, row.type, row.source, row.at, row.payload)


async def process(db: Database, workspace_id: uuid.UUID, *, limit: int = 1000) -> Processed:
    """Process one batch of waiting events. Call again while `events` equals `limit`."""
    try:
        async with db.session() as session, session.begin():
            return await _process_batch(session, workspace_id, limit)
    except Exception:
        log.exception("batch_failed", workspace_id=str(workspace_id))
    total = Processed()
    for _ in range(limit):
        async with db.session() as session:
            rows = await _take(session, workspace_id, 1)
        if not rows:
            break
        try:
            async with db.session() as session, session.begin():
                one = await _process_batch(session, workspace_id, 1)
            total.visits += one.visits
            total.orders += one.orders
        except Exception as exc:
            total.rejected += 1
            metrics.EVENTS.labels(rows[0].type, "rejected").inc()
            async with db.session() as session, session.begin():
                await session.execute(
                    text("UPDATE events SET status = 'rejected', note = :note WHERE id = :id"),
                    {"id": rows[0].id, "note": f"{type(exc).__name__}: {str(exc)[:300]}"},
                )
        total.events += 1
    return total


async def _process_batch(session: AsyncSession, workspace_id: uuid.UUID, limit: int) -> Processed:
    await lock_workspace(session, workspace_id)
    rows = await _take(session, workspace_id, limit)
    workspace = await session.get(Workspace, workspace_id)
    if not rows or workspace is None:
        return Processed()
    done, notes = await apply_events(session, workspace, [_incoming(r) for r in rows])
    await _finish(session, rows, notes)
    await publish(
        session,
        workspace_id,
        {
            "type": "events.processed",
            "events": done.events,
            "visits": done.visits,
            "orders": done.orders[-20:],
        },
    )
    return done


async def waiting_workspaces(db: Database) -> list[uuid.UUID]:
    async with db.session() as session:
        found = await session.scalars(
            text("SELECT DISTINCT workspace_id FROM events WHERE status = 'queued' LIMIT 50")
        )
        return list(found.all())


async def drain(db: Database, *, limit: int = 1000) -> int:
    """Process everything that waits (the background loop calls this every second)."""
    total = 0
    for workspace_id in await waiting_workspaces(db):
        while True:
            done = await process(db, workspace_id, limit=limit)
            total += done.events
            if done.events < limit:
                break
    return total


async def purge(db: Database, *, days: int) -> None:
    async with db.session() as session, session.begin():
        await session.execute(
            text(
                """DELETE FROM events WHERE status <> 'queued'
                    AND received_at < now() - make_interval(days => :days)"""
            ),
            {"days": days},
        )
