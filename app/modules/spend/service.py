"""Writing ad spend, whatever it came from."""

import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.content.channels import BY_KEY, PAID
from app.modules.spend.models import Campaign
from app.pipeline.apply import insert_rows, lock_workspace
from app.pipeline.classify import Visited, classify
from app.sim.world import HOUR_WEIGHTS

SOURCES = {"meta": "facebook", "google ads": "google", "google_ads": "google"}


@dataclass(frozen=True, slots=True)
class SpendRow:
    """A campaign's numbers for one hour."""

    campaign: str  # name
    external_id: str | None
    channel: str
    hour: datetime
    spend_minor: int
    impressions: int
    clicks: int
    platform_orders: float
    platform_revenue_minor: int

    @property
    def label(self) -> str:
        return self.external_id or self.campaign.lower()


def channel_for(platform: str, campaign: str) -> str:
    """The channel of a campaign that an ad platform reports, read from its name."""
    platform = platform.strip().lower()
    if platform in BY_KEY and BY_KEY[platform].kind in ("paid", "owned"):
        return platform
    source = SOURCES.get(platform, platform)
    found = classify(Visited(source=source, medium="cpc", campaign=campaign)).channel
    return found if found in PAID else "other_paid"


def split_day(total: float) -> list[float]:
    """A daily number spread over the day like shop traffic, for platforms without hourly data."""
    return [float(total * w) for w in HOUR_WEIGHTS / HOUR_WEIGHTS.sum()]


async def write_spend(
    session: AsyncSession, workspace_id: uuid.UUID, rows: Sequence[SpendRow], source: str
) -> int:
    """Insert or replace hours. Returns the number of campaigns. A campaign that visits already
    brought in through `utm_campaign` is recognised by its id or name and kept."""
    await lock_workspace(session, workspace_id)
    known: dict[str, Campaign] = {}
    for campaign in await session.scalars(
        select(Campaign).where(Campaign.workspace_id == workspace_id)
    ):
        for key in (campaign.key, campaign.name.lower(), campaign.external_id):
            if key:
                known[key] = campaign
    ids: dict[str, uuid.UUID] = {}
    for row in rows:
        if row.label in ids:
            continue
        found = known.get(row.label) or known.get(row.campaign.lower()[:200])
        if found is None:
            found = Campaign(
                workspace_id=workspace_id,
                channel=row.channel,
                key=row.campaign.lower()[:200],
                name=row.campaign[:200],
                external_id=row.external_id,
                source=source,
            )
            session.add(found)
            await session.flush()
            known[found.key] = found
        else:
            found.channel, found.name = row.channel, row.campaign[:200]
            found.external_id = found.external_id or row.external_id
        ids[row.label] = found.id
    cells = {(ids[r.label], r.hour): r for r in rows}
    if cells:
        values = list(cells.values())
        await insert_rows(
            session,
            "ad_stats",
            {
                "workspace_id": ("uuid", [workspace_id] * len(cells)),
                "campaign_id": ("uuid", [k[0] for k in cells]),
                "hour": ("timestamptz", [k[1] for k in cells]),
                "spend_minor": ("bigint", [r.spend_minor for r in values]),
                "impressions": ("int", [r.impressions for r in values]),
                "clicks": ("int", [r.clicks for r in values]),
                "platform_orders": ("float8", [r.platform_orders for r in values]),
                "platform_revenue_minor": ("bigint", [r.platform_revenue_minor for r in values]),
            },
            """ON CONFLICT (campaign_id, hour) DO UPDATE SET
                 spend_minor = EXCLUDED.spend_minor, impressions = EXCLUDED.impressions,
                 clicks = EXCLUDED.clicks, platform_orders = EXCLUDED.platform_orders,
                 platform_revenue_minor = EXCLUDED.platform_revenue_minor""",
        )
    return len(set(ids.values()))
