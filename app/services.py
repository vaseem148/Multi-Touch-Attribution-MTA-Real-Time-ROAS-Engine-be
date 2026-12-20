"""The long-lived objects that requests and background work share."""

import asyncio
from dataclasses import dataclass, field

import httpx

from app.ai.claude import Claude
from app.core.config import Settings
from app.core.db import Database
from app.core.realtime import RealtimeHub
from app.seed.status import SeedStatus
from app.sim.live import LiveMarket


@dataclass
class Services:
    settings: Settings
    db: Database
    claude: Claude
    hub: RealtimeHub
    market: LiveMarket
    meta_transport: httpx.AsyncBaseTransport | None = None
    seed: SeedStatus = field(default_factory=SeedStatus)
    heavy: asyncio.Semaphore = field(default_factory=lambda: asyncio.Semaphore(1))
