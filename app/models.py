"""Imports every ORM model so `Base.metadata` is complete (Alembic, tests, seeding)."""

from app.core.db import Base
from app.core.jobs import Job
from app.modules.alerts.models import Alert, AlertRule
from app.modules.auth.models import RefreshToken, User, WsTicket
from app.modules.experiments.models import Calibration, Experiment
from app.modules.spend.models import AdStat, Campaign, Connector, SpendImport
from app.modules.tracking.models import ApiKey, ChannelRule
from app.modules.workspaces.models import Membership, Workspace
from app.pipeline.models import (
    Device,
    DeviceLogin,
    Event,
    ModelRun,
    Order,
    OrderTouch,
    PersonIdentity,
    Refund,
    RollupDaily,
    Touchpoint,
    TrafficHourly,
)
from app.sim.models import DemoOrder, SimState

__all__ = [
    "AdStat",
    "Alert",
    "AlertRule",
    "ApiKey",
    "Base",
    "Calibration",
    "Campaign",
    "ChannelRule",
    "Connector",
    "DemoOrder",
    "Device",
    "DeviceLogin",
    "Event",
    "Experiment",
    "Job",
    "Membership",
    "ModelRun",
    "Order",
    "OrderTouch",
    "PersonIdentity",
    "RefreshToken",
    "Refund",
    "RollupDaily",
    "SimState",
    "SpendImport",
    "Touchpoint",
    "TrafficHourly",
    "User",
    "Workspace",
    "WsTicket",
]
