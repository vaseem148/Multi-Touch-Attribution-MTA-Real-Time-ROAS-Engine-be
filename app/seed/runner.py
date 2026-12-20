"""The demo data: 24 weeks of a fictional shop, "Sidra & Salt" (bath and home fragrance).

The history goes through the same pipeline as live traffic. Only the order of work differs: credit
is computed once at the end, with the trained models.
"""

import asyncio
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any, cast

import structlog
from sqlalchemy import CursorResult, delete, func, select, text

from app.content.channels import MARKETING
from app.core.config import Settings
from app.core.db import Database
from app.core.security import hash_password
from app.core.timeutil import utcnow
from app.modules.alerts.service import evaluate
from app.modules.auth.models import User
from app.modules.auth.service import color_for
from app.modules.experiments.models import Experiment
from app.modules.experiments.service import analyze_and_store, apply_calibration
from app.modules.spend.models import Campaign
from app.modules.workspaces.models import Membership, Role, Workspace
from app.modules.workspaces.service import create_workspace
from app.pipeline.inbox import Incoming, apply_events
from app.pipeline.training import train
from app.pipeline.workspace import identity_key
from app.seed.status import SeedStatus
from app.sim.emit import Emitter, HourStat
from app.sim.live import LiveMarket, write_stats
from app.sim.models import SimState
from app.sim.scenario import TESTS, history, to_json
from app.sim.world import BURN_IN, CAMPAIGNS, SEED, World, day_draws, population, run

log = structlog.get_logger("seed")
PASSWORD = "Demo@123"  # public demo login
DEMO_USERS = (
    ("owner@nisba.demo", "Noor Al Amiri", Role.OWNER),
    ("analyst@nisba.demo", "Omar Haddad", Role.ANALYST),
    ("viewer@nisba.demo", "Sara Nasser", Role.VIEWER),
)
TEST_NAMES = {
    "google_brand": (
        "Do we need ads on our own name?",
        "Brand search looks like our best channel. But people who search for our name may find us "
        "without the ad.",
    ),
    "tiktok": (
        "Is TikTok better than its clicks?",
        "Last click gives TikTok almost nothing, but brand searches rise when it runs.",
    ),
    "meta_prospecting": (
        "What does Meta prospecting really bring?",
        "It is our biggest budget. Meta claims much more than our own reports show.",
    ),
    "meta_retargeting": (
        "Does retargeting cause orders?",
        "Meta claims a high ROAS for people who already visited us. Most of them might have bought "
        "anyway.",
    ),
}


async def seed_if_empty(
    db: Database, settings: Settings, market: LiveMarket, status: SeedStatus
) -> None:
    async with db.session() as session:
        if await session.scalar(select(func.count()).select_from(User)):
            status.state, status.percent = "done", 100
            return
    status.state = "running"
    try:
        await seed(db, settings, market, status)
    except Exception:
        status.state = "failed"
        raise
    status.state, status.step, status.percent = "done", "", 100


async def remove_demo(db: Database) -> bool:
    """Delete the simulated shop and the demo accounts. Real shops and accounts stay."""
    async with db.session() as session, session.begin():
        gone = await session.execute(delete(Workspace).where(Workspace.is_simulated.is_(True)))
        emails = [email for email, _, _ in DEMO_USERS]
        await session.execute(delete(User).where(User.email.in_(emails)))
        return bool(cast(CursorResult[Any], gone).rowcount)


def truth_of(days: int, seed_: int, persons: int) -> dict[str, object]:
    """Run the market once more without each channel: the difference is what it caused."""
    nothing: frozenset[str] = frozenset()
    worlds = [nothing, *(frozenset({c}) for c in MARKETING), frozenset(MARKETING)]
    out = run(days, history(days), worlds=worlds, seed=seed_, persons=persons)
    real = out[nothing].revenue.sum(axis=1)
    return {
        "total": [round(float(v), 2) for v in real],
        "channels": {
            c: [round(float(v), 2) for v in real - out[frozenset({c})].revenue.sum(axis=1)]
            for c in MARKETING
        },
        "withoutMarketing": [
            round(float(v), 2) for v in out[frozenset(MARKETING)].revenue.sum(axis=1)
        ],
    }


async def seed(
    db: Database,
    settings: Settings,
    market: LiveMarket,
    status: SeedStatus,
    *,
    now: datetime | None = None,
    random_seed: int = SEED,
) -> uuid.UUID:
    now = now or utcnow()
    days, persons = settings.seed_weeks * 7, settings.sim_persons
    local_today = (now + timedelta(minutes=240)).date()
    start_day = local_today - timedelta(days=local_today.weekday() + days)  # a Monday
    schedule = history(days)
    status.step = "shop"
    async with db.session() as session, session.begin():
        ws = await create_workspace(
            session,
            settings,
            name="Sidra & Salt",
            site_url=f"{settings.allowed_origins[0]}/shop",
            is_simulated=True,
            target_roas=2.5,
        )
        ws.default_model = "calibrated"  # this shop has run experiments
        workspace_id = ws.id
        for email, name, role in DEMO_USERS:
            user = User(
                email=email,
                name=name,
                password_hash=hash_password(PASSWORD, settings),
                color=color_for(email),
            )
            session.add(user)
            await session.flush()
            session.add(Membership(workspace_id=ws.id, user_id=user.id, role=role))
        session.add_all(
            Campaign(
                workspace_id=ws.id,
                channel=c.channel,
                key=c.key,
                name=c.name,
                external_id=f"{1202300000000 + i * 7919}",
                source="demo",
            )
            for i, c in enumerate(CAMPAIGNS)
        )

    status.step = "truth"
    truth = await asyncio.to_thread(truth_of, days, random_seed, persons)
    status.percent = 25

    status.step = "history"
    world = World(schedule, seed=random_seed, persons=persons)
    people = population(random_seed, persons)
    emitter = Emitter(identity_key(ws, settings), start_day, 240, people, schedule)
    recent: list[tuple[str, datetime, int]] = []

    def one_day(day: int) -> tuple[list[Incoming], list[HourStat]]:
        _, _, detail = world.step(day_draws(random_seed, day, persons), detail=day >= 0)
        return (emitter.events(detail), emitter.stats(detail)) if detail else ([], [])

    for day in range(-BURN_IN, 0):
        await asyncio.to_thread(one_day, day)
    for monday in range(0, days, 7):
        week: list[Incoming] = []
        hours: list[HourStat] = []
        for day in range(monday, monday + 7):
            events, stats = await asyncio.to_thread(one_day, day)
            events += emitter.refunds(recent, day)
            recent = [o for o in recent if o[1] > emitter.midnight(day - 11)]
            recent += [
                (e.payload["orderId"], e.at, e.payload["grossMinor"])
                for e in events
                if e.type == "order" and e.source == "server"
            ]
            week += events
            hours += stats
        async with db.session() as session, session.begin():
            shop = await session.get_one(Workspace, workspace_id)
            await apply_events(session, shop, week, credit=False)
            await write_stats(session, shop, hours)
        status.percent = 25 + round(50 * (monday + 7) / days)

    status.step = "models"
    midnight = emitter.midnight(days)
    async with db.session() as session, session.begin():
        await session.execute(text("ANALYZE"))
        shop = await session.get_one(Workspace, workspace_id)
        shop.clock_at = midnight
        await train(session, shop, midnight, everything=True)
        session.add(
            SimState(
                workspace_id=workspace_id,
                seed=random_seed,
                persons=persons,
                start_day=start_day,
                day=days,
                world=world.dump(),
                schedule=to_json(schedule),
                truth=truth,
            )
        )
        await evaluate(session, shop, midnight, announce=False)
        await session.execute(
            text("UPDATE alerts SET read_at = now() WHERE at < :recent"),
            {"recent": midnight - timedelta(days=14)},
        )
    status.percent = 85

    status.step = "experiments"
    async with db.session() as session, session.begin():
        shop = await session.get_one(Workspace, workspace_id)
        owner = await session.scalar(select(User.id).where(User.email == DEMO_USERS[0][0]))
        tests = []
        for pause in TESTS:
            if pause.start >= days:
                continue
            name, why = TEST_NAMES[pause.channel]
            first = start_day + timedelta(days=pause.start)
            test = Experiment(
                workspace_id=workspace_id,
                name=name,
                hypothesis=why,
                channel=pause.channel,
                regions=list(pause.regions),
                status="running",
                start_day=first,
                end_day=start_day + timedelta(days=pause.end),
                created_by=owner,
                created_at=datetime(first.year, first.month, first.day, 6, tzinfo=UTC)
                - timedelta(days=3),
            )
            session.add(test)
            tests.append(test)
        await session.flush()
        for test in tests:
            await analyze_and_store(session, shop, test)
            if test.status == "done":
                await apply_calibration(session, shop, test, owner)
    status.percent = 90

    status.step = "today"
    await market.advance(workspace_id, now - midnight)
    async with db.session() as session, session.begin():
        await session.execute(text("UPDATE sim_state SET ticked_at = NULL"))
    log.info("seeded", days=days, persons=persons)
    return workspace_id
