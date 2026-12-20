"""Moves the demo market forward: a minute per second while somebody watches, or by days on request.

One simulated day is computed at once from the stored state of all shoppers, which always gives the
same day. Its events are then handed out as the clock passes them, in the same transaction that
moves the clock. Whatever happens to the process, no minute is lost or delivered twice.
"""

import asyncio
import json
import uuid
from collections import OrderedDict
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import numpy.typing as npt
import structlog
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.core.db import Database
from app.core.realtime import RealtimeHub, publish
from app.core.timeutil import utcnow
from app.modules.alerts.service import evaluate
from app.modules.experiments.models import Experiment
from app.modules.experiments.service import read_in_background
from app.modules.workspaces.models import Workspace
from app.pipeline.apply import insert_rows, lock_workspace
from app.pipeline.inbox import Incoming, apply_events
from app.pipeline.training import train
from app.pipeline.workspace import identity_key
from app.sim.emit import Emitter, HourStat
from app.sim.models import SimState
from app.sim.scenario import from_json
from app.sim.world import BudgetChange, World, day_draws, population

log = structlog.get_logger("sim")
F64 = npt.NDArray[np.float64]
SHOWN_EVENTS = 400  # per step, kept in the inbox for the live debugger


@dataclass
class DayPlan:
    """One simulated day, ready to be handed out."""

    start: datetime
    end: datetime
    events: list[Incoming]
    stats: list[HourStat]
    next_world: bytes


def emitter_of(state: SimState, key: bytes, offset_minutes: int) -> Emitter:
    people = population(state.seed, state.persons)
    return Emitter(key, state.start_day, offset_minutes, people, from_json(state.schedule))


def plan_day(state: SimState, key: bytes, offset_minutes: int) -> DayPlan:
    schedule = from_json(state.schedule)
    world = World.load(state.world, schedule, seed=state.seed, persons=state.persons)
    _, _, detail = world.step(day_draws(state.seed, world.day, state.persons), detail=True)
    assert detail is not None
    emitter = emitter_of(state, key, offset_minutes)
    return DayPlan(
        start=emitter.midnight(detail.day),
        end=emitter.midnight(detail.day + 1),
        events=emitter.events(detail),
        stats=emitter.stats(detail),
        next_world=world.dump(),
    )


@dataclass
class Outcome:
    revenue: F64  # per day
    spend: float


def compare_budgets(
    state: SimState, factors: dict[str, float], days: int
) -> tuple[Outcome, Outcome]:
    """The coming days with today's budgets and with other ones, on the same random numbers."""
    schedule = from_json(state.schedule)
    change = BudgetChange(state.day, factors)
    changed = replace(schedule, budgets=(*schedule.budgets, change))
    worlds = [
        World.load(state.world, s, seed=state.seed, persons=state.persons)
        for s in (schedule, changed)
    ]
    out = [Outcome(np.zeros(days), 0.0) for _ in worlds]
    for i in range(days):
        draws = day_draws(state.seed, state.day + i, state.persons)
        for world, outcome in zip(worlds, out, strict=True):
            outcome.spend += float(world.spend(world.day)[1].sum())
            revenue, _, _ = world.step(draws)
            outcome.revenue[i] = float(revenue.sum())
    return out[0], out[1]


async def write_stats(session: AsyncSession, ws: Workspace, stats: list[HourStat]) -> None:
    if not stats:
        return
    found = await session.execute(
        text("SELECT key, id FROM campaigns WHERE workspace_id = :w"), {"w": ws.id}
    )
    ids = {row.key: row.id for row in found}
    await insert_rows(
        session,
        "ad_stats",
        {
            "workspace_id": ("uuid", [ws.id] * len(stats)),
            "campaign_id": ("uuid", [ids[s.campaign] for s in stats]),
            "hour": ("timestamptz", [s.at for s in stats]),
            "spend_minor": ("bigint", [s.spend_minor for s in stats]),
            "impressions": ("int", [s.impressions for s in stats]),
            "clicks": ("int", [s.clicks for s in stats]),
            "platform_orders": ("float8", [s.platform_orders for s in stats]),
            "platform_revenue_minor": ("bigint", [s.platform_revenue_minor for s in stats]),
        },
        "ON CONFLICT DO NOTHING",
    )


async def due_refunds(
    session: AsyncSession, ws: Workspace, emitter: Emitter, day: int
) -> list[Incoming]:
    start = emitter.midnight(day)
    rows = await session.execute(
        text(
            """SELECT external_id, at, gross_minor FROM orders
                WHERE workspace_id = :w AND at >= :a AND at < :b AND external_id LIKE 'SS-%'"""
        ),
        {"w": ws.id, "a": start - timedelta(days=11), "b": start},
    )
    return emitter.refunds([(r.external_id, r.at, r.gross_minor) for r in rows], day)


class LiveMarket:
    def __init__(self, db: Database, settings: Settings, hub: RealtimeHub) -> None:
        self.db, self.settings, self.hub = db, settings, hub
        self.cache: OrderedDict[tuple[uuid.UUID, int, str], DayPlan] = OrderedDict()

    async def _plan(self, session: AsyncSession, ws: Workspace, state: SimState) -> DayPlan:
        key = (ws.id, state.day, json.dumps(state.schedule, sort_keys=True))
        plan = self.cache.get(key)
        if plan is None:
            secret = identity_key(ws, self.settings)
            plan = await asyncio.to_thread(plan_day, state, secret, ws.utc_offset_minutes)
            emitter = emitter_of(state, secret, ws.utc_offset_minutes)
            plan.events += await due_refunds(session, ws, emitter, state.day)
            plan.events.sort(key=lambda e: e.at)
            self.cache[key] = plan
            while len(self.cache) > 2:
                self.cache.popitem(last=False)
        return plan

    async def tick(self) -> None:
        """Called every few seconds. Advances the markets that somebody is looking at."""
        for workspace_id in list(self.hub.rooms):
            async with self.db.session() as session:
                state = await session.get(SimState, workspace_id)
                if state is None or not state.running or state.day >= self.settings.sim_max_days:
                    continue
                last = state.ticked_at
            usual = self.settings.sim_tick_seconds
            elapsed = (utcnow() - last).total_seconds() if last else usual
            if elapsed < usual * 0.8:
                continue  # another instance is moving this market
            step = timedelta(seconds=min(elapsed, usual * 4) * self.settings.sim_speed)
            await self.advance(workspace_id, step)

    async def advance(self, workspace_id: uuid.UUID, by: timedelta) -> None:
        async with self.db.session() as session:
            ws = await session.get_one(Workspace, workspace_id)
            assert ws.clock_at is not None
            target = ws.clock_at + by
        await self.advance_to(workspace_id, target)

    async def advance_to(self, workspace_id: uuid.UUID, target: datetime) -> None:
        """Move the clock. Every simulated day (or part of one) is its own transaction."""
        while True:
            async with self.db.session() as session, session.begin():
                await lock_workspace(session, workspace_id)
                ws = await session.get_one(Workspace, workspace_id)
                state = await session.get_one(SimState, workspace_id, with_for_update=True)
                assert ws.clock_at is not None
                if ws.clock_at >= target:
                    return
                await self._step(session, ws, state, target)

    async def _step(
        self, session: AsyncSession, ws: Workspace, state: SimState, target: datetime
    ) -> None:
        assert ws.clock_at is not None
        plan = await self._plan(session, ws, state)
        clock, until, hour = ws.clock_at, min(target, plan.end), timedelta(hours=1)
        events = [e for e in plan.events if clock <= e.at < until]
        await write_stats(session, ws, [s for s in plan.stats if clock < s.at + hour <= until])
        done, notes = await apply_events(session, ws, events)
        await self._show(session, ws, events[-SHOWN_EVENTS:], notes)
        ws.clock_at = until
        state.ticked_at = utcnow()
        if until == plan.end:
            state.day += 1
            state.world = plan.next_world
            if state.day % 7 == 0:  # every Monday
                await train(session, ws, until)
            await self._read_tests(session, ws)
        if until - clock >= hour or until.hour != clock.hour:
            await evaluate(session, ws, until.replace(minute=0, second=0, microsecond=0))
        await publish(
            session,
            ws.id,
            {
                "type": "live.tick",
                "clock": until.isoformat(),
                "visits": done.visits,
                "orders": done.orders[-20:],
            },
        )

    async def _show(
        self,
        session: AsyncSession,
        ws: Workspace,
        events: list[Incoming],
        notes: dict[str, dict[str, Any]],
    ) -> None:
        if not events:
            return
        await insert_rows(
            session,
            "events",
            {
                "workspace_id": ("uuid", [ws.id] * len(events)),
                "event_key": ("text", [e.key for e in events]),
                "type": ("text", [e.type for e in events]),
                "source": ("text", [e.source for e in events]),
                "payload": ("jsonb", [json.dumps(e.payload) for e in events]),
                "at": ("timestamptz", [e.at for e in events]),
                "status": ("text", ["done"] * len(events)),
                "result": ("jsonb", [json.dumps(notes.get(e.key, {})) for e in events]),
            },
            "ON CONFLICT DO NOTHING",
        )

    async def _read_tests(self, session: AsyncSession, ws: Workspace) -> None:
        """Read running experiments every midnight; the last reading closes them."""
        assert ws.clock_at is not None
        today = (ws.clock_at + timedelta(minutes=ws.utc_offset_minutes)).date()
        tests = await session.scalars(
            select(Experiment).where(
                Experiment.workspace_id == ws.id, Experiment.status == "running"
            )
        )
        for test in tests.all():
            if test.start_day and (today - test.start_day).days >= 7:
                await read_in_background(session, ws, test)
