"""The job queue, and what runs in the background of a real shop."""

import asyncio
import uuid
from datetime import timedelta
from typing import Any

import pytest
from fastapi import FastAPI
from sqlalchemy import select, update

from app import tasks
from app.core import jobs
from app.core.config import Settings
from app.core.db import Database
from app.core.jobs import (
    LEASE_SECONDS,
    ClaimedJob,
    Job,
    JobRunner,
    JobStatus,
    claim_next,
    enqueue,
    requeue_expired_leases,
)
from app.core.timeutil import utcnow
from app.modules.alerts.models import Alert
from app.modules.alerts.service import evaluate as watch_alerts
from app.modules.experiments.models import Experiment
from app.pipeline.apply import Batch, OrderSeen, Scope, Visit, apply_batch
from app.pipeline.models import ModelRun

from .factories import Team, make_team


async def _enqueue(db: Database, kind: str = "demo", **options: object) -> bool:
    async with db.session() as session, session.begin():
        return await enqueue(session, kind, **options)  # type: ignore[arg-type]


async def _job(db: Database) -> Job:
    async with db.session() as session:
        return (await session.scalars(select(Job))).one()


async def _make_due(db: Database) -> None:
    async with db.session() as session, session.begin():
        await session.execute(update(Job).values(run_at=utcnow() - timedelta(seconds=1)))


async def test_parallel_workers_never_claim_the_same_job(db: Database) -> None:
    for _ in range(12):
        await _enqueue(db)
    claimed = await asyncio.gather(*(claim_next(db, f"worker-{i}") for i in range(20)))
    ids = [job.id for job in claimed if job is not None]
    assert len(ids) == len(set(ids)) == 12


async def test_a_failing_job_is_retried_with_backoff_and_then_parked(db: Database) -> None:
    runner = JobRunner(db)
    attempts: list[int] = []

    @runner.handler("demo")
    async def broken(job: ClaimedJob) -> None:
        attempts.append(job.attempts)
        raise RuntimeError("the network is down")

    await _enqueue(db, max_attempts=2)
    assert await runner.drain() == 1  # the retry is scheduled for later, not run at once
    waiting = await _job(db)
    assert waiting.status == JobStatus.QUEUED and waiting.run_at > utcnow()
    await _make_due(db)
    assert await runner.drain() == 1
    parked = await _job(db)
    assert parked.status == JobStatus.DEAD and "the network is down" in (parked.last_error or "")
    assert attempts == [1, 2]


async def test_jobs_of_a_crashed_worker_run_again(db: Database) -> None:
    await _enqueue(db)
    assert await claim_next(db, "crashed") is not None
    assert await requeue_expired_leases(db) == 0  # the lease still holds
    async with db.session() as session, session.begin():
        expired = utcnow() - timedelta(seconds=LEASE_SECONDS + 1)
        await session.execute(update(Job).values(locked_at=expired))
    assert await requeue_expired_leases(db) == 1
    again = await claim_next(db, "healthy")
    assert again is not None and again.attempts == 2


async def test_an_equal_job_is_queued_once_until_it_is_done(db: Database) -> None:
    runner = JobRunner(db)

    @runner.handler("demo")
    async def fine(_: ClaimedJob) -> None:
        return None

    queued = await asyncio.gather(*(_enqueue(db, dedupe_key="weekly") for _ in range(8)))
    assert queued.count(True) == 1
    assert await runner.drain() == 1
    assert await _enqueue(db, dedupe_key="weekly")


async def test_a_long_job_keeps_its_lease(db: Database, monkeypatch: pytest.MonkeyPatch) -> None:
    """On a slow server a job may take longer than the lease. It must not run twice."""
    monkeypatch.setattr(jobs, "LEASE_SECONDS", 1.0)
    runner, runs = JobRunner(db), 0

    @runner.handler("demo")
    async def slow(_: ClaimedJob) -> None:
        nonlocal runs
        runs += 1
        for _step in range(8):
            await asyncio.sleep(0.25)
            assert await requeue_expired_leases(db) == 0

    await _enqueue(db)
    assert await runner.drain() == 1
    assert runs == 1 and (await _job(db)).status == JobStatus.DONE


# -- the work of real shops --------------------------------------------------------------------


def _periodic(app: FastAPI, db: Database) -> tuple[JobRunner, dict[str, Any]]:
    runner = JobRunner(db)
    tasks.register_tasks(runner, app.state.services)
    return runner, {task.name: task.run for task in runner.periodic}


async def _busy_shop(db: Database, settings: Settings, *, gap: bool) -> Team:
    """Five weeks with 30 visits and two orders an hour; with `gap`, the last hours have none."""
    team = await make_team(db, settings)
    now = utcnow().replace(minute=0, second=0, microsecond=0)
    batch = Batch()
    for hour in range(1, 35 * 24):
        at = now - timedelta(hours=hour)
        batch.orders += [
            OrderSeen(f"{hour}-{n}", at + timedelta(minutes=50), 20_000, device=f"{hour}-{n}")
            for n in range(2)
        ]
        if gap and 2 <= hour <= 6:
            continue
        batch.visits += [
            Visit(f"{hour}-{n}", f"{hour}-{n}", at + timedelta(minutes=n), "email", engaged=n < 9)
            for n in range(30)
        ]
    async with db.session() as session, session.begin():
        await apply_batch(session, Scope(team.id, 240), batch)
    return team


async def test_real_shops_are_watched_and_trained_without_anybody_looking(
    app: FastAPI, db: Database, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    broken = await _busy_shop(db, settings, gap=False)
    healthy = await _busy_shop(db, settings, gap=True)
    runner, periodic = _periodic(app, db)

    async def evaluate(session: Any, ws: Any, until: Any) -> Any:
        if ws.id == broken.id:
            raise RuntimeError("this shop has strange data")
        return await watch_alerts(session, ws, until)

    monkeypatch.setattr("app.tasks.evaluate", evaluate)
    await periodic["watch-workspaces"]()  # the trouble of one shop is not the trouble of the other
    async with db.session() as session:
        alerts = (await session.scalars(select(Alert))).all()
    assert {(a.workspace_id, a.kind) for a in alerts} == {(healthy.id, "tracking_gap")}

    await periodic["schedule-training"]()
    await periodic["schedule-training"]()  # already queued
    assert await runner.drain() == 2
    async with db.session() as session:
        active = (await session.scalars(select(ModelRun).where(ModelRun.active))).all()
    assert {m.workspace_id for m in active} == {broken.id, healthy.id}
    await periodic["schedule-training"]()
    assert await runner.drain() == 0  # once a day


async def test_a_test_without_sales_does_not_stop_the_others(
    app: FastAPI, db: Database, settings: Settings
) -> None:
    team = await make_team(db, settings)
    today = utcnow().date()
    async with db.session() as session, session.begin():
        session.add(
            Experiment(
                id=uuid.uuid4(),
                workspace_id=team.id,
                name="Nothing was sold",
                hypothesis="",
                channel="tiktok",
                regions=["dubai", "sharjah"],
                status="running",
                start_day=today - timedelta(days=40),
                end_day=today - timedelta(days=1),
                created_by=team.members[0].user.id,
            )
        )
    _, periodic = _periodic(app, db)
    await periodic["watch-workspaces"]()
    async with db.session() as session:
        stored = (await session.scalars(select(Experiment))).one()
    assert stored.status == "running" and stored.result is None
