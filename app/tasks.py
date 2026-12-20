"""Background work: processing the inbox, the demo market, spend syncs, training and cleaning up."""

import uuid
from datetime import datetime, timedelta

import structlog
from sqlalchemy import delete, func, select, text

from app.core.jobs import ClaimedJob, JobRunner, enqueue, purge_finished, requeue_expired_leases
from app.core.realtime import publish
from app.modules.alerts.service import evaluate
from app.modules.analytics.router import TRAIN_JOB
from app.modules.auth.models import WsTicket
from app.modules.demo.router import ADVANCE_JOB
from app.modules.experiments.models import Experiment
from app.modules.experiments.service import read_in_background
from app.modules.spend.meta import SYNC_JOB, run_sync
from app.modules.spend.models import Connector
from app.modules.workspaces.access import workspace_now
from app.modules.workspaces.models import Workspace
from app.pipeline import inbox
from app.pipeline.training import train
from app.services import Services

log = structlog.get_logger("tasks")
UNTRAINED = """
    SELECT w.id FROM workspaces w
     WHERE NOT w.is_simulated
       AND EXISTS (SELECT 1 FROM orders o WHERE o.workspace_id = w.id)
       AND NOT EXISTS (SELECT 1 FROM model_runs m WHERE m.workspace_id = w.id AND m.active
                        AND m.created_at > now() - interval '1 day')"""


def register_tasks(runner: JobRunner, services: Services) -> None:
    db, settings = services.db, services.settings

    @runner.handler(SYNC_JOB)
    async def sync(job: ClaimedJob) -> None:
        await run_sync(services, uuid.UUID(job.payload["connectorId"]))

    @runner.handler(TRAIN_JOB)
    async def fit(job: ClaimedJob) -> None:
        async with db.session() as session, session.begin():
            ws = await session.get(Workspace, uuid.UUID(job.payload["workspaceId"]))
            if ws is not None:
                await train(session, ws, workspace_now(ws))

    @runner.handler(ADVANCE_JOB)
    async def advance(job: ClaimedJob) -> None:
        workspace_id = uuid.UUID(job.payload["workspaceId"])
        try:
            until = datetime.fromisoformat(job.payload["until"])
            await services.market.advance_to(workspace_id, until)
        finally:
            async with db.session() as session, session.begin():
                await publish(session, workspace_id, {"type": "demo.advanced"})

    async def process_inbox() -> None:
        await inbox.drain(db, limit=settings.inbox_batch_size)

    async def schedule_syncs() -> None:
        async with db.session() as session, session.begin():
            for connector_id in (await session.scalars(select(Connector.id))).all():
                payload = {"connectorId": str(connector_id)}
                await enqueue(session, SYNC_JOB, payload, dedupe_key=f"sync:{connector_id}")

    async def schedule_training() -> None:
        """Real workspaces learn once a day. Demo ones do it when their own week ends."""
        async with db.session() as session, session.begin():
            for workspace_id in (await session.scalars(text(UNTRAINED))).all():
                payload = {"workspaceId": str(workspace_id)}
                await enqueue(session, TRAIN_JOB, payload, dedupe_key=f"train:{workspace_id}")

    async def watch_one(workspace_id: uuid.UUID) -> None:
        async with db.session() as session, session.begin():
            ws = await session.get_one(Workspace, workspace_id)
            now = workspace_now(ws)
            await evaluate(session, ws, now.replace(minute=0, second=0, microsecond=0))
            today = (now + timedelta(minutes=ws.utc_offset_minutes)).date()
            ended = await session.scalars(
                select(Experiment).where(
                    Experiment.workspace_id == ws.id,
                    Experiment.status == "running",
                    Experiment.end_day <= today,
                )
            )
            for test in ended.all():
                await read_in_background(session, ws, test)

    async def watch() -> None:
        """Alerts and finished experiments of real workspaces. One shop's trouble is its own."""
        async with db.session() as session:
            real = select(Workspace.id).where(Workspace.is_simulated.is_(False))
            ids = (await session.scalars(real)).all()
        for workspace_id in ids:
            try:
                await watch_one(workspace_id)
            except Exception:
                log.exception("workspace_not_watched", workspace_id=str(workspace_id))

    async def requeue() -> None:
        await requeue_expired_leases(db)

    async def clean() -> None:
        await purge_finished(db, older_than=timedelta(days=2))
        await inbox.purge(db, days=settings.inbox_retention_days)
        async with db.session() as session, session.begin():
            await session.execute(
                delete(WsTicket).where(WsTicket.expires_at < func.now() - timedelta(hours=1))
            )

    runner.every("process-inbox", 1, process_inbox)
    runner.every("demo-market", settings.sim_tick_seconds, services.market.tick)
    runner.every("requeue-expired-leases", 60, requeue)
    runner.every("watch-workspaces", 900, watch)
    runner.every("schedule-spend-syncs", 3600, schedule_syncs)
    runner.every("schedule-training", 3600, schedule_training)
    runner.every("clean-up", 3600, clean)
