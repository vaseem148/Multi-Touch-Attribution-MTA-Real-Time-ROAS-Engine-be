"""Train the data-driven models on the workspace's own journeys.

A training journey is a run of visits by one person, cut at every order. It ends with an order or
without one. Journeys that went quiet only days ago are left out: they may still end in an order,
and counting them as failures would punish channels with slow buyers.
"""

import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import numpy.typing as npt
from sqlalchemy import text, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.content.channels import KEYS
from app.core.realtime import publish
from app.engine import markov, shapley
from app.modules.workspaces.models import Workspace
from app.pipeline.apply import lock_workspace, rescore
from app.pipeline.models import ModelRun
from app.pipeline.workspace import load_scope

I64 = npt.NDArray[np.int64]
TRAIN_DAYS = 90
QUIET_DAYS = 7  # a journey without an order counts as lost after this many quiet days
RESCORE_DAYS = 45  # older orders keep their credit, so last quarter's report does not change
MIN_ORDERS = 50
SECONDS = 86_400


@dataclass(frozen=True)
class Journeys:
    """Visits of all journeys, sorted by journey and time."""

    journey: I64  # per visit
    channel: I64  # per visit, index into `KEYS`
    age: npt.NDArray[np.float64]  # per visit: days before the end of the journey
    converted: npt.NDArray[np.bool_]  # per journey

    def exposure(self, half_life_days: float) -> npt.NDArray[np.float64]:
        """Faded visits per journey and channel."""
        cells = self.journey * len(KEYS) + self.channel
        faded = 0.5 ** (self.age / half_life_days)
        total = np.bincount(cells, weights=faded, minlength=len(self.converted) * len(KEYS))
        return np.asarray(total.reshape(-1, len(KEYS)), dtype=np.float64)

    def paths(self, max_length: int = 12) -> dict[tuple[str, ...], tuple[int, int]]:
        """Channel sequences without repeats in a row, with (orders, no orders)."""
        out: dict[tuple[str, ...], list[int]] = {}
        starts = np.flatnonzero(np.diff(self.journey, prepend=-1))
        ends = np.append(starts[1:], len(self.journey))
        channels = self.channel.tolist()
        for j, (a, b) in enumerate(zip(starts.tolist(), ends.tolist(), strict=True)):
            path: list[str] = []
            for c in channels[a:b]:
                name = KEYS[c]
                if not path or path[-1] != name:
                    path.append(name)
            cell = out.setdefault(tuple(path[-max_length:]), [0, 0])
            cell[0 if self.converted[j] else 1] += 1
        return {p: (k[0], k[1]) for p, k in out.items()}


def build_journeys(
    touch_person: I64,
    touch_at: I64,
    touch_channel: I64,
    order_person: I64,
    order_at: I64,
    now: int,
    lookback_days: int,
) -> Journeys:
    """Times are seconds since any fixed moment. Touches and orders are sorted by person, time."""
    n = len(touch_person)
    big = np.int64(1) << 34
    touch_key = touch_person * big + touch_at
    order_key = order_person * big + order_at
    following = np.searchsorted(order_key, touch_key, side="left")
    has_next = following < len(order_key)
    same = np.zeros(n, dtype=bool)
    same[has_next] = order_person[following[has_next]] == touch_person[has_next]
    lookback = lookback_days * SECONDS
    ends = np.zeros(n, dtype=np.int64)
    ends[same] = order_at[following[same]]
    wins = same & (ends - touch_at < lookback)

    # A journey: same person, same next order. Visits too old for that order form their own one.
    segment = following * 2 + wins
    new = np.ones(n, dtype=bool)
    new[1:] = (touch_person[1:] != touch_person[:-1]) | (segment[1:] != segment[:-1])
    journey = np.cumsum(new) - 1
    starts = np.flatnonzero(new)
    last = np.append(starts[1:], n) - 1
    converted = wins[starts]
    end = np.where(converted, ends[starts], touch_at[last])

    keep_journey = converted | (end < now - QUIET_DAYS * SECONDS)
    keep = keep_journey[journey] & (end[journey] - touch_at < lookback)
    renumber = np.cumsum(keep_journey) - 1
    return Journeys(
        journey=renumber[journey[keep]],
        channel=touch_channel[keep],
        age=(end[journey[keep]] - touch_at[keep]) / SECONDS,
        converted=converted[keep_journey],
    )


async def _load(
    session: AsyncSession, statement: str, params: dict[str, Any], columns: int
) -> list[I64]:
    """Read a large result in pieces into compact arrays (the host has 512 MB)."""
    parts: list[list[I64]] = [[] for _ in range(columns)]
    result = await session.stream(text(statement), params)
    async for rows in result.partitions(5000):
        for i, column in enumerate(zip(*rows, strict=True)):
            parts[i].append(np.array(column, dtype=np.int64))
    return [np.concatenate(p) if p else np.empty(0, np.int64) for p in parts]


async def load_journeys(session: AsyncSession, workspace: Workspace, now: datetime) -> Journeys:
    since = now - timedelta(days=TRAIN_DAYS)
    params: dict[str, Any] = {"w": workspace.id, "since": since, "now": now}
    touches = await _load(
        session,
        """SELECT person_id, CAST(EXTRACT(EPOCH FROM at) AS bigint),
                  array_position(CAST(:channels AS text[]), CAST(channel AS text)) - 1
             FROM touchpoints WHERE workspace_id = :w AND at >= :since AND at < :now
            ORDER BY person_id, at, session_hash""",
        {**params, "channels": list(KEYS)},
        3,
    )
    orders = await _load(
        session,
        """SELECT person_id, CAST(EXTRACT(EPOCH FROM at) AS bigint) FROM orders
            WHERE workspace_id = :w AND at >= :since AND at < :now AND person_id IS NOT NULL
            ORDER BY person_id, at""",
        params,
        2,
    )
    return build_journeys(
        touches[0],
        touches[1],
        touches[2],
        orders[0],
        orders[1],
        int(now.timestamp()),
        workspace.lookback_days,
    )


def fit_models(journeys: Journeys, half_life_days: float) -> tuple[dict[str, Any], dict[str, Any]]:
    """Both models as JSON: parameters to apply them, and how well they fit."""
    chain = markov.fit(journeys.paths())
    used = sorted(set(journeys.channel.tolist()))
    names = [KEYS[i] for i in used]
    exposure = journeys.exposure(half_life_days)[:, used]
    model = shapley.fit(exposure, journeys.converted.astype(float), names, half_life_days)
    params = {
        "markov": {
            "order": chain.order,
            "baseRate": chain.base_rate,
            "weights": chain.weights,
            "removal": chain.removal,
            "bic": {str(k): v for k, v in chain.bic.items()},
            "transitions": chain.transitions,
        },
        "shapley": {
            "intercept": model.intercept,
            "coefficients": model.coefficients,
            "halfLifeDays": half_life_days,
        },
    }
    metrics = {
        **model.metrics,
        "channels": len(names),
        "markovOrder": chain.order,
    }
    return params, metrics


async def train(
    session: AsyncSession, workspace: Workspace, now: datetime, *, everything: bool = False
) -> ModelRun | None:
    """Fit both models and rescore recent orders, inside the caller's transaction.

    Returns None when there are too few orders; the models then keep answering like "linear".
    """
    began = time.perf_counter()
    await lock_workspace(session, workspace.id)
    journeys = await load_journeys(session, workspace, now)
    if int(journeys.converted.sum()) < MIN_ORDERS:
        return None
    params, metrics = fit_models(journeys, workspace.half_life_days)
    await session.execute(
        update(ModelRun)
        .where(ModelRun.workspace_id == workspace.id, ModelRun.active.is_(True))
        .values(active=False)
    )
    offset = timedelta(minutes=workspace.utc_offset_minutes)
    run = ModelRun(
        id=uuid.uuid4(),
        workspace_id=workspace.id,
        trained_at=now,
        window_from=(now - timedelta(days=TRAIN_DAYS) + offset).date(),
        window_to=(now + offset).date(),
        params=params,
        metrics=metrics,
    )
    session.add(run)
    await session.flush()
    since = None if everything else now - timedelta(days=RESCORE_DAYS)
    rescored = await rescore(session, await load_scope(session, workspace), since=since)
    run.metrics = {**metrics, "rescoredOrders": rescored}
    run.seconds = round(time.perf_counter() - began, 3)
    await publish(session, workspace.id, {"type": "model.trained", "id": str(run.id)})
    return run
