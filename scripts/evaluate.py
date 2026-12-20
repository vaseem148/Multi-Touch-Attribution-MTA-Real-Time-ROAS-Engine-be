"""How good are the numbers? Builds simulated shops from different random numbers and compares every
model with the truth, which a real shop never knows.

    uv run python scripts/evaluate.py                     # the demo shop and four others
    uv run python scripts/evaluate.py --shops 2 --persons 20000

For every shop: the share of revenue that each model gives to the right channel, what the budget
plan of each model really earns in the 28 days that follow, and whether the 90% intervals of the geo
experiments held the truth. Uses a throwaway database. A full-size shop takes about three minutes.

The simulator and the models share an author. The order of the models is the interesting part, not
the exact numbers: a real shop will differ.
"""

import argparse
import asyncio
import shutil
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run as `python scripts/x.py`

from sqlalchemy import select, text

from app.core.config import Settings
from app.core.db import Database, resolve_database_url
from app.core.logging import configure_logging
from app.core.migrate import upgrade_to_head
from app.core.realtime import RealtimeHub
from app.models import Base
from app.modules.analytics.reports import compare_models
from app.modules.analytics.service import ALL_MODELS, truth_period
from app.modules.budget.service import load_judge, load_planner, make_plan
from app.modules.experiments.models import Experiment
from app.modules.workspaces.models import Workspace
from app.seed.runner import seed
from app.seed.status import SeedStatus
from app.sim.live import LiveMarket, compare_budgets
from app.sim.models import SimState
from app.sim.world import SEED


async def measure(
    db: Database,
) -> tuple[dict[str, float], dict[str, tuple[float, float]], list[str]]:
    accuracy: dict[str, float] = {}
    plans: dict[str, tuple[float, float]] = {}
    tests: list[str] = []
    async with db.session() as session:
        ws = (await session.scalars(select(Workspace))).one()
        period = await truth_period(session, ws)
        assert period
        accuracy = (await compare_models(session, ws, period)).accuracy or {}
        state = await session.get_one(SimState, ws.id)
        for model in ALL_MODELS:
            planner = await load_planner(session, ws, model)
            plan = make_plan(planner, await load_judge(session, ws, model, planner), None, {})
            factors = {c: spend / planner.now[c] for c, spend in plan.spend.items()}
            now, then = compare_budgets(state, factors, 28)
            earned = float(then.revenue.sum() - now.revenue.sum()) - (then.spend - now.spend)
            plans[model] = plan.claimed, earned / 28
        for test in await session.scalars(select(Experiment).order_by(Experiment.start_day)):
            r = test.result or {}
            if not r.get("final") or "iroasLow" not in r:
                continue
            held = r["iroasLow"] <= r["trueRoas"] <= r["iroasHigh"]
            tests.append(
                f"{test.channel}: ROAS {r['iroas']:.2f} [{r['iroasLow']:.2f}, {r['iroasHigh']:.2f}], "
                f"truth {r['trueRoas']:.2f}, {'held' if held else 'MISSED'}"
            )
    return accuracy, plans, tests


async def main(shops: int, persons: int, weeks: int) -> None:
    folder = tempfile.mkdtemp(prefix="nisba-evaluate-")
    settings = Settings(
        embedded_pg_dir=folder,
        database_url=None,
        sim_persons=persons,
        seed_weeks=weeks,
        log_level="ERROR",
    )
    configure_logging("ERROR", json=False)
    urls = await asyncio.to_thread(resolve_database_url, settings)
    await asyncio.to_thread(upgrade_to_head, urls.sqlalchemy)
    db = Database(urls, pool_size=5, max_overflow=5)
    market = LiveMarket(db, settings, RealtimeHub(urls.asyncpg))
    scores: dict[str, list[float]] = defaultdict(list)
    claimed: dict[str, list[float]] = defaultdict(list)
    earned: dict[str, list[float]] = defaultdict(list)
    held: list[bool] = []
    tables = ", ".join(t.name for t in Base.metadata.sorted_tables)
    try:
        for shop in range(shops):
            started = time.perf_counter()
            async with db.engine.begin() as conn:
                await conn.execute(text(f"TRUNCATE {tables} RESTART IDENTITY CASCADE"))
            await seed(db, settings, market, SeedStatus(), random_seed=SEED + shop)
            accuracy, plans, tests = await measure(db)
            print(
                f"\nShop {shop + 1} of {shops} ({time.perf_counter() - started:.0f} s)", flush=True
            )
            for model in ALL_MODELS:
                scores[model].append(accuracy[model])
                claimed[model].append(plans[model][0])
                earned[model].append(plans[model][1])
                print(
                    f"  {model:16} right {accuracy[model]:6.1%}   plan claims {plans[model][0]:7,.0f}"
                    f" a day, really {plans[model][1]:7,.0f}"
                )
            for line in tests:
                held.append(line.endswith("held"))
                print(f"  {line}", flush=True)
    finally:
        await db.dispose()
        shutil.rmtree(folder, ignore_errors=True)

    print(f"\nAverage of {shops} shops: share of revenue given to the right channel (worst to best")
    print("shop), and the plan's extra revenue a day as claimed and as it really came")
    for model in ALL_MODELS:
        s, c, e = scores[model], claimed[model], earned[model]
        print(
            f"  {model:16} {sum(s) / len(s):6.1%} ({min(s):.1%} to {max(s):.1%})"
            f"   {sum(c) / len(c):7,.0f}   {sum(e) / len(e):7,.0f} ({min(e):,.0f} to {max(e):,.0f})"
        )
    if held:
        print(f"  {sum(held)} of {len(held)} intervals of the experiments held the truth")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare the models with the truth")
    parser.add_argument("--shops", type=int, default=5)
    parser.add_argument("--persons", type=int, default=60_000)
    parser.add_argument("--weeks", type=int, default=24)
    given = parser.parse_args()
    asyncio.run(main(given.shops, given.persons, given.weeks))
