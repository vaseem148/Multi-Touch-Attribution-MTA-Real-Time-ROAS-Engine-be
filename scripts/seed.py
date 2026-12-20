"""Create the demo shop without starting the API.

    uv run python scripts/seed.py            # only if the database is empty
    uv run python scripts/seed.py --reset    # delete the demo shop and build it again

Uses DATABASE_URL, or the embedded PostgreSQL when it is unset. Building 24 weeks of history takes
about three minutes of a laptop's processor, and far longer on a small free server: fill a hosted
database from your own machine before the first deploy. `--reset` removes the simulated shop and the
demo accounts, never a real shop.
"""

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run as `python scripts/x.py`

from app.core.config import get_settings
from app.core.db import Database, resolve_database_url
from app.core.logging import configure_logging
from app.core.migrate import upgrade_to_head
from app.core.realtime import RealtimeHub
from app.seed.runner import remove_demo, seed_if_empty
from app.seed.status import SeedStatus
from app.sim.live import LiveMarket


async def show(status: SeedStatus) -> None:
    last = ""
    while True:
        if status.step != last:
            last = status.step
            print(f"  {status.percent:3d}%  {last or 'done'}", flush=True)
        await asyncio.sleep(0.2)


async def main(reset: bool) -> int:
    settings = get_settings()
    configure_logging(settings.log_level, json=False)
    urls = await asyncio.to_thread(resolve_database_url, settings)
    await asyncio.to_thread(upgrade_to_head, urls.sqlalchemy)
    db = Database(urls, pool_size=settings.db_pool_size, max_overflow=settings.db_max_overflow)
    status = SeedStatus()
    progress = asyncio.create_task(show(status))
    try:
        if reset and await remove_demo(db):
            print("Removed the old demo shop.")
        market = LiveMarket(db, settings, RealtimeHub(urls.asyncpg))
        await seed_if_empty(db, settings, market, status)
        built = status.percent == 100 and progress.done() is False
    finally:
        progress.cancel()
        await db.dispose()
    print("The demo shop is ready: owner@nisba.demo / Demo@123" if built else "Nothing to do.")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create the Nisba demo shop")
    parser.add_argument("--reset", action="store_true", help="delete the demo shop first")
    sys.exit(asyncio.run(main(parser.parse_args().reset)))
