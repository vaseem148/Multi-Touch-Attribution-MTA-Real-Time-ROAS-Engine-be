"""Run Alembic migrations programmatically (used at startup and by the test suite)."""

from pathlib import Path

from alembic import command
from alembic.config import Config

ROOT = Path(__file__).resolve().parents[2]


def alembic_config(sqlalchemy_url: str) -> Config:
    config = Config(str(ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(ROOT / "migrations"))
    config.attributes["sqlalchemy_url"] = sqlalchemy_url
    config.attributes["skip_logging_config"] = True
    return config


def upgrade_to_head(sqlalchemy_url: str) -> None:
    """Blocking: call it with `asyncio.to_thread` from async code (env.py runs its own loop)."""
    command.upgrade(alembic_config(sqlalchemy_url), "head")
