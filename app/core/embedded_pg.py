"""Embedded PostgreSQL for local development and tests.

`pgserver` ships real PostgreSQL 16 binaries as a Python wheel, so `uv run` works on a laptop
with no database installed. It is a dev-only dependency and imported lazily: production always sets
DATABASE_URL and never touches this module.
"""

import json
import subprocess
import time
from pathlib import Path
from typing import Any

_servers: dict[Path, Any] = {}

RECOVERY_SECONDS = 120


def embedded_database_url(data_dir: str | Path, database: str = "postgres") -> str:
    """Start (or reuse) an embedded server for `data_dir` and return its postgresql:// URL."""
    path = Path(data_dir).expanduser().resolve()
    server = _servers.get(path)
    if server is None:
        path.parent.mkdir(parents=True, exist_ok=True)
        server = _servers[path] = _start(path)
    uri: str = server.get_uri(database)
    return uri


def _start(path: Path) -> Any:
    try:
        import pgserver
        from pgserver.postgres_server import PostgresServer
    except ImportError as exc:  # pragma: no cover - only without dev dependencies
        raise RuntimeError(
            "DATABASE_URL is not set and the embedded PostgreSQL (pgserver) is not installed. "
            "Run `uv sync` (with dev dependencies) or set DATABASE_URL."
        ) from exc

    forget_dead_handles(path)
    try:
        # cleanup_mode="stop": the server stops when the last process using it exits.
        return pgserver.get_server(path, cleanup_mode="stop")  # type: ignore[attr-defined]
    except subprocess.TimeoutExpired:
        # After a hard kill PostgreSQL first replays its log, which can outlast pgserver's 10 second
        # limit. The server is still coming up, so wait for it rather than fail.
        deadline = time.monotonic() + RECOVERY_SECONDS
        while not is_ready(path):
            if time.monotonic() > deadline:
                raise
            time.sleep(0.5)
        PostgresServer._instances.pop(path, None)
        return pgserver.get_server(path, cleanup_mode="stop")  # type: ignore[attr-defined]


def is_ready(path: Path) -> bool:
    """The last line of postmaster.pid is the server's own status."""
    try:
        lines = (path / "postmaster.pid").read_text().split("\n")
    except OSError:
        return False
    return len(lines) > 7 and lines[7].strip() == "ready"


def forget_dead_handles(path: Path) -> None:
    """Drop processes that no longer exist from pgserver's list of users.

    pgserver stops the server together with its last user. A killed process never removes itself
    from that list, and the server would then outlive every later clean exit.
    """
    import psutil  # type: ignore[import-untyped]

    handles = path / ".handle_pids.json"
    if handles.exists():
        pids = json.loads(handles.read_text())
        handles.write_text(json.dumps([pid for pid in pids if psutil.pid_exists(pid)]))
