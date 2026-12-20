"""The development database helper: recovery after a killed process."""

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from app.core import embedded_pg


def pid_file(path: Path, status: str) -> None:
    lines = ["1234", str(path), "1797680673", "60648", "", "127.0.0.1", "", f"{status}   ", ""]
    (path / "postmaster.pid").write_text("\n".join(lines))


def test_ready_is_read_from_the_pid_file(tmp_path: Path) -> None:
    assert not embedded_pg.is_ready(tmp_path)
    pid_file(tmp_path, "starting")
    assert not embedded_pg.is_ready(tmp_path)
    pid_file(tmp_path, "ready")
    assert embedded_pg.is_ready(tmp_path)


def test_killed_processes_are_forgotten(tmp_path: Path) -> None:
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    handles = tmp_path / ".handle_pids.json"
    handles.write_text(json.dumps([os.getpid(), dead.pid]))
    # The exited process keeps its id while this handle is open, so release it first.
    pid = dead.pid
    del dead
    embedded_pg.forget_dead_handles(tmp_path)
    left = json.loads(handles.read_text())
    assert os.getpid() in left
    assert pid not in left


def test_slow_recovery_is_waited_for(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import pgserver

    calls: list[Path] = []
    server = object()

    def get_server(path: Path, cleanup_mode: str) -> Any:
        calls.append(path)
        if len(calls) == 1:
            pid_file(tmp_path, "ready")
            raise subprocess.TimeoutExpired("pg_ctl", 10)
        return server

    monkeypatch.setattr(pgserver, "get_server", get_server)
    assert embedded_pg._start(tmp_path) is server
    assert len(calls) == 2


def test_a_server_that_never_comes_up_still_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import pgserver

    def get_server(path: Path, cleanup_mode: str) -> Any:
        raise subprocess.TimeoutExpired("pg_ctl", 10)

    monkeypatch.setattr(pgserver, "get_server", get_server)
    monkeypatch.setattr(embedded_pg, "RECOVERY_SECONDS", 0)
    with pytest.raises(subprocess.TimeoutExpired):
        embedded_pg._start(tmp_path)
