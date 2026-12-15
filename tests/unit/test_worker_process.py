"""Unit tests for WorkerProcessHandle (off-loop orjson IPC, shielded spawn, teardown, drain)."""

from __future__ import annotations

import asyncio
import datetime
import logging
import os
import sys
import threading

import pytest

from google_meridian_mcp_server.domain.errors import (
    MeridianMcpError,
    WorkerFailedError,
)
from google_meridian_mcp_server.execution.base_subprocess import orjson_dumps_bytes
from google_meridian_mcp_server.execution.worker_process import WorkerProcessHandle


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


@pytest.mark.asyncio
async def test_worker_process_handle_roundtrips_orjson_off_loop(tmp_path, monkeypatch):
    main_thread = threading.get_ident()
    off_loop_calls: list[tuple[str, int]] = []
    real_to_thread = asyncio.to_thread

    async def _spy_to_thread(func, /, *args, **kwargs):
        def _wrapped(*a, **kw):
            off_loop_calls.append(
                (getattr(func, "__name__", repr(func)), threading.get_ident())
            )
            return func(*a, **kw)

        return await real_to_thread(_wrapped, *args, **kwargs)

    monkeypatch.setattr(asyncio, "to_thread", _spy_to_thread)

    class _ArrayLike:
        def tolist(self):
            return [1.5, 2.5]

    payload = {
        "operation": "get_contribution",
        "model_id": "m1",
        "params": {
            "as_of": datetime.date(2025, 1, 15),
            "raw": b"utf8-bytes",
            "vec": _ArrayLike(),
            "nan_val": float("nan"),
            "inf_val": float("inf"),
        },
    }

    handle = WorkerProcessHandle()
    workdir, req, resp = await handle.prepare_request_dir(tmp_path, payload)
    assert workdir.is_dir()
    assert req.exists()
    assert resp == workdir / "resp.json"
    logp = workdir / "log"
    logp.write_text("worker stderr tail\n", encoding="utf-8")

    # Verify orjson serialized NaN/Inf -> null, date -> ISO, bytes -> str, tolist -> list.
    resp.write_bytes(orjson_dumps_bytes({"ok": True, "result": {"echo": payload}}))
    decoded = await handle.decode_response_async(0, resp, logp)
    assert decoded["echo"]["params"] == {
        "as_of": "2025-01-15",
        "raw": "utf8-bytes",
        "vec": [1.5, 2.5],
        "nan_val": None,
        "inf_val": None,
    }

    # Verify typed error envelope reconstruction off-loop.
    resp.write_bytes(
        orjson_dumps_bytes(
            {
                "ok": False,
                "error": {
                    "error_code": "missing_model_data",
                    "message": "no media data",
                    "details": {"field": "media"},
                },
            }
        )
    )
    with pytest.raises(MeridianMcpError) as exc_info:
        await handle.decode_response_async(0, resp, logp)
    assert exc_info.value.error_code == "missing_model_data"
    assert str(exc_info.value) == "no media data"
    assert exc_info.value.details == {"field": "media"}

    # Verify malformed / unparseable response raises WorkerFailedError.
    resp.write_bytes(b"{not-valid-json")
    with pytest.raises(WorkerFailedError):
        await handle.decode_response_async(1, resp, logp)

    # Verify non-dict JSON raises WorkerFailedError cleanly.
    resp.write_bytes(b"[1, 2, 3]")
    with pytest.raises(WorkerFailedError):
        await handle.decode_response_async(1, resp, logp)

    # Verify off-loop tail_log_async and cleanup_dir_async.
    tail = await handle.tail_log_async(logp)
    assert "worker stderr tail" in tail

    await handle.cleanup_dir_async(workdir)
    assert not workdir.exists()

    # Every IPC/fs call ran via asyncio.to_thread on a non-event-loop worker thread.
    assert len(off_loop_calls) >= 6
    assert all(tid != main_thread for _, tid in off_loop_calls)


@pytest.mark.asyncio
async def test_spawn_cancellation_kills_late_subprocess_and_runs_cleanup(monkeypatch):
    handle = WorkerProcessHandle()
    spawn_started = asyncio.Event()
    allow_spawn = asyncio.Event()
    late_pid: list[int] = []
    cleanup_called = asyncio.Event()

    real_create = asyncio.create_subprocess_exec

    async def _delayed_create(*args, **kwargs):
        spawn_started.set()
        await allow_spawn.wait()
        proc = await real_create(*args, **kwargs)
        late_pid.append(proc.pid)
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _delayed_create)

    caller = asyncio.create_task(
        handle.spawn(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            dict(os.environ),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            on_cancel_cleanup=cleanup_called.set,
        )
    )
    await spawn_started.wait()
    assert handle.pending_spawns

    caller.cancel()
    with pytest.raises(asyncio.CancelledError):
        await caller

    # Now let the shielded spawn finish after the caller was already cancelled.
    allow_spawn.set()
    await asyncio.wait_for(cleanup_called.wait(), timeout=3.0)
    await handle.drain()

    assert late_pid, "expected late subprocess to have spawned"
    assert not _pid_alive(late_pid[0])
    assert not handle.pending_spawns
    assert not handle.cleanup_tasks


@pytest.mark.asyncio
async def test_terminate_sigkills_process_group():
    handle = WorkerProcessHandle()
    proc = await handle.spawn(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        dict(os.environ),
        stdin=None,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
    )
    assert _pid_alive(proc.pid)

    await handle.terminate(proc, graceful_timeout=0.0)
    assert not _pid_alive(proc.pid)
    assert proc.returncode is not None


@pytest.mark.asyncio
async def test_drain_tasks_drains_and_warns_on_cap(caplog):
    completed = []

    async def _work(item: int) -> None:
        await asyncio.sleep(0.01)
        completed.append(item)

    tasks: set[asyncio.Task[None]] = set()
    for i in range(3):
        t = asyncio.create_task(_work(i))
        tasks.add(t)
        t.add_done_callback(tasks.discard)

    await WorkerProcessHandle.drain_tasks(tasks, max_rounds=20)
    assert sorted(completed) == [0, 1, 2]
    assert not tasks

    # Verify cap warning when a stuck task never finishes.
    class _StuckTask:
        def done(self):
            return False

        def cancel(self):
            return True

        def __await__(self):
            return iter(())

    stuck = {_StuckTask()}
    logger = logging.getLogger("test.drain_tasks")
    with caplog.at_level(logging.WARNING, logger="test.drain_tasks"):
        await WorkerProcessHandle.drain_tasks(
            stuck, max_rounds=2, cancel=True, logger=logger
        )
    assert any("iteration cap" in rec.getMessage() for rec in caplog.records)
