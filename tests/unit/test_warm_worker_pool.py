import asyncio
import logging
import os
import signal
import sys

import pytest

from google_meridian_mcp_server.domain.errors import (
    MeridianMcpError,
    WorkerFailedError,
    WorkerTimeoutError,
)
from google_meridian_mcp_server.execution.warm_worker_pool import WarmWorkerPool

FAKE_WORKER = """
import sys, json, time, os

sys.stderr.write(f"WORKER_START pid={os.getpid()}\\n")
sys.stderr.flush()

if os.environ.get("FAKE_BOOT_HANG") == "1":
    time.sleep(30)

delay = float(os.environ.get("FAKE_BOOT_DELAY", "0.0"))
if delay > 0:
    time.sleep(delay)
if os.environ.get("FAKE_BOOT_FAIL") == "1":
    sys.exit(1)

rss_mib = int(os.environ.get("FAKE_BOOT_RSS_MIB", "100"))
sys.stdout.write(json.dumps({"ready": True, "pid": os.getpid(), "rss_mib": rss_mib}) + "\\n")
sys.stdout.flush()

call_count = 0
while True:
    line = sys.stdin.readline()
    if not line:
        break
    req_msg = json.loads(line)
    req_path = req_msg["req"]
    resp_path = req_msg["resp"]

    with open(req_path, "r") as f:
        req_data = json.load(f)

    model_id = req_data.get("model_id")
    params = req_data.get("params") or {}

    if params.get("crash"):
        sys.stderr.write(f"WORKER_CRASH pid={os.getpid()}\\n")
        sys.stderr.flush()
        os._exit(1)

    if params.get("sleep"):
        sys.stderr.write(f"WORKER_SLEEP pid={os.getpid()}\\n")
        sys.stderr.flush()
        time.sleep(float(params["sleep"]))

    rc = 0
    if params.get("domain_error"):
        resp_payload = {
            "ok": False,
            "error": {
                "error_code": "invalid_filters",
                "message": "bad filter",
                "details": {},
            },
        }
    elif params.get("internal_error"):
        rc = 1
        resp_payload = {
            "ok": False,
            "error": {
                "error_code": "internal_error",
                "message": "boom",
                "details": {},
            },
        }
    else:
        resp_payload = {
            "ok": True,
            "result": {"worker_pid": os.getpid(), "model_id": model_id},
        }

    with open(resp_path, "w") as f:
        json.dump(resp_payload, f)

    call_count += 1

    rss_mib = int(os.environ.get("FAKE_CALL_RSS_MIB", "100"))
    if call_count > 1 and os.environ.get("FAKE_CALL_RSS_MIB_INC"):
        rss_mib += int(os.environ.get("FAKE_CALL_RSS_MIB_INC")) * (call_count - 1)

    sys.stdout.write(json.dumps({"ok": True, "rc": rc, "rss_mib": rss_mib, "models": [model_id]}) + "\\n")
    sys.stdout.flush()
"""


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


@pytest.fixture
async def fake_pool_factory(tmp_path):
    pools = []

    async def factory(**kwargs):
        kwargs.setdefault("run_timeout", 5.0)
        kwargs.setdefault("workdir_root", tmp_path)
        kwargs.setdefault("worker_argv_prefix", [sys.executable, "-c", FAKE_WORKER])
        pool = WarmWorkerPool(**kwargs)
        pools.append(pool)
        return pool

    yield factory

    for pool in pools:
        await pool.shutdown()


@pytest.mark.asyncio
async def test_prewarm_is_non_blocking_and_reused_by_first_call(fake_pool_factory):
    pool = await fake_pool_factory(prewarm=True, pool_size=2)
    pool.start_prewarm()
    # Wait until both prewarm workers have finished booting.
    for _ in range(100):
        if len(pool._idle_slots) == 2 and all(
            s.boot_future.done() for s in pool._idle_slots
        ):
            break
        await asyncio.sleep(0.02)

    res = await pool.run("op", "model-a", {})
    assert "worker_pid" in res
    assert pool.total_spawns == 2


@pytest.mark.asyncio
async def test_concurrent_callers_during_prewarm_respect_pool_size(fake_pool_factory):
    pool = await fake_pool_factory(
        prewarm=True, pool_size=2, env_base={"FAKE_BOOT_DELAY": "0.15"}
    )
    pool.start_prewarm()

    t1 = asyncio.create_task(pool.run("op", "model-a", {}))
    t2 = asyncio.create_task(pool.run("op", "model-b", {}))

    res1, res2 = await asyncio.gather(t1, t2)
    assert pool.total_spawns <= 2
    assert res1["worker_pid"] != 0


@pytest.mark.asyncio
async def test_prewarm_boot_failure_releases_slot_and_does_not_hang(
    fake_pool_factory, caplog
):
    pool = await fake_pool_factory(prewarm=True, pool_size=2)
    pool._env_base["FAKE_BOOT_FAIL"] = "1"
    with caplog.at_level(
        logging.WARNING,
        logger="google_meridian_mcp_server.execution.warm_worker_pool",
    ):
        pool.start_prewarm()
        for _ in range(100):
            if (
                pool.total_spawns == 2
                and not pool._slots
                and not pool._boot_tasks
                and pool._reserved_slots == 0
            ):
                break
            await asyncio.sleep(0.02)

    assert any(
        r.levelno == logging.WARNING
        and "analysis worker failed during boot" in r.message
        and "WORKER_START pid=" in r.message
        for r in caplog.records
    )

    # Pre-warm failed for both slots; first run should spawn a new one and succeed.
    pool._env_base["FAKE_BOOT_FAIL"] = "0"

    await pool.run("op", "model-a", {})

    assert pool.total_spawns == 3


@pytest.mark.asyncio
async def test_concurrency_cap_and_reuse(fake_pool_factory):
    pool = await fake_pool_factory(
        prewarm=False, pool_size=2, env_base={"FAKE_BOOT_DELAY": "0.1"}
    )
    tasks = [asyncio.create_task(pool.run("op", f"m-{i}", {})) for i in range(6)]
    results = await asyncio.gather(*tasks)

    pids = {r["worker_pid"] for r in results}
    assert len(pids) <= 2
    assert pool.total_spawns <= 2


@pytest.mark.asyncio
async def test_model_affinity_prefers_worker_holding_model(fake_pool_factory):
    pool = await fake_pool_factory(prewarm=False, pool_size=2)

    # Warm up two workers with different models concurrently
    t1 = asyncio.create_task(pool.run("op", "model-a", {}))
    t2 = asyncio.create_task(pool.run("op", "model-b", {}))
    res_a1, res_b1 = await asyncio.gather(t1, t2)

    pid_a = res_a1["worker_pid"]
    pid_b = res_b1["worker_pid"]
    assert pid_a != pid_b

    # Run a again, should hit pid_a
    res_a2 = await pool.run("op", "model-a", {})
    assert res_a2["worker_pid"] == pid_a

    # Run b again, should hit pid_b
    res_b2 = await pool.run("op", "model-b", {})
    assert res_b2["worker_pid"] == pid_b


@pytest.mark.asyncio
async def test_recycles_worker_after_max_calls(fake_pool_factory):
    pool = await fake_pool_factory(prewarm=False, pool_size=2, max_calls=2)

    res1 = await pool.run("op", "model-a", {})
    pid1 = res1["worker_pid"]

    res2 = await pool.run("op", "model-a", {})
    assert res2["worker_pid"] == pid1

    res3 = await pool.run("op", "model-a", {})
    assert res3["worker_pid"] != pid1
    assert pool.total_spawns == 2


@pytest.mark.asyncio
async def test_recycles_worker_when_rss_exceeds_threshold(fake_pool_factory):
    pool = await fake_pool_factory(
        prewarm=False,
        pool_size=2,
        max_rss_mib=2048,
        env_base={"FAKE_CALL_RSS_MIB": "1000", "FAKE_CALL_RSS_MIB_INC": "1500"},
    )

    res1 = await pool.run("op", "model-a", {})
    pid1 = res1["worker_pid"]

    # Call 2 returns rss_mib 2500, which exceeds max_rss_mib, so it should be recycled after call 2
    res2 = await pool.run("op", "model-a", {})
    assert res2["worker_pid"] == pid1

    # Call 3 should hit a new worker
    res3 = await pool.run("op", "model-a", {})
    assert res3["worker_pid"] != pid1
    assert pool.total_spawns == 2


@pytest.mark.asyncio
async def test_run_forwards_catalog_entry_if_provided(fake_pool_factory):
    pool = await fake_pool_factory(prewarm=False, pool_size=1)

    from google_meridian_mcp_server.domain.models import (
        ModelCatalogEntry,
    )

    entry = ModelCatalogEntry(
        model_id="model-with-entry",
        display_name="Test Model",
        source_backend="test",
        source_path="/fake",
        model_format="test",
    )

    # We will read req.json from within the fake worker, we can just intercept it there.
    # The FAKE_WORKER just reads stdin, writes ok... actually FAKE_WORKER doesn't verify req content.
    # But wait, we can't easily assert the file contents from FAKE_WORKER without changing it.
    # Let's just mock write_text instead... wait, workdir is created inside.
    # We can patch pathlib.Path.write_text to intercept it.

    import json
    from pathlib import Path
    from unittest import mock

    orig_write_bytes = Path.write_bytes

    intercepted_req = None

    def mock_write_bytes(self, data):
        nonlocal intercepted_req
        if self.name == "req.json":
            intercepted_req = json.loads(data)
        return orig_write_bytes(self, data)

    with mock.patch("pathlib.Path.write_bytes", new=mock_write_bytes):
        await pool.run("op", "model-with-entry", {}, catalog_entry=entry)

    assert intercepted_req is not None
    assert "catalog_entry" in intercepted_req
    assert intercepted_req["catalog_entry"]["model_id"] == "model-with-entry"

    intercepted_req = None
    with mock.patch("pathlib.Path.write_bytes", new=mock_write_bytes):
        await pool.run("op", "model-without-entry", {})

    assert intercepted_req is not None
    assert "catalog_entry" not in intercepted_req


@pytest.mark.asyncio
async def test_boot_timeout_kills_hanging_worker_and_releases_slot(
    fake_pool_factory, tmp_path, caplog
):
    pool = await fake_pool_factory(
        prewarm=False,
        pool_size=1,
        run_timeout=0.2,
        env_base={"FAKE_BOOT_HANG": "1"},
    )

    with caplog.at_level(
        logging.WARNING,
        logger="google_meridian_mcp_server.execution.warm_worker_pool",
    ):
        with pytest.raises(WorkerTimeoutError):
            await pool.run("op", "model-a", {})

    # Extract hanging worker PID from its stderr log and confirm it was killed & reaped.
    logs = list(tmp_path.glob("worker-*.log"))
    assert logs, "expected worker log to exist"
    log_text = logs[0].read_text(encoding="utf-8")
    assert "WORKER_START pid=" in log_text
    hanging_pid = int(log_text.split("WORKER_START pid=")[1].splitlines()[0])
    assert not _pid_alive(hanging_pid)

    assert any(
        r.levelno == logging.WARNING
        and "analysis worker failed during boot" in r.message
        and f"WORKER_START pid={hanging_pid}" in r.message
        for r in caplog.records
    )

    # Pool slot must have been released so a subsequent call succeeds.
    pool._env_base["FAKE_BOOT_HANG"] = "0"
    res = await pool.run("op", "model-a", {})
    assert res["worker_pid"] != hanging_pid
    assert pool.total_spawns == 2


@pytest.mark.asyncio
async def test_timeout_kills_only_timed_out_worker_and_retains_workdir(
    fake_pool_factory, tmp_path
):
    pool = await fake_pool_factory(prewarm=False, pool_size=2, run_timeout=0.25)

    # Warm up two workers so we know both PIDs ahead of time.
    r1, r2 = await asyncio.gather(
        pool.run("op", "model-a", {"sleep": 0.05}),
        pool.run("op", "model-b", {"sleep": 0.05}),
    )
    pid_a = r1["worker_pid"]
    pid_b = r2["worker_pid"]
    assert pid_a != pid_b

    # Slow call on model-a (affinity -> pid_a) times out; fast call on model-b succeeds.
    slow_task = asyncio.create_task(pool.run("op", "model-a", {"sleep": 5.0}))
    fast_task = asyncio.create_task(pool.run("op", "model-b", {"sleep": 0.05}))

    fast_res = await fast_task
    assert fast_res["worker_pid"] == pid_b

    with pytest.raises(WorkerTimeoutError):
        await slow_task

    assert not _pid_alive(pid_a)
    assert _pid_alive(pid_b)

    # Timed-out call's workdir (containing req.json) and worker log must be retained.
    retained_dirs = [p for p in tmp_path.iterdir() if p.is_dir()]
    assert len(retained_dirs) == 1
    assert (retained_dirs[0] / "req.json").exists()

    logs = list(tmp_path.glob("worker-*.log"))
    assert any(
        f"WORKER_SLEEP pid={pid_a}" in p.read_text(encoding="utf-8") for p in logs
    )


@pytest.mark.asyncio
async def test_cancellation_kills_worker_and_releases_pool_slot(
    fake_pool_factory, tmp_path
):
    pool = await fake_pool_factory(prewarm=False, pool_size=1, run_timeout=5.0)

    # Prime worker so we know its PID.
    res1 = await pool.run("op", "model-a", {})
    pid1 = res1["worker_pid"]

    # Launch a long-running call and cancel it while in flight.
    in_flight = asyncio.create_task(pool.run("op", "model-a", {"sleep": 5.0}))
    await asyncio.sleep(0.08)
    in_flight.cancel()
    with pytest.raises(asyncio.CancelledError):
        await in_flight

    assert not _pid_alive(pid1)

    # Cancelled call's workdir (with req.json) and worker log must be retained on disk.
    retained_dirs = [p for p in tmp_path.iterdir() if p.is_dir()]
    assert len(retained_dirs) == 1
    assert (retained_dirs[0] / "req.json").exists()

    logs = list(tmp_path.glob("worker-*.log"))
    assert any(
        f"WORKER_SLEEP pid={pid1}" in p.read_text(encoding="utf-8") for p in logs
    )

    # Slot must be released so a subsequent call succeeds on a fresh worker.
    res2 = await asyncio.wait_for(pool.run("op", "model-a", {}), timeout=2.0)
    assert res2["worker_pid"] != pid1
    assert pool.total_spawns == 2


@pytest.mark.asyncio
async def test_dead_idle_worker_retries_once_transparently(fake_pool_factory):
    pool = await fake_pool_factory(prewarm=False, pool_size=1, run_timeout=5.0)

    res1 = await pool.run("op", "model-a", {})
    pid1 = res1["worker_pid"]
    assert pool.total_spawns == 1

    # Externally SIGKILL the idle worker.
    os.kill(pid1, signal.SIGKILL)
    await asyncio.sleep(0.05)

    # Next call must detect the dead idle worker, discard it, spawn a fresh one, and succeed.
    res2 = await pool.run("op", "model-a", {})
    assert res2["worker_pid"] != pid1
    assert pool.total_spawns == 2


@pytest.mark.asyncio
async def test_mid_call_crash_raises_worker_failed_without_retry(
    fake_pool_factory, tmp_path
):
    pool = await fake_pool_factory(prewarm=False, pool_size=1, run_timeout=5.0)

    with pytest.raises(WorkerFailedError):
        await pool.run("op", "model-a", {"crash": True})

    # Must NOT retry on mid-call crash.
    assert pool.total_spawns == 1

    # Workdir must be retained for postmortem.
    retained_dirs = [p for p in tmp_path.iterdir() if p.is_dir()]
    assert len(retained_dirs) == 1
    assert (retained_dirs[0] / "req.json").exists()


@pytest.mark.asyncio
async def test_domain_error_reuses_worker_while_internal_error_recycles_it(
    fake_pool_factory, tmp_path
):
    pool = await fake_pool_factory(prewarm=False, pool_size=1, run_timeout=5.0)

    res1 = await pool.run("op", "model-a", {})
    pid1 = res1["worker_pid"]

    # Domain error (rc == 0): raises MeridianMcpError, reuses worker, cleans workdir.
    with pytest.raises(MeridianMcpError) as exc_domain:
        await pool.run("op", "model-a", {"domain_error": True})
    assert exc_domain.value.error_code == "invalid_filters"
    assert [p for p in tmp_path.iterdir() if p.is_dir()] == []

    res2 = await pool.run("op", "model-a", {})
    assert res2["worker_pid"] == pid1
    assert pool.total_spawns == 1

    # Internal error (rc == 1): raises MeridianMcpError, retires worker, retains workdir.
    with pytest.raises(MeridianMcpError) as exc_internal:
        await pool.run("op", "model-a", {"internal_error": True})
    assert exc_internal.value.error_code == "internal_error"
    assert not _pid_alive(pid1)

    retained_dirs = [p for p in tmp_path.iterdir() if p.is_dir()]
    assert len(retained_dirs) == 1
    assert (retained_dirs[0] / "req.json").exists()

    # Next call spawns a fresh worker.
    res3 = await pool.run("op", "model-a", {})
    assert res3["worker_pid"] != pid1
    assert pool.total_spawns == 2


@pytest.mark.asyncio
async def test_shutdown_drains_prewarm_idle_and_busy_workers(
    fake_pool_factory, tmp_path
):
    # Part 1: shutdown drains an in-flight pre-warm worker cleanly.
    prewarm_dir = tmp_path / "prewarm"
    prewarm_pool = await fake_pool_factory(
        prewarm=True,
        pool_size=1,
        run_timeout=5.0,
        workdir_root=prewarm_dir,
        env_base={"FAKE_BOOT_HANG": "1"},
    )
    prewarm_pool.start_prewarm()
    await asyncio.sleep(0.08)
    await prewarm_pool.shutdown()

    prewarm_logs = list(prewarm_dir.glob("worker-*.log"))
    if prewarm_logs:
        text = prewarm_logs[0].read_text(encoding="utf-8")
        if "WORKER_START pid=" in text:
            prewarm_pid = int(text.split("WORKER_START pid=")[1].splitlines()[0])
            assert not _pid_alive(prewarm_pid)

    # Part 2: shutdown drains both an idle worker and an in-flight busy worker.
    pool = await fake_pool_factory(prewarm=True, pool_size=2, run_timeout=5.0)
    pool.start_prewarm()

    # Warm up two workers: one will stay idle, one will run an in-flight slow call.
    r1, r2 = await asyncio.gather(
        pool.run("op", "model-a", {"sleep": 0.05}),
        pool.run("op", "model-b", {"sleep": 0.05}),
    )
    pid_idle = r1["worker_pid"]
    pid_busy = r2["worker_pid"]
    assert pid_idle != pid_busy
    assert _pid_alive(pid_idle)
    assert _pid_alive(pid_busy)

    # Start an in-flight call on model-b (pid_busy), leaving pid_idle in idle pool.
    busy_task = asyncio.create_task(pool.run("op", "model-b", {"sleep": 5.0}))
    await asyncio.sleep(0.08)

    await pool.shutdown()

    # Both idle and busy worker PIDs must be dead and reaped (zero orphaned PIDs).
    assert not _pid_alive(pid_idle)
    assert not _pid_alive(pid_busy)

    # In-flight task must settle cleanly (not hang).
    with pytest.raises((WorkerFailedError, asyncio.CancelledError)):
        await asyncio.wait_for(busy_task, timeout=1.0)


@pytest.mark.asyncio
async def test_pre_send_serialization_error_does_not_leak_pool_slot(fake_pool_factory):
    pool = await fake_pool_factory(prewarm=False, pool_size=1, run_timeout=5.0)

    with pytest.raises(TypeError):
        await pool.run("op", "model-a", {"bad": object()})

    # The slot must be returned cleanly so a subsequent call succeeds without hanging.
    res = await asyncio.wait_for(pool.run("op", "model-a", {}), timeout=2.0)
    assert "worker_pid" in res
    assert pool.total_spawns == 1


@pytest.mark.asyncio
async def test_prewarm_spawns_all_pool_size_slots_in_parallel(fake_pool_factory):
    pool = await fake_pool_factory(
        prewarm=True,
        pool_size=2,
        env_base={"FAKE_BOOT_DELAY": "0.15"},
    )
    t0 = asyncio.get_running_loop().time()
    pool.start_prewarm()

    # Wait until both slots are idle and finished booting (no run() called yet).
    for _ in range(100):
        if len(pool._idle_slots) == 2 and all(
            s.boot_future.done() for s in pool._idle_slots
        ):
            break
        await asyncio.sleep(0.02)

    elapsed = asyncio.get_running_loop().time() - t0
    assert pool.total_spawns == 2
    assert len(pool._idle_slots) == 2
    assert all(
        s.boot_future.done() and not s.boot_future.cancelled() for s in pool._idle_slots
    )
    # Two 0.15s boots in parallel should complete well under serial + overhead.
    assert elapsed < 1.5


@pytest.mark.asyncio
async def test_acquire_slot_spawns_outside_condition_lock(
    fake_pool_factory, monkeypatch
):
    pool = await fake_pool_factory(prewarm=False, pool_size=2, run_timeout=5.0)

    # Warm slot 1 with model-a so it sits idle in the pool.
    r1 = await pool.run("op", "model-a", {})
    pid_a = r1["worker_pid"]
    assert len(pool._idle_slots) == 1

    # Intercept the next spawn (for model-b into spare capacity slot 2) so it blocks
    # until explicitly released.
    spawn_started = asyncio.Event()
    release_spawn = asyncio.Event()
    real_create = asyncio.create_subprocess_exec
    intercepted = False

    async def _slow_second_spawn(*args, **kwargs):
        nonlocal intercepted
        if not intercepted:
            intercepted = True
            spawn_started.set()
            await release_spawn.wait()
        return await real_create(*args, **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _slow_second_spawn)

    slow_task = asyncio.create_task(pool.run("op", "model-b", {}))
    await asyncio.wait_for(spawn_started.wait(), timeout=2.0)

    # While slot 2 is mid-spawn, a concurrent call targeting idle slot 1 must complete
    # immediately without waiting for slot 2's spawn.
    fast_res = await asyncio.wait_for(pool.run("op", "model-a", {}), timeout=1.0)
    assert fast_res["worker_pid"] == pid_a
    assert not slow_task.done()

    # Now release slot 2's spawn and confirm it finishes on a distinct worker.
    release_spawn.set()
    slow_res = await asyncio.wait_for(slow_task, timeout=3.0)
    assert slow_res["worker_pid"] != pid_a
    assert pool.total_spawns == 2


@pytest.mark.asyncio
async def test_acquire_slot_prefers_affinity_then_spare_capacity_then_least_loaded_idle(
    fake_pool_factory,
):
    # Case 1 (prewarm=False, pool_size=2): spare capacity beats reusing an idle slot
    # holding another model, while affinity reuses the slot holding the same model.
    pool = await fake_pool_factory(prewarm=False, pool_size=2, run_timeout=5.0)

    r_a1 = await pool.run("op", "model-a", {})
    pid_a = r_a1["worker_pid"]
    assert pool.total_spawns == 1

    r_b1 = await pool.run("op", "model-b", {})
    pid_b = r_b1["worker_pid"]
    assert pid_b != pid_a
    assert pool.total_spawns == 2

    r_a2 = await pool.run("op", "model-a", {})
    assert r_a2["worker_pid"] == pid_a
    r_b2 = await pool.run("op", "model-b", {})
    assert r_b2["worker_pid"] == pid_b

    # Case 2 (prewarm=True, pool_size=2): with both prewarmed slots idle, requesting
    # model-b after model-a picks the empty slot 2 rather than LIFO-reusing slot 1.
    prewarm_pool = await fake_pool_factory(prewarm=True, pool_size=2, run_timeout=5.0)
    prewarm_pool.start_prewarm()
    for _ in range(100):
        if len(prewarm_pool._idle_slots) == 2 and all(
            s.boot_future.done() for s in prewarm_pool._idle_slots
        ):
            break
        await asyncio.sleep(0.02)
    assert len(prewarm_pool._idle_slots) == 2

    p_a1 = await prewarm_pool.run("op", "model-a", {})
    p_b1 = await prewarm_pool.run("op", "model-b", {})
    assert p_b1["worker_pid"] != p_a1["worker_pid"]

    p_a2 = await prewarm_pool.run("op", "model-a", {})
    assert p_a2["worker_pid"] == p_a1["worker_pid"]
    assert prewarm_pool.total_spawns == 2


@pytest.mark.asyncio
async def test_cancellation_during_lock_free_spawn_and_shutdown_during_boot_never_leak(
    fake_pool_factory, tmp_path, monkeypatch
):
    # Part 1: cancelling a caller mid-spawn releases _reserved_slots, wakes waiters,
    # and kills any late-arriving subprocess.
    pool = await fake_pool_factory(
        prewarm=False,
        pool_size=1,
        run_timeout=5.0,
        workdir_root=tmp_path / "cancel_spawn",
    )

    spawn_started = asyncio.Event()
    allow_late_spawn = asyncio.Event()
    late_pids: list[int] = []
    real_create = asyncio.create_subprocess_exec
    first_call = True

    async def _gated_first_spawn(*args, **kwargs):
        nonlocal first_call
        if first_call:
            first_call = False
            spawn_started.set()
            await allow_late_spawn.wait()
            proc = await real_create(*args, **kwargs)
            late_pids.append(proc.pid)
            return proc
        return await real_create(*args, **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _gated_first_spawn)

    caller1 = asyncio.create_task(pool.run("op", "model-a", {}))
    await asyncio.wait_for(spawn_started.wait(), timeout=2.0)
    assert pool._reserved_slots == 1

    # Queue a second caller that must wait on self._cond because pool_size=1 is reserved.
    caller2 = asyncio.create_task(pool.run("op", "model-a", {}))
    await asyncio.sleep(0.03)
    assert not caller2.done()

    # Cancel caller1 mid-spawn.
    caller1.cancel()
    with pytest.raises(asyncio.CancelledError):
        await caller1

    # caller2 must wake up and succeed without deadlock.
    res2 = await asyncio.wait_for(caller2, timeout=3.0)
    assert res2["worker_pid"] > 0
    assert pool._reserved_slots == 0

    # Let the late-arriving spawn from cancelled caller1 resolve; deferred teardown must kill it.
    allow_late_spawn.set()
    for _ in range(100):
        if late_pids and not _pid_alive(late_pids[0]) and not pool._cleanup_tasks:
            break
        await asyncio.sleep(0.02)
    assert late_pids, "expected late subprocess to have resolved"
    assert not _pid_alive(late_pids[0])

    # Restore real create_subprocess_exec for Part 2.
    monkeypatch.setattr(asyncio, "create_subprocess_exec", real_create)

    # Part 2: shutdown() while prewarm slots are mid-boot terminates every booting worker.
    prewarm_dir = tmp_path / "prewarm_boot"
    prewarm_pool = await fake_pool_factory(
        prewarm=True,
        pool_size=2,
        run_timeout=5.0,
        workdir_root=prewarm_dir,
        env_base={"FAKE_BOOT_HANG": "1"},
    )
    prewarm_pool.start_prewarm()

    def _started_pids(log_dir) -> list[int]:
        pids = []
        for p in log_dir.glob("worker-*.log"):
            text = p.read_text(encoding="utf-8")
            if "WORKER_START pid=" in text:
                pids.append(int(text.split("WORKER_START pid=")[1].splitlines()[0]))
        return pids

    for _ in range(100):
        if len(_started_pids(prewarm_dir)) == 2:
            break
        await asyncio.sleep(0.02)
    booting_pids = _started_pids(prewarm_dir)
    assert len(booting_pids) == 2

    await prewarm_pool.shutdown()
    for pid in booting_pids:
        assert not _pid_alive(pid)
    assert prewarm_pool._reserved_slots == 0
    assert prewarm_pool._slots == []
    assert prewarm_pool._idle_slots == []

    # Part 3: shutdown() while acquire callers are mid-boot cancels & terminates all workers.
    acquire_dir = tmp_path / "acquire_boot"
    acquire_pool = await fake_pool_factory(
        prewarm=False,
        pool_size=2,
        run_timeout=5.0,
        workdir_root=acquire_dir,
        env_base={"FAKE_BOOT_HANG": "1"},
    )
    req1 = asyncio.create_task(acquire_pool.run("op", "model-a", {}))
    req2 = asyncio.create_task(acquire_pool.run("op", "model-b", {}))

    for _ in range(100):
        if len(_started_pids(acquire_dir)) == 2:
            break
        await asyncio.sleep(0.02)
    acquire_pids = _started_pids(acquire_dir)
    assert len(acquire_pids) == 2

    await acquire_pool.shutdown()
    for pid in acquire_pids:
        assert not _pid_alive(pid)
    for req in (req1, req2):
        with pytest.raises((WorkerFailedError, asyncio.CancelledError)):
            await asyncio.wait_for(req, timeout=2.0)
    assert acquire_pool._reserved_slots == 0
    assert acquire_pool._slots == []


@pytest.mark.asyncio
async def test_shutdown_and_cancel_mid_log_open_never_spawn_or_leak(
    fake_pool_factory, tmp_path, monkeypatch, caplog
):
    import threading

    from google_meridian_mcp_server.execution import warm_worker_pool as wwp

    # Part 1: shutdown() while an acquire caller is blocked in _open_worker_log_sync
    # waits for _reserved_slots == 0, logs no drain-cap warning, spawns zero processes,
    # and cleans up the opened log file/fd.
    log_dir = tmp_path / "shutdown_log_open"
    pool = await fake_pool_factory(
        prewarm=False,
        pool_size=1,
        run_timeout=5.0,
        workdir_root=log_dir,
    )

    real_open_log = wwp._open_worker_log_sync
    real_create = asyncio.create_subprocess_exec
    entered_log_open = threading.Event()
    release_log_open = threading.Event()
    spawn_calls = 0

    def _blocked_open_log(root):
        entered_log_open.set()
        release_log_open.wait(timeout=5.0)
        return real_open_log(root)

    async def _counting_create(*args, **kwargs):
        nonlocal spawn_calls
        spawn_calls += 1
        return await real_create(*args, **kwargs)

    monkeypatch.setattr(wwp, "_open_worker_log_sync", _blocked_open_log)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", _counting_create)

    caller = asyncio.create_task(pool.run("op", "model-a", {}))
    for _ in range(100):
        if entered_log_open.is_set():
            break
        await asyncio.sleep(0.01)
    assert entered_log_open.is_set()
    assert pool._reserved_slots == 1

    with caplog.at_level(
        logging.WARNING,
        logger="google_meridian_mcp_server.execution.warm_worker_pool",
    ):
        shutdown_task = asyncio.create_task(pool.shutdown())
        # Give shutdown() plenty of event-loop turns; it must wait for the in-flight
        # log-open instead of spinning out on sleep(0) and returning early.
        await asyncio.sleep(0.05)
        assert not shutdown_task.done()

        release_log_open.set()
        await asyncio.wait_for(shutdown_task, timeout=3.0)

    with pytest.raises(WorkerFailedError, match="shut down"):
        await asyncio.wait_for(caller, timeout=2.0)

    assert pool._reserved_slots == 0
    assert pool._pending_log_opens == set()
    assert pool._cleanup_tasks == set()
    assert pool.total_spawns == 0
    assert spawn_calls == 0
    assert list(log_dir.glob("worker-*.log")) == []
    assert not any("iteration cap" in rec.getMessage() for rec in caplog.records)

    # Part 2: cancelling a caller mid-_open_worker_log_sync releases _reserved_slots
    # and cleans up (log_file, logp) once the background thread finishes.
    cancel_dir = tmp_path / "cancel_log_open"
    cancel_pool = await fake_pool_factory(
        prewarm=False,
        pool_size=1,
        run_timeout=5.0,
        workdir_root=cancel_dir,
    )
    entered_cancel = threading.Event()
    release_cancel = threading.Event()
    opened_files: list[tuple] = []
    first_open = True

    def _gated_cancel_open(root):
        nonlocal first_open
        if first_open:
            first_open = False
            entered_cancel.set()
            release_cancel.wait(timeout=5.0)
            pair = real_open_log(root)
            opened_files.append(pair)
            return pair
        return real_open_log(root)

    monkeypatch.setattr(wwp, "_open_worker_log_sync", _gated_cancel_open)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", real_create)

    c1 = asyncio.create_task(cancel_pool.run("op", "model-a", {}))
    for _ in range(100):
        if entered_cancel.is_set():
            break
        await asyncio.sleep(0.01)
    assert entered_cancel.is_set()
    assert cancel_pool._reserved_slots == 1

    c2 = asyncio.create_task(cancel_pool.run("op", "model-a", {}))
    await asyncio.sleep(0.02)
    assert not c2.done()

    c1.cancel()
    with pytest.raises(asyncio.CancelledError):
        await c1

    # c2 must wake up and succeed without waiting on c1's late log open.
    res = await asyncio.wait_for(c2, timeout=3.0)
    assert res["worker_pid"] > 0
    assert cancel_pool._reserved_slots == 0

    # Release c1's background log-open; deferred cleanup must close and unlink it.
    release_cancel.set()
    for _ in range(100):
        if (
            opened_files
            and opened_files[0][1].closed
            and not opened_files[0][0].exists()
            and not cancel_pool._pending_log_opens
            and not cancel_pool._cleanup_tasks
        ):
            break
        await asyncio.sleep(0.02)

    assert opened_files, "expected background log open to complete"
    late_logp, late_log_file = opened_files[0]
    assert late_log_file.closed
    assert not late_logp.exists()
