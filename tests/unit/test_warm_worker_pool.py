import asyncio
import sys

import pytest

from google_meridian_mcp_server.execution.warm_worker_pool import WarmWorkerPool

FAKE_WORKER = """
import sys, json, time, os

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
    
    with open(resp_path, "w") as f:
        json.dump({"ok": True, "result": {"worker_pid": os.getpid(), "model_id": model_id}}, f)
        
    rc = 0
    call_count += 1
    
    rss_mib = int(os.environ.get("FAKE_CALL_RSS_MIB", "100"))
    if call_count > 1 and os.environ.get("FAKE_CALL_RSS_MIB_INC"):
        rss_mib += int(os.environ.get("FAKE_CALL_RSS_MIB_INC")) * (call_count - 1)
        
    sys.stdout.write(json.dumps({"ok": True, "rc": rc, "rss_mib": rss_mib, "models": [model_id]}) + "\\n")
    sys.stdout.flush()
"""


@pytest.fixture
def fake_pool_factory(tmp_path):
    pools = []

    async def factory(**kwargs):
        kwargs.setdefault("run_timeout", 5.0)
        kwargs.setdefault("workdir_root", tmp_path)
        kwargs.setdefault("worker_argv_prefix", [sys.executable, "-c", FAKE_WORKER])
        pool = WarmWorkerPool(**kwargs)
        pools.append(pool)
        return pool

    yield factory

    async def cleanup():
        for pool in pools:
            await pool.shutdown()

    asyncio.run(cleanup())


@pytest.mark.asyncio
async def test_prewarm_is_non_blocking_and_reused_by_first_call(fake_pool_factory):
    pool = await fake_pool_factory(prewarm=True, pool_size=2)
    pool.start_prewarm()
    # Wait a bit to ensure it boots
    await asyncio.sleep(0.1)

    res = await pool.run("op", "model-a", {})
    assert "worker_pid" in res
    assert pool.total_spawns == 1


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
async def test_prewarm_boot_failure_releases_slot_and_does_not_hang(fake_pool_factory):
    pool = await fake_pool_factory(prewarm=True, pool_size=2)
    pool._env_base["FAKE_BOOT_FAIL"] = "1"
    pool.start_prewarm()
    await asyncio.sleep(0.1)

    # Pre-warm failed, first run should spawn a new one and succeed if we override env.
    pool._env_base["FAKE_BOOT_FAIL"] = "0"

    await pool.run("op", "model-a", {})

    assert pool.total_spawns == 2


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

    orig_write_text = Path.write_text

    intercepted_req = None

    def mock_write_text(self, data, encoding=None, errors=None):
        nonlocal intercepted_req
        if self.name == "req.json":
            intercepted_req = json.loads(data)
        return orig_write_text(self, data, encoding=encoding, errors=errors)

    with mock.patch("pathlib.Path.write_text", new=mock_write_text):
        await pool.run("op", "model-with-entry", {}, catalog_entry=entry)

    assert intercepted_req is not None
    assert "catalog_entry" in intercepted_req
    assert intercepted_req["catalog_entry"]["model_id"] == "model-with-entry"

    intercepted_req = None
    with mock.patch("pathlib.Path.write_text", new=mock_write_text):
        await pool.run("op", "model-without-entry", {})

    assert intercepted_req is not None
    assert "catalog_entry" not in intercepted_req
