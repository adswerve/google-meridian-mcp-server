"""Unit tests for the local warm optimization worker pool (Task 5)."""

from __future__ import annotations

import io
import json
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from google_meridian_mcp_server.config import load_config
from google_meridian_mcp_server.domain.models import RuntimeConfig
from google_meridian_mcp_server.domain.optimization import (
    OptimizationConfig,
    OptimizationRun,
    RunStatus,
)
from google_meridian_mcp_server.execution.subprocess_executor import (
    AsyncSubprocessExecutor,
)
from google_meridian_mcp_server.persistence.optimization_run_registry import (
    LocalOptimizationRunRegistry,
)

FAKE_OPT_WORKER = """\
import json
import os
import sys
import time
from pathlib import Path

if os.environ.get("FAKE_BOOT_CRASH") == "1":
    sys.stderr.write("boot crash\\n")
    sys.stderr.flush()
    sys.exit(1)

runs_root = Path(os.environ["OPTIMIZATION_RUNS_ROOT"]) / "runs"
exit_marker_dir = os.environ.get("FAKE_EXIT_MARKER_DIR")
default_rss = int(os.environ.get("FAKE_RSS_MIB", "100"))

boot = {"ready": True, "pid": os.getpid(), "rss_mib": default_rss}
sys.stdout.write(json.dumps(boot) + "\\n")
sys.stdout.flush()

loaded_models = set()

for raw_line in sys.stdin:
    line = raw_line.strip()
    if not line:
        continue
    msg = json.loads(line)
    run_id = msg["run_id"]
    run_dir = runs_root / run_id
    record = json.loads((run_dir / "record.json").read_text(encoding="utf-8"))
    model_id = record["model_id"]
    label = record.get("label", "")
    opts = json.loads(label) if label.startswith("{") else {}

    # Write RUNNING state immediately.
    (run_dir / "state.json").write_text(
        json.dumps({"run_id": run_id, "status": "running"}),
        encoding="utf-8",
    )

    if "started_file" in opts:
        Path(opts["started_file"]).write_text(str(os.getpid()), encoding="utf-8")

    if "wait_file" in opts:
        gate = Path(opts["wait_file"])
        while not gate.exists():
            time.sleep(0.01)

    if "sleep" in opts:
        time.sleep(float(opts["sleep"]))

    rc = int(opts.get("rc", 0))
    rss_mib = int(opts.get("rss_mib", default_rss))
    loaded_models.add(model_id)

    if rc == 0:
        (run_dir / "result.json").write_text(
            json.dumps(
                {
                    "worker_pid": os.getpid(),
                    "model_id": model_id,
                    "run_id": run_id,
                }
            ),
            encoding="utf-8",
        )
        (run_dir / "state.json").write_text(
            json.dumps({"run_id": run_id, "status": "completed"}),
            encoding="utf-8",
        )
    else:
        (run_dir / "state.json").write_text(
            json.dumps(
                {
                    "run_id": run_id,
                    "status": "failed",
                    "error": {"code": "optimization_failed", "message": "forced rc=1"},
                }
            ),
            encoding="utf-8",
        )

    reply = {
        "ok": True,
        "rc": rc,
        "rss_mib": rss_mib,
        "models": sorted(loaded_models),
    }
    sys.stdout.write(json.dumps(reply) + "\\n")
    sys.stdout.flush()

if exit_marker_dir:
    Path(exit_marker_dir, f"clean-{os.getpid()}").write_text("eof", encoding="utf-8")
"""


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _wait_until(predicate, *, timeout: float = 5.0, step: float = 0.01) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(step)
    raise AssertionError(f"condition not met within {timeout}s")


def _make_run(
    run_id: str,
    model_id: str = "m1",
    opts: dict[str, Any] | None = None,
) -> OptimizationRun:
    cfg = OptimizationConfig.model_validate({"scenario": {"type": "fixed_budget"}})
    return OptimizationRun(
        run_id=run_id,
        label=json.dumps(opts) if opts else "l",
        model_id=model_id,
        config=cfg,
        config_fingerprint=f"fp-{run_id}",
        compute_tier_requested="local",
        compute_tier_resolved="local",
        size_score=1,
        created_at="2026-12-14T00:00:00+00:00",
        meridian_version="2.2.2",
        server_version="0.4.0",
    )


@pytest.fixture
def fake_worker_script(tmp_path: Path) -> Path:
    script = tmp_path / "fake_opt_worker.py"
    script.write_text(FAKE_OPT_WORKER, encoding="utf-8")
    return script


@pytest.fixture
def pool_factory(tmp_path: Path, fake_worker_script: Path):
    executors: list[AsyncSubprocessExecutor] = []
    reg_root = tmp_path / "registry"
    log_root = tmp_path / "logs"
    reg = LocalOptimizationRunRegistry(str(reg_root))

    def factory(
        **kwargs,
    ) -> tuple[LocalOptimizationRunRegistry, AsyncSubprocessExecutor]:
        env_base = {"OPTIMIZATION_RUNS_ROOT": str(reg_root)}
        extra_env = kwargs.pop("env_base", None)
        if extra_env:
            env_base.update(extra_env)
        kwargs.setdefault("max_parallel", 2)
        kwargs.setdefault("log_root", log_root)
        kwargs.setdefault(
            "worker_argv_prefix", [sys.executable, str(fake_worker_script)]
        )
        ex = AsyncSubprocessExecutor(reg, env_base=env_base, **kwargs)
        executors.append(ex)
        return reg, ex

    yield factory

    for ex in executors:
        ex.shutdown()


def _submit_and_wait(
    reg: LocalOptimizationRunRegistry,
    ex: AsyncSubprocessExecutor,
    run: OptimizationRun,
    *,
    expected_status: RunStatus = RunStatus.COMPLETED,
) -> dict[str, Any] | None:
    reg.create(run)
    ex.submit(run)
    _wait_until(
        lambda: (
            run.run_id not in ex._handles
            or getattr(ex._handles[run.run_id], "done", False)
        )
    )
    ex.pump()
    assert reg.get_state(run.run_id).status == expected_status
    if expected_status == RunStatus.COMPLETED:
        return reg.get_result(run.run_id)
    return None


def test_lazy_spawn_zero_workers_at_init(pool_factory):
    _, ex = pool_factory()
    assert ex.total_spawns == 0
    assert ex._idle_slots == []


def test_reuses_warm_worker_across_sequential_runs(pool_factory):
    reg, ex = pool_factory(max_parallel=2)
    res1 = _submit_and_wait(reg, ex, _make_run("r1", model_id="m1"))
    res2 = _submit_and_wait(reg, ex, _make_run("r2", model_id="m1"))
    assert res1 is not None and res2 is not None
    assert res1["worker_pid"] == res2["worker_pid"]
    assert ex.total_spawns == 1
    assert len(ex._idle_slots) == 1


def test_model_affinity_picks_matching_idle_worker(pool_factory, tmp_path: Path):
    reg, ex = pool_factory(max_parallel=2)
    gate = tmp_path / "release_both"
    started1 = tmp_path / "started1"
    started2 = tmp_path / "started2"

    r1 = _make_run(
        "r1",
        model_id="m1",
        opts={"started_file": str(started1), "wait_file": str(gate)},
    )
    r2 = _make_run(
        "r2",
        model_id="m2",
        opts={"started_file": str(started2), "wait_file": str(gate)},
    )
    reg.create(r1)
    reg.create(r2)
    ex.submit(r1)
    ex.submit(r2)

    _wait_until(lambda: started1.exists() and started2.exists())
    gate.write_text("go", encoding="utf-8")
    _wait_until(lambda: len(ex._idle_slots) == 2)
    ex.pump()

    pid_m1 = reg.get_result("r1")["worker_pid"]
    pid_m2 = reg.get_result("r2")["worker_pid"]
    assert pid_m1 != pid_m2
    assert ex.total_spawns == 2

    res3 = _submit_and_wait(reg, ex, _make_run("r3", model_id="m2"))
    assert res3 is not None
    assert res3["worker_pid"] == pid_m2
    assert ex.total_spawns == 2


def test_cancel_kills_only_active_worker_preserving_idle_slot(
    pool_factory, tmp_path: Path
):
    reg, ex = pool_factory(max_parallel=2)
    # Warm slot A and return it to idle.
    res_a = _submit_and_wait(reg, ex, _make_run("ra", model_id="m1"))
    assert res_a is not None
    pid_a = res_a["worker_pid"]
    assert len(ex._idle_slots) == 1

    # Hold slot A busy briefly so slot B spawns separately, then release A so A is idle while B runs.
    gate_a = tmp_path / "gate_a"
    started_a2 = tmp_path / "started_a2"
    started_b = tmp_path / "started_b"
    gate_b = tmp_path / "gate_b"

    ra2 = _make_run(
        "ra2",
        model_id="m1",
        opts={"started_file": str(started_a2), "wait_file": str(gate_a)},
    )
    rb = _make_run(
        "rb",
        model_id="m2",
        opts={"started_file": str(started_b), "wait_file": str(gate_b)},
    )
    reg.create(ra2)
    reg.create(rb)
    ex.submit(ra2)
    ex.submit(rb)
    _wait_until(lambda: started_a2.exists() and started_b.exists())
    pid_b = int(started_b.read_text(encoding="utf-8"))
    assert pid_b != pid_a

    # Let slot A return to idle while slot B remains active.
    gate_a.write_text("go", encoding="utf-8")
    _wait_until(lambda: len(ex._idle_slots) == 1)
    ex.pump()
    assert ex._idle_slots[0].proc.pid == pid_a

    # Cancel run B -> kills only slot B.
    ex.cancel("rb")
    assert reg.get_state("rb").status == RunStatus.CANCELED
    _wait_until(lambda: not _pid_alive(pid_b))
    assert _pid_alive(pid_a)
    assert len(ex._idle_slots) == 1

    spawns_before = ex.total_spawns
    res_after = _submit_and_wait(reg, ex, _make_run("ra3", model_id="m1"))
    assert res_after is not None
    assert res_after["worker_pid"] == pid_a
    assert ex.total_spawns == spawns_before


def test_recycles_worker_on_nonzero_rc_or_max_rss_or_max_calls(
    pool_factory, tmp_path: Path
):
    # 1. Non-zero rc recycles slot (does not return to _idle_slots) and retains log.
    rc_logs = tmp_path / "rc_logs"
    reg, ex_rc = pool_factory(
        max_parallel=1, max_calls=10, max_rss_mib=2048, log_root=rc_logs
    )
    _submit_and_wait(
        reg,
        ex_rc,
        _make_run("rc1", model_id="m1", opts={"rc": 1}),
        expected_status=RunStatus.FAILED,
    )
    _wait_until(lambda: not ex_rc._waiters)
    assert ex_rc._idle_slots == []
    assert len(list(rc_logs.glob("opt-worker-*.log"))) == 1
    res_next = _submit_and_wait(reg, ex_rc, _make_run("rc2", model_id="m1"))
    assert res_next is not None
    assert ex_rc.total_spawns == 2

    # 2. RSS >= max_rss_mib recycles slot cleanly and unlinks log.
    rss_logs = tmp_path / "rss_logs"
    _, ex_rss = pool_factory(
        max_parallel=1, max_calls=10, max_rss_mib=500, log_root=rss_logs
    )
    res_hi = _submit_and_wait(
        reg, ex_rss, _make_run("rss1", model_id="m1", opts={"rss_mib": 500})
    )
    _wait_until(lambda: not ex_rss._waiters)
    assert res_hi is not None
    assert ex_rss._idle_slots == []
    assert list(rss_logs.glob("opt-worker-*.log")) == []
    res_hi2 = _submit_and_wait(reg, ex_rss, _make_run("rss2", model_id="m1"))
    assert res_hi2 is not None
    assert res_hi2["worker_pid"] != res_hi["worker_pid"]
    assert ex_rss.total_spawns == 2

    # 3. calls_served >= max_calls recycles slot cleanly and unlinks log.
    calls_logs = tmp_path / "calls_logs"
    _, ex_calls = pool_factory(
        max_parallel=1, max_calls=2, max_rss_mib=2048, log_root=calls_logs
    )
    c1 = _submit_and_wait(reg, ex_calls, _make_run("c1", model_id="m1"))
    assert len(ex_calls._idle_slots) == 1
    c2 = _submit_and_wait(reg, ex_calls, _make_run("c2", model_id="m1"))
    _wait_until(lambda: not ex_calls._waiters)
    assert c1 is not None and c2 is not None
    assert c2["worker_pid"] == c1["worker_pid"]
    assert ex_calls._idle_slots == []
    assert list(calls_logs.glob("opt-worker-*.log")) == []
    c3 = _submit_and_wait(reg, ex_calls, _make_run("c3", model_id="m1"))
    assert c3 is not None
    assert c3["worker_pid"] != c1["worker_pid"]
    assert ex_calls.total_spawns == 2


def test_idle_ttl_reaps_expired_idle_workers_during_reap(pool_factory, tmp_path: Path):
    marker_dir = tmp_path / "exit_markers"
    marker_dir.mkdir()
    reg, ex = pool_factory(
        max_parallel=1,
        idle_ttl_seconds=0.1,
        env_base={"FAKE_EXIT_MARKER_DIR": str(marker_dir)},
    )
    res = _submit_and_wait(reg, ex, _make_run("ttl1", model_id="m1"))
    assert res is not None
    pid = res["worker_pid"]
    assert len(ex._idle_slots) == 1
    log_path = ex._idle_slots[0].log_path

    time.sleep(0.15)
    ex.pump()

    assert ex._idle_slots == []
    assert not _pid_alive(pid)
    assert (marker_dir / f"clean-{pid}").exists()
    assert not log_path.exists()


def test_reap_retains_log_for_dead_idle_worker_and_unlinks_ttl_expired(
    pool_factory, tmp_path: Path
):
    marker_dir = tmp_path / "reap_partition_markers"
    marker_dir.mkdir()
    reg, ex = pool_factory(
        max_parallel=2,
        idle_ttl_seconds=0.15,
        env_base={"FAKE_EXIT_MARKER_DIR": str(marker_dir)},
    )
    gate = tmp_path / "reap_gate"
    started1 = tmp_path / "reap_started1"
    started2 = tmp_path / "reap_started2"

    r1 = _make_run(
        "rp1",
        model_id="m1",
        opts={"started_file": str(started1), "wait_file": str(gate)},
    )
    r2 = _make_run(
        "rp2",
        model_id="m2",
        opts={"started_file": str(started2), "wait_file": str(gate)},
    )
    reg.create(r1)
    reg.create(r2)
    ex.submit(r1)
    ex.submit(r2)
    _wait_until(lambda: started1.exists() and started2.exists())
    gate.write_text("go", encoding="utf-8")
    _wait_until(lambda: len(ex._idle_slots) == 2)

    dead_slot, ttl_slot = ex._idle_slots[0], ex._idle_slots[1]
    dead_log = dead_slot.log_path
    ttl_log = ttl_slot.log_path
    ttl_pid = ttl_slot.proc.pid

    # Kill one idle worker unexpectedly while leaving the other healthy until TTL elapses.
    os.kill(dead_slot.proc.pid, signal.SIGKILL)
    dead_slot.proc.wait(timeout=5)
    assert dead_slot.proc.poll() is not None

    time.sleep(0.2)
    ex.pump()

    assert ex._idle_slots == []
    assert dead_log.exists()
    assert not ttl_log.exists()
    assert (marker_dir / f"clean-{ttl_pid}").exists()


def test_dead_idle_slot_recovers_transparently_on_launch(pool_factory):
    # Case 1: Idle worker killed out-of-band before next submit (poll() != None).
    reg, ex = pool_factory(max_parallel=1)
    res1 = _submit_and_wait(reg, ex, _make_run("d1", model_id="m1"))
    assert res1 is not None
    pid1 = res1["worker_pid"]
    assert len(ex._idle_slots) == 1

    os.kill(pid1, signal.SIGKILL)
    ex._idle_slots[0].proc.wait(timeout=5)
    assert ex._idle_slots[0].proc.poll() is not None

    res2 = _submit_and_wait(reg, ex, _make_run("d2", model_id="m1"))
    assert res2 is not None
    pid2 = res2["worker_pid"]
    assert pid2 != pid1
    assert ex.total_spawns == 2

    # Case 2: BrokenPipeError on stdin.write against a stale idle slot.
    assert len(ex._idle_slots) == 1
    stale_slot = ex._idle_slots[0]

    class _BrokenStdin:
        def write(self, data):
            raise BrokenPipeError("broken pipe")

        def flush(self):
            pass

        def close(self):
            pass

    real_stdin = stale_slot.proc.stdin
    stale_slot.proc.stdin = _BrokenStdin()  # type: ignore[assignment]
    try:
        res3 = _submit_and_wait(reg, ex, _make_run("d3", model_id="m1"))
    finally:
        if real_stdin is not None:
            real_stdin.close()

    assert res3 is not None
    assert res3["worker_pid"] != pid2
    assert ex.total_spawns == 3
    _wait_until(lambda: not _pid_alive(pid2))


def test_shutdown_terminates_idle_and_active_workers_cleanly(
    pool_factory, tmp_path: Path
):
    marker_dir = tmp_path / "shutdown_markers"
    marker_dir.mkdir()
    reg, ex = pool_factory(
        max_parallel=2,
        env_base={"FAKE_EXIT_MARKER_DIR": str(marker_dir)},
    )

    # Warm slot A and return to idle.
    res_a = _submit_and_wait(reg, ex, _make_run("sa", model_id="m1"))
    assert res_a is not None
    pid_a = res_a["worker_pid"]

    # Hold slot A briefly while launching slot B, then release slot A so A is idle and B is active.
    gate_a = tmp_path / "sd_gate_a"
    started_a2 = tmp_path / "sd_started_a2"
    started_b = tmp_path / "sd_started_b"
    gate_b = tmp_path / "sd_gate_b"

    ra2 = _make_run(
        "sa2",
        model_id="m1",
        opts={"started_file": str(started_a2), "wait_file": str(gate_a)},
    )
    rb = _make_run(
        "sb",
        model_id="m2",
        opts={"started_file": str(started_b), "wait_file": str(gate_b)},
    )
    reg.create(ra2)
    reg.create(rb)
    ex.submit(ra2)
    ex.submit(rb)
    _wait_until(lambda: started_a2.exists() and started_b.exists())
    pid_b = int(started_b.read_text(encoding="utf-8"))

    gate_a.write_text("go", encoding="utf-8")
    _wait_until(lambda: len(ex._idle_slots) == 1)
    ex.pump()

    # shutdown() must not deadlock with _wait_for_completion acquiring _lock.
    ex.shutdown()

    assert not _pid_alive(pid_a)
    assert not _pid_alive(pid_b)
    assert (marker_dir / f"clean-{pid_a}").exists()
    assert ex._idle_slots == []
    assert all(not t.is_alive() for t in list(ex._waiters))

    # Subsequent _launch() must raise RuntimeError.
    with pytest.raises(RuntimeError, match="shut down"):
        ex._launch(_make_run("after_shutdown", model_id="m1"))


def test_cancel_after_completion_before_pump_does_not_kill_reused_slot(
    pool_factory, tmp_path: Path
):
    reg, ex = pool_factory(max_parallel=2)
    r1 = _make_run("r1", model_id="m1")
    reg.create(r1)
    ex.submit(r1)
    handle_1 = ex._handles["r1"]

    # Wait until r1 finishes and its slot returns to _idle_slots, WITHOUT calling pump().
    _wait_until(lambda: handle_1.done and len(ex._idle_slots) == 1)
    pid_a = handle_1.pid

    # Launch r2 on the reused slot A (max_parallel=2 so r1 doesn't block r2 before pump).
    gate2 = tmp_path / "gate2"
    started2 = tmp_path / "started2"
    r2 = _make_run(
        "r2",
        model_id="m1",
        opts={"started_file": str(started2), "wait_file": str(gate2)},
    )
    reg.create(r2)
    # Bypass pump()'s _reap by invoking _launch directly so handle_1 stays unreaped.
    handle_2 = ex._launch(r2)
    ex._handles["r2"] = handle_2
    _wait_until(lambda: started2.exists())
    assert int(started2.read_text(encoding="utf-8")) == pid_a

    # Late _terminate(handle_1) must be a no-op because handle_1.done is True.
    ex._terminate(handle_1)
    assert _pid_alive(pid_a)

    # Release r2 and verify it completes cleanly on slot A.
    gate2.write_text("go", encoding="utf-8")
    _wait_until(lambda: handle_2.done)
    ex.pump()
    assert reg.get_state("r2").status == RunStatus.COMPLETED
    assert reg.get_result("r2")["worker_pid"] == pid_a


def test_worker_crash_during_boot_sets_handle_done_without_slot_leak(pool_factory):
    reg, ex = pool_factory(max_parallel=1, env_base={"FAKE_BOOT_CRASH": "1"})
    r1 = _make_run("boot1", model_id="m1")
    reg.create(r1)
    ex.submit(r1)

    handle = ex._handles["boot1"]
    _wait_until(lambda: handle.done)
    ex.pump()

    assert "boot1" not in ex._handles
    assert reg.get_state("boot1").status == RunStatus.FAILED
    assert ex._idle_slots == []

    # Fix boot env and submit a second run to prove max_parallel=1 slot was not leaked.
    ex._env_base.pop("FAKE_BOOT_CRASH", None)
    res2 = _submit_and_wait(reg, ex, _make_run("boot2", model_id="m1"))
    assert res2 is not None
    assert reg.get_state("boot2").status == RunStatus.COMPLETED


def test_optimization_worker_loop_serves_multiple_runs_via_run_worker(
    monkeypatch: pytest.MonkeyPatch,
):
    import google_meridian_mcp_server.execution.worker as worker_mod
    from google_meridian_mcp_server.execution.worker import OptimizationWorkerLoop

    calls: list[str] = []

    class _FakeCatalog:
        def __init__(self) -> None:
            self._models: list[str] = []

        def loaded_model_ids(self) -> list[str]:
            return list(self._models)

    catalog = _FakeCatalog()
    registry = object()

    def _fake_run_worker(run_id: str, *, registry: Any, catalog: Any) -> int:
        calls.append(run_id)
        if run_id == "boom":
            raise RuntimeError("pre-try failure")
        catalog._models.append(f"model-{run_id}")
        return 0 if run_id != "fail-rc" else 1

    monkeypatch.setattr(worker_mod, "run_worker", _fake_run_worker)

    stdin = io.StringIO(
        '{"run_id":"r1"}\n\n{"run_id":"boom"}\n{"run_id":"fail-rc"}\n{"run_id":"r2"}\n'
    )
    proto_out = io.StringIO()

    loop = OptimizationWorkerLoop(catalog, registry, preimport_meridian=False)
    exit_code = loop.run_forever(stdin, proto_out)

    assert exit_code == 0
    assert calls == ["r1", "boom", "fail-rc", "r2"]

    lines = [json.loads(line) for line in proto_out.getvalue().splitlines()]
    assert len(lines) == 5
    # Boot message
    assert lines[0]["ready"] is True
    assert lines[0]["pid"] == os.getpid()
    assert isinstance(lines[0]["rss_mib"], int)
    # r1 -> rc=0
    assert lines[1]["ok"] is True
    assert lines[1]["rc"] == 0
    assert lines[1]["models"] == ["model-r1"]
    # boom -> caught, rc=1
    assert lines[2]["ok"] is True
    assert lines[2]["rc"] == 1
    assert lines[2]["models"] == ["model-r1"]
    # fail-rc -> rc=1
    assert lines[3]["ok"] is True
    assert lines[3]["rc"] == 1
    assert lines[3]["models"] == ["model-r1", "model-fail-rc"]
    # r2 -> rc=0
    assert lines[4]["ok"] is True
    assert lines[4]["rc"] == 0
    assert lines[4]["models"] == ["model-r1", "model-fail-rc", "model-r2"]


def test_optimization_worker_loop_refreshes_discovery_for_new_and_updated_models(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from datetime import datetime, timezone

    import google_meridian_mcp_server.meridian.catalog as catalog_mod
    from google_meridian_mcp_server.domain.models import (
        ModelCatalogEntry,
        ModelFormat,
        PersistenceBackend,
    )
    from google_meridian_mcp_server.execution.worker import OptimizationWorkerLoop
    from google_meridian_mcp_server.meridian.catalog import ModelCatalog
    from google_meridian_mcp_server.persistence.base import ModelProvider
    from google_meridian_mcp_server.persistence.cache import (
        DiscoveryCache,
        MaterializationCache,
    )

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    m1_file = models_dir / "m1.binpb"
    m1_file.write_text("m1-v1", encoding="utf-8")
    m2_file = models_dir / "m2.binpb"

    def _entry(model_id: str, path: Path, etag: str) -> ModelCatalogEntry:
        return ModelCatalogEntry(
            model_id=model_id,
            display_name=model_id,
            source_backend=PersistenceBackend.LOCAL.value,
            source_path=str(path),
            model_format=ModelFormat.BINPB.value,
            etag_or_fingerprint=etag,
            last_modified=datetime(2026, 12, 14, tzinfo=timezone.utc),
        )

    entries: list[ModelCatalogEntry] = [_entry("m1", m1_file, "etag-m1-v1")]

    class _MutableProvider(ModelProvider):
        def discover(self) -> list[ModelCatalogEntry]:
            return list(entries)

        def materialize(self, entry: ModelCatalogEntry, dest_dir: Path) -> Path:
            return Path(entry.source_path)

        def materialize_mediator(self, entry, mediator, dest_dir: Path) -> Path:
            raise AssertionError("unused")

    load_counts: dict[str, int] = {}

    def _fake_load(path: Path) -> dict[str, Any]:
        version = path.read_text(encoding="utf-8")
        key = path.stem
        load_counts[key] = load_counts.get(key, 0) + 1
        return {"version": version}

    class _FakeOptimizerFacade:
        def __init__(self, loaded: Any) -> None:
            self._loaded = loaded

        def execute(self, config: Any) -> dict[str, Any]:
            return {
                "outcome_mode": "revenue",
                "summary": {
                    "non_optimized_efficiency": 1.0,
                    "optimized_efficiency": 1.2,
                    "optimized_budget": 100.0,
                },
                "loaded_version": self._loaded.mmm["version"],
                "facade_id": id(self),
            }

    monkeypatch.setattr(catalog_mod, "load_meridian_model", _fake_load)
    monkeypatch.setattr(catalog_mod, "OptimizerFacade", _FakeOptimizerFacade)

    provider = _MutableProvider()
    # Explicitly use the default 7200s (2-hour) DiscoveryCache TTL.
    discovery = DiscoveryCache(provider)
    assert discovery._ttl == 7200
    catalog = ModelCatalog(
        discovery,
        MaterializationCache(provider, str(tmp_path / "cache")),
        max_loaded_models=3,
    )
    reg = LocalOptimizationRunRegistry(str(tmp_path / "reg"))
    for rid, mid in (
        ("r1", "m1"),
        ("r2", "m1"),
        ("r3", "m2"),
        ("r4", "m1"),
    ):
        reg.create(_make_run(rid, model_id=mid))

    def _stdin_stream():
        # Run 1: initial load of m1@v1
        yield '{"run_id":"r1"}\n'
        # Run 2: m1 unchanged -> should stay cached in RAM
        yield '{"run_id":"r2"}\n'
        # Add brand new model m2 while worker is already warm
        m2_file.write_text("m2-v1", encoding="utf-8")
        entries.append(_entry("m2", m2_file, "etag-m2-v1"))
        yield '{"run_id":"r3"}\n'
        # Replace m1 in place with a new ETag while worker is still warm
        m1_file.write_text("m1-v2", encoding="utf-8")
        entries[0] = _entry("m1", m1_file, "etag-m1-v2")
        yield '{"run_id":"r4"}\n'

    proto_out = io.StringIO()
    loop = OptimizationWorkerLoop(catalog, reg, preimport_meridian=False)
    exit_code = loop.run_forever(_stdin_stream(), proto_out)  # type: ignore[arg-type]

    assert exit_code == 0
    replies = [json.loads(line) for line in proto_out.getvalue().splitlines()][1:]
    assert [r["rc"] for r in replies] == [0, 0, 0, 0]

    res1 = reg.get_result("r1")
    res2 = reg.get_result("r2")
    res3 = reg.get_result("r3")
    res4 = reg.get_result("r4")

    # Unchanged model reused cached LoadedModel + OptimizerFacade without reload.
    assert res1["loaded_version"] == "m1-v1"
    assert res2["loaded_version"] == "m1-v1"
    assert res2["facade_id"] == res1["facade_id"]
    # Newly added model picked up immediately by warm worker.
    assert res3["loaded_version"] == "m2-v1"
    # Updated model reloaded with fresh weights + new OptimizerFacade.
    assert res4["loaded_version"] == "m1-v2"
    assert res4["facade_id"] != res1["facade_id"]
    assert load_counts == {"m1": 2, "m2": 1}


def test_config_validates_positive_idle_ttl(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    cfg = RuntimeConfig(persistence_backend="local", local_models_root=str(tmp_path))
    assert cfg.optimization_worker_idle_ttl_seconds == 600.0

    monkeypatch.setenv("PERSISTENCE_BACKEND", "local")
    monkeypatch.setenv("LOCAL_MODELS_ROOT", str(tmp_path))
    monkeypatch.delenv("OPTIMIZATION_WORKER_IDLE_TTL_SECONDS", raising=False)
    assert load_config().optimization_worker_idle_ttl_seconds == 600.0

    monkeypatch.setenv("OPTIMIZATION_WORKER_IDLE_TTL_SECONDS", "120.5")
    parsed = load_config()
    assert parsed.optimization_worker_idle_ttl_seconds == 120.5

    from google_meridian_mcp_server.bootstrap import build_executor

    ex = build_executor(parsed, LocalOptimizationRunRegistry(str(tmp_path / "reg")))
    assert ex._idle_ttl_seconds == 120.5
    assert ex._max_calls == parsed.worker_max_calls
    assert ex._max_rss_mib == parsed.worker_max_rss_mib

    for bad in (0, -1, -0.5):
        with pytest.raises(
            ValidationError, match="OPTIMIZATION_WORKER_IDLE_TTL_SECONDS"
        ):
            RuntimeConfig(
                persistence_backend="local",
                local_models_root=str(tmp_path),
                optimization_worker_idle_ttl_seconds=bad,
            )
