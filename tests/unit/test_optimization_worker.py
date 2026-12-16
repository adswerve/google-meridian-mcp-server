# tests/unit/test_optimization_worker.py
import os
import threading
import time
from types import SimpleNamespace
from typing import Any

import google_meridian_mcp_server.bootstrap as bootstrap_mod
import google_meridian_mcp_server.config as config_mod
import google_meridian_mcp_server.execution.worker as worker_mod
from google_meridian_mcp_server.domain.models import RuntimeConfig
from google_meridian_mcp_server.domain.optimization import (
    OptimizationConfig,
    OptimizationRun,
    RunStatus,
)
from google_meridian_mcp_server.execution.base_subprocess import MERIDIAN_BACKEND
from google_meridian_mcp_server.execution.worker import (
    _expected_parent_pid,
    _is_orphaned,
    build_worker_catalog,
    run_worker,
)
from google_meridian_mcp_server.meridian.catalog import ModelCatalog
from google_meridian_mcp_server.meridian.optimizer_facade import OptimizerFacade
from google_meridian_mcp_server.persistence.optimization_run_registry import (
    LocalOptimizationRunRegistry,
)


class _FakeFacade:
    def __init__(self, result=None, boom=False):
        self._result = result or {
            "outcome_mode": "revenue",
            "summary": {
                "optimized_efficiency": 2.6,
                "non_optimized_efficiency": 2.0,
                "optimized_budget": 1000.0,
            },
        }
        self._boom = boom

    def run(self, config):
        raise AssertionError("worker must dispatch via execute(), not run()")

    def execute(self, config):
        if self._boom:
            raise RuntimeError("optimize blew up")
        return self._result


class _FakeCatalog:
    def __init__(self, facade):
        self._facade = facade

    def get_optimizer_facade(self, model_id):
        return self._facade


def _seed_run(reg, run_id="m-1"):
    cfg = OptimizationConfig.model_validate({"scenario": {"type": "fixed_budget"}})
    reg.create(
        OptimizationRun(
            run_id=run_id,
            label="l",
            model_id="m",
            config=cfg,
            config_fingerprint="fp",
            compute_tier_requested="auto",
            compute_tier_resolved="local",
            size_score=1,
            created_at="2026-06-29T00:00:00+00:00",
            meridian_version="1.7.0",
            server_version="0.1.0",
        )
    )


def test_is_orphaned_compares_against_original_ppid():
    """Orphan check compares against captured original ppid (works for PID 1 and subreapers)."""
    assert _is_orphaned(original_ppid=500, current_ppid=500) is False
    assert _is_orphaned(original_ppid=500, current_ppid=1) is True
    assert _is_orphaned(original_ppid=500, current_ppid=999) is True


def test_expected_parent_pid_prefers_env_over_getppid(monkeypatch):
    """Uses MERIDIAN_PARENT_PID when set, otherwise falls back to os.getppid()."""
    monkeypatch.setenv("MERIDIAN_PARENT_PID", "12345")
    assert _expected_parent_pid() == 12345
    monkeypatch.delenv("MERIDIAN_PARENT_PID", raising=False)
    assert _expected_parent_pid() == os.getppid()


def test_build_worker_catalog(tmp_path):
    cfg = RuntimeConfig(persistence_backend="local", local_models_root=str(tmp_path))
    assert isinstance(build_worker_catalog(cfg), ModelCatalog)


def test_worker_happy_path_writes_result_and_completed(tmp_path):
    reg = LocalOptimizationRunRegistry(str(tmp_path))
    _seed_run(reg)
    code = run_worker("m-1", registry=reg, catalog=_FakeCatalog(_FakeFacade()))
    assert code == 0
    assert reg.get_state("m-1").status == RunStatus.COMPLETED
    assert reg.get_state("m-1").headline is not None
    assert reg.get_result("m-1")["summary"]["optimized_efficiency"] == 2.6


def test_worker_failure_writes_failed_state(tmp_path):
    reg = LocalOptimizationRunRegistry(str(tmp_path))
    _seed_run(reg)
    code = run_worker(
        "m-1",
        registry=reg,
        catalog=_FakeCatalog(_FakeFacade(boom=True)),
    )
    assert code == 1
    state = reg.get_state("m-1")
    assert state.status == RunStatus.FAILED
    assert "optimize blew up" in state.error["message"]
    assert "traceback" not in state.error


class _RecordingRegistry:
    def __init__(self, record, *, on_heartbeat=None):
        self._record = record
        self._on_heartbeat = on_heartbeat
        self.states: list[Any] = []

    def get_record(self, run_id):
        return self._record

    def write_state(self, state):
        self.states.append(state)
        if self._on_heartbeat and sum(1 for s in self.states if s.heartbeat_at) >= 3:
            self._on_heartbeat()

    def write_result(self, run_id, result):
        pass


def test_worker_emits_heartbeats_during_optimize():
    cfg = OptimizationConfig.model_validate({"scenario": {"type": "fixed_budget"}})
    record = OptimizationRun(
        run_id="m-1",
        label="l",
        model_id="m",
        config=cfg,
        config_fingerprint="fp",
        compute_tier_requested="auto",
        compute_tier_resolved="local",
        size_score=1,
        created_at="2026-06-29T00:00:00+00:00",
        meridian_version="1.7.0",
        server_version="0.1.0",
    )
    got_bg_heartbeat = threading.Event()
    registry = _RecordingRegistry(record, on_heartbeat=got_bg_heartbeat.set)

    class _WaitingFacade:
        def execute(self, config):
            assert got_bg_heartbeat.wait(timeout=2.0), (
                "background heartbeat never fired"
            )
            return {"outcome_mode": "revenue", "summary": {}}

    class _Catalog:
        def get_optimizer_facade(self, model_id):
            return _WaitingFacade()

    rc = run_worker(
        record.run_id,
        registry=registry,
        catalog=_Catalog(),
        heartbeat_interval=0.01,
    )
    assert rc == 0
    heartbeats = [s.heartbeat_at for s in registry.states if s.heartbeat_at]
    # initial running write + >=1 background heartbeat + terminal
    assert len(heartbeats) >= 3
    assert registry.states[-1].status == RunStatus.COMPLETED


class _SlowHeartbeatRegistry:
    """Simulates a slow in-flight background heartbeat write."""

    def __init__(self, record, *, slow_seconds: float, hb_entered: threading.Event):
        self._record = record
        self._slow_seconds = slow_seconds
        self._hb_entered = hb_entered
        self._caller_thread = threading.current_thread()
        self.states: list[Any] = []

    def get_record(self, run_id):
        return self._record

    def write_state(self, state):
        if (
            state.status == RunStatus.RUNNING
            and state.heartbeat_at
            and threading.current_thread() is not self._caller_thread
        ):
            self._hb_entered.set()
            time.sleep(self._slow_seconds)
        self.states.append(state)

    def write_result(self, run_id, result):
        pass


def test_f8_heartbeat_join_waits_for_in_flight_write_before_terminal_state():
    """An in-flight background heartbeat write must finish before COMPLETED is written."""
    cfg = OptimizationConfig.model_validate({"scenario": {"type": "fixed_budget"}})
    record = OptimizationRun(
        run_id="m-1",
        label="l",
        model_id="m",
        config=cfg,
        config_fingerprint="fp",
        compute_tier_requested="auto",
        compute_tier_resolved="local",
        size_score=1,
        created_at="2026-06-29T00:00:00+00:00",
        meridian_version="1.7.0",
        server_version="0.1.0",
    )
    hb_entered = threading.Event()
    registry = _SlowHeartbeatRegistry(record, slow_seconds=0.08, hb_entered=hb_entered)

    class _QuickFacade:
        def execute(self, config):
            assert hb_entered.wait(timeout=2.0), "background heartbeat never started"
            return {"outcome_mode": "revenue", "summary": {}}

    class _Catalog:
        def get_optimizer_facade(self, model_id):
            return _QuickFacade()

    rc = run_worker(
        record.run_id,
        registry=registry,
        catalog=_Catalog(),
        heartbeat_interval=0.01,
    )

    assert rc == 0
    assert len(registry.states) >= 3
    assert registry.states[-1].status == RunStatus.COMPLETED, (
        "the terminal write must be LAST -- a stale in-flight heartbeat write "
        "must never land after it"
    )


def test_catalog_get_optimizer_facade_returns_and_caches(monkeypatch):
    """ModelCatalog.get_optimizer_facade returns an OptimizerFacade and caches it."""
    # Build a minimal ModelCatalog without real persistence dependencies
    from unittest.mock import MagicMock

    discovery_cache = MagicMock()
    materialization_cache = MagicMock()
    catalog = ModelCatalog(
        discovery_cache=discovery_cache,
        materialization_cache=materialization_cache,
    )

    sentinel = object()
    monkeypatch.setattr(catalog, "resolve", lambda model_id: sentinel)

    facade1 = catalog.get_optimizer_facade("m")
    facade2 = catalog.get_optimizer_facade("m")

    assert isinstance(facade1, OptimizerFacade)
    # Same cached instance
    assert facade1 is facade2


def test_main_forces_x64_and_backend_for_optimization_and_analysis(monkeypatch):
    """Both optimization and analysis worker entrypoints override ambient x64=false."""
    monkeypatch.setattr(worker_mod, "build_worker_catalog", lambda cfg: object())
    monkeypatch.setattr(
        worker_mod, "run_worker", lambda run_id, *, registry, catalog: 0
    )
    monkeypatch.setattr(worker_mod, "run_analysis", lambda req, resp, *, catalog: 0)
    monkeypatch.setattr(bootstrap_mod, "build_registry", lambda cfg: object())
    monkeypatch.setattr(config_mod, "load_config", lambda: SimpleNamespace())

    monkeypatch.setenv("OPTIMIZATION_RUN_ID", "run-1")
    for argv in (["worker.py"], ["worker.py", "analysis", "req.json", "resp.json"]):
        monkeypatch.setenv("MERIDIAN_ENABLE_JAX_X64", "false")
        assert worker_mod.main(argv) == 0
        assert os.environ["MERIDIAN_ENABLE_JAX_X64"] == "true"
        assert os.environ["MERIDIAN_BACKEND"] == MERIDIAN_BACKEND
