# tests/unit/test_optimization_service.py
import sys
import threading

import pytest

from google_meridian_mcp_server.domain.models import RuntimeConfig
from google_meridian_mcp_server.domain.optimization import (
    FutureOptimizationConfig,
    OptimizationConfig,
    OptimizationRun,
    OptimizationRunState,
    RunStatus,
)
from google_meridian_mcp_server.persistence.cache import ResultCache
from google_meridian_mcp_server.persistence.optimization_run_registry import (
    LocalOptimizationRunRegistry,
    RunNotFoundError,
)
from google_meridian_mcp_server.services.optimization_service import (
    InvalidOptimizationConfigError,
    OptimizationService,
)

_SIZE_FEATURES = {
    "n_geos": 2,
    "n_time_units": 10,
    "n_channels": 2,
    "n_posterior_samples": 100,
}


def _preflight_ok(**overrides) -> dict:
    payload = {
        "channel_order": ["tv", "search"],
        "has_revenue_per_kpi": True,
        "use_kpi": False,
        "size_features": dict(_SIZE_FEATURES),
        "validation_error": None,
    }
    payload.update(overrides)
    return payload


class FakeRunner:
    """Fake worker runner: records calls, returns a canned preflight dict
    (or raises, if `to_raise` is set) instead of ever touching Meridian."""

    def __init__(self, result=None, *, to_raise: Exception | None = None):
        self.calls: list[tuple[str, str, dict]] = []
        self._result = result if result is not None else _preflight_ok()
        self._to_raise = to_raise

    async def run(self, operation, model_id, params):
        self.calls.append((operation, model_id, dict(params)))
        if self._to_raise is not None:
            raise self._to_raise
        return self._result


class _Executor:
    def __init__(self):
        self.submitted = []

    def submit(self, run):
        self.submitted.append(run.run_id)

    def pump(self):
        pass


class _CancellableExecutor:
    """Fake executor that records cancellations and mirrors what BaseExecutor.cancel does."""

    def __init__(self, registry):
        self._registry = registry
        self.submitted = []
        self.terminated = []

    def submit(self, run):
        self.submitted.append(run.run_id)

    def pump(self):
        pass

    def cancel(self, run_id):
        from google_meridian_mcp_server.domain.optimization import OptimizationRunState

        self.terminated.append(run_id)
        state = self._registry.get_state(run_id)
        if state.status in (RunStatus.QUEUED, RunStatus.RUNNING):
            self._registry.write_state(
                OptimizationRunState(run_id=run_id, status=RunStatus.CANCELED)
            )


def _svc(tmp_path, runner=None, result_cache=None):
    cfg = RuntimeConfig(
        persistence_backend="local",
        local_models_root=str(tmp_path),
        optimization_runs_root=str(tmp_path / "runs"),
    )
    reg = LocalOptimizationRunRegistry(str(tmp_path / "runs"))
    return (
        OptimizationService(
            runner or FakeRunner(), reg, _Executor(), cfg, result_cache=result_cache
        ),
        reg,
    )


@pytest.fixture
def service_with_fakes(tmp_path):
    """OptimizationService wired with a FakeRunner, for future-optimization tests."""
    runner = FakeRunner()
    executor = _Executor()
    cfg = RuntimeConfig(
        persistence_backend="local",
        local_models_root=str(tmp_path),
        optimization_runs_root=str(tmp_path / "runs"),
    )
    registry = LocalOptimizationRunRegistry(str(tmp_path / "runs"))
    service = OptimizationService(runner, registry, executor, cfg)
    fakes = {"runner": runner, "executor": executor, "registry": registry}
    return service, fakes


@pytest.mark.asyncio
async def test_submit_does_not_import_meridian(tmp_path):
    """Crux guard: submitting an optimization must never import the meridian
    package into the SERVER process -- all model-derived values come from the
    (faked, here) worker-side preflight_optimization op."""
    svc, _ = _svc(tmp_path)
    before = {m for m in sys.modules if m.split(".")[0] == "meridian"}

    await svc.run_optimization("m1", {"scenario": {"type": "fixed_budget"}})

    after = {m for m in sys.modules if m.split(".")[0] == "meridian"}
    assert after == before


@pytest.mark.asyncio
async def test_run_optimization_creates_queued_run(tmp_path):
    svc, reg = _svc(tmp_path)
    out = await svc.run_optimization("m", {"scenario": {"type": "fixed_budget"}})
    assert out["reused"] is False
    assert out["compute_tier_resolved"] == "local"
    assert reg.get_record(out["run_id"]).model_id == "m"
    assert svc._executor.submitted == [out["run_id"]]


@pytest.mark.asyncio
@pytest.mark.parametrize(("use_kpi", "objective"), [(True, "KPI"), (False, "ROAS")])
async def test_run_records_the_objective_preflight_resolved(
    tmp_path, use_kpi, objective
):
    """use_kpi omitted resolves to the model's native objective in preflight; the
    run keeps that resolution, and list_runs labels the run by it."""
    runner = FakeRunner(_preflight_ok(has_revenue_per_kpi=not use_kpi, use_kpi=use_kpi))
    svc, reg = _svc(tmp_path, runner=runner)
    out = await svc.run_optimization(
        "m", {"scenario": {"type": "target_roas", "target_value": 2.0}}
    )

    record = reg.get_record(out["run_id"])
    assert record.config.use_kpi is None
    assert record.use_kpi_resolved is use_kpi
    [run] = svc.list_runs()["runs"]
    assert f" . {objective} . " in run["config_summary"]


@pytest.mark.asyncio
async def test_future_run_records_the_objective_preflight_resolved(tmp_path):
    runner = FakeRunner(_preflight_ok(has_revenue_per_kpi=False, use_kpi=True))
    svc, reg = _svc(tmp_path, runner=runner)
    out = await svc.run_future_optimization(
        "m",
        {
            "scenario": {"type": "fixed_budget"},
            "future": {"start_date": "2099-01-01", "horizon": 4},
        },
    )
    assert reg.get_record(out["run_id"]).use_kpi_resolved is True


@pytest.mark.asyncio
async def test_identical_config_reuses_completed_run(tmp_path):
    svc, reg = _svc(tmp_path)
    first = await svc.run_optimization("m", {"scenario": {"type": "fixed_budget"}})
    from google_meridian_mcp_server.domain.optimization import OptimizationRunState

    reg.write_state(
        OptimizationRunState(run_id=first["run_id"], status=RunStatus.COMPLETED)
    )
    again = await svc.run_optimization("m", {"scenario": {"type": "fixed_budget"}})
    assert again["reused"] is True
    assert again["run_id"] == first["run_id"]


@pytest.mark.asyncio
async def test_preflight_is_cached_by_config_fingerprint_across_service_instances(
    tmp_path,
):
    """Fable finding 3: a fresh OptimizationService is constructed PER TOOL
    CALL (see transport/tools.py:_optimization_service), so a bespoke
    instance-local preflight cache never survives past a single call -- it
    caches nothing, ever. The cache must live in the lifespan-scoped
    ResultCache instead. Simulate that here with a SHARED enabled ResultCache
    passed to TWO separate OptimizationService instances (one per simulated
    tool call); the underlying runner.run for preflight_optimization must be
    invoked only ONCE across both submits of the same config. Use
    force_rerun on the second call so registry dedup doesn't short-circuit
    inside _submit and mask this."""
    runner = FakeRunner()
    shared_cache = ResultCache(enabled=True)
    config = {"scenario": {"type": "fixed_budget"}}

    svc1, _ = _svc(tmp_path, runner=runner, result_cache=shared_cache)
    await svc1.run_optimization("m", config)

    svc2, _ = _svc(tmp_path, runner=runner, result_cache=shared_cache)
    await svc2.run_optimization("m", config, force_rerun=True)

    preflight_calls = [c for c in runner.calls if c[0] == "preflight_optimization"]
    assert len(preflight_calls) == 1


@pytest.mark.asyncio
async def test_preflight_cache_is_config_dependent_not_model_only(tmp_path):
    """A DIFFERENT config for the same model_id must NOT reuse a cached
    preflight from a different config -- validation_error/use_kpi are
    config-dependent, not model-only (correctness, not just performance).
    Uses the same shared-ResultCache-across-instances setup as the fingerprint
    cache-hit test above."""
    runner = FakeRunner()
    shared_cache = ResultCache(enabled=True)

    svc1, _ = _svc(tmp_path, runner=runner, result_cache=shared_cache)
    await svc1.run_optimization("m", {"scenario": {"type": "fixed_budget"}})

    svc2, _ = _svc(tmp_path, runner=runner, result_cache=shared_cache)
    await svc2.run_optimization(
        "m", {"scenario": {"type": "target_roas", "target_value": 2.0}}
    )

    preflight_calls = [c for c in runner.calls if c[0] == "preflight_optimization"]
    assert len(preflight_calls) == 2


@pytest.mark.asyncio
async def test_preflight_not_cached_without_result_cache(tmp_path):
    """No result_cache (None, the default) -> no caching at all: every
    submission re-runs preflight. Guards against accidentally reintroducing
    an always-on cache with no way to disable it."""
    runner = FakeRunner()
    config = {"scenario": {"type": "fixed_budget"}}

    svc, _ = _svc(tmp_path, runner=runner)  # result_cache=None
    await svc.run_optimization("m", config)
    await svc.run_optimization("m", config, force_rerun=True)

    preflight_calls = [c for c in runner.calls if c[0] == "preflight_optimization"]
    assert len(preflight_calls) == 2


@pytest.mark.asyncio
async def test_force_rerun_bypasses_reuse(tmp_path):
    svc, reg = _svc(tmp_path)
    first = await svc.run_optimization("m", {"scenario": {"type": "fixed_budget"}})
    from google_meridian_mcp_server.domain.optimization import OptimizationRunState

    reg.write_state(
        OptimizationRunState(run_id=first["run_id"], status=RunStatus.COMPLETED)
    )
    again = await svc.run_optimization(
        "m", {"scenario": {"type": "fixed_budget"}}, force_rerun=True
    )
    assert again["reused"] is False and again["run_id"] != first["run_id"]


@pytest.mark.asyncio
async def test_unknown_model_raises(tmp_path):
    from google_meridian_mcp_server.domain.errors import ModelNotFoundError

    runner = FakeRunner(to_raise=ModelNotFoundError("nope"))
    svc, _ = _svc(tmp_path, runner=runner)
    with pytest.raises(ModelNotFoundError):
        await svc.run_optimization("nope", {"scenario": {"type": "fixed_budget"}})


@pytest.mark.asyncio
async def test_invalid_per_channel_config_raises(tmp_path):
    """A per_channel constraint missing bounds for a channel is only
    detectable with the model's channel_order (worker-side, via preflight's
    to_optimize_kwargs check) -- simulate that via the preflight
    validation_error, same as the real _preflight_optimization op would
    surface it."""
    runner = FakeRunner(
        result=_preflight_ok(
            validation_error={
                "error_code": "invalid_optimization_config",
                "message": "per_channel constraint is missing bounds for channels: ['search']",
                "details": {},
            }
        )
    )
    svc, _ = _svc(tmp_path, runner=runner)
    with pytest.raises(InvalidOptimizationConfigError):
        await svc.run_optimization(
            "m",
            {
                "scenario": {"type": "fixed_budget"},
                "constraint": {
                    "mode": "per_channel",
                    "bounds": {"tv": {"lower_pct": 0.1, "upper_pct": 0.2}},
                },
            },
        )


@pytest.mark.asyncio
async def test_preflight_validation_error_raises_invalid_optimization_config(tmp_path):
    """A validation_error surfaced from the worker-side preflight op (e.g. an
    unknown per_channel constraint channel, detected only with model access)
    must raise InvalidOptimizationConfigError BEFORE the run is launched."""
    runner = FakeRunner(
        result=_preflight_ok(
            validation_error={
                "error_code": "invalid_optimization_config",
                "message": "unknown channels: ['bogus']",
                "details": {},
            }
        )
    )
    svc, reg = _svc(tmp_path, runner=runner)
    with pytest.raises(InvalidOptimizationConfigError):
        await svc.run_optimization("m", {"scenario": {"type": "fixed_budget"}})
    # Nothing was launched: no run record was ever created.
    assert reg.list() == []


@pytest.mark.asyncio
async def test_disallowed_compute_tier_raises_typed_error(tmp_path):
    """FIX 2: disallowed compute_tier -> InvalidOptimizationConfigError, not bare ValueError."""
    svc, _ = _svc(tmp_path)
    with pytest.raises(InvalidOptimizationConfigError):
        await svc.run_optimization(
            "m",
            {"scenario": {"type": "fixed_budget"}},
            compute_tier="cloud_gpu",  # OPTIMIZATION_TIER=local does not run cloud_gpu
        )


def test_list_runs_bad_status_raises_typed_error(tmp_path):
    """FIX 2: unknown status string in list_runs -> InvalidOptimizationConfigError, not bare ValueError."""
    svc, _ = _svc(tmp_path)
    with pytest.raises(InvalidOptimizationConfigError):
        svc.list_runs(status="bogus")


@pytest.mark.asyncio
async def test_reused_running_run_reports_running_status(tmp_path):
    """FIX 6: reused envelope reports actual status, not hardcoded 'completed'."""
    from google_meridian_mcp_server.domain.optimization import OptimizationRunState

    svc, reg = _svc(tmp_path)
    first = await svc.run_optimization("m", {"scenario": {"type": "fixed_budget"}})

    # Advance to RUNNING
    reg.write_state(
        OptimizationRunState(run_id=first["run_id"], status=RunStatus.RUNNING)
    )

    again = await svc.run_optimization("m", {"scenario": {"type": "fixed_budget"}})
    assert again["reused"] is True
    assert again["status"] == "running"


@pytest.mark.asyncio
async def test_identical_config_reuses_completed_run_reports_completed(tmp_path):
    """FIX 6 regression: COMPLETED reuse must still report 'completed'."""
    from google_meridian_mcp_server.domain.optimization import OptimizationRunState

    svc, reg = _svc(tmp_path)
    first = await svc.run_optimization("m", {"scenario": {"type": "fixed_budget"}})
    reg.write_state(
        OptimizationRunState(run_id=first["run_id"], status=RunStatus.COMPLETED)
    )
    again = await svc.run_optimization("m", {"scenario": {"type": "fixed_budget"}})
    assert again["reused"] is True
    assert again["status"] == "completed"


@pytest.mark.asyncio
async def test_submit_envelope_reports_meridian_version_not_backend(tmp_path):
    """Spec 6.3: `backend` carried no information once JAX became the only
    backend, and `meridian_version` was written to the manifest and returned by
    nothing. Both envelopes swap one for the other."""
    import importlib.metadata

    svc, reg = _svc(tmp_path)
    out = await svc.run_optimization("m", {"scenario": {"type": "fixed_budget"}})
    assert "backend" not in out
    assert out["meridian_version"] == importlib.metadata.version("google-meridian")
    assert reg.get_record(out["run_id"]).meridian_version == out["meridian_version"]


@pytest.mark.asyncio
async def test_get_status_reports_meridian_version_not_backend(tmp_path):
    svc, reg = _svc(tmp_path)
    out = await svc.run_optimization("m", {"scenario": {"type": "fixed_budget"}})
    status = svc.get_status(out["run_id"])
    assert "backend" not in status
    assert status["meridian_version"] == out["meridian_version"]


def test_server_version_is_read_from_package_metadata():
    """It was hardcoded '0.1.0', already stale against pyproject's 0.3.1, on the
    line below the one this change edits."""
    from google_meridian_mcp_server.services import optimization_service

    assert optimization_service._SERVER_VERSION != "0.1.0"


def test_cancel_unknown_run_raises_run_not_found(tmp_path):
    """FIX 4: cancel('unknown-run-id') raises RunNotFoundError."""
    from google_meridian_mcp_server.persistence.optimization_run_registry import (
        RunNotFoundError,
    )

    svc, _ = _svc(tmp_path)
    with pytest.raises(RunNotFoundError):
        svc.cancel("unknown-run-id")


@pytest.mark.asyncio
async def test_cancel_marks_canceled_and_terminates(tmp_path):
    """Task 6: cancel returns the correct envelope, calls executor.cancel, and the state is CANCELED."""
    from google_meridian_mcp_server.domain.optimization import OptimizationRunState

    cfg = RuntimeConfig(
        persistence_backend="local",
        local_models_root=str(tmp_path),
        optimization_runs_root=str(tmp_path / "runs"),
    )
    reg = LocalOptimizationRunRegistry(str(tmp_path / "runs"))
    executor = _CancellableExecutor(reg)
    svc = OptimizationService(FakeRunner(), reg, executor, cfg)

    # Create a run then advance it to RUNNING
    out = await svc.run_optimization("m", {"scenario": {"type": "fixed_budget"}})
    run_id = out["run_id"]
    reg.write_state(OptimizationRunState(run_id=run_id, status=RunStatus.RUNNING))

    result = svc.cancel(run_id)

    assert result == {"run_id": run_id, "status": "canceled"}
    assert executor.terminated == [run_id]
    assert reg.get_state(run_id).status == RunStatus.CANCELED


@pytest.mark.asyncio
async def test_delete_cancels_before_removing_registry_record(tmp_path):
    """F2(b): delete() must dequeue/terminate the executor-side entry (like
    cancel_optimization does) BEFORE removing the registry record. Without
    this, a QUEUED run's id lingers in the executor's internal queue after
    its registry record is gone, and a later pump() would pop it and hit
    RunNotFoundError trying to launch it."""
    from google_meridian_mcp_server.persistence.optimization_run_registry import (
        RunNotFoundError,
    )

    cfg = RuntimeConfig(
        persistence_backend="local",
        local_models_root=str(tmp_path),
        optimization_runs_root=str(tmp_path / "runs"),
    )
    reg = LocalOptimizationRunRegistry(str(tmp_path / "runs"))
    executor = _CancellableExecutor(reg)
    svc = OptimizationService(FakeRunner(), reg, executor, cfg)

    out = await svc.run_optimization("m", {"scenario": {"type": "fixed_budget"}})
    run_id = out["run_id"]

    result = svc.delete(run_id)

    assert result == {"run_id": run_id, "deleted": True}
    assert executor.terminated == [run_id]  # cancel() was called before delete
    with pytest.raises(RunNotFoundError):
        reg.get_record(run_id)


def test_delete_unknown_run_raises_run_not_found(tmp_path):
    """delete() of an unknown run_id still raises RunNotFoundError (via
    executor.cancel -> registry.get_state), same as before the F2(b) fix."""
    from google_meridian_mcp_server.persistence.optimization_run_registry import (
        RunNotFoundError,
    )

    cfg = RuntimeConfig(
        persistence_backend="local",
        local_models_root=str(tmp_path),
        optimization_runs_root=str(tmp_path / "runs"),
    )
    reg = LocalOptimizationRunRegistry(str(tmp_path / "runs"))
    svc = OptimizationService(FakeRunner(), reg, _CancellableExecutor(reg), cfg)

    with pytest.raises(RunNotFoundError):
        svc.delete("unknown-run-id")


@pytest.mark.asyncio
async def test_run_future_optimization_returns_queued_envelope(service_with_fakes):
    service, fakes = service_with_fakes
    out = await service.run_future_optimization(
        "national-revenue",
        {
            "scenario": {"type": "fixed_budget"},
            "future": {"start_date": "2099-01-01", "horizon": 4},
        },
    )
    assert out["status"] == "queued"
    assert out["reused"] is False
    assert "run_id" in out


@pytest.mark.asyncio
async def test_run_future_optimization_reuses_identical_run(service_with_fakes):
    service, fakes = service_with_fakes
    cfg = {
        "scenario": {"type": "fixed_budget"},
        "future": {"start_date": "2099-01-01", "horizon": 4},
    }
    first = await service.run_future_optimization("national-revenue", cfg)
    second = await service.run_future_optimization("national-revenue", cfg)
    assert second["reused"] is True
    assert second["run_id"] == first["run_id"]


@pytest.mark.asyncio
async def test_run_future_invalid_config_raises(service_with_fakes):
    service, _ = service_with_fakes
    with pytest.raises(InvalidOptimizationConfigError):
        await service.run_future_optimization(
            "national-revenue",
            {
                "scenario": {"type": "fixed_budget"},
                "future": {"start_date": "2099-01-01", "horizon": 0},
            },
        )


@pytest.mark.asyncio
async def test_preflight_receives_validated_config_dump_with_kind(
    service_with_fakes,
):
    """Fable finding 6: preflight must branch on the VALIDATED config's dump,
    not the raw incoming config_dict -- a direct service caller can omit the
    'kind' key entirely (pydantic defaults it), and the raw dict would then
    lack the discriminator the worker-side op branches on. Assert the params
    passed to the preflight_optimization runner call carry the correct
    'kind' even when the caller-supplied dict omits it."""
    service, fakes = service_with_fakes
    await service.run_future_optimization(
        "national-revenue",
        {
            # no "kind" key at all -- caller omitted the discriminator
            "scenario": {"type": "fixed_budget"},
            "future": {"start_date": "2099-01-01", "horizon": 4},
        },
    )
    preflight_calls = [
        c for c in fakes["runner"].calls if c[0] == "preflight_optimization"
    ]
    assert len(preflight_calls) == 1
    _, _, params = preflight_calls[0]
    assert params["config"]["kind"] == "future"


class _ThreadRecordingExecutor:
    """Fake executor whose submit() records which thread called it."""

    def __init__(self):
        self.submitted = []
        self.threads: list[threading.Thread] = []

    def submit(self, run):
        self.submitted.append(run.run_id)
        self.threads.append(threading.current_thread())

    def pump(self):
        pass


@pytest.mark.asyncio
async def test_run_optimization_offloads_submit_to_worker_thread(tmp_path):
    """D1: run_optimization's sync submit tail (_submit, which acquires the
    executor's RLock and does registry I/O + launch) must run via
    asyncio.to_thread, not on the event-loop thread. get_status/cancel/etc.
    are offloaded (F6) and can hold that same lock across GCS RPCs /
    _terminate's handle.wait(5); a submit running synchronously on the loop
    would block the WHOLE loop waiting on it."""
    main_thread = threading.current_thread()
    cfg = RuntimeConfig(
        persistence_backend="local",
        local_models_root=str(tmp_path),
        optimization_runs_root=str(tmp_path / "runs"),
    )
    reg = LocalOptimizationRunRegistry(str(tmp_path / "runs"))
    executor = _ThreadRecordingExecutor()
    svc = OptimizationService(FakeRunner(), reg, executor, cfg)

    out = await svc.run_optimization("m", {"scenario": {"type": "fixed_budget"}})

    assert out["reused"] is False
    assert executor.submitted == [out["run_id"]]
    assert executor.threads[0] is not main_thread


@pytest.mark.asyncio
async def test_run_future_optimization_offloads_submit_to_worker_thread(tmp_path):
    """D1: same offload requirement for run_future_optimization's submit tail."""
    main_thread = threading.current_thread()
    cfg = RuntimeConfig(
        persistence_backend="local",
        local_models_root=str(tmp_path),
        optimization_runs_root=str(tmp_path / "runs"),
    )
    reg = LocalOptimizationRunRegistry(str(tmp_path / "runs"))
    executor = _ThreadRecordingExecutor()
    svc = OptimizationService(FakeRunner(), reg, executor, cfg)

    out = await svc.run_future_optimization(
        "national-revenue",
        {
            "scenario": {"type": "fixed_budget"},
            "future": {"start_date": "2099-01-01", "horizon": 4},
        },
    )

    assert out["reused"] is False
    assert executor.submitted == [out["run_id"]]
    assert executor.threads[0] is not main_thread


@pytest.mark.asyncio
async def test_run_future_validate_future_error_becomes_invalid_config(tmp_path):
    """FIX 7: a config that passes pydantic but fails the worker-side
    facade.validate_future (unknown cost_multipliers channel) must surface as
    InvalidOptimizationConfigError via preflight's validation_error, not a
    bare ValueError."""
    runner = FakeRunner(
        result=_preflight_ok(
            validation_error={
                "error_code": "invalid_optimization_config",
                "message": "unknown channels: ['not_a_channel']",
                "details": {},
            }
        )
    )
    svc, _ = _svc(tmp_path, runner=runner)
    with pytest.raises(InvalidOptimizationConfigError):
        await svc.run_future_optimization(
            "national-revenue",
            {
                "scenario": {"type": "fixed_budget"},
                "future": {
                    "start_date": "2099-01-01",
                    "horizon": 4,
                    "cost_multipliers": {"not_a_channel": 1.2},
                },
            },
        )


def _seed_completed_run(
    reg,
    *,
    run_id: str,
    config: dict,
    result: dict,
) -> None:
    """Create a run record, mark it COMPLETED and write its result -- the
    minimal durable state get_result() reads from."""
    kind = config.get("kind", "historical")
    cfg = (
        FutureOptimizationConfig.model_validate(config)
        if kind == "future"
        else OptimizationConfig.model_validate(config)
    )
    reg.create(
        OptimizationRun(
            run_id=run_id,
            label="label",
            model_id="m",
            config=cfg,
            config_fingerprint=f"fp-{run_id}",
            compute_tier_requested="auto",
            compute_tier_resolved="local",
            size_score=10,
            created_at="2026-06-29T00:00:00+00:00",
            meridian_version="1.7.0",
            server_version="0.1.0",
        )
    )
    reg.write_state(OptimizationRunState(run_id=run_id, status=RunStatus.COMPLETED))
    reg.write_result(run_id, result)


def test_get_result_echoes_all_three_submitted_future_inputs(tmp_path):
    """T176: a forward run that submitted cost_multipliers,
    revenue_per_kpi_multiplier and planned_allocation must see all three
    echoed back in `assumptions` -- the capability gap the audit found."""
    svc, reg = _svc(tmp_path)
    _seed_completed_run(
        reg,
        run_id="fwd-1",
        config={
            "kind": "future",
            "scenario": {"type": "fixed_budget"},
            "future": {
                "start_date": "2099-01-01",
                "horizon": 4,
                "cost_multipliers": {"tv": 1.2},
                "revenue_per_kpi_multiplier": 1.1,
                "planned_allocation": {"tv": 0.6},
            },
        },
        result={
            "outcome_mode": "revenue",
            "assumptions": {
                "budget": None,
                "budget_source": "determined_by_target",
                "reference_mode": "trailing",
                "excluded_channels": [],
            },
        },
    )

    out = svc.get_result("fwd-1")

    assert out["assumptions"]["cost_multipliers"] == {"tv": 1.2}
    assert out["assumptions"]["revenue_per_kpi_multiplier"] == 1.1
    assert out["assumptions"]["planned_allocation_submitted"] == {"tv": 0.6}


def test_get_result_echoes_explicit_nulls_when_future_inputs_not_submitted(tmp_path):
    """Decision (b): a field the caller did not submit is echoed as an
    explicit null, not omitted -- matching the existing `budget` field's
    precedent in this same dict, and keeping the dashboard's frozen,
    extra='forbid' parser unambiguous."""
    svc, reg = _svc(tmp_path)
    _seed_completed_run(
        reg,
        run_id="fwd-2",
        config={
            "kind": "future",
            "scenario": {"type": "fixed_budget"},
            "future": {"start_date": "2099-01-01", "horizon": 4},
        },
        result={
            "outcome_mode": "revenue",
            "assumptions": {
                "budget": None,
                "budget_source": "determined_by_target",
                "reference_mode": "trailing",
                "excluded_channels": [],
            },
        },
    )

    out = svc.get_result("fwd-2")

    assert "cost_multipliers" in out["assumptions"]
    assert out["assumptions"]["cost_multipliers"] is None
    assert "planned_allocation_submitted" in out["assumptions"]
    assert out["assumptions"]["planned_allocation_submitted"] is None
    # revenue_per_kpi_multiplier has a non-null pydantic default (1.0) --
    # it is always meaningfully present, never null.
    assert out["assumptions"]["revenue_per_kpi_multiplier"] == 1.0


def test_get_result_historical_run_is_untouched(tmp_path):
    """T176 ruling 3: a historical run's result carries response_curves and
    NO assumptions -- the merge must not add keys to it."""
    svc, reg = _svc(tmp_path)
    historical_result = {
        "outcome_mode": "revenue",
        "response_curves": [
            {"channel": "tv", "spend": 1.0, "incremental_outcome": 2.0}
        ],
    }
    _seed_completed_run(
        reg,
        run_id="hist-1",
        config={"scenario": {"type": "fixed_budget"}},
        result=dict(historical_result),
    )

    out = svc.get_result("hist-1")

    assert out == {"run_id": "hist-1", **historical_result}
    assert "assumptions" not in out


def test_get_result_with_a_readable_result_but_no_record_raises_not_found(tmp_path):
    """A run whose RESULT is readable but whose record is gone raises the
    service's own not-found error rather than returning partial assumptions.

    The input matters: a run id with no directory at all is refused earlier, by
    ``get_result`` -> ``get_state``, before the record is ever read -- a test using
    that input passes even when the record lookup swallows its error (review
    finding, T176). Deleting only ``record.json`` on an otherwise complete forward
    run is what reaches the lookup this change added.
    """
    svc, reg = _svc(tmp_path)
    _seed_completed_run(
        reg,
        run_id="fwd-3",
        config={
            "kind": "future",
            "scenario": {"type": "fixed_budget"},
            "future": {"start_date": "2099-01-01", "horizon": 4},
        },
        result={
            "outcome_mode": "revenue",
            "assumptions": {
                "budget": None,
                "budget_source": "determined_by_target",
                "reference_mode": "trailing",
                "excluded_channels": [],
            },
        },
    )
    (record,) = [p for p in tmp_path.rglob("record.json") if p.parent.name == "fwd-3"]
    record.unlink()
    with pytest.raises(RunNotFoundError):
        svc.get_result("fwd-3")


@pytest.mark.asyncio
async def test_get_result_keeps_full_funnel_assumptions_through_the_echo_merge(
    tmp_path,
):
    svc, reg = _svc(tmp_path)
    cfg = {
        "scenario": {"type": "fixed_budget"},
        "future": {"start_date": "2099-01-05", "horizon": 4},
    }
    submit = await svc.run_future_optimization("m", cfg)
    ff = {"mediators": ["M1"], "mediator_treatment": "predicted_from_planned_spend"}
    reg.write_result(
        submit["run_id"],
        {
            "outcome_mode": "revenue",
            "assumptions": {"budget": 1.0, "full_funnel": ff},
        },
    )
    reg.write_state(
        OptimizationRunState(run_id=submit["run_id"], status=RunStatus.COMPLETED)
    )
    assert svc.get_result(submit["run_id"])["assumptions"]["full_funnel"] == ff
