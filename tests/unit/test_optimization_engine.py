"""Unit tests for OptimizationEngine, LRU grid cache, and OptimizerFacade integration."""

from __future__ import annotations

from typing import Any

import arviz as az
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from meridian import constants
from meridian.analysis import optimizer as optimizer_mod
from meridian.data import input_data as input_data_mod
from meridian.model import model as model_mod
from meridian.model import spec as spec_mod

from google_meridian_mcp_server.domain.optimization import OptimizationConfig
from google_meridian_mcp_server.meridian.loaded_model import LoadedModel
from google_meridian_mcp_server.meridian.optimization_engine import (
    OptimizationEngine,
    OptimizationRunOutput,
)


def _build_synthetic_mmm(
    *,
    seed: int = 101,
    n_geos: int = 3,
    n_times: int = 8,
    media_channels: list[str] | None = None,
    rf_channels: list[str] | None = None,
    n_chains: int = 1,
    n_draws: int = 2,
    max_lag: int = 2,
    dark_media_idx_after: tuple[int, int] | None = None,
) -> model_mod.Meridian:
    """Build a small real Meridian model with deterministic synthetic posterior."""
    rng = np.random.default_rng(seed)
    geos = [f"g{i}" for i in range(n_geos)]
    times = [
        d.strftime("%Y-%m-%d")
        for d in pd.date_range("2024-01-01", periods=n_times, freq="7D")
    ]
    m_ch = ["m0", "m1"] if media_channels is None else list(media_channels)
    r_ch = ["rf0"] if rf_channels is None else list(rf_channels)

    media_vals = rng.uniform(20.0, 100.0, (n_geos, n_times, len(m_ch)))
    media_spend_vals = rng.uniform(500.0, 2000.0, (n_geos, n_times, len(m_ch)))
    if dark_media_idx_after is not None:
        ch_idx, start_t = dark_media_idx_after
        media_vals[:, start_t:, ch_idx] = 0.0
        media_spend_vals[:, start_t:, ch_idx] = 0.0

    kwargs: dict[str, Any] = {
        "kpi": xr.DataArray(
            rng.uniform(200.0, 800.0, (n_geos, n_times)),
            coords={"geo": geos, "time": times},
            dims=("geo", "time"),
            name="kpi",
        ),
        "kpi_type": constants.NON_REVENUE,
        "revenue_per_kpi": xr.DataArray(
            rng.uniform(1.5, 3.0, (n_geos, n_times)),
            coords={"geo": geos, "time": times},
            dims=("geo", "time"),
            name="revenue_per_kpi",
        ),
        "population": xr.DataArray(
            rng.uniform(1e4, 1e5, (n_geos,)),
            coords={"geo": geos},
            dims=("geo",),
            name="population",
        ),
    }

    if m_ch:
        kwargs["media"] = xr.DataArray(
            media_vals,
            coords={"geo": geos, "media_time": times, "media_channel": m_ch},
            dims=("geo", "media_time", "media_channel"),
            name="media",
        )
        kwargs["media_spend"] = xr.DataArray(
            media_spend_vals,
            coords={"geo": geos, "time": times, "media_channel": m_ch},
            dims=("geo", "time", "media_channel"),
            name="media_spend",
        )

    if r_ch:
        kwargs["reach"] = xr.DataArray(
            rng.uniform(100.0, 500.0, (n_geos, n_times, len(r_ch))),
            coords={"geo": geos, "media_time": times, "rf_channel": r_ch},
            dims=("geo", "media_time", "rf_channel"),
            name="reach",
        )
        kwargs["frequency"] = xr.DataArray(
            rng.uniform(1.2, 4.5, (n_geos, n_times, len(r_ch))),
            coords={"geo": geos, "media_time": times, "rf_channel": r_ch},
            dims=("geo", "media_time", "rf_channel"),
            name="frequency",
        )
        kwargs["rf_spend"] = xr.DataArray(
            rng.uniform(400.0, 1500.0, (n_geos, n_times, len(r_ch))),
            coords={"geo": geos, "time": times, "rf_channel": r_ch},
            dims=("geo", "time", "rf_channel"),
            name="rf_spend",
        )

    data = input_data_mod.InputData(**kwargs)
    model_spec = spec_mod.ModelSpec(max_lag=max_lag)
    mmm = model_mod.Meridian(input_data=data, model_spec=model_spec)

    coords: dict[str, Any] = {
        "chain": np.arange(n_chains),
        "draw": np.arange(n_draws),
        "geo": geos,
        "time": times,
    }
    data_vars: dict[str, tuple[tuple[str, ...], np.ndarray]] = {
        "mu_t": (
            ("chain", "draw", "time"),
            rng.normal(0.0, 0.2, (n_chains, n_draws, n_times)),
        ),
        "tau_g": (
            ("chain", "draw", "geo"),
            rng.normal(0.0, 0.2, (n_chains, n_draws, n_geos)),
        ),
    }

    if m_ch:
        coords["media_channel"] = m_ch
        data_vars["alpha_m"] = (
            ("chain", "draw", "media_channel"),
            rng.uniform(0.15, 0.7, (n_chains, n_draws, len(m_ch))),
        )
        data_vars["beta_gm"] = (
            ("chain", "draw", "geo", "media_channel"),
            rng.uniform(0.08, 0.45, (n_chains, n_draws, n_geos, len(m_ch))),
        )
        data_vars["ec_m"] = (
            ("chain", "draw", "media_channel"),
            rng.uniform(0.6, 2.2, (n_chains, n_draws, len(m_ch))),
        )
        data_vars["slope_m"] = (
            ("chain", "draw", "media_channel"),
            rng.uniform(0.5, 0.95, (n_chains, n_draws, len(m_ch))),
        )

    if r_ch:
        coords["rf_channel"] = r_ch
        data_vars["alpha_rf"] = (
            ("chain", "draw", "rf_channel"),
            rng.uniform(0.15, 0.7, (n_chains, n_draws, len(r_ch))),
        )
        data_vars["beta_grf"] = (
            ("chain", "draw", "geo", "rf_channel"),
            rng.uniform(0.08, 0.45, (n_chains, n_draws, n_geos, len(r_ch))),
        )
        data_vars["ec_rf"] = (
            ("chain", "draw", "rf_channel"),
            rng.uniform(1.2, 3.0, (n_chains, n_draws, len(r_ch))),
        )
        data_vars["slope_rf"] = (
            ("chain", "draw", "rf_channel"),
            rng.uniform(0.6, 2.0, (n_chains, n_draws, len(r_ch))),
        )

    post = xr.Dataset(data_vars, coords=coords)
    mmm._inference_data = az.InferenceData(posterior=post)
    return mmm


def _assert_budget_datasets_close(
    got: xr.Dataset, ref: xr.Dataset, *, rtol: float = 1e-6
) -> None:
    for var in (
        constants.SPEND,
        constants.PCT_OF_SPEND,
        constants.INCREMENTAL_OUTCOME,
        constants.ROI,
        constants.MROI,
        constants.CPIK,
        constants.EFFECTIVENESS,
    ):
        np.testing.assert_allclose(
            got[var].values, ref[var].values, rtol=rtol, atol=1e-8, equal_nan=True
        )
    for attr in (
        constants.BUDGET,
        constants.TOTAL_INCREMENTAL_OUTCOME,
        constants.TOTAL_ROI,
    ):
        np.testing.assert_allclose(
            float(got.attrs[attr]), float(ref.attrs[attr]), rtol=rtol, atol=1e-8
        )


@pytest.fixture(scope="module")
def synthetic_mmm() -> model_mod.Meridian:
    return _build_synthetic_mmm(seed=101)


def test_fused_grid_and_response_curves_single_evaluate_call(
    synthetic_mmm: model_mod.Meridian, monkeypatch: pytest.MonkeyPatch
) -> None:
    loaded = LoadedModel("fused-model", synthetic_mmm)
    engine = loaded.optimization_engine
    assert isinstance(engine, OptimizationEngine)

    eval_mult_shapes: list[tuple[int, ...]] = []
    orig_eval_mult = loaded.counterfactuals.evaluate_multipliers

    def counted_eval_mult(*args: Any, **kwargs: Any) -> np.ndarray:
        mult = args[1] if len(args) > 1 else kwargs["multipliers"]
        eval_mult_shapes.append(tuple(np.asarray(mult).shape))
        return orig_eval_mult(*args, **kwargs)

    opt_freq_calls = 0
    orig_opt_freq = loaded.counterfactuals.evaluate_optimal_frequency

    def counted_opt_freq(*args: Any, **kwargs: Any) -> Any:
        nonlocal opt_freq_calls
        opt_freq_calls += 1
        return orig_opt_freq(*args, **kwargs)

    budget_ds_calls = 0
    orig_create_budget = optimizer_mod.BudgetOptimizer._create_budget_dataset

    def counted_create_budget(self: Any, *args: Any, **kwargs: Any) -> xr.Dataset:
        nonlocal budget_ds_calls
        budget_ds_calls += 1
        return orig_create_budget(self, *args, **kwargs)

    monkeypatch.setattr(
        loaded.counterfactuals, "evaluate_multipliers", counted_eval_mult
    )
    monkeypatch.setattr(
        loaded.counterfactuals, "evaluate_optimal_frequency", counted_opt_freq
    )
    monkeypatch.setattr(
        optimizer_mod.BudgetOptimizer, "_create_budget_dataset", counted_create_budget
    )

    kwargs = {
        "fixed_budget": True,
        "spend_constraint_lower": 0.1,
        "spend_constraint_upper": 0.1,
        "gtol": 0.05,
    }
    out = engine.run(kwargs, enrich_curves=True)

    assert isinstance(out, OptimizationRunOutput)
    assert len(eval_mult_shapes) == 1
    assert opt_freq_calls == 1
    assert budget_ds_calls == 2
    assert out.response_curves is not None
    assert list(out.response_curves.coords[constants.METRIC].values) == [constants.MEAN]
    assert out.response_curves[constants.SPEND].dims == (
        constants.SPEND_MULTIPLIER,
        constants.CHANNEL,
    )
    assert out.response_curves[constants.INCREMENTAL_OUTCOME].dims == (
        constants.SPEND_MULTIPLIER,
        constants.CHANNEL,
        constants.METRIC,
    )

    # Verify numerical parity with stock BudgetOptimizer
    monkeypatch.setattr(
        optimizer_mod.BudgetOptimizer, "_create_budget_dataset", orig_create_budget
    )
    stock_res = optimizer_mod.BudgetOptimizer(
        synthetic_mmm, analyzer=loaded.analyzers.primary
    ).optimize(**kwargs)
    _assert_budget_datasets_close(out.nonoptimized_data, stock_res.nonoptimized_data)
    _assert_budget_datasets_close(out.optimized_data, stock_res.optimized_data)

    stock_rc = stock_res.get_response_curves()
    np.testing.assert_allclose(
        out.response_curves[constants.SPEND].values,
        stock_rc[constants.SPEND].values,
        rtol=1e-6,
        atol=1e-8,
    )
    np.testing.assert_allclose(
        out.response_curves[constants.INCREMENTAL_OUTCOME]
        .sel(metric=constants.MEAN)
        .values,
        stock_rc[constants.INCREMENTAL_OUTCOME].sel(metric=constants.MEAN).values,
        rtol=1e-6,
        atol=1e-8,
    )


def test_grid_lru_cache_hit_miss_widening_and_eviction(
    synthetic_mmm: model_mod.Meridian, monkeypatch: pytest.MonkeyPatch
) -> None:
    loaded = LoadedModel("cache-model", synthetic_mmm)
    engine = OptimizationEngine(
        synthetic_mmm,
        loaded.analyzers,
        loaded.metadata,
        loaded.counterfactuals,
        max_cached_grids=2,
    )

    eval_mult_rows: list[int] = []
    orig_eval_mult = loaded.counterfactuals.evaluate_multipliers

    def counted_eval_mult(*args: Any, **kwargs: Any) -> np.ndarray:
        mult = args[1] if len(args) > 1 else kwargs["multipliers"]
        eval_mult_rows.append(int(np.asarray(mult).shape[0]))
        return orig_eval_mult(*args, **kwargs)

    opt_freq_calls = 0
    orig_opt_freq = loaded.counterfactuals.evaluate_optimal_frequency

    def counted_opt_freq(*args: Any, **kwargs: Any) -> Any:
        nonlocal opt_freq_calls
        opt_freq_calls += 1
        return orig_opt_freq(*args, **kwargs)

    monkeypatch.setattr(
        loaded.counterfactuals, "evaluate_multipliers", counted_eval_mult
    )
    monkeypatch.setattr(
        loaded.counterfactuals, "evaluate_optimal_frequency", counted_opt_freq
    )

    # 1st run (±30%, enrich_curves=True): populates cache with fused grid + RC
    engine.run(
        {
            "fixed_budget": True,
            "spend_constraint_lower": 0.3,
            "spend_constraint_upper": 0.3,
            "gtol": 0.05,
        },
        enrich_curves=True,
    )
    assert len(eval_mult_rows) == 1
    assert opt_freq_calls == 1
    fused_rows = eval_mult_rows[-1]

    # 2nd run (±20%, enrich_curves=True): hits cached grid, evaluates ONLY RC
    out_hit_rc = engine.run(
        {
            "fixed_budget": True,
            "spend_constraint_lower": 0.2,
            "spend_constraint_upper": 0.2,
            "gtol": 0.05,
        },
        enrich_curves=True,
    )
    assert len(eval_mult_rows) == 2
    assert opt_freq_calls == 1
    assert out_hit_rc.response_curves is not None
    rc_only_rows = int(out_hit_rc.response_curves.sizes[constants.SPEND_MULTIPLIER])
    assert eval_mult_rows[-1] == rc_only_rows
    assert rc_only_rows < fused_rows

    # 2nd run variant (target_roas within cached bounds, enrich_curves=False): 0 calls
    engine.run(
        {
            "fixed_budget": False,
            "target_roi": 1.0,
            "spend_constraint_lower": 0.2,
            "spend_constraint_upper": 0.2,
            "gtol": 0.05,
        },
        enrich_curves=False,
    )
    assert len(eval_mult_rows) == 2
    assert opt_freq_calls == 1

    # 3rd run (widening to ±60%): check_optimization_bounds fails -> cache miss & rebuild
    engine.run(
        {
            "fixed_budget": True,
            "spend_constraint_lower": 0.6,
            "spend_constraint_upper": 0.6,
            "gtol": 0.05,
        },
        enrich_curves=True,
    )
    assert len(eval_mult_rows) == 3
    assert opt_freq_calls == 2
    assert eval_mult_rows[-1] > fused_rows

    # LRU eviction with max_cached_grids=2 across 3 distinct slices
    lru_engine = OptimizationEngine(
        synthetic_mmm,
        loaded.analyzers,
        loaded.metadata,
        loaded.counterfactuals,
        max_cached_grids=2,
    )
    eval_mult_rows.clear()
    base = {
        "fixed_budget": True,
        "spend_constraint_lower": 0.3,
        "spend_constraint_upper": 0.3,
        "gtol": 0.05,
    }
    slice_a = {**base, "selected_geos": ["g0"]}
    slice_b = {**base, "selected_geos": ["g1"]}
    slice_c = {**base, "selected_geos": ["g2"]}

    lru_engine.run(slice_a, enrich_curves=False)  # miss -> [A]
    lru_engine.run(slice_b, enrich_curves=False)  # miss -> [A, B]
    assert len(eval_mult_rows) == 2

    lru_engine.run(slice_a, enrich_curves=False)  # hit A -> MRU [B, A]
    assert len(eval_mult_rows) == 2

    lru_engine.run(slice_c, enrich_curves=False)  # miss C -> evicts B -> [A, C]
    assert len(eval_mult_rows) == 3

    lru_engine.run(slice_a, enrich_curves=False)  # A still cached -> hit
    assert len(eval_mult_rows) == 3

    lru_engine.run(slice_b, enrich_curves=False)  # B was evicted -> miss
    assert len(eval_mult_rows) == 4


def test_future_run_with_new_data_skips_grid_cache(
    synthetic_mmm: model_mod.Meridian, monkeypatch: pytest.MonkeyPatch
) -> None:
    loaded = LoadedModel("future-model", synthetic_mmm)
    engine = loaded.optimization_engine

    # Seed historical cache first
    engine.run(
        {
            "fixed_budget": True,
            "spend_constraint_lower": 0.3,
            "spend_constraint_upper": 0.3,
            "gtol": 0.05,
        },
        enrich_curves=False,
    )
    initial_keys = list(engine._grid_cache.keys())
    assert len(initial_keys) == 1

    # Build future new_data
    opt = optimizer_mod.BudgetOptimizer(
        synthetic_mmm, analyzer=loaded.analyzers.primary
    )
    n_geos, horizon = 3, 4
    future_times = [
        d.strftime("%Y-%m-%d")
        for d in pd.date_range("2025-01-06", periods=horizon, freq="7D")
    ]
    rng = np.random.default_rng(202)
    new_data = opt.create_optimization_tensors(
        time=future_times,
        cpmu=np.array([15.0, 20.0]),
        media_spend=rng.uniform(400.0, 1200.0, (n_geos, horizon, 2)),
        cprf=np.array([2.5]),
        rf_spend=rng.uniform(300.0, 900.0, (n_geos, horizon, 1)),
        revenue_per_kpi=rng.uniform(1.5, 3.0, (n_geos, horizon)),
    )

    eval_calls = 0
    orig_eval_mult = loaded.counterfactuals.evaluate_multipliers

    def counted_eval_mult(*args: Any, **kwargs: Any) -> np.ndarray:
        nonlocal eval_calls
        eval_calls += 1
        return orig_eval_mult(*args, **kwargs)

    monkeypatch.setattr(
        loaded.counterfactuals, "evaluate_multipliers", counted_eval_mult
    )

    future_kwargs = {
        "new_data": new_data,
        "start_date": future_times[0],
        "end_date": future_times[-1],
        "fixed_budget": True,
        "spend_constraint_lower": 0.3,
        "spend_constraint_upper": 0.3,
        "gtol": 0.05,
    }
    out1 = engine.run(future_kwargs, enrich_curves=False)
    out2 = engine.run(future_kwargs, enrich_curves=False)

    assert eval_calls == 2
    assert list(engine._grid_cache.keys()) == initial_keys
    assert out1.response_curves is None
    assert out2.response_curves is None
    _assert_budget_datasets_close(out1.optimized_data, out2.optimized_data)
    assert np.isfinite(
        float(out2.optimized_data.attrs[constants.TOTAL_INCREMENTAL_OUTCOME])
    )


def test_geo_sliced_optimization_bypasses_validate_grid_bug(
    synthetic_mmm: model_mod.Meridian, monkeypatch: pytest.MonkeyPatch
) -> None:
    loaded = LoadedModel("geo-slice-model", synthetic_mmm)
    engine = loaded.optimization_engine

    geo_kwargs = {
        "selected_geos": ["g0", "g1"],
        "fixed_budget": True,
        "spend_constraint_lower": 0.3,
        "spend_constraint_upper": 0.3,
        "gtol": 0.05,
    }

    validate_grid_calls = 0
    create_grids_calls = 0

    def forbid_validate_grid(*args: Any, **kwargs: Any) -> bool:
        nonlocal validate_grid_calls
        validate_grid_calls += 1
        raise AssertionError("_validate_grid must never be called on fast path")

    def forbid_create_grids(*args: Any, **kwargs: Any) -> Any:
        nonlocal create_grids_calls
        create_grids_calls += 1
        raise AssertionError("_create_grids must never be called on fast path")

    monkeypatch.setattr(
        optimizer_mod.BudgetOptimizer, "_validate_grid", forbid_validate_grid
    )
    monkeypatch.setattr(
        optimizer_mod.BudgetOptimizer, "_create_grids", forbid_create_grids
    )

    out = engine.run(geo_kwargs, enrich_curves=True)
    # Second tighter geo-sliced call hits cached grid — still must never call _validate_grid
    out_tighter = engine.run(
        {
            **geo_kwargs,
            "spend_constraint_lower": 0.2,
            "spend_constraint_upper": 0.2,
        },
        enrich_curves=False,
    )

    assert validate_grid_calls == 0
    assert create_grids_calls == 0
    assert out.response_curves is not None
    assert out_tighter.optimization_grid is out.optimization_grid
    assert np.isfinite(
        float(out.optimized_data.attrs[constants.TOTAL_INCREMENTAL_OUTCOME])
    )

    # Confirm historical_spend is strictly geo-sliced (not all-geo)
    all_geo_spend = np.asarray(
        loaded.analyzers.primary.get_aggregated_spend().data, dtype=np.float64
    )
    assert np.all(out.optimization_grid.historical_spend < all_geo_spend)


def test_fallback_to_stock_budget_optimizer_when_unsupported_or_changepoint_effect(
    synthetic_mmm: model_mod.Meridian, monkeypatch: pytest.MonkeyPatch
) -> None:
    loaded = LoadedModel("fallback-model", synthetic_mmm)
    engine = loaded.optimization_engine
    captured_kwargs: list[dict[str, Any]] = []
    sentinel = object()
    fake_rc = xr.Dataset()

    class _FakeResults:
        nonoptimized_data = xr.Dataset()
        optimized_data = xr.Dataset()
        optimization_grid = sentinel
        new_data = None

        def get_response_curves(self) -> xr.Dataset | None:
            return fake_rc

    def fake_optimize(self: Any, **kwargs: Any) -> _FakeResults:
        captured_kwargs.append(kwargs)
        return _FakeResults()

    monkeypatch.setattr(optimizer_mod.BudgetOptimizer, "optimize", fake_optimize)

    # 1. changepoint_effect forces stock BudgetOptimizer even when fast path is supported
    assert loaded.counterfactuals.supports_fast_path() is True
    out_cp = engine.run(
        {"fixed_budget": True, "changepoint_effect": "last"},
        enrich_curves=False,
    )
    assert len(captured_kwargs) == 1
    assert captured_kwargs[0]["changepoint_effect"] == "last"
    assert out_cp.optimization_grid is sentinel
    assert out_cp.response_curves is None

    # 2. supports_fast_path() == False forces stock BudgetOptimizer and enriches curves
    monkeypatch.setattr(
        loaded.counterfactuals, "supports_fast_path", lambda **kwargs: False
    )
    out_unsup = engine.run(
        {
            "fixed_budget": True,
            "spend_constraint_lower": 0.3,
            "spend_constraint_upper": 0.3,
            "gtol": 0.05,
        },
        enrich_curves=True,
    )
    assert len(captured_kwargs) == 2
    assert isinstance(out_unsup, OptimizationRunOutput)
    assert out_unsup.optimization_grid is sentinel
    assert out_unsup.response_curves is fake_rc


def test_optimization_engine_falls_back_on_changepoint_effect_kwarg_or_changepoint_model(
    synthetic_mmm: model_mod.Meridian, monkeypatch: pytest.MonkeyPatch
) -> None:
    from meridian.analysis import changepoint_effects

    loaded = LoadedModel("cp-fallback-model", synthetic_mmm)
    engine = loaded.optimization_engine
    captured_kwargs: list[dict[str, Any]] = []
    sentinel = object()

    class _FakeResults:
        nonoptimized_data = xr.Dataset()
        optimized_data = xr.Dataset()
        optimization_grid = sentinel
        new_data = None

        def get_response_curves(self) -> xr.Dataset | None:
            return None

    def fake_optimize(self: Any, **kwargs: Any) -> _FakeResults:
        captured_kwargs.append(kwargs)
        return _FakeResults()

    monkeypatch.setattr(optimizer_mod.BudgetOptimizer, "optimize", fake_optimize)
    assert loaded.counterfactuals.supports_fast_path() is True

    # 1. Explicit changepoint_effect=Latest() routes to stock BudgetOptimizer
    out_kw = engine.run(
        {"fixed_budget": True, "changepoint_effect": changepoint_effects.Latest()},
        enrich_curves=False,
    )
    assert len(captured_kwargs) == 1
    assert captured_kwargs[0]["changepoint_effect"] == changepoint_effects.Latest()
    assert out_kw.optimization_grid is sentinel

    # 2. metadata.has_changepoints() == True routes to stock BudgetOptimizer even without kwarg
    monkeypatch.setattr(loaded.metadata, "has_changepoints", lambda: True)
    out_model = engine.run({"fixed_budget": True}, enrich_curves=False)
    assert len(captured_kwargs) == 2
    assert "changepoint_effect" not in captured_kwargs[1]
    assert out_model.optimization_grid is sentinel


def test_optimizer_facade_delegates_to_engine_but_preserves_monkeypatch_hook(
    synthetic_mmm: model_mod.Meridian, monkeypatch: pytest.MonkeyPatch
) -> None:
    loaded = LoadedModel("facade-model", synthetic_mmm)
    facade = loaded.optimizer

    captured_outputs: list[OptimizationRunOutput] = []
    orig_run = loaded.optimization_engine.run

    def counted_run(*args: Any, **kwargs: Any) -> OptimizationRunOutput:
        out = orig_run(*args, **kwargs)
        captured_outputs.append(out)
        return out

    monkeypatch.setattr(loaded.optimization_engine, "run", counted_run)

    cfg = OptimizationConfig.model_validate(
        {
            "scenario": {"type": "fixed_budget"},
            "constraint": {"mode": "global", "pct": 0.3},
        }
    )
    result = facade.run(cfg)
    assert len(captured_outputs) == 1
    assert "summary" in result
    assert "channel_tables" in result
    assert "response_curves" in result

    # Now monkeypatch meridian.analysis.optimizer.BudgetOptimizer: facade must fall
    # back to the monkeypatched class rather than calling loaded.optimization_engine.run.
    fake_opt_calls = 0
    sample_out = captured_outputs[0]

    class FakeResults:
        nonoptimized_data = sample_out.nonoptimized_data
        optimized_data = sample_out.optimized_data
        optimization_grid = sample_out.optimization_grid
        new_data = sample_out.new_data

        def get_response_curves(self) -> xr.Dataset | None:
            return sample_out.response_curves

    class FakeBudgetOptimizer:
        def __init__(self, mmm: Any, *, analyzer: Any = None) -> None:
            self.mmm = mmm
            self.analyzer = analyzer

        def optimize(self, **kwargs: Any) -> FakeResults:
            nonlocal fake_opt_calls
            fake_opt_calls += 1
            return FakeResults()

    monkeypatch.setattr(optimizer_mod, "BudgetOptimizer", FakeBudgetOptimizer)

    result_patched = facade.run(cfg)
    assert fake_opt_calls == 1
    assert len(captured_outputs) == 1
    assert result_patched["summary"] == result["summary"]


def test_excluded_dark_channel_zero_hist_spend_no_nan_at_row_zero() -> None:
    """Excluded dark channel (hist_spend == 0, lower == upper == 0) produces 0.0 at row 0, not NaN."""
    mmm = _build_synthetic_mmm(seed=303, dark_media_idx_after=(1, 4))
    loaded = LoadedModel("dark-channel-model", mmm)
    times = loaded.metadata.get_time_values()

    out = loaded.optimization_engine.run(
        {
            "start_date": times[4],
            "end_date": times[-1],
            "fixed_budget": True,
            "pct_of_spend": [0.6, 0.0, 0.4],
            "spend_constraint_lower": [0.3, 0.0, 0.3],
            "spend_constraint_upper": [0.3, 0.0, 0.3],
            "gtol": 0.05,
        },
        enrich_curves=True,
    )

    assert out.optimization_grid.historical_spend[1] == 0.0
    assert out.optimization_grid.spend_grid.values[0, 1] == 0.0
    assert out.optimization_grid.incremental_outcome_grid.values[0, 1] == 0.0
    assert not np.isnan(out.optimization_grid.incremental_outcome_grid.values[0, 1])
    assert float(out.optimized_data[constants.SPEND].sel(channel="m1").values) == 0.0
    assert (
        float(
            out.optimized_data[constants.INCREMENTAL_OUTCOME]
            .sel(channel="m1", metric=constants.MEAN)
            .values
        )
        == 0.0
    )
    assert np.isfinite(
        float(out.optimized_data.attrs[constants.TOTAL_INCREMENTAL_OUTCOME])
    )
