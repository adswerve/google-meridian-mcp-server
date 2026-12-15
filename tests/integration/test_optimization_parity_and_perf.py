"""Real-model optimization parity, CPU latency, and warm-pool integration suite.

Verifies:
1. Exact numerical parity (rtol=1e-5, atol=1e-6 on xarray datasets and exact
   equality on every ``_sig6``-rounded JSON field) between ``OptimizationEngine``
   / ``OptimizerFacade`` and stock Meridian ``BudgetOptimizer`` across real
   ``_eval/``, ``_perf/``, ``_validation/`` models and a synthetic
   ``hill_before_adstock=True`` model.
2. Analysis parity via shared ``CounterfactualEngine`` for
   ``ResponseCurveEngine`` and ``StaticDynamicsCache.reach_frequency`` against
   stock ``Analyzer`` / ``AnalyzerFullFunnel``.
3. Warm-compute CPU latency budgets across real models (including geo+date
   sliced optimization proving stock ``_validate_grid`` is bypassed).
4. End-to-end warm local optimization worker pool reuse and grid-cache latency
   through ``AsyncSubprocessExecutor`` + ``LocalOptimizationRunRegistry``.
"""

from __future__ import annotations

import math
import os
import time
import warnings
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import arviz as az
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from google_meridian_mcp_server.domain.filters import AnalysisFilters
from google_meridian_mcp_server.domain.optimization import (
    FutureOptimizationConfig,
    OptimizationConfig,
    OptimizationRun,
    RunStatus,
)
from google_meridian_mcp_server.execution.subprocess_executor import (
    AsyncSubprocessExecutor,
)
from google_meridian_mcp_server.meridian.full_funnel.loading import load_full_funnel
from google_meridian_mcp_server.meridian.loaded_model import LoadedModel
from google_meridian_mcp_server.meridian.loader import load_meridian_model
from google_meridian_mcp_server.meridian.optimizer_facade import OptimizerFacade
from google_meridian_mcp_server.persistence.optimization_run_registry import (
    LocalOptimizationRunRegistry,
)
from scripts.validation.fixtures import (
    ensure_fixture_model,
    ensure_full_funnel_fixture,
)

pytestmark = pytest.mark.integration

RTOL = 1e-5
ATOL = 1e-6

_EVAL_ROOT = Path("models/_eval")
_PERF_ROOT = Path("models/_perf")
_VALIDATION_ROOT = Path("models/_validation")


# -- Model loading helpers & fixtures -----------------------------------------


def _load_eval_loaded_model(name: str) -> LoadedModel:
    model_path = _EVAL_ROOT / name / "model.binpb"
    if not model_path.is_file():
        pytest.skip(f"Optional eval model not present: {model_path}")
    mmm = load_meridian_model(model_path)
    return LoadedModel(f"_eval/{name}", mmm)


def _load_perf_full_funnel_model() -> LoadedModel:
    root = _PERF_ROOT / "google-full-funnel"
    stage2_path = root / "model.binpb"
    med_dir = root / "mediators"
    if not stage2_path.is_file() or not med_dir.is_dir():
        pytest.skip(f"Optional perf full-funnel model not present: {stage2_path}")
    mediator_paths = {p.stem: p for p in sorted(med_dir.glob("*.binpb"))}
    if not mediator_paths:
        pytest.skip(f"No mediator .binpb files under {med_dir}")
    mmm, mediators = load_full_funnel(stage2_path, mediator_paths)
    return LoadedModel("_perf/google-full-funnel", mmm, mediators)


def _build_synthetic_hill_before_adstock_model() -> LoadedModel:
    """Build a real Meridian model with hill_before_adstock=True and media + RF."""
    from meridian import constants
    from meridian.data import input_data as input_data_mod
    from meridian.model import model as model_mod
    from meridian.model import spec as spec_mod

    rng = np.random.default_rng(777)
    n_geos, n_times = 4, 24
    n_chains, n_draws = 2, 8
    geos = [f"g{i}" for i in range(n_geos)]
    times = [
        d.strftime("%Y-%m-%d")
        for d in pd.date_range("2024-01-01", periods=n_times, freq="7D")
    ]
    m_ch = ["m0", "m1"]
    r_ch = ["rf0"]

    data = input_data_mod.InputData(
        kpi=xr.DataArray(
            rng.uniform(200.0, 800.0, (n_geos, n_times)),
            coords={"geo": geos, "time": times},
            dims=("geo", "time"),
            name="kpi",
        ),
        kpi_type=constants.NON_REVENUE,
        revenue_per_kpi=xr.DataArray(
            rng.uniform(1.5, 3.0, (n_geos, n_times)),
            coords={"geo": geos, "time": times},
            dims=("geo", "time"),
            name="revenue_per_kpi",
        ),
        population=xr.DataArray(
            rng.uniform(1e4, 1e5, (n_geos,)),
            coords={"geo": geos},
            dims=("geo",),
            name="population",
        ),
        media=xr.DataArray(
            rng.uniform(20.0, 100.0, (n_geos, n_times, len(m_ch))),
            coords={"geo": geos, "media_time": times, "media_channel": m_ch},
            dims=("geo", "media_time", "media_channel"),
            name="media",
        ),
        media_spend=xr.DataArray(
            rng.uniform(500.0, 2000.0, (n_geos, n_times, len(m_ch))),
            coords={"geo": geos, "time": times, "media_channel": m_ch},
            dims=("geo", "time", "media_channel"),
            name="media_spend",
        ),
        reach=xr.DataArray(
            rng.uniform(100.0, 500.0, (n_geos, n_times, len(r_ch))),
            coords={"geo": geos, "media_time": times, "rf_channel": r_ch},
            dims=("geo", "media_time", "rf_channel"),
            name="reach",
        ),
        frequency=xr.DataArray(
            rng.uniform(1.2, 4.5, (n_geos, n_times, len(r_ch))),
            coords={"geo": geos, "media_time": times, "rf_channel": r_ch},
            dims=("geo", "media_time", "rf_channel"),
            name="frequency",
        ),
        rf_spend=xr.DataArray(
            rng.uniform(400.0, 1500.0, (n_geos, n_times, len(r_ch))),
            coords={"geo": geos, "time": times, "rf_channel": r_ch},
            dims=("geo", "time", "rf_channel"),
            name="rf_spend",
        ),
    )
    mmm = model_mod.Meridian(
        input_data=data,
        model_spec=spec_mod.ModelSpec(max_lag=4, hill_before_adstock=True),
    )
    post = xr.Dataset(
        {
            "mu_t": (
                ("chain", "draw", "time"),
                rng.normal(0.0, 0.2, (n_chains, n_draws, n_times)),
            ),
            "tau_g": (
                ("chain", "draw", "geo"),
                rng.normal(0.0, 0.2, (n_chains, n_draws, n_geos)),
            ),
            "alpha_m": (
                ("chain", "draw", "media_channel"),
                rng.uniform(0.15, 0.7, (n_chains, n_draws, len(m_ch))),
            ),
            "beta_gm": (
                ("chain", "draw", "geo", "media_channel"),
                rng.uniform(0.08, 0.45, (n_chains, n_draws, n_geos, len(m_ch))),
            ),
            "ec_m": (
                ("chain", "draw", "media_channel"),
                rng.uniform(0.6, 2.2, (n_chains, n_draws, len(m_ch))),
            ),
            "slope_m": (
                ("chain", "draw", "media_channel"),
                rng.uniform(0.5, 0.95, (n_chains, n_draws, len(m_ch))),
            ),
            "alpha_rf": (
                ("chain", "draw", "rf_channel"),
                rng.uniform(0.15, 0.7, (n_chains, n_draws, len(r_ch))),
            ),
            "beta_grf": (
                ("chain", "draw", "geo", "rf_channel"),
                rng.uniform(0.08, 0.45, (n_chains, n_draws, n_geos, len(r_ch))),
            ),
            "ec_rf": (
                ("chain", "draw", "rf_channel"),
                rng.uniform(1.3, 3.0, (n_chains, n_draws, len(r_ch))),
            ),
            "slope_rf": (
                ("chain", "draw", "rf_channel"),
                rng.uniform(0.6, 2.0, (n_chains, n_draws, len(r_ch))),
            ),
        },
        coords={
            "chain": np.arange(n_chains),
            "draw": np.arange(n_draws),
            "geo": geos,
            "time": times,
            "media_channel": m_ch,
            "rf_channel": r_ch,
        },
    )
    mmm._inference_data = az.InferenceData(posterior=post)
    return LoadedModel("synthetic/hill-before-adstock", mmm)


@pytest.fixture(scope="module")
def eval_geo_revenue() -> LoadedModel:
    return _load_eval_loaded_model("geo-revenue")


@pytest.fixture(scope="module")
def eval_geo_revenue_media_only() -> LoadedModel:
    return _load_eval_loaded_model("geo-revenue-media-only")


@pytest.fixture(scope="module")
def perf_google_full_funnel() -> LoadedModel:
    return _load_perf_full_funnel_model()


@pytest.fixture(scope="module")
def val_geo_full_funnel() -> LoadedModel:
    mmm, mediators = ensure_full_funnel_fixture("geo-full-funnel")
    return LoadedModel("_validation/geo-full-funnel", mmm, mediators)


@pytest.fixture(scope="module")
def val_geo_kpi_only() -> LoadedModel:
    return LoadedModel("_validation/geo-kpi-only", ensure_fixture_model("geo-kpi-only"))


@pytest.fixture(scope="module")
def val_national_revenue() -> LoadedModel:
    return LoadedModel(
        "_validation/national-revenue", ensure_fixture_model("national-revenue")
    )


@pytest.fixture(scope="module")
def synthetic_hill_before_adstock() -> LoadedModel:
    return _build_synthetic_hill_before_adstock_model()


# -- Parity assertion helpers -------------------------------------------------


def _assert_dataset_parity(
    actual: xr.Dataset,
    expected: xr.Dataset,
    *,
    context: str,
    rtol: float = RTOL,
    atol: float = ATOL,
) -> None:
    assert set(actual.data_vars) == set(expected.data_vars), (
        f"{context}: data_vars mismatch: "
        f"{sorted(actual.data_vars)} != {sorted(expected.data_vars)}"
    )
    for dim in expected.dims:
        assert dim in actual.dims, f"{context}: missing dim {dim!r}"
        assert actual.sizes[dim] == expected.sizes[dim], (
            f"{context}: dim {dim!r} size mismatch: "
            f"{actual.sizes[dim]} != {expected.sizes[dim]}"
        )
        if dim in expected.coords and dim in actual.coords:
            a_coord = np.asarray(actual.coords[dim].values)
            e_coord = np.asarray(expected.coords[dim].values)
            if np.issubdtype(a_coord.dtype, np.number) and np.issubdtype(
                e_coord.dtype, np.number
            ):
                np.testing.assert_allclose(
                    a_coord.astype(float),
                    e_coord.astype(float),
                    rtol=rtol,
                    atol=atol,
                    equal_nan=True,
                    err_msg=f"{context}: coord [{dim}] mismatch",
                )
            else:
                assert [str(v) for v in a_coord] == [str(v) for v in e_coord], (
                    f"{context}: coord [{dim}] mismatch"
                )
    for vn in sorted(expected.data_vars):
        a_arr = np.asarray(actual[vn].transpose(*expected[vn].dims).values, dtype=float)
        e_arr = np.asarray(expected[vn].values, dtype=float)
        np.testing.assert_allclose(
            a_arr,
            e_arr,
            rtol=rtol,
            atol=atol,
            equal_nan=True,
            err_msg=f"{context}: data_var [{vn}] mismatch",
        )
    for attr_name in (
        "budget",
        "total_roi",
        "total_incremental_outcome",
        "fixed_budget",
        "target_roi",
        "target_mroi",
    ):
        if attr_name not in expected.attrs:
            continue
        assert attr_name in actual.attrs, f"{context}: missing attr {attr_name!r}"
        av = actual.attrs[attr_name]
        ev = expected.attrs[attr_name]
        if isinstance(ev, bool):
            assert av == ev, f"{context}: attr [{attr_name}] {av!r} != {ev!r}"
        elif isinstance(ev, (int, float, np.number)):
            np.testing.assert_allclose(
                float(av),
                float(ev),
                rtol=rtol,
                atol=atol,
                equal_nan=True,
                err_msg=f"{context}: attr [{attr_name}] mismatch",
            )
        else:
            assert av == ev, f"{context}: attr [{attr_name}] {av!r} != {ev!r}"


def _assert_json_exact_equal(
    actual: Any,
    expected: Any,
    *,
    context: str,
) -> None:
    if isinstance(expected, dict):
        assert isinstance(actual, dict), f"{context}: expected dict, got {type(actual)}"
        assert list(actual.keys()) == list(expected.keys()), (
            f"{context}: key mismatch {list(actual.keys())} != {list(expected.keys())}"
        )
        for key in expected:
            _assert_json_exact_equal(
                actual[key], expected[key], context=f"{context}.{key}"
            )
    elif isinstance(expected, list):
        assert isinstance(actual, list), f"{context}: expected list, got {type(actual)}"
        assert len(actual) == len(expected), (
            f"{context}: len mismatch {len(actual)} != {len(expected)}"
        )
        for idx, (a_item, e_item) in enumerate(zip(actual, expected, strict=True)):
            _assert_json_exact_equal(a_item, e_item, context=f"{context}[{idx}]")
    elif isinstance(expected, float) and isinstance(actual, float):
        if math.isnan(expected) and math.isnan(actual):
            return
        assert actual == expected, f"{context}: {actual!r} != {expected!r}"
    else:
        assert actual == expected, f"{context}: {actual!r} != {expected!r}"


def _assert_df_parity(
    actual: pd.DataFrame,
    expected: pd.DataFrame,
    *,
    context: str,
    rtol: float = RTOL,
    atol: float = ATOL,
) -> None:
    assert list(actual.columns) == list(expected.columns), (
        f"{context}: columns {list(actual.columns)} != {list(expected.columns)}"
    )
    assert len(actual) == len(expected), (
        f"{context}: rows {len(actual)} != {len(expected)}"
    )
    for col in actual.columns:
        a_ser = actual[col].reset_index(drop=True)
        e_ser = expected[col].reset_index(drop=True)
        if pd.api.types.is_numeric_dtype(a_ser) or pd.api.types.is_numeric_dtype(e_ser):
            np.testing.assert_allclose(
                pd.to_numeric(a_ser, errors="raise").to_numpy(dtype=float),
                pd.to_numeric(e_ser, errors="raise").to_numpy(dtype=float),
                rtol=rtol,
                atol=atol,
                equal_nan=True,
                err_msg=f"{context} [{col}] numeric mismatch",
            )
        else:
            assert [str(v) for v in a_ser] == [str(v) for v in e_ser], (
                f"{context} [{col}] string mismatch"
            )


def _fresh_upstream_analyzer(loaded: LoadedModel) -> Any:
    """Build a fresh stock Meridian Analyzer / AnalyzerFullFunnel."""
    from meridian.analysis import analyzer as analyzer_mod

    if loaded.mediators:
        from google_meridian_mcp_server.meridian.full_funnel import (
            analyzer as ff_analyzer_mod,
        )

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="The `meridian` argument is deprecated",
                category=DeprecationWarning,
            )
            return ff_analyzer_mod.AnalyzerFullFunnel(
                meridian=loaded.mmm, mediator_models=dict(loaded.mediators)
            )
    return analyzer_mod.Analyzer(
        model_context=loaded.mmm.model_context,
        inference_data=loaded.mmm.inference_data,
    )


def _run_and_assert_optimization_parity(
    loaded: LoadedModel,
    config: OptimizationConfig | FutureOptimizationConfig,
    *,
    label: str,
) -> tuple[dict[str, Any], Any]:
    """Compare OptimizationEngine + OptimizerFacade against stock BudgetOptimizer.

    Runs stock ``BudgetOptimizer.optimize`` once, checks raw xarray parity
    (``rtol=1e-5, atol=1e-6``) on ``nonoptimized_data``, ``optimized_data``, and
    ``response_curves``, and checks exact equality on every ``_sig6``-rounded
    JSON field produced by ``OptimizerFacade``.
    """
    from meridian.analysis import optimizer as optimizer_mod

    is_future = getattr(config, "kind", "historical") == "future"
    enrich_curves = not is_future

    fast_facade = OptimizerFacade(loaded)
    stock_facade = OptimizerFacade(loaded.mmm, loaded.mediators)
    use_kpi = fast_facade.resolve_use_kpi(config)

    stock_analyzer = _fresh_upstream_analyzer(loaded)
    stock_opt = optimizer_mod.BudgetOptimizer(loaded.mmm, analyzer=stock_analyzer)
    build_kwargs = (
        fast_facade._future_kwargs if is_future else fast_facade._historical_kwargs
    )
    kwargs = build_kwargs(config, stock_opt, use_kpi)
    assumptions = kwargs.pop("_assumptions", None)

    assert loaded.counterfactuals.supports_fast_path(
        new_data=kwargs.get("new_data"),
        use_posterior=kwargs.get("use_posterior", True),
    ), f"{label}: expected CounterfactualEngine fast path to be active"

    # 1. Fast engine cold miss (clear grid cache so we test fresh grid build).
    loaded.optimization_engine._grid_cache.clear()
    fast_out = loaded.optimization_engine.run(dict(kwargs), enrich_curves=enrich_curves)

    # 2. Stock BudgetOptimizer reference.
    stock_res = stock_opt.optimize(**dict(kwargs))
    stock_curves = stock_res.get_response_curves() if enrich_curves else None

    # 3. Raw xarray Dataset parity (rtol=1e-5, atol=1e-6).
    _assert_dataset_parity(
        fast_out.nonoptimized_data,
        stock_res.nonoptimized_data,
        context=f"{label}.nonoptimized_data",
    )
    _assert_dataset_parity(
        fast_out.optimized_data,
        stock_res.optimized_data,
        context=f"{label}.optimized_data",
    )
    if enrich_curves:
        assert fast_out.response_curves is not None
        assert stock_curves is not None
        # OptimizationEngine intentionally computes metric=["mean"] for
        # OptimizerFacade._response_curve_rows (which selects metric="mean").
        _assert_dataset_parity(
            fast_out.response_curves.sel(metric="mean"),
            stock_curves.sel(metric="mean"),
            context=f"{label}.response_curves",
        )
    else:
        assert fast_out.response_curves is None

    # 4. Exact _sig6-rounded JSON parity through OptimizerFacade.
    stock_direct = None
    if stock_facade.is_full_funnel:
        stock_direct = {
            "initial": stock_facade._direct_incremental(
                stock_res, stock_res.nonoptimized_data, kwargs, use_kpi
            ),
            "optimized": stock_facade._direct_incremental(
                stock_res,
                stock_res.optimized_data,
                kwargs,
                use_kpi,
                optimal_frequency=stock_res.optimization_grid.optimal_frequency,
            ),
        }
    stock_json = stock_facade.build_result(
        stock_res.nonoptimized_data,
        stock_res.optimized_data,
        use_kpi=use_kpi,
        response_curves=stock_curves,
        assumptions=assumptions,
        direct=stock_direct,
    )

    # Run OptimizerFacade(loaded).execute(config) end-to-end (exercises grid cache
    # hit on historical runs and full facade orchestration on all runs).
    fast_json = fast_facade.execute(config)

    # Verify every required top-level section exists and matches exactly.
    required_sections = ("summary", "channel_tables", "allocation", "spend_delta")
    for section in required_sections:
        assert section in fast_json, f"{label}: missing {section!r} in fast_json"
        _assert_json_exact_equal(
            fast_json[section], stock_json[section], context=f"{label}.{section}"
        )
    if enrich_curves:
        assert "response_curves" in fast_json
        _assert_json_exact_equal(
            fast_json["response_curves"],
            stock_json["response_curves"],
            context=f"{label}.response_curves",
        )
    else:
        assert "response_curves" not in fast_json
    _assert_json_exact_equal(fast_json, stock_json, context=f"{label}.full_json")
    return fast_json, fast_out


# -- 1. Optimization Parity Tests ---------------------------------------------


@pytest.mark.parametrize(
    "scenario_kind",
    ["fixed_30pct", "target_roas_50pct", "date_geo_sliced", "future_13w"],
)
def test_eval_geo_revenue_optimization_parity(
    eval_geo_revenue: LoadedModel,
    scenario_kind: str,
) -> None:
    times = eval_geo_revenue.metadata.get_time_values()
    geos = eval_geo_revenue.metadata.geo_names()

    if scenario_kind == "fixed_30pct":
        config: OptimizationConfig | FutureOptimizationConfig = (
            OptimizationConfig.model_validate(
                {
                    "scenario": {"type": "fixed_budget"},
                    "constraint": {"mode": "global", "pct": 0.3},
                }
            )
        )
    elif scenario_kind == "target_roas_50pct":
        config = OptimizationConfig.model_validate(
            {
                "scenario": {"type": "target_roas", "target_value": 3.5},
                "constraint": {"mode": "global", "pct": 0.5},
            }
        )
    elif scenario_kind == "date_geo_sliced":
        config = OptimizationConfig.model_validate(
            {
                "scenario": {"type": "fixed_budget"},
                "constraint": {"mode": "global", "pct": 0.3},
                "start_date": times[10][:10],
                "end_date": times[-10][:10],
                "selected_geos": geos[:2],
            }
        )
    elif scenario_kind == "future_13w":
        last = date.fromisoformat(times[-1][:10])
        config = FutureOptimizationConfig.model_validate(
            {
                "scenario": {"type": "fixed_budget"},
                "constraint": {"mode": "global", "pct": 0.3},
                "future": {
                    "start_date": (last + timedelta(days=7)).isoformat(),
                    "horizon": 13,
                },
            }
        )
    else:  # pragma: no cover
        raise AssertionError(f"Unknown scenario_kind={scenario_kind!r}")

    _run_and_assert_optimization_parity(
        eval_geo_revenue, config, label=f"_eval/geo-revenue[{scenario_kind}]"
    )


def test_eval_geo_revenue_media_only_optimization_parity(
    eval_geo_revenue_media_only: LoadedModel,
) -> None:
    config = OptimizationConfig.model_validate(
        {
            "scenario": {"type": "fixed_budget"},
            "constraint": {"mode": "global", "pct": 0.3},
        }
    )
    _, fast_out = _run_and_assert_optimization_parity(
        eval_geo_revenue_media_only,
        config,
        label="_eval/geo-revenue-media-only[fixed_30pct]",
    )
    grid_rows = int(fast_out.optimization_grid.grid_dataset.sizes["grid_spend_index"])
    assert grid_rows >= 1800, f"Expected large (~1,833-row) grid, got {grid_rows}"


def test_perf_google_full_funnel_optimization_parity(
    perf_google_full_funnel: LoadedModel,
) -> None:
    config = OptimizationConfig.model_validate(
        {
            "scenario": {"type": "fixed_budget"},
            "constraint": {"mode": "global", "pct": 0.3},
        }
    )
    fast_json, _ = _run_and_assert_optimization_parity(
        perf_google_full_funnel,
        config,
        label="_perf/google-full-funnel[fixed_30pct]",
    )
    for table_name in ("initial", "optimized"):
        for row in fast_json["channel_tables"][table_name]:
            assert "incremental_outcome_direct" in row
            assert "incremental_outcome_indirect" in row


def test_validation_geo_full_funnel_optimization_parity(
    val_geo_full_funnel: LoadedModel,
) -> None:
    assert len(val_geo_full_funnel.mediators) == 2
    config = OptimizationConfig.model_validate(
        {
            "scenario": {"type": "fixed_budget"},
            "constraint": {"mode": "global", "pct": 0.3},
        }
    )
    fast_json, _ = _run_and_assert_optimization_parity(
        val_geo_full_funnel,
        config,
        label="_validation/geo-full-funnel[fixed_30pct]",
    )
    for table_name in ("initial", "optimized"):
        for row in fast_json["channel_tables"][table_name]:
            assert "incremental_outcome_direct" in row
            assert "incremental_outcome_indirect" in row


@pytest.mark.parametrize("scenario_kind", ["fixed_30pct", "target_cpik_50pct"])
def test_validation_geo_kpi_only_optimization_parity(
    val_geo_kpi_only: LoadedModel,
    scenario_kind: str,
) -> None:
    assert not val_geo_kpi_only.metadata.has_revenue_per_kpi()
    if scenario_kind == "fixed_30pct":
        config = OptimizationConfig.model_validate(
            {
                "scenario": {"type": "fixed_budget"},
                "constraint": {"mode": "global", "pct": 0.3},
                "use_kpi": True,
            }
        )
    else:
        # In KPI mode, target_roas.target_value is a CPIK target inverted internally.
        config = OptimizationConfig.model_validate(
            {
                "scenario": {"type": "target_roas", "target_value": 1.0},
                "constraint": {"mode": "global", "pct": 0.5},
                "use_kpi": True,
            }
        )
    fast_json, _ = _run_and_assert_optimization_parity(
        val_geo_kpi_only,
        config,
        label=f"_validation/geo-kpi-only[{scenario_kind}]",
    )
    assert fast_json["outcome_mode"] == "kpi"


def test_validation_national_revenue_optimization_parity(
    val_national_revenue: LoadedModel,
) -> None:
    config = OptimizationConfig.model_validate(
        {
            "scenario": {"type": "fixed_budget"},
            "constraint": {"mode": "global", "pct": 0.3},
        }
    )
    _run_and_assert_optimization_parity(
        val_national_revenue,
        config,
        label="_validation/national-revenue[fixed_30pct]",
    )


def test_synthetic_hill_before_adstock_optimization_parity(
    synthetic_hill_before_adstock: LoadedModel,
) -> None:
    assert synthetic_hill_before_adstock.mmm.model_spec.hill_before_adstock is True
    config = OptimizationConfig.model_validate(
        {
            "scenario": {"type": "fixed_budget"},
            "constraint": {"mode": "global", "pct": 0.3},
        }
    )
    _run_and_assert_optimization_parity(
        synthetic_hill_before_adstock,
        config,
        label="synthetic/hill-before-adstock[fixed_30pct]",
    )


# -- 2. Analysis Parity via Shared CounterfactualEngine -----------------------


def _ds_to_df(ds: xr.Dataset) -> pd.DataFrame:
    if hasattr(ds, "coords") and "distribution" in ds.coords:
        ds = ds.sel(distribution="posterior", drop=True)
    frames = [ds[vn].to_dataframe(name=vn).reset_index() for vn in ds.data_vars]
    out = frames[0]
    for frame in frames[1:]:
        out = out.merge(frame, how="outer")
    if "distribution" in out.columns:
        out = out.drop(columns=["distribution"])
    return out


def _assert_response_curve_and_spend_response_parity(
    loaded: LoadedModel,
    *,
    filters: AnalysisFilters,
    label: str,
) -> None:
    assert loaded.counterfactuals.supports_fast_path()
    upstream = _fresh_upstream_analyzer(loaded)

    selected_geos = list(filters.geos) or None
    selected_times = (
        loaded.mmm.model_context.expand_selected_time_dims(
            filters.start_date.isoformat() if filters.start_date else None,
            filters.end_date.isoformat() if filters.end_date else None,
        )
        if filters.start_date is not None or filters.end_date is not None
        else None
    )
    use_kpi = loaded.metadata.resolve_use_kpi(filters)

    # 1. ResponseCurveEngine.response_curves vs stock Analyzer.response_curves
    loaded.curves._curve_cache.clear()
    got_curves = loaded.curves.response_curves(filters)
    up_ds = upstream.response_curves(
        selected_geos=selected_geos,
        selected_times=selected_times,
        use_kpi=use_kpi,
        confidence_level=0.9,
    )
    _assert_df_parity(got_curves, _ds_to_df(up_ds), context=f"{label}.response_curves")

    # 2. ResponseCurveEngine.spend_response vs stock Analyzer.response_curves
    ch = loaded.metadata.paid_channels()[0]
    base_spend, time_units = loaded.curves.channel_mean_spend(ch, filters)
    spend_points = [base_spend, base_spend * 1.25]
    got_resp = loaded.curves.spend_response(ch, spend_points, filters)

    max_mult_ceil = max(1, math.ceil(max(spend_points) / base_spend))
    up_sat_ds = upstream.response_curves(
        spend_multipliers=list(np.linspace(0.0, float(max_mult_ceil), 50)),
        selected_geos=selected_geos,
        selected_times=selected_times,
        use_kpi=use_kpi,
        confidence_level=0.9,
    )
    up_sat_df = _ds_to_df(up_sat_ds)
    ch_df = up_sat_df[up_sat_df["channel"] == ch]
    spend_arr = np.asarray(spend_points, dtype=float)
    for metric_name in ("mean", "ci_lo", "ci_hi"):
        mdf = ch_df[ch_df["metric"] == metric_name].sort_values("spend")
        xp = mdf["spend"].to_numpy(dtype=float) / time_units
        fp = mdf["incremental_outcome"].to_numpy(dtype=float) / time_units
        expected_vals = np.interp(spend_arr, xp, fp)
        actual_vals = np.array([pt[metric_name] for pt in got_resp], dtype=float)
        np.testing.assert_allclose(
            actual_vals,
            expected_vals,
            rtol=RTOL,
            atol=ATOL,
            err_msg=f"{label}.spend_response[{metric_name}]",
        )


def _assert_reach_frequency_parity(
    loaded: LoadedModel,
    *,
    filters: AnalysisFilters,
    label: str,
) -> None:
    upstream = _fresh_upstream_analyzer(loaded)
    selected_geos = list(filters.geos) or None
    selected_times = (
        loaded.mmm.model_context.expand_selected_time_dims(
            filters.start_date.isoformat() if filters.start_date else None,
            filters.end_date.isoformat() if filters.end_date else None,
        )
        if filters.start_date is not None or filters.end_date is not None
        else None
    )
    use_kpi = loaded.metadata.resolve_use_kpi(filters)

    loaded.dynamics._rf_cache.clear()
    got_df = loaded.dynamics.reach_frequency(filters, confidence_level=0.9)

    ds = upstream.optimal_freq(
        selected_geos=selected_geos,
        selected_times=selected_times,
        use_kpi=use_kpi,
        confidence_level=0.9,
    )
    roi = ds["roi"].to_dataframe(name="roi").reset_index()
    roi_wide = (
        roi.pivot(index=["rf_channel", "frequency"], columns="metric", values="roi")
        .reset_index()
        .rename(columns={"mean": "roi"})
    )
    optimal = (
        ds["optimal_frequency"].to_dataframe(name="optimal_frequency").reset_index()
    )
    if "metric" in optimal.columns:
        optimal = optimal[optimal["metric"] == "mean"].drop(columns="metric")
    exp_df = roi_wide.merge(optimal, on="rf_channel").rename(
        columns={"rf_channel": "channel"}
    )
    ordered = ["channel", "frequency", "roi", "ci_lo", "ci_hi", "optimal_frequency"]
    exp_df = exp_df.reindex(columns=[c for c in ordered if c in exp_df.columns])
    exp_df.columns.name = None

    _assert_df_parity(got_df, exp_df, context=f"{label}.reach_frequency")


@pytest.mark.parametrize("use_subset", [False, True], ids=["full", "subset"])
def test_analysis_parity_eval_geo_revenue(
    eval_geo_revenue: LoadedModel,
    use_subset: bool,
) -> None:
    times = eval_geo_revenue.metadata.get_time_values()
    geos = eval_geo_revenue.metadata.geo_names()
    filters = (
        AnalysisFilters(
            start_date=date.fromisoformat(times[10][:10]),
            end_date=date.fromisoformat(times[-10][:10]),
            geos=geos[:2],
        )
        if use_subset
        else AnalysisFilters()
    )
    tag = f"_eval/geo-revenue({'subset' if use_subset else 'full'})"
    _assert_response_curve_and_spend_response_parity(
        eval_geo_revenue, filters=filters, label=tag
    )
    _assert_reach_frequency_parity(eval_geo_revenue, filters=filters, label=tag)


@pytest.mark.parametrize("use_subset", [False, True], ids=["full", "subset"])
def test_analysis_parity_perf_google_full_funnel(
    perf_google_full_funnel: LoadedModel,
    use_subset: bool,
) -> None:
    times = perf_google_full_funnel.metadata.get_time_values()
    geos = perf_google_full_funnel.metadata.geo_names()
    filters = (
        AnalysisFilters(
            start_date=date.fromisoformat(times[12][:10]),
            end_date=date.fromisoformat(times[-12][:10]),
            geos=geos[:4],
        )
        if use_subset
        else AnalysisFilters()
    )
    tag = f"_perf/google-full-funnel({'subset' if use_subset else 'full'})"
    _assert_response_curve_and_spend_response_parity(
        perf_google_full_funnel, filters=filters, label=tag
    )


# -- 3. CPU Latency Budgets (Warm Compute) ------------------------------------


def test_cpu_latency_eval_geo_revenue_fixed(eval_geo_revenue: LoadedModel) -> None:
    facade = OptimizerFacade(eval_geo_revenue)
    config = OptimizationConfig.model_validate(
        {
            "scenario": {"type": "fixed_budget"},
            "constraint": {"mode": "global", "pct": 0.3},
        }
    )
    # Warm up JAX JIT, then clear grid cache to measure warm full compute.
    facade.run(config)
    eval_geo_revenue.optimization_engine._grid_cache.clear()

    t0 = time.perf_counter()
    res = facade.run(config)
    elapsed = time.perf_counter() - t0
    print(f"\n[CPU Perf] _eval/geo-revenue fixed +-30%: {elapsed:.3f}s (budget < 1.0s)")
    assert res["summary"]["optimized_budget"] > 0
    assert elapsed < 1.0, f"Expected < 1.0s, got {elapsed:.3f}s"


def test_cpu_latency_eval_geo_revenue_date_geo_sliced(
    eval_geo_revenue: LoadedModel,
) -> None:
    times = eval_geo_revenue.metadata.get_time_values()
    geos = eval_geo_revenue.metadata.geo_names()
    facade = OptimizerFacade(eval_geo_revenue)
    config_30 = OptimizationConfig.model_validate(
        {
            "scenario": {"type": "fixed_budget"},
            "constraint": {"mode": "global", "pct": 0.3},
            "start_date": times[10][:10],
            "end_date": times[-10][:10],
            "selected_geos": geos[:2],
        }
    )
    config_20 = OptimizationConfig.model_validate(
        {
            "scenario": {"type": "fixed_budget"},
            "constraint": {"mode": "global", "pct": 0.2},
            "start_date": times[10][:10],
            "end_date": times[-10][:10],
            "selected_geos": geos[:2],
        }
    )
    # Warm up, then clear grid cache to measure warm full compute on geo+date slice.
    facade.run(config_30)
    eval_geo_revenue.optimization_engine._grid_cache.clear()

    t0 = time.perf_counter()
    res_30 = facade.run(config_30)
    elapsed_miss = time.perf_counter() - t0
    assert len(eval_geo_revenue.optimization_engine._grid_cache) == 1
    grid_before = next(iter(eval_geo_revenue.optimization_engine._grid_cache.values()))[
        0
    ]

    # Tighter bounds on the same geo+date slice must hit the LRU grid cache
    # without triggering Meridian's buggy _validate_grid.
    t1 = time.perf_counter()
    res_20 = facade.run(config_20)
    elapsed_hit = time.perf_counter() - t1

    print(
        f"\n[CPU Perf] _eval/geo-revenue date+geo sliced: "
        f"miss={elapsed_miss:.3f}s hit={elapsed_hit:.3f}s (budget < 1.0s)"
    )
    assert res_30["summary"]["optimized_budget"] > 0
    assert res_20["summary"]["optimized_budget"] > 0
    assert len(eval_geo_revenue.optimization_engine._grid_cache) == 1
    grid_after = next(iter(eval_geo_revenue.optimization_engine._grid_cache.values()))[
        0
    ]
    assert grid_after is grid_before, (
        "Expected tighter geo+date slice to reuse the exact cached OptimizationGrid"
    )
    assert elapsed_miss < 1.0, f"Expected < 1.0s, got {elapsed_miss:.3f}s"
    assert elapsed_hit < 1.0, f"Expected cache hit < 1.0s, got {elapsed_hit:.3f}s"


def test_cpu_latency_eval_geo_revenue_media_only(
    eval_geo_revenue_media_only: LoadedModel,
) -> None:
    facade = OptimizerFacade(eval_geo_revenue_media_only)
    config = OptimizationConfig.model_validate(
        {
            "scenario": {"type": "fixed_budget"},
            "constraint": {"mode": "global", "pct": 0.3},
        }
    )
    facade.run(config)
    eval_geo_revenue_media_only.optimization_engine._grid_cache.clear()

    t0 = time.perf_counter()
    res = facade.run(config)
    elapsed = time.perf_counter() - t0
    print(
        f"\n[CPU Perf] _eval/geo-revenue-media-only (~1833-row grid): "
        f"{elapsed:.3f}s (budget < 1.5s)"
    )
    assert res["summary"]["optimized_budget"] > 0
    assert elapsed < 1.5, f"Expected < 1.5s, got {elapsed:.3f}s"


def test_cpu_latency_perf_google_full_funnel(
    perf_google_full_funnel: LoadedModel,
) -> None:
    facade = OptimizerFacade(perf_google_full_funnel)
    config = OptimizationConfig.model_validate(
        {
            "scenario": {"type": "fixed_budget"},
            "constraint": {"mode": "global", "pct": 0.3},
        }
    )
    facade.run(config)
    perf_google_full_funnel.optimization_engine._grid_cache.clear()

    t0 = time.perf_counter()
    res = facade.run(config)
    elapsed = time.perf_counter() - t0
    print(
        f"\n[CPU Perf] _perf/google-full-funnel (20gx156w, 400d): "
        f"{elapsed:.3f}s (budget < 4.0s)"
    )
    assert res["summary"]["optimized_budget"] > 0
    assert elapsed < 4.0, f"Expected < 4.0s, got {elapsed:.3f}s"


def test_cpu_latency_cold_reach_frequency_eval_geo_revenue(
    eval_geo_revenue: LoadedModel,
) -> None:
    eval_geo_revenue.dynamics._rf_cache.clear()
    t0 = time.perf_counter()
    df = eval_geo_revenue.dynamics.reach_frequency(AnalysisFilters())
    elapsed = time.perf_counter() - t0
    print(
        f"\n[CPU Perf] _eval/geo-revenue cold reach_frequency: "
        f"{elapsed:.3f}s (budget < 0.5s)"
    )
    assert not df.empty
    assert elapsed < 0.5, f"Expected < 0.5s, got {elapsed:.3f}s"


# -- 4. End-to-End Warm Local Optimization Pool Reuse -------------------------


def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _wait_until(predicate, *, timeout: float = 120.0, step: float = 0.02) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(step)
    raise AssertionError(f"condition not met within {timeout}s")


def _make_local_run(
    run_id: str,
    model_id: str,
    *,
    pct: float,
) -> OptimizationRun:
    cfg = OptimizationConfig.model_validate(
        {
            "scenario": {"type": "fixed_budget"},
            "constraint": {"mode": "global", "pct": pct},
        }
    )
    return OptimizationRun(
        run_id=run_id,
        label=f"warm-pool-{run_id}",
        model_id=model_id,
        config=cfg,
        config_fingerprint=f"fp-{run_id}",
        compute_tier_requested="local",
        compute_tier_resolved="local",
        size_score=1,
        created_at="2026-12-15T00:00:00+00:00",
        meridian_version="2.2.2",
        server_version="0.4.0",
    )


def test_warm_local_optimization_pool_end_to_end_reuse(tmp_path: Path) -> None:
    if (_EVAL_ROOT / "geo-revenue" / "model.binpb").is_file():
        models_root = _EVAL_ROOT
        model_id = "geo-revenue"
    else:
        ensure_fixture_model("national-revenue")
        models_root = _VALIDATION_ROOT
        model_id = "national-revenue"

    runs_root = tmp_path / "runs_registry"
    registry = LocalOptimizationRunRegistry(str(runs_root))
    executor = AsyncSubprocessExecutor(
        registry,
        max_parallel=1,
        log_root=tmp_path / "worker_logs",
        max_rss_mib=4096,
        env_base={
            "PERSISTENCE_BACKEND": "local",
            "LOCAL_MODELS_ROOT": str(models_root.resolve()),
            "OPTIMIZATION_RUNS_ROOT": str(runs_root),
            "MODEL_CACHE_ROOT": str(tmp_path / "model_cache"),
        },
    )
    worker_pid = 0
    try:
        # Run 1 (cold worker boot + model load + grid build at +-30%).
        run1 = _make_local_run("warm-pool-r1", model_id, pct=0.3)
        registry.create(run1)
        t0 = time.perf_counter()
        executor.submit(run1)
        _wait_until(
            lambda: (
                run1.run_id not in executor._handles
                or getattr(executor._handles[run1.run_id], "done", False)
            ),
            timeout=180.0,
        )
        executor.pump()
        elapsed_1 = time.perf_counter() - t0

        state1 = registry.get_state(run1.run_id)
        assert state1.status == RunStatus.COMPLETED, f"Run 1 failed: {state1}"
        assert executor.total_spawns == 1
        assert len(executor._idle_slots) == 1
        worker_pid = executor._idle_slots[0].proc.pid
        assert worker_pid > 0
        res1 = registry.get_result(run1.run_id)
        assert res1["summary"]["optimized_budget"] > 0

        # Run 2 (tighter +-20% constraint hits warm worker + in-worker LRU grid cache).
        run2 = _make_local_run("warm-pool-r2", model_id, pct=0.2)
        registry.create(run2)
        t1 = time.perf_counter()
        executor.submit(run2)
        _wait_until(
            lambda: (
                run2.run_id not in executor._handles
                or getattr(executor._handles[run2.run_id], "done", False)
            ),
            timeout=60.0,
        )
        executor.pump()
        elapsed_2 = time.perf_counter() - t1

        state2 = registry.get_state(run2.run_id)
        assert state2.status == RunStatus.COMPLETED, f"Run 2 failed: {state2}"
        assert executor.total_spawns == 1
        assert len(executor._idle_slots) == 1
        assert executor._idle_slots[0].proc.pid == worker_pid
        res2 = registry.get_result(run2.run_id)
        assert res2["summary"]["optimized_budget"] > 0

        print(
            f"\n[Warm Opt Pool] model={model_id} "
            f"run1_cold={elapsed_1:.3f}s run2_warm_hit={elapsed_2:.3f}s "
            f"(budget < 1.5s) spawns={executor.total_spawns}"
        )
        assert elapsed_2 < 1.5, (
            f"Expected 2nd warm run (grid cache hit) < 1.5s, got {elapsed_2:.3f}s"
        )
    finally:
        executor.shutdown()

    assert len(executor._idle_slots) == 0
    assert not _pid_is_alive(worker_pid)
