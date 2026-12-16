"""Unit tests for shared streaming CounterfactualEngine."""

from __future__ import annotations

from types import SimpleNamespace
from unittest import mock

import arviz as az
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from meridian import constants
from meridian.analysis import analyzer as analyzer_mod
from meridian.analysis import tensors as tensors_mod
from meridian.data import input_data as input_data_mod
from meridian.model import model as model_mod
from meridian.model import spec as spec_mod

from google_meridian_mcp_server.meridian.counterfactual_engine import (
    CounterfactualEngine,
)
from google_meridian_mcp_server.meridian.loaded_model import AnalyzerSet, LoadedModel
from google_meridian_mcp_server.meridian.metadata import ModelMetadataInspector


def _build_synthetic_mmm(
    *,
    seed: int = 42,
    n_geos: int = 3,
    n_times: int = 8,
    n_media_lag_prefix: int = 0,
    media_channels: list[str] | None = None,
    rf_channels: list[str] | None = None,
    organic_media_channels: list[str] | None = None,
    n_chains: int = 1,
    n_draws: int = 2,
    max_lag: int = 2,
    hill_before_adstock: bool = False,
    saturation_spec: str | dict[str, str] = "hill",
    adstock_decay_spec: str | dict[str, str] = "geometric",
    include_ec_slope_for_linear: bool = True,
    include_prior: bool = False,
) -> model_mod.Meridian:
    """Build a small real Meridian model with deterministic synthetic posterior."""
    rng = np.random.default_rng(seed)
    geos = [f"g{i}" for i in range(n_geos)]
    n_media_times = n_times + n_media_lag_prefix
    all_dates = [
        d.strftime("%Y-%m-%d")
        for d in pd.date_range("2024-01-01", periods=n_media_times, freq="7D")
    ]
    media_times = all_dates
    times = all_dates[n_media_lag_prefix:]

    m_ch = ["m0", "m1"] if media_channels is None else list(media_channels)
    r_ch = ["rf0"] if rf_channels is None else list(rf_channels)
    om_ch = list(organic_media_channels or [])

    kwargs: dict[str, object] = {
        "kpi": xr.DataArray(
            rng.uniform(100.0, 500.0, (n_geos, n_times)),
            coords={"geo": geos, "time": times},
            dims=("geo", "time"),
            name="kpi",
        ),
        "kpi_type": constants.NON_REVENUE,
        "revenue_per_kpi": xr.DataArray(
            rng.uniform(1.5, 3.5, (n_geos, n_times)),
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
            rng.uniform(10.0, 100.0, (n_geos, n_media_times, len(m_ch))),
            coords={"geo": geos, "media_time": media_times, "media_channel": m_ch},
            dims=("geo", "media_time", "media_channel"),
            name="media",
        )
        kwargs["media_spend"] = xr.DataArray(
            rng.uniform(50.0, 200.0, (n_geos, n_times, len(m_ch))),
            coords={"geo": geos, "time": times, "media_channel": m_ch},
            dims=("geo", "time", "media_channel"),
            name="media_spend",
        )

    if r_ch:
        kwargs["reach"] = xr.DataArray(
            rng.uniform(100.0, 500.0, (n_geos, n_media_times, len(r_ch))),
            coords={"geo": geos, "media_time": media_times, "rf_channel": r_ch},
            dims=("geo", "media_time", "rf_channel"),
            name="reach",
        )
        kwargs["frequency"] = xr.DataArray(
            rng.uniform(1.2, 4.5, (n_geos, n_media_times, len(r_ch))),
            coords={"geo": geos, "media_time": media_times, "rf_channel": r_ch},
            dims=("geo", "media_time", "rf_channel"),
            name="frequency",
        )
        kwargs["rf_spend"] = xr.DataArray(
            rng.uniform(40.0, 150.0, (n_geos, n_times, len(r_ch))),
            coords={"geo": geos, "time": times, "rf_channel": r_ch},
            dims=("geo", "time", "rf_channel"),
            name="rf_spend",
        )

    if om_ch:
        kwargs["organic_media"] = xr.DataArray(
            rng.uniform(5.0, 50.0, (n_geos, n_media_times, len(om_ch))),
            coords={
                "geo": geos,
                "media_time": media_times,
                "organic_media_channel": om_ch,
            },
            dims=("geo", "media_time", "organic_media_channel"),
            name="organic_media",
        )

    data = input_data_mod.InputData(**kwargs)  # type: ignore[arg-type]
    model_spec = spec_mod.ModelSpec(
        max_lag=max_lag,
        hill_before_adstock=hill_before_adstock,
        saturation_spec=saturation_spec,
        adstock_decay_spec=adstock_decay_spec,
    )
    mmm = model_mod.Meridian(input_data=data, model_spec=model_spec)

    coords: dict[str, object] = {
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

    has_media_hill = (
        saturation_spec == "hill"
        if isinstance(saturation_spec, str)
        else any(saturation_spec.get(c, "hill") == "hill" for c in m_ch)
    )
    if m_ch:
        coords["media_channel"] = m_ch
        data_vars["alpha_m"] = (
            ("chain", "draw", "media_channel"),
            rng.uniform(0.15, 0.75, (n_chains, n_draws, len(m_ch))),
        )
        data_vars["beta_gm"] = (
            ("chain", "draw", "geo", "media_channel"),
            rng.uniform(0.05, 0.5, (n_chains, n_draws, n_geos, len(m_ch))),
        )
        if has_media_hill or include_ec_slope_for_linear:
            data_vars["ec_m"] = (
                ("chain", "draw", "media_channel"),
                rng.uniform(0.5, 2.5, (n_chains, n_draws, len(m_ch))),
            )
            data_vars["slope_m"] = (
                ("chain", "draw", "media_channel"),
                rng.uniform(0.5, 2.5, (n_chains, n_draws, len(m_ch))),
            )

    has_rf_hill = (
        saturation_spec == "hill"
        if isinstance(saturation_spec, str)
        else any(saturation_spec.get(c, "hill") == "hill" for c in r_ch)
    )
    if r_ch:
        coords["rf_channel"] = r_ch
        data_vars["alpha_rf"] = (
            ("chain", "draw", "rf_channel"),
            rng.uniform(0.15, 0.75, (n_chains, n_draws, len(r_ch))),
        )
        data_vars["beta_grf"] = (
            ("chain", "draw", "geo", "rf_channel"),
            rng.uniform(0.05, 0.5, (n_chains, n_draws, n_geos, len(r_ch))),
        )
        if has_rf_hill or include_ec_slope_for_linear:
            data_vars["ec_rf"] = (
                ("chain", "draw", "rf_channel"),
                rng.uniform(1.2, 3.2, (n_chains, n_draws, len(r_ch))),
            )
            data_vars["slope_rf"] = (
                ("chain", "draw", "rf_channel"),
                rng.uniform(0.6, 2.5, (n_chains, n_draws, len(r_ch))),
            )

    if om_ch:
        coords["organic_media_channel"] = om_ch
        data_vars["alpha_om"] = (
            ("chain", "draw", "organic_media_channel"),
            rng.uniform(0.2, 0.75, (n_chains, n_draws, len(om_ch))),
        )
        data_vars["beta_gom"] = (
            ("chain", "draw", "geo", "organic_media_channel"),
            rng.uniform(0.05, 0.4, (n_chains, n_draws, n_geos, len(om_ch))),
        )
        data_vars["ec_om"] = (
            ("chain", "draw", "organic_media_channel"),
            rng.uniform(0.5, 2.0, (n_chains, n_draws, len(om_ch))),
        )
        data_vars["slope_om"] = (
            ("chain", "draw", "organic_media_channel"),
            rng.uniform(0.5, 2.0, (n_chains, n_draws, len(om_ch))),
        )

    post = xr.Dataset(data_vars, coords=coords)
    if include_prior:
        mmm._inference_data = az.InferenceData(
            posterior=post, prior=post.copy(deep=True)
        )
    else:
        mmm._inference_data = az.InferenceData(posterior=post)
    return mmm


def _reference_incremental_by_multiplier(
    analyzer: analyzer_mod.Analyzer,
    mult_values: list[float],
    *,
    selected_geos: list[str] | None = None,
    selected_times: list[str] | None = None,
    use_kpi: bool = False,
) -> np.ndarray:
    """Evaluate stock Analyzer.incremental_outcome for each scalar multiplier."""
    n_paid = len(analyzer.model_context.input_data.get_all_paid_channels())
    post = analyzer.inference_data.posterior
    n_chains = int(post.sizes["chain"])
    n_draws = int(post.sizes["draw"])
    out = np.zeros((len(mult_values), n_chains, n_draws, n_paid), dtype=np.float64)
    for idx, m in enumerate(mult_values):
        if m == 0.0:
            out[idx] = 0.0
            continue
        inc = analyzer.incremental_outcome(
            scaling_factor0=0.0,
            scaling_factor1=m,
            selected_geos=selected_geos,
            selected_times=selected_times,
            use_kpi=use_kpi,
            include_non_paid_channels=False,
        )
        out[idx] = np.asarray(inc, dtype=np.float64)
    return out


def _make_engine(
    mmm: model_mod.Meridian,
    mediators: dict[str, model_mod.Meridian] | None = None,
) -> tuple[CounterfactualEngine, AnalyzerSet, ModelMetadataInspector]:
    analyzers = AnalyzerSet(mmm, mediators)
    metadata = ModelMetadataInspector(mmm, mediators)
    engine = CounterfactualEngine(mmm, analyzers, metadata)
    return engine, analyzers, metadata


@pytest.fixture(scope="module")
def default_engine_bundle() -> tuple[
    model_mod.Meridian, CounterfactualEngine, AnalyzerSet, ModelMetadataInspector
]:
    mmm = _build_synthetic_mmm(seed=40, n_media_lag_prefix=2, max_lag=2)
    engine, analyzers, metadata = _make_engine(mmm)
    return mmm, engine, analyzers, metadata


@pytest.fixture(scope="module")
def ff_engine_bundle() -> tuple[
    model_mod.Meridian,
    model_mod.Meridian,
    CounterfactualEngine,
    AnalyzerSet,
    ModelMetadataInspector,
]:
    stage2 = _build_synthetic_mmm(
        seed=70,
        media_channels=["m0", "m1"],
        rf_channels=[],
        organic_media_channels=["M1"],
        saturation_spec={"m0": "hill", "m1": "hill", "M1": "none"},
        adstock_decay_spec={"m0": "geometric", "m1": "binomial", "M1": "geometric"},
        max_lag=2,
    )
    mediator = _build_synthetic_mmm(
        seed=71,
        media_channels=["m0"],
        rf_channels=[],
        saturation_spec={"m0": "hill"},
        adstock_decay_spec={"m0": "geometric"},
        max_lag=2,
    )
    mediator.input_data.population.values[:] = stage2.input_data.population.values
    mediator.model_context._population = stage2.model_context.population
    engine, analyzers, metadata = _make_engine(stage2, {"M1": mediator})
    return stage2, mediator, engine, analyzers, metadata


def test_evaluate_multipliers_matches_analyzer_forward_adstock(
    default_engine_bundle,
) -> None:
    mmm, _, _, _ = default_engine_bundle
    loaded = LoadedModel("forward-model", mmm)
    assert isinstance(loaded.counterfactuals, CounterfactualEngine)
    engine = loaded.counterfactuals
    assert engine.supports_fast_path()

    mult_list = [0.0, 0.5, 1.75]
    n_paid = 3
    mult_grid = np.broadcast_to(
        np.asarray(mult_list)[:, None], (len(mult_list), n_paid)
    ).copy()

    # Full range
    ref_draws = _reference_incremental_by_multiplier(
        loaded.analyzers.primary, mult_list
    )
    got_draws = engine.evaluate_multipliers(
        None,
        mult_grid,
        selected_geos=None,
        selected_times=None,
        return_draws=True,
    )
    got_mean = engine.evaluate_multipliers(
        None,
        mult_grid,
        selected_geos=None,
        selected_times=None,
        return_draws=False,
    )
    np.testing.assert_allclose(got_draws, ref_draws, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(
        got_mean, ref_draws.mean(axis=(1, 2)), rtol=1e-10, atol=1e-10
    )

    # Subset of geos and times
    times = loaded.metadata.get_time_values()
    sel_geos = ["g0"]
    sel_times = times[2:6]
    sub_mults = [0.0, 1.4]
    sub_grid = np.broadcast_to(np.asarray(sub_mults)[:, None], (2, n_paid)).copy()
    ref_sub = _reference_incremental_by_multiplier(
        loaded.analyzers.primary,
        sub_mults,
        selected_geos=sel_geos,
        selected_times=sel_times,
    )
    got_sub_draws = engine.evaluate_multipliers(
        None,
        sub_grid,
        selected_geos=sel_geos,
        selected_times=sel_times,
        return_draws=True,
    )
    got_sub_mean = engine.evaluate_multipliers(
        None,
        sub_grid,
        selected_geos=sel_geos,
        selected_times=sel_times,
        return_draws=False,
    )
    np.testing.assert_allclose(got_sub_draws, ref_sub, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(
        got_sub_mean, ref_sub.mean(axis=(1, 2)), rtol=1e-10, atol=1e-10
    )


def test_evaluate_multipliers_hill_before_adstock_adjoint_parity() -> None:
    mmm = _build_synthetic_mmm(
        seed=20,
        hill_before_adstock=True,
        n_media_lag_prefix=2,
        max_lag=2,
    )
    engine, analyzers, metadata = _make_engine(mmm)
    mult_list = [0.0, 0.5, 1.75]
    mult_grid = np.broadcast_to(
        np.asarray(mult_list)[:, None], (len(mult_list), 3)
    ).copy()

    # Full range
    ref_full = _reference_incremental_by_multiplier(analyzers.primary, mult_list)
    got_full = engine.evaluate_multipliers(
        None,
        mult_grid,
        selected_geos=None,
        selected_times=None,
        return_draws=True,
    )
    np.testing.assert_allclose(got_full, ref_full, rtol=1e-10, atol=1e-10)

    # Sliced times
    times = metadata.get_time_values()
    sel_times = times[2:6]
    sub_mults = [0.0, 1.4]
    sub_grid = np.broadcast_to(np.asarray(sub_mults)[:, None], (2, 3)).copy()
    ref_sliced = _reference_incremental_by_multiplier(
        analyzers.primary, sub_mults, selected_times=sel_times
    )
    got_sliced = engine.evaluate_multipliers(
        None,
        sub_grid,
        selected_geos=None,
        selected_times=sel_times,
        return_draws=True,
    )
    np.testing.assert_allclose(got_sliced, ref_sliced, rtol=1e-10, atol=1e-10)


def test_evaluate_multipliers_mixed_saturation_and_binomial_decay() -> None:
    mmm = _build_synthetic_mmm(
        seed=30,
        saturation_spec={"m0": "hill", "m1": "none", "rf0": "hill"},
        adstock_decay_spec={"m0": "binomial", "m1": "geometric", "rf0": "binomial"},
        max_lag=2,
    )
    engine, analyzers, _ = _make_engine(mmm)
    assert engine.supports_fast_path()

    mult_list = [0.0, 0.4, 1.6]
    mult_grid = np.broadcast_to(
        np.asarray(mult_list)[:, None], (len(mult_list), 3)
    ).copy()
    ref_draws = _reference_incremental_by_multiplier(analyzers.primary, mult_list)
    got_draws = engine.evaluate_multipliers(
        None,
        mult_grid,
        selected_geos=None,
        selected_times=None,
        return_draws=True,
    )
    got_mean = engine.evaluate_multipliers(
        None,
        mult_grid,
        selected_geos=None,
        selected_times=None,
        return_draws=False,
    )
    np.testing.assert_allclose(got_draws, ref_draws, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(
        got_mean, ref_draws.mean(axis=(1, 2)), rtol=1e-10, atol=1e-10
    )


def test_evaluate_multipliers_ragged_nan_and_zero_multiplier(
    default_engine_bundle,
) -> None:
    _, engine, analyzers, _ = default_engine_bundle

    ragged = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.5, 0.5, 1.2],
            [1.2, 0.8, np.nan],
            [0.8, np.nan, np.nan],
        ],
        dtype=np.float64,
    )

    got_mean = engine.evaluate_multipliers(
        None,
        ragged,
        selected_geos=None,
        selected_times=None,
        return_draws=False,
    )
    got_draws = engine.evaluate_multipliers(
        None,
        ragged,
        selected_geos=None,
        selected_times=None,
        return_draws=True,
    )

    # Row 0: exact 0.0 (no NaN from 0 ** slope or 0 / 0)
    assert np.array_equal(got_mean[0], np.zeros(3, dtype=np.float64))
    assert np.array_equal(got_draws[0], np.zeros_like(got_draws[0]))

    # NaN cells preserved as NaN
    nan_mask = np.isnan(ragged)
    assert np.all(np.isnan(got_mean[nan_mask]))
    assert np.all(
        np.isnan(
            got_draws[nan_mask[:, None, None] & np.ones_like(got_draws, dtype=bool)]
        )
    )

    # Valid non-zero cells match Analyzer.incremental_outcome (deduplicated by value)
    ref_by_val = {
        v: np.asarray(
            analyzers.primary.incremental_outcome(
                scaling_factor0=0.0,
                scaling_factor1=v,
                include_non_paid_channels=False,
            ),
            dtype=np.float64,
        )
        for v in (0.5, 0.8, 1.2)
    }
    for row_idx in range(1, ragged.shape[0]):
        for col_idx in range(ragged.shape[1]):
            val = ragged[row_idx, col_idx]
            if np.isnan(val):
                continue
            ref = ref_by_val[float(val)][..., col_idx]
            np.testing.assert_allclose(
                got_draws[row_idx, :, :, col_idx], ref, rtol=1e-10, atol=1e-10
            )
            np.testing.assert_allclose(
                got_mean[row_idx, col_idx], ref.mean(), rtol=1e-10, atol=1e-10
            )


def test_evaluate_multipliers_streaming_batch_size_invariance(
    default_engine_bundle,
) -> None:
    _, engine, _, _ = default_engine_bundle
    mult_grid = np.array(
        [
            [0.0, 0.3, 0.5],
            [0.7, 1.0, 1.2],
            [1.4, 1.8, 2.0],
        ],
        dtype=np.float64,
    )

    mean_small = engine.evaluate_multipliers(
        None,
        mult_grid,
        selected_geos=None,
        selected_times=None,
        return_draws=False,
        batch_size=2,
    )
    mean_large = engine.evaluate_multipliers(
        None,
        mult_grid,
        selected_geos=None,
        selected_times=None,
        return_draws=False,
        batch_size=100,
    )
    np.testing.assert_allclose(mean_small, mean_large, rtol=1e-12, atol=1e-12)

    draws_small = engine.evaluate_multipliers(
        None,
        mult_grid,
        selected_geos=None,
        selected_times=None,
        return_draws=True,
        batch_size=2,
    )
    draws_large = engine.evaluate_multipliers(
        None,
        mult_grid,
        selected_geos=None,
        selected_times=None,
        return_draws=True,
        batch_size=100,
    )
    np.testing.assert_allclose(draws_small, draws_large, rtol=1e-12, atol=1e-12)


def test_evaluate_optimal_frequency_matches_analyzer_optimal_freq(
    default_engine_bundle, ff_engine_bundle
) -> None:
    _, engine, analyzers, _ = default_engine_bundle

    ref_ds = analyzers.primary.optimal_freq(confidence_level=0.9)
    opt_freq, got_ds = engine.evaluate_optimal_frequency(
        None,
        selected_geos=None,
        selected_times=None,
        confidence_level=0.9,
        return_grid=True,
    )
    assert got_ds is not None
    np.testing.assert_allclose(
        opt_freq, ref_ds.optimal_frequency.values, rtol=1e-10, atol=1e-10
    )
    np.testing.assert_allclose(
        got_ds.optimal_frequency.values,
        ref_ds.optimal_frequency.values,
        rtol=1e-10,
        atol=1e-10,
    )
    np.testing.assert_allclose(
        got_ds.roi.values, ref_ds.roi.values, rtol=1e-10, atol=1e-10
    )
    assert list(got_ds.coords["metric"].values) == ["mean", "median", "ci_lo", "ci_hi"]

    # Future-style filled_data with frequency=1.0 everywhere must still derive
    # max_freq from model_context.rf_tensors.frequency (non-empty freq_grid).
    n_geos, n_future = 3, 4
    future_times = [
        d.strftime("%Y-%m-%d")
        for d in pd.date_range("2025-01-06", periods=n_future, freq="7D")
    ]
    rng = np.random.default_rng(61)
    future_filled = tensors_mod.DataTensors(
        media=rng.uniform(10.0, 50.0, (n_geos, n_future, 2)),
        media_spend=rng.uniform(50.0, 150.0, (n_geos, n_future, 2)),
        reach=rng.uniform(100.0, 300.0, (n_geos, n_future, 1)),
        frequency=np.ones((n_geos, n_future, 1), dtype=np.float64),
        rf_spend=rng.uniform(40.0, 120.0, (n_geos, n_future, 1)),
        revenue_per_kpi=rng.uniform(1.5, 3.0, (n_geos, n_future)),
        time=future_times,
    )
    future_opt, future_ds = engine.evaluate_optimal_frequency(
        future_filled,
        selected_geos=None,
        selected_times=None,
        return_grid=True,
    )
    assert future_ds is not None
    assert future_ds.sizes["frequency"] == got_ds.sizes["frequency"]
    assert future_opt.shape == (1,)
    assert np.all(np.isfinite(future_opt)) and future_opt[0] >= 1.0

    # Model with n_rf == 0 raises ValueError (reuse stage2 from ff_engine_bundle which has rf_channels=[])
    stage2_no_rf = ff_engine_bundle[0]
    no_rf_engine, _, _ = _make_engine(stage2_no_rf)
    with pytest.raises(ValueError, match="reach and frequency"):
        no_rf_engine.evaluate_optimal_frequency(
            None, selected_geos=None, selected_times=None
        )


def test_evaluate_multipliers_full_funnel_mediator_adjoint_parity(
    ff_engine_bundle,
) -> None:
    _, _, engine, analyzers, metadata = ff_engine_bundle
    assert engine.supports_fast_path()

    mult_list = [0.0, 0.7, 1.3]
    mult_grid = np.broadcast_to(
        np.asarray(mult_list)[:, None], (len(mult_list), 2)
    ).copy()

    # Full time range
    ref_full = _reference_incremental_by_multiplier(analyzers.primary, mult_list)
    got_full_draws = engine.evaluate_multipliers(
        None,
        mult_grid,
        selected_geos=None,
        selected_times=None,
        return_draws=True,
    )
    got_full_mean = engine.evaluate_multipliers(
        None,
        mult_grid,
        selected_geos=None,
        selected_times=None,
        return_draws=False,
    )
    np.testing.assert_allclose(got_full_draws, ref_full, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(
        got_full_mean, ref_full.mean(axis=(1, 2)), rtol=1e-10, atol=1e-10
    )

    # Sub-window selected_times: proves Stage-1 W_indirect is NOT re-masked by selected_times
    times = metadata.get_time_values()
    sel_times = times[3:7]
    ref_sub = _reference_incremental_by_multiplier(
        analyzers.primary, mult_list, selected_times=sel_times
    )
    got_sub_draws = engine.evaluate_multipliers(
        None,
        mult_grid,
        selected_geos=None,
        selected_times=sel_times,
        return_draws=True,
    )
    got_sub_mean = engine.evaluate_multipliers(
        None,
        mult_grid,
        selected_geos=None,
        selected_times=sel_times,
        return_draws=False,
    )
    np.testing.assert_allclose(got_sub_draws, ref_sub, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(
        got_sub_mean, ref_sub.mean(axis=(1, 2)), rtol=1e-10, atol=1e-10
    )


def test_supports_fast_path_guards(default_engine_bundle, ff_engine_bundle) -> None:
    mmm, engine, _, _ = default_engine_bundle
    # 1. by_reach=False -> False; missing prior -> False
    assert engine.supports_fast_path(by_reach=True, use_posterior=True) is True
    assert engine.supports_fast_path(by_reach=False, use_posterior=True) is False
    assert engine.supports_fast_path(by_reach=True, use_posterior=False) is False

    # 2. Changepoints on Stage-2 or Stage-1 mediator -> False; empty {} -> True
    orig_cp = getattr(mmm.model_context.model_spec, "changepoints", None)
    try:
        object.__setattr__(mmm.model_context.model_spec, "changepoints", {})
        assert engine.supports_fast_path() is True
        object.__setattr__(
            mmm.model_context.model_spec, "changepoints", {"m0": ["2024-03-04"]}
        )
        assert engine.supports_fast_path() is False
    finally:
        object.__setattr__(mmm.model_context.model_spec, "changepoints", orig_cp)

    _, mediator, ff_engine, _, _ = ff_engine_bundle
    orig_med_cp = getattr(mediator.model_context.model_spec, "changepoints", None)
    try:
        assert ff_engine.supports_fast_path() is True
        object.__setattr__(
            mediator.model_context.model_spec, "changepoints", {"m0": ["2024-03-04"]}
        )
        assert ff_engine.supports_fast_path() is False
    finally:
        object.__setattr__(
            mediator.model_context.model_spec, "changepoints", orig_med_cp
        )

    # 3. Full-funnel with RF channels (in Stage 2) -> False (reuse default_mmm as Stage-2 with RF)
    ff_rf_engine, _, _ = _make_engine(mmm, {"M1": mediator})
    assert ff_rf_engine.supports_fast_path() is False

    # 4. Bare mocks (SimpleNamespace and MagicMock) -> False
    bare_ns = SimpleNamespace(
        input_data=SimpleNamespace(get_all_paid_channels=lambda: np.asarray(["m0"])),
        model_context=object(),
        inference_data=SimpleNamespace(),
    )
    assert (
        CounterfactualEngine(
            bare_ns, AnalyzerSet(bare_ns), ModelMetadataInspector(bare_ns)
        ).supports_fast_path()
        is False
    )
    bare_mock = mock.MagicMock()
    assert (
        CounterfactualEngine(
            bare_mock, AnalyzerSet(bare_mock), ModelMetadataInspector(bare_mock)
        ).supports_fast_path()
        is False
    )

    # 5. Pure-linear (saturation_spec="none") without ec_m/slope_m -> True + exact linearity
    linear_mmm = _build_synthetic_mmm(
        seed=83,
        media_channels=["m0", "m1"],
        rf_channels=[],
        saturation_spec="none",
        include_ec_slope_for_linear=False,
    )
    assert "ec_m" not in linear_mmm.inference_data.posterior
    assert "slope_m" not in linear_mmm.inference_data.posterior
    linear_engine, _, _ = _make_engine(linear_mmm)
    assert linear_engine.supports_fast_path() is True

    mult_grid = np.array([[0.0, 0.0], [0.5, 1.5], [1.0, 1.0]], dtype=np.float64)
    got_lin = linear_engine.evaluate_multipliers(
        None,
        mult_grid,
        selected_geos=None,
        selected_times=None,
        return_draws=False,
    )
    np.testing.assert_allclose(got_lin[0], [0.0, 0.0], atol=0.0)
    np.testing.assert_allclose(
        got_lin[1], got_lin[2] * np.array([0.5, 1.5]), rtol=1e-12, atol=1e-12
    )

    ref_post = linear_mmm.inference_data.posterior.assign(
        ec_m=(("chain", "draw", "media_channel"), np.ones((1, 2, 2))),
        slope_m=(("chain", "draw", "media_channel"), np.ones((1, 2, 2))),
    )
    ref_analyzer = analyzer_mod.Analyzer(
        model_context=linear_mmm.model_context,
        inference_data=az.InferenceData(posterior=ref_post),
    )
    ref_1 = np.asarray(
        ref_analyzer.incremental_outcome(
            scaling_factor0=0.0, scaling_factor1=1.0, include_non_paid_channels=False
        ),
        dtype=np.float64,
    ).mean(axis=(0, 1))
    np.testing.assert_allclose(got_lin[2], ref_1, rtol=1e-10, atol=1e-10)


def test_float32_posterior_ec_slope_matches_meridian_precision(
    default_engine_bundle,
) -> None:
    """TF-trained float32 posteriors compute ec**slope in float32 inside Meridian."""
    mmm = default_engine_bundle[0]
    orig_idata = mmm.inference_data
    post32 = orig_idata.posterior.assign(
        {
            k: orig_idata.posterior[k].astype(np.float32)
            for k in ("ec_m", "slope_m", "ec_rf", "slope_rf")
        }
    )
    mmm._inference_data = az.InferenceData(posterior=post32)
    try:
        engine, analyzers, _ = _make_engine(mmm)
        mults = [0.0, 0.75, 1.8]
        mult_grid = np.broadcast_to(
            np.asarray(mults, dtype=np.float64)[:, None], (len(mults), 3)
        ).copy()
        got = engine.evaluate_multipliers(
            None,
            mult_grid,
            selected_geos=None,
            selected_times=None,
            return_draws=True,
        )
        ref = _reference_incremental_by_multiplier(analyzers.primary, mults)
        np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12)

        got_opt_f, got_ds = engine.evaluate_optimal_frequency(
            None,
            selected_geos=None,
            selected_times=None,
            return_grid=True,
        )
        ref_ds = analyzers.primary.optimal_freq()
        assert got_ds is not None
        np.testing.assert_allclose(
            got_opt_f,
            np.asarray(ref_ds["optimal_frequency"].values, dtype=float),
            rtol=1e-12,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            np.asarray(got_ds["roi"].values, dtype=float),
            np.asarray(ref_ds["roi"].values, dtype=float),
            rtol=1e-12,
            atol=1e-12,
        )
    finally:
        mmm._inference_data = orig_idata
