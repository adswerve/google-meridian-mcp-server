"""Unit tests for ResponseCurveEngine and StaticDynamicsCache."""

from __future__ import annotations

from datetime import date
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from google_meridian_mcp_server.domain.filters import AnalysisFilters
from google_meridian_mcp_server.meridian.loaded_model import AnalyzerSet, LoadedModel
from google_meridian_mcp_server.meridian.metadata import ModelMetadataInspector
from google_meridian_mcp_server.meridian.response_curve_engine import (
    ResponseCurveEngine,
    StaticDynamicsCache,
)

TIMES = ["2024-01-01", "2024-01-08", "2024-01-15", "2024-01-22"]
MEDIA_TIMES = ["2023-12-18", "2023-12-25", *TIMES]  # 2 pre-window lag weeks
GEOS = ["g0", "g1"]


def _expand_times(start: str | None, end: str | None) -> list[str] | None:
    """Mimic Meridian's expand_selected_time_dims including full-range -> None."""
    start_d = date.fromisoformat(start) if start else None
    end_d = date.fromisoformat(end) if end else None
    matched = [
        t
        for t in TIMES
        if (start_d is None or date.fromisoformat(t) >= start_d)
        and (end_d is None or date.fromisoformat(t) <= end_d)
    ]
    if len(matched) == len(TIMES):
        return None
    return matched


def _build_synthetic_mmm() -> Any:
    """Build a synthetic Meridian-like model with lag weeks, media, RF, and organic."""
    # media_spend shape (2 geos, 4 times, 2 channels):
    # chA per-week sum across geos = [80, 100, 120, 100] -> total=400, mean=100/wk
    #   g0: [50, 60, 70, 60], g1: [30, 40, 50, 40]
    # chB per-week sum across geos = [50, 60, 70, 60] -> total=240, mean=60/wk
    #   g0: [30, 35, 40, 35], g1: [20, 25, 30, 25]
    media_spend_vals = np.array(
        [
            [[50.0, 30.0], [60.0, 35.0], [70.0, 40.0], [60.0, 35.0]],
            [[30.0, 20.0], [40.0, 25.0], [50.0, 30.0], [40.0, 25.0]],
        ]
    )
    # rf_spend shape (2 geos, 4 times, 2 channels):
    # yt per-week sum across geos = [40, 40, 60, 60] -> total=200, mean=50/wk
    #   g0: [25, 25, 35, 35], g1: [15, 15, 25, 25]
    # tv per-week sum across geos = [20, 20, 20, 20] -> total=80, mean=20/wk
    rf_spend_vals = np.array(
        [
            [[25.0, 12.0], [25.0, 12.0], [35.0, 12.0], [35.0, 12.0]],
            [[15.0, 8.0], [15.0, 8.0], [25.0, 8.0], [25.0, 8.0]],
        ]
    )

    posterior = SimpleNamespace(
        alpha_m=SimpleNamespace(
            values=np.array([[[0.2, 0.4], [0.4, 0.6]]])  # (1 chain, 2 draws, 2 ch)
        ),
        alpha_rf=SimpleNamespace(values=np.array([[[0.5, 0.7], [0.7, 0.9]]])),
        alpha_om=SimpleNamespace(values=np.array([[[0.1], [0.3]]])),
        alpha_orf=SimpleNamespace(values=np.array([[[0.2], [0.4]]])),
    )

    input_data = SimpleNamespace(
        time=xr.DataArray(TIMES, coords={"time": TIMES}, dims=("time",)),
        media_time=xr.DataArray(
            MEDIA_TIMES, coords={"media_time": MEDIA_TIMES}, dims=("media_time",)
        ),
        geo=xr.DataArray(GEOS, coords={"geo": GEOS}, dims=("geo",)),
        population=xr.DataArray([1000, 500], coords={"geo": GEOS}, dims=("geo",)),
        revenue_per_kpi=xr.DataArray(
            np.ones((2, 4)), coords={"geo": GEOS, "time": TIMES}, dims=("geo", "time")
        ),
        media_channel=xr.DataArray(
            ["chA", "chB"],
            coords={"media_channel": ["chA", "chB"]},
            dims=("media_channel",),
        ),
        media=xr.DataArray(
            np.ones((2, len(MEDIA_TIMES), 2)),
            coords={
                "geo": GEOS,
                "media_time": MEDIA_TIMES,
                "media_channel": ["chA", "chB"],
            },
            dims=("geo", "media_time", "media_channel"),
        ),
        media_spend=xr.DataArray(
            media_spend_vals,
            coords={"geo": GEOS, "time": TIMES, "media_channel": ["chA", "chB"]},
            dims=("geo", "time", "media_channel"),
        ),
        rf_channel=xr.DataArray(
            ["yt", "tv"], coords={"rf_channel": ["yt", "tv"]}, dims=("rf_channel",)
        ),
        reach=xr.DataArray(
            np.ones((2, len(MEDIA_TIMES), 2)),
            coords={"geo": GEOS, "media_time": MEDIA_TIMES, "rf_channel": ["yt", "tv"]},
            dims=("geo", "media_time", "rf_channel"),
        ),
        frequency=xr.DataArray(
            np.ones((2, len(MEDIA_TIMES), 2)),
            coords={"geo": GEOS, "media_time": MEDIA_TIMES, "rf_channel": ["yt", "tv"]},
            dims=("geo", "media_time", "rf_channel"),
        ),
        rf_spend=xr.DataArray(
            rf_spend_vals,
            coords={"geo": GEOS, "time": TIMES, "rf_channel": ["yt", "tv"]},
            dims=("geo", "time", "rf_channel"),
        ),
        organic_media_channel=xr.DataArray(
            ["email"],
            coords={"organic_media_channel": ["email"]},
            dims=("organic_media_channel",),
        ),
        organic_rf_channel=xr.DataArray(
            ["podcast"],
            coords={"organic_rf_channel": ["podcast"]},
            dims=("organic_rf_channel",),
        ),
        non_media_channel=None,
        control_variable=None,
        get_all_paid_channels=lambda: np.asarray(["chA", "chB", "yt", "tv"]),
        get_all_channels=lambda: np.asarray(
            ["chA", "chB", "yt", "tv", "email", "podcast"]
        ),
    )

    return SimpleNamespace(
        is_national=False,
        input_data=input_data,
        model_context=SimpleNamespace(
            n_media_channels=2,
            n_rf_channels=2,
            input_data=input_data,
        ),
        inference_data=SimpleNamespace(posterior=posterior),
        expand_selected_time_dims=_expand_times,
    )


class _RecordingCurveAnalyzer:
    """Fake Analyzer recording response_curves, adstock_decay, optimal_freq calls."""

    def __init__(self) -> None:
        self.response_curves_calls: list[dict[str, Any]] = []
        self.get_aggregated_spend_calls: list[dict[str, Any]] = []
        self.adstock_calls: list[dict[str, Any]] = []
        self.optimal_freq_calls: list[dict[str, Any]] = []

    def get_aggregated_spend(self, **kwargs: Any) -> xr.DataArray:
        self.get_aggregated_spend_calls.append(dict(kwargs))
        selected_times = kwargs.get("selected_times")
        n_times = len(selected_times) if selected_times is not None else len(TIMES)
        channels: list[str] = []
        values: list[float] = []
        if kwargs.get("include_media", True):
            channels.extend(["chA", "chB"])
            values.extend([100.0 * n_times, 60.0 * n_times])
        if kwargs.get("include_rf", True):
            channels.extend(["yt", "tv"])
            values.extend([50.0 * n_times, 20.0 * n_times])
        return xr.DataArray(
            np.asarray(values, dtype=float),
            dims=["channel"],
            coords={"channel": channels},
        )

    def response_curves(self, **kwargs: Any) -> xr.Dataset:
        self.response_curves_calls.append(dict(kwargs))
        mults = kwargs.get("spend_multipliers")
        if mults is None:
            mults = [round(0.2 * i, 1) for i in range(11)]
        mults_arr = np.asarray(mults, dtype=float)
        cl = float(kwargs.get("confidence_level", 0.9))
        use_kpi = bool(kwargs.get("use_kpi", False))
        selected_times = kwargs.get("selected_times")
        n_times = len(selected_times) if selected_times is not None else len(TIMES)
        # Base weekly spend per channel: chA=100, chB=60, yt=50, tv=20
        base_weekly = np.array([100.0, 60.0, 50.0, 20.0])
        channels = ["chA", "chB", "yt", "tv"]
        # Total spend over window: spend = mult * base_weekly * n_times
        spend = mults_arr[:, None] * (base_weekly[None, :] * n_times)
        # Linear outcome for exact interpolation assertions:
        # slope = 2.0 for revenue, 0.5 for kpi; ci spread varies with confidence_level
        slope = 0.5 if use_kpi else 2.0
        mean_inc = spend * slope
        ci_lo_inc = mean_inc * (1.0 - 0.1 * cl)
        ci_hi_inc = mean_inc * (1.0 + 0.1 * cl)
        inc = np.stack([mean_inc, ci_lo_inc, ci_hi_inc], axis=-1)
        return xr.Dataset(
            data_vars={
                "spend": (("spend_multiplier", "channel"), spend),
                "incremental_outcome": (("spend_multiplier", "channel", "metric"), inc),
            },
            coords={
                "spend_multiplier": mults_arr,
                "channel": channels,
                "metric": ["mean", "ci_lo", "ci_hi"],
            },
        )

    def adstock_decay(self, **kwargs: Any) -> pd.DataFrame:
        self.adstock_calls.append(dict(kwargs))
        cl = float(kwargs.get("confidence_level", 0.9))
        return pd.DataFrame(
            {
                "channel": ["chA", "chA", "chB"],
                "distribution": ["prior", "posterior", "posterior"],
                "time_units": [0, 0, 0],
                "mean": [0.5, 1.0, 2.0],
                "ci_lo": [0.2, 1.0 - 0.1 * cl, 2.0 - 0.1 * cl],
                "ci_hi": [0.8, 1.0 + 0.1 * cl, 2.0 + 0.1 * cl],
            }
        )

    def optimal_freq(self, **kwargs: Any) -> xr.Dataset:
        self.optimal_freq_calls.append(dict(kwargs))
        cl = float(kwargs.get("confidence_level", 0.9))
        return xr.Dataset(
            data_vars={
                "roi": (
                    ("rf_channel", "frequency", "metric"),
                    np.array(
                        [
                            [[1.5, 1.5 - 0.1 * cl, 1.5 + 0.1 * cl], [2.0, 1.8, 2.2]],
                            [[1.0, 0.9, 1.1], [1.2, 1.1, 1.3]],
                        ]
                    ),
                ),
                "optimal_frequency": (
                    ("rf_channel", "metric"),
                    np.array([[2.0, 1.5, 2.5], [1.0, 1.0, 2.0]]),
                ),
            },
            coords={
                "rf_channel": ["yt", "tv"],
                "frequency": [1.0, 2.0],
                "metric": ["mean", "ci_lo", "ci_hi"],
            },
        )


class _RecordingStage1Analyzer:
    """Fake stage-1 mediator Analyzer recording summary_metrics calls."""

    def __init__(self, mediator_name: str, channels: list[str]) -> None:
        self.mediator_name = mediator_name
        self.channels = channels
        self.summary_calls: list[dict[str, Any]] = []

    def summary_metrics(self, **kwargs: Any) -> xr.Dataset:
        self.summary_calls.append(dict(kwargs))
        cl = float(kwargs.get("confidence_level", 0.9))
        n = len(self.channels)
        inc = np.zeros((n, 3, 2))
        cpik = np.zeros((n, 3, 2))
        spend = np.zeros((n,))
        for i in range(n):
            base = float((i + 1) * 100)
            spend[i] = base * 2.0
            # posterior index=1
            inc[i, :, 1] = [base, base * (1.0 - 0.1 * cl), base * (1.0 + 0.1 * cl)]
            cpik[i, :, 1] = [2.0, 1.8, 2.2]
        return xr.Dataset(
            data_vars={
                "incremental_outcome": (("channel", "metric", "distribution"), inc),
                "spend": (("channel",), spend),
                "cpik": (("channel", "metric", "distribution"), cpik),
            },
            coords={
                "channel": self.channels,
                "metric": ["mean", "ci_lo", "ci_hi"],
                "distribution": ["prior", "posterior"],
            },
        )


def _make_engine(
    *, max_cached_slices: int = 16
) -> tuple[ResponseCurveEngine, _RecordingCurveAnalyzer]:
    mmm = _build_synthetic_mmm()
    analyzers = AnalyzerSet(mmm)
    fake = _RecordingCurveAnalyzer()
    analyzers._primary = fake
    metadata = ModelMetadataInspector(mmm)
    engine = ResponseCurveEngine(
        mmm, analyzers, metadata, max_cached_slices=max_cached_slices
    )
    return engine, fake


def test_resolve_base_spend_uses_selected_time_units_not_media_time_lag():
    engine, _ = _make_engine()

    # Unfiltered: divides by len(input_data.time) == 4, NOT len(media_time) == 6.
    assert engine.resolve_base_spend("chA", AnalysisFilters()) == pytest.approx(100.0)
    assert engine.resolve_base_spend("chB", AnalysisFilters()) == pytest.approx(60.0)
    assert engine.resolve_base_spend("yt", AnalysisFilters()) == pytest.approx(50.0)
    assert engine.resolve_base_spend("tv", AnalysisFilters()) == pytest.approx(20.0)

    # Full-range date filter where expand_selected_time_dims returns None -> len(time)=4.
    full_range = AnalysisFilters(
        start_date=date(2024, 1, 1), end_date=date(2024, 1, 22)
    )
    assert engine.resolve_base_spend("chA", full_range) == pytest.approx(100.0)
    assert engine.resolve_base_spend("yt", full_range) == pytest.approx(50.0)

    # Geo + date slice: g0 over 2024-01-08..2024-01-15 (2 periods)
    # chA g0: [60, 70] -> sum=130 / 2 = 65.0
    # yt g0:  [25, 35] -> sum=60 / 2 = 30.0
    sliced = AnalysisFilters(
        geos=["g0"], start_date=date(2024, 1, 8), end_date=date(2024, 1, 15)
    )
    assert engine.resolve_base_spend("chA", sliced) == pytest.approx(65.0)
    assert engine.resolve_base_spend("yt", sliced) == pytest.approx(30.0)

    # Empty time range ([] != None) raises ValueError cleanly.
    empty_range = AnalysisFilters(
        start_date=date(2025, 1, 1), end_date=date(2025, 1, 8)
    )
    with pytest.raises(ValueError, match="no model time periods"):
        engine.resolve_base_spend("chA", empty_range)

    # Unknown channel / unknown geo raise ValueError.
    with pytest.raises(ValueError, match="No spend data"):
        engine.resolve_base_spend("unknown_ch", AnalysisFilters())
    with pytest.raises(ValueError, match="Unknown geo"):
        engine.resolve_base_spend("chA", AnalysisFilters(geos=["mars"]))


def test_response_curves_and_summary_share_cached_11pt_curve_keyed_by_confidence_level():
    engine, fake = _make_engine()
    filters = AnalysisFilters(
        start_date=date(2024, 1, 8), end_date=date(2024, 1, 15), use_kpi=False
    )

    curves_df = engine.response_curves(filters, confidence_level=0.9)
    summary_df = engine.response_curve_summary(filters, confidence_level=0.9)
    # Channel-filtered query on the same slice also reuses cache!
    filtered_summary_df = engine.response_curve_summary(
        filters.model_copy(update={"channels": ["chB"]}), confidence_level=0.9
    )

    assert len(fake.response_curves_calls) == 1
    assert fake.response_curves_calls[0]["confidence_level"] == 0.9
    assert fake.response_curves_calls[0]["selected_times"] == [
        "2024-01-08",
        "2024-01-15",
    ]
    assert set(curves_df["channel"].unique()) == {"chA", "chB", "yt", "tv"}
    assert {"channel", "spend", "spend_multiplier", "mean", "ci_lo", "ci_hi"} <= set(
        summary_df.columns
    )
    assert set(filtered_summary_df["channel"].unique()) == {"chB"}

    # Changing confidence_level misses cache and forwards the new confidence_level.
    summary_80 = engine.response_curve_summary(filters, confidence_level=0.8)
    assert len(fake.response_curves_calls) == 2
    assert fake.response_curves_calls[1]["confidence_level"] == 0.8
    # Verify ci_lo differs between 0.9 and 0.8 on non-zero spend.
    ch_a_90 = summary_df[
        (summary_df["channel"] == "chA") & (summary_df["spend_multiplier"] == 1.0)
    ]["ci_lo"].iloc[0]
    ch_a_80 = summary_80[
        (summary_80["channel"] == "chA") & (summary_80["spend_multiplier"] == 1.0)
    ]["ci_lo"].iloc[0]
    assert ch_a_90 != pytest.approx(ch_a_80)


def test_spend_response_reuses_exact_max_mult_ceil_bucket_and_clamps_nonpositive_max():
    engine, fake = _make_engine(max_cached_slices=2)
    filters = AnalysisFilters(use_kpi=False)

    # chA mean_spend = 100 -> max 120 -> ceil(1.2) == 2
    r1 = engine.spend_response("chA", [100.0, 120.0], filters)
    # chA mean_spend = 100 -> max 150 -> ceil(1.5) == 2 (cache hit!)
    r2 = engine.spend_response("chA", [100.0, 150.0], filters)
    # chB mean_spend = 60 -> max 90 -> ceil(1.5) == 2 (cross-channel cache hit!)
    r3 = engine.spend_response("chB", [80.0, 90.0], filters)

    assert len(fake.response_curves_calls) == 1
    mults_bucket2 = fake.response_curves_calls[0]["spend_multipliers"]
    assert len(mults_bucket2) == 50
    assert mults_bucket2[0] == pytest.approx(0.0)
    assert mults_bucket2[-1] == pytest.approx(2.0)

    # Verify linear interpolation values (slope=2.0, cl=0.9 -> ci_lo=0.91*mean, ci_hi=1.09*mean)
    assert r1[0]["mean"] == pytest.approx(200.0)
    assert r1[1]["mean"] == pytest.approx(240.0)
    assert r1[1]["ci_lo"] == pytest.approx(240.0 * 0.91)
    assert r1[1]["ci_hi"] == pytest.approx(240.0 * 1.09)
    assert r2[1]["mean"] == pytest.approx(300.0)
    assert r3[0]["mean"] == pytest.approx(160.0)
    assert r3[1]["mean"] == pytest.approx(180.0)

    # Bucket 4 uses its own exact key (order-independent)
    r4 = engine.spend_response("chA", [100.0, 350.0], filters)
    assert len(fake.response_curves_calls) == 2
    assert fake.response_curves_calls[1]["spend_multipliers"][-1] == pytest.approx(4.0)
    assert r4[1]["mean"] == pytest.approx(700.0)

    # Re-calling bucket 2 hits cache (still 2 calls total) and refreshes bucket 2 in LRU.
    engine.spend_response("chA", [100.0, 180.0], filters)
    assert len(fake.response_curves_calls) == 2

    # Non-positive max spend clamps max_mult_ceil to max(1, ...) == 1 cleanly.
    r_nonpos = engine.spend_response("chA", [-10.0, 0.0], filters)
    assert len(fake.response_curves_calls) == 3
    assert fake.response_curves_calls[2]["spend_multipliers"][-1] == pytest.approx(1.0)
    assert r_nonpos[1]["mean"] == pytest.approx(0.0)
    assert r_nonpos[0]["mean"] == pytest.approx(-20.0)

    # LRU never exceeds max_cached_slices == 2 (bucket 4 was LRU and got evicted).
    assert len(engine._curve_cache) == 2
    engine.spend_response("chA", [100.0, 120.0], filters)  # bucket 2 still cached
    assert len(fake.response_curves_calls) == 3
    engine.spend_response(
        "chA", [100.0, 350.0], filters
    )  # bucket 4 was evicted -> miss
    assert len(fake.response_curves_calls) == 4
    assert len(engine._curve_cache) == 2

    # Empty spend_values raises ValueError.
    with pytest.raises(ValueError, match="At least one spend value"):
        engine.spend_response("chA", [], filters)


def test_static_dynamics_cache_reuses_across_channel_filters_and_keys_confidence_level():
    mmm = _build_synthetic_mmm()
    med_m1 = SimpleNamespace(
        input_data=SimpleNamespace(
            get_all_paid_channels=lambda: np.asarray(["chA", "chB"])
        ),
        model_context=object(),
        inference_data=object(),
    )
    analyzers = AnalyzerSet(mmm, {"M1": med_m1})
    fake_primary = _RecordingCurveAnalyzer()
    fake_stage1 = _RecordingStage1Analyzer("M1", ["chA", "chB"])
    analyzers._primary = fake_primary
    analyzers._stage1["M1"] = fake_stage1
    metadata = ModelMetadataInspector(mmm, {"M1": med_m1})
    cache = StaticDynamicsCache(analyzers, metadata, max_cached_slices=2)

    # 1. adstock_decay: cached by confidence_level, filtered by channels from cache
    ad_all = cache.adstock_decay(AnalysisFilters(), confidence_level=0.9)
    ad_a = cache.adstock_decay(AnalysisFilters(channels=["chA"]), confidence_level=0.9)
    assert len(fake_primary.adstock_calls) == 1
    assert "distribution" not in ad_all.columns
    assert list(ad_all["channel"]) == ["chA", "chB"]
    assert list(ad_a["channel"]) == ["chA"]

    cache.adstock_decay(AnalysisFilters(), confidence_level=0.8)
    assert len(fake_primary.adstock_calls) == 2
    assert fake_primary.adstock_calls[1]["confidence_level"] == 0.8

    # 2. alpha_summary: computed once across all 4 families, filtered from cache
    alphas_all = cache.alpha_summary(AnalysisFilters())
    alphas_rf = cache.alpha_summary(AnalysisFilters(channels=["yt"]))
    assert {(r["channel"], r["channel_type"]) for r in alphas_all} == {
        ("chA", "media"),
        ("chB", "media"),
        ("yt", "rf"),
        ("tv", "rf"),
        ("email", "organic_media"),
        ("podcast", "organic_rf"),
    }
    assert [r["channel"] for r in alphas_rf] == ["yt"]

    # 3. reach_frequency: cached by (use_kpi, confidence_level, geos, times)
    rf_all = cache.reach_frequency(AnalysisFilters(), confidence_level=0.9)
    rf_yt = cache.reach_frequency(
        AnalysisFilters(channels=["yt"]), confidence_level=0.9
    )
    assert len(fake_primary.optimal_freq_calls) == 1
    assert list(rf_all.columns) == [
        "channel",
        "frequency",
        "roi",
        "ci_lo",
        "ci_hi",
        "optimal_frequency",
    ]
    assert set(rf_yt["channel"].unique()) == {"yt"}

    cache.reach_frequency(AnalysisFilters(), confidence_level=0.8)
    assert len(fake_primary.optimal_freq_calls) == 2
    assert fake_primary.optimal_freq_calls[1]["confidence_level"] == 0.8

    # Verify RF LRU cap == 2
    cache.reach_frequency(AnalysisFilters(geos=["g0"]), confidence_level=0.9)
    assert len(cache._rf_cache) == 2

    # 4. mediator_lift: cached by (mediator_name, confidence_level, geos, times), no aggregate_times
    lift_a = cache.mediator_lift(
        AnalysisFilters(channels=["chA"]), confidence_level=0.9
    )
    lift_b = cache.mediator_lift(
        AnalysisFilters(channels=["chB"]), confidence_level=0.9
    )
    lift_all = cache.mediator_lift(AnalysisFilters(), confidence_level=0.9)
    assert len(fake_stage1.summary_calls) == 1
    assert "aggregate_times" not in fake_stage1.summary_calls[0]
    assert [r["channel"] for r in lift_a] == ["chA"]
    assert [r["channel"] for r in lift_b] == ["chB"]
    assert [r["channel"] for r in lift_all] == ["chA", "chB"]

    cache.mediator_lift(AnalysisFilters(), confidence_level=0.8)
    assert len(fake_stage1.summary_calls) == 2
    assert fake_stage1.summary_calls[1]["confidence_level"] == 0.8

    # Verify mediator_lift LRU cap == 2
    cache.mediator_lift(AnalysisFilters(geos=["g0"]), confidence_level=0.9)
    assert len(cache._mediator_lift_cache) == 2


def test_loaded_model_attaches_curves_and_dynamics_engines():
    mmm = _build_synthetic_mmm()
    loaded = LoadedModel("m1", mmm)

    assert isinstance(loaded.curves, ResponseCurveEngine)
    assert isinstance(loaded.dynamics, StaticDynamicsCache)
    assert loaded.curves._analyzers is loaded.analyzers
    assert loaded.curves._metadata is loaded.metadata
    assert loaded.curves._counterfactuals is loaded.counterfactuals
    assert loaded.dynamics._analyzers is loaded.analyzers
    assert loaded.dynamics._metadata is loaded.metadata
    assert loaded.dynamics._counterfactuals is loaded.counterfactuals


class _SpyCounterfactualEngine:
    """Spy CounterfactualEngine recording fast-path checks and evaluations."""

    def __init__(self, *, fast_path: bool = True) -> None:
        self.fast_path = fast_path
        self.supports_calls: list[dict[str, Any]] = []
        self.evaluate_multipliers_calls: list[dict[str, Any]] = []
        self.evaluate_optimal_frequency_calls: list[dict[str, Any]] = []

    def supports_fast_path(self, **kwargs: Any) -> bool:
        self.supports_calls.append(dict(kwargs))
        return self.fast_path

    def evaluate_multipliers(
        self,
        filled_data: Any | None,
        multipliers: np.ndarray,
        *,
        selected_geos: Any = None,
        selected_times: Any = None,
        use_posterior: bool = True,
        use_kpi: bool = False,
        optimal_frequency: Any = None,
        return_draws: bool = False,
        batch_size: int = 100,
    ) -> np.ndarray:
        mult = np.asarray(multipliers, dtype=float)
        self.evaluate_multipliers_calls.append(
            {
                "filled_data": filled_data,
                "multipliers": mult.copy(),
                "selected_geos": selected_geos,
                "selected_times": selected_times,
                "use_posterior": use_posterior,
                "use_kpi": use_kpi,
                "optimal_frequency": optimal_frequency,
                "return_draws": return_draws,
                "batch_size": batch_size,
            }
        )
        n_times = len(selected_times) if selected_times is not None else len(TIMES)
        base_weekly = np.array([100.0, 60.0, 50.0, 20.0])
        slope = 0.5 if use_kpi else 2.0
        mean_inc = mult * (base_weekly[None, :] * n_times) * slope
        # Shape (K, n_chains=2, n_draws=3, n_paid=4); symmetric offsets around mean_inc
        offsets = np.array([[0.9, 1.0, 1.1], [0.9, 1.0, 1.1]])
        draws = mean_inc[:, None, None, :] * offsets[None, :, :, None]
        if return_draws:
            return draws
        return draws.mean(axis=(1, 2))

    def evaluate_optimal_frequency(
        self,
        filled_data: Any | None,
        *,
        selected_geos: Any = None,
        selected_times: Any = None,
        use_posterior: bool = True,
        use_kpi: bool = False,
        max_frequency: float | None = None,
        confidence_level: float = 0.9,
        return_grid: bool = False,
    ) -> tuple[np.ndarray, xr.Dataset | None]:
        self.evaluate_optimal_frequency_calls.append(
            {
                "filled_data": filled_data,
                "selected_geos": selected_geos,
                "selected_times": selected_times,
                "use_posterior": use_posterior,
                "use_kpi": use_kpi,
                "max_frequency": max_frequency,
                "confidence_level": confidence_level,
                "return_grid": return_grid,
            }
        )
        opt = np.array([2.0, 1.0], dtype=np.float64)
        if not return_grid:
            return opt, None
        cl = float(confidence_level)
        ds = xr.Dataset(
            data_vars={
                "roi": (
                    ("frequency", "rf_channel", "metric"),
                    np.array(
                        [
                            [
                                [1.5, 1.5, 1.5 - 0.1 * cl, 1.5 + 0.1 * cl],
                                [1.0, 1.0, 0.9, 1.1],
                            ],
                            [
                                [2.0, 2.0, 1.8, 2.2],
                                [1.2, 1.2, 1.1, 1.3],
                            ],
                        ]
                    ),
                ),
                "optimal_frequency": (("rf_channel",), opt),
            },
            coords={
                "frequency": [1.0, 2.0],
                "rf_channel": ["yt", "tv"],
                "metric": ["mean", "median", "ci_lo", "ci_hi"],
            },
        )
        return opt, ds


def test_standard_curves_delegate_to_counterfactual_engine_with_historical_rf_freq():
    mmm = _build_synthetic_mmm()
    analyzers = AnalyzerSet(mmm)
    fake = _RecordingCurveAnalyzer()
    analyzers._primary = fake
    metadata = ModelMetadataInspector(mmm)
    spy = _SpyCounterfactualEngine(fast_path=True)
    engine = ResponseCurveEngine(mmm, analyzers, metadata, counterfactuals=spy)

    filters = AnalysisFilters(
        start_date=date(2024, 1, 8), end_date=date(2024, 1, 15), use_kpi=False
    )
    curves_df = engine.response_curves(filters, confidence_level=0.9)
    # Summary reuses cached standard curve without re-evaluating.
    summary_df = engine.response_curve_summary(filters, confidence_level=0.9)
    # Saturation curve (50 points) also delegates to CounterfactualEngine.
    resp = engine.spend_response("chA", [100.0, 200.0], filters, confidence_level=0.9)

    assert len(fake.response_curves_calls) == 0
    assert len(spy.evaluate_multipliers_calls) == 2
    assert len(fake.get_aggregated_spend_calls) == 2
    for spend_call in fake.get_aggregated_spend_calls:
        assert spend_call["include_media"] is True
        assert spend_call["include_rf"] is True
        assert spend_call["selected_times"] == ["2024-01-08", "2024-01-15"]

    std_call, sat_call = spy.evaluate_multipliers_calls
    for call in (std_call, sat_call):
        assert call["filled_data"] is None
        assert call["optimal_frequency"] is None
        assert call["return_draws"] is True
        assert call["selected_times"] == ["2024-01-08", "2024-01-15"]
        assert call["use_kpi"] is False
    assert std_call["multipliers"].shape == (11, 4)
    assert sat_call["multipliers"].shape == (50, 4)

    assert set(curves_df.columns) == {
        "channel",
        "spend_multiplier",
        "metric",
        "spend",
        "incremental_outcome",
    }
    assert set(curves_df["metric"].unique()) == {"mean", "ci_lo", "ci_hi"}
    assert set(curves_df["channel"].unique()) == {"chA", "chB", "yt", "tv"}
    # Zero multiplier yields exactly 0.0 for all metrics.
    zero_rows = curves_df[curves_df["spend_multiplier"] == 0.0]
    assert np.all(zero_rows["incremental_outcome"].to_numpy() == 0.0)
    # chA over 2 periods: hist_spend=200, at m=1.0 -> mean=400, ci_lo < mean < ci_hi
    cha_1 = summary_df[
        (summary_df["channel"] == "chA") & (summary_df["spend_multiplier"] == 1.0)
    ].iloc[0]
    assert cha_1["spend"] == pytest.approx(200.0)
    assert cha_1["mean"] == pytest.approx(400.0)
    assert cha_1["ci_lo"] < cha_1["mean"] < cha_1["ci_hi"]

    # spend_response interpolation on chA (slope=2.0 -> 100->200, 200->400)
    assert resp[0]["mean"] == pytest.approx(200.0)
    assert resp[1]["mean"] == pytest.approx(400.0)
    assert resp[0]["ci_lo"] < resp[0]["mean"] < resp[0]["ci_hi"]


def test_response_curve_engine_falls_back_when_fast_path_unsupported():
    mmm = _build_synthetic_mmm()
    analyzers = AnalyzerSet(mmm)
    fake = _RecordingCurveAnalyzer()
    analyzers._primary = fake
    metadata = ModelMetadataInspector(mmm)
    spy = _SpyCounterfactualEngine(fast_path=False)
    engine = ResponseCurveEngine(mmm, analyzers, metadata, counterfactuals=spy)

    filters = AnalysisFilters(use_kpi=False)
    curves_df = engine.response_curves(filters, confidence_level=0.9)
    resp = engine.spend_response("chA", [100.0, 200.0], filters, confidence_level=0.9)

    assert len(spy.supports_calls) == 2
    assert len(spy.evaluate_multipliers_calls) == 0
    assert len(fake.get_aggregated_spend_calls) == 0
    assert len(fake.response_curves_calls) == 2
    assert set(curves_df.columns) == {
        "channel",
        "spend_multiplier",
        "metric",
        "spend",
        "incremental_outcome",
    }
    assert resp[0]["mean"] == pytest.approx(200.0)
    assert resp[1]["mean"] == pytest.approx(400.0)


def test_reach_frequency_delegates_to_counterfactual_engine_and_falls_back():
    mmm = _build_synthetic_mmm()
    analyzers = AnalyzerSet(mmm)
    fake = _RecordingCurveAnalyzer()
    analyzers._primary = fake
    metadata = ModelMetadataInspector(mmm)
    filters = AnalysisFilters(
        geos=["g0"],
        start_date=date(2024, 1, 8),
        end_date=date(2024, 1, 15),
        use_kpi=False,
    )

    # Fast path delegates to CounterfactualEngine.evaluate_optimal_frequency(..., return_grid=True)
    spy_fast = _SpyCounterfactualEngine(fast_path=True)
    cache_fast = StaticDynamicsCache(analyzers, metadata, counterfactuals=spy_fast)
    rf_fast = cache_fast.reach_frequency(filters, confidence_level=0.9)

    assert len(fake.optimal_freq_calls) == 0
    assert len(spy_fast.evaluate_optimal_frequency_calls) == 1
    rf_call = spy_fast.evaluate_optimal_frequency_calls[0]
    assert rf_call["filled_data"] is None
    assert rf_call["return_grid"] is True
    assert rf_call["confidence_level"] == 0.9
    assert rf_call["selected_geos"] == ["g0"]
    assert rf_call["selected_times"] == ["2024-01-08", "2024-01-15"]
    assert rf_call["use_kpi"] is False
    assert list(rf_fast.columns) == [
        "channel",
        "frequency",
        "roi",
        "ci_lo",
        "ci_hi",
        "optimal_frequency",
    ]
    yt_f2 = rf_fast[(rf_fast["channel"] == "yt") & (rf_fast["frequency"] == 2.0)].iloc[
        0
    ]
    assert yt_f2["roi"] == pytest.approx(2.0)
    assert yt_f2["optimal_frequency"] == pytest.approx(2.0)

    # Unsupported fast path falls back cleanly to analyzers.primary.optimal_freq(...)
    spy_slow = _SpyCounterfactualEngine(fast_path=False)
    cache_slow = StaticDynamicsCache(analyzers, metadata, counterfactuals=spy_slow)
    rf_slow = cache_slow.reach_frequency(filters, confidence_level=0.9)

    assert len(spy_slow.supports_calls) == 1
    assert len(spy_slow.evaluate_optimal_frequency_calls) == 0
    assert len(fake.optimal_freq_calls) == 1
    assert list(rf_slow.columns) == [
        "channel",
        "frequency",
        "roi",
        "ci_lo",
        "ci_hi",
        "optimal_frequency",
    ]
