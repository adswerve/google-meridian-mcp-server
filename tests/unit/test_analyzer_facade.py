"""Unit tests for thin AnalyzerFacade public delegation behavior."""

from __future__ import annotations

from datetime import date
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from google_meridian_mcp_server.domain.errors import ObjectiveNotAvailableError
from google_meridian_mcp_server.domain.filters import AnalysisFilters
from google_meridian_mcp_server.meridian.analyzer_facade import AnalyzerFacade
from google_meridian_mcp_server.meridian.loaded_model import LoadedModel
from google_meridian_mcp_server.meridian.response_curve_engine import (
    ResponseCurveEngine,
)

TIMES = ["2024-01-01", "2024-01-08"]
GEOS = ["us"]


def _build_synthetic_model(*, has_revenue: bool = True) -> SimpleNamespace:
    rpk = (
        xr.DataArray(
            [[2.0, 2.0]], coords={"geo": GEOS, "time": TIMES}, dims=("geo", "time")
        )
        if has_revenue
        else None
    )
    input_data = SimpleNamespace(
        time=xr.DataArray(TIMES, coords={"time": TIMES}, dims=("time",)),
        geo=xr.DataArray(GEOS, coords={"geo": GEOS}, dims=("geo",)),
        population=xr.DataArray([100], coords={"geo": GEOS}, dims=("geo",)),
        kpi=xr.DataArray(
            [[11.0, 13.0]], coords={"geo": GEOS, "time": TIMES}, dims=("geo", "time")
        ),
        kpi_type="non_revenue",
        revenue_per_kpi=rpk,
        media_channel=xr.DataArray(
            ["search"], coords={"media_channel": ["search"]}, dims=("media_channel",)
        ),
        media=xr.DataArray(
            [[[100.0], [120.0]]],
            coords={"geo": GEOS, "media_time": TIMES, "media_channel": ["search"]},
            dims=("geo", "media_time", "media_channel"),
        ),
        media_spend=xr.DataArray(
            [[[100.0], [200.0]]],
            coords={"geo": GEOS, "time": TIMES, "media_channel": ["search"]},
            dims=("geo", "time", "media_channel"),
        ),
        rf_channel=xr.DataArray(
            ["youtube"], coords={"rf_channel": ["youtube"]}, dims=("rf_channel",)
        ),
        reach=xr.DataArray(
            [[[50.0], [50.0]]],
            coords={"geo": GEOS, "media_time": TIMES, "rf_channel": ["youtube"]},
            dims=("geo", "media_time", "rf_channel"),
        ),
        frequency=xr.DataArray(
            [[[2.0], [2.0]]],
            coords={"geo": GEOS, "media_time": TIMES, "rf_channel": ["youtube"]},
            dims=("geo", "media_time", "rf_channel"),
        ),
        rf_spend=xr.DataArray(
            [[[40.0], [60.0]]],
            coords={"geo": GEOS, "time": TIMES, "rf_channel": ["youtube"]},
            dims=("geo", "time", "rf_channel"),
        ),
        organic_media_channel=xr.DataArray(
            ["email"],
            coords={"organic_media_channel": ["email"]},
            dims=("organic_media_channel",),
        ),
        organic_media=xr.DataArray(
            [[[10.0], [20.0]]],
            coords={
                "geo": GEOS,
                "media_time": TIMES,
                "organic_media_channel": ["email"],
            },
            dims=("geo", "media_time", "organic_media_channel"),
        ),
        organic_rf_channel=None,
        non_media_channel=None,
        control_variable=None,
        get_all_paid_channels=lambda: np.asarray(["search", "youtube"]),
        get_all_channels=lambda: np.asarray(["search", "youtube", "email"]),
    )

    def _expand(start: str | None, end: str | None) -> list[str] | None:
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

    return SimpleNamespace(
        is_national=False,
        input_data=input_data,
        expand_selected_time_dims=_expand,
    )


def _attach_fake_summary_analyzer(facade: AnalyzerFacade) -> mock.Mock:
    analyzer = mock.Mock()
    # Draws shape (1 chain, 4 draws, 1 geo, 2 times, 3 channels):
    # search, youtube, email
    inc_all = np.zeros((1, 4, 1, 2, 3), dtype=float)
    inc_all[0, :, 0, 0, :] = [
        [2.0, 1.0, 0.5],
        [3.0, 1.5, 0.5],
        [4.0, 2.0, 1.0],
        [5.0, 2.5, 1.0],
    ]
    inc_all[0, :, 0, 1, :] = inc_all[0, :, 0, 0, :]
    expected = np.full((1, 4, 1, 2), 10.0, dtype=float)
    expected[0, :, 0, 0] = [9.0, 9.5, 10.5, 11.0]
    expected[0, :, 0, 1] = [11.0, 11.5, 12.5, 13.0]
    baseline = np.full((1, 4, 1, 2), 4.0, dtype=float)
    baseline[0, :, 0, 0] = [3.0, 3.5, 4.5, 5.0]
    baseline[0, :, 0, 1] = [4.0, 4.5, 5.5, 6.0]
    # delta_mroi for search/youtube (paid only, 2 channels) -> mroi = delta / (spend * 0.01)
    # Total spend for search = 300, spend * 0.01 = 3.0 -> draws [3.6, 4.5, 6.0, 9.0] give mroi [1.2, 1.5, 2.0, 3.0]
    delta_mroi = np.zeros((1, 4, 1, 2, 2), dtype=float)
    delta_mroi[0, :, 0, 0, 0] = [1.8, 2.25, 3.0, 4.5]
    delta_mroi[0, :, 0, 1, 0] = [1.8, 2.25, 3.0, 4.5]
    delta_mroi[0, :, 0, :, 1] = 1.0

    def _inc(**kwargs):
        if kwargs.get("scaling_factor1") == 1.01:
            return delta_mroi
        if kwargs.get("include_non_paid_channels", True):
            return inc_all
        return inc_all[..., :2]

    analyzer.incremental_outcome.side_effect = _inc
    analyzer.expected_outcome.side_effect = lambda **kwargs: expected
    analyzer._calculate_baseline_expected_outcome.side_effect = lambda **kwargs: (
        baseline
    )
    facade._analyzers._primary = analyzer
    return analyzer


def test_facade_constructed_from_loaded_model_shares_engines():
    loaded = LoadedModel("m1", _build_synthetic_model())
    facade = AnalyzerFacade(loaded)

    assert facade._summaries is loaded.summaries
    assert facade._curves is loaded.curves
    assert facade._dynamics is loaded.dynamics
    assert facade._metadata is loaded.metadata
    assert facade._analyzers is loaded.analyzers


def test_get_baseline_summary_metrics_returns_posterior_only():
    facade = AnalyzerFacade(_build_synthetic_model(has_revenue=False))
    _attach_fake_summary_analyzer(facade)

    rows = facade.get_baseline_summary_metrics(AnalysisFilters())

    assert len(rows) == 4
    assert {r["metric"] for r in rows} == {"mean", "median", "ci_lo", "ci_hi"}
    assert all("distribution" not in r for r in rows)
    assert all(r["channel"] == "baseline" for r in rows)
    mean_row = next(r for r in rows if r["metric"] == "mean")
    # sum across 2 weeks of mean([3,3.5,4.5,5])=4.0 + mean([4,4.5,5.5,6])=5.0 -> 9.0
    assert mean_row["baseline_outcome"] == pytest.approx(9.0)


def test_paid_summary_defaults_to_kpi_when_no_revenue():
    facade = AnalyzerFacade(_build_synthetic_model(has_revenue=False))
    analyzer = _attach_fake_summary_analyzer(facade)

    rows = facade.get_paid_summary_metrics(AnalysisFilters())

    assert rows
    assert analyzer.incremental_outcome.call_args_list[0].kwargs["use_kpi"] is True


@pytest.mark.parametrize(
    "method_name",
    ["get_roi", "get_cpik", "get_marginal_roi", "get_marginal_cpik"],
)
def test_metric_extractors_return_empty_when_aggregate_times_false(method_name):
    facade = AnalyzerFacade(_build_synthetic_model(has_revenue=True))
    _attach_fake_summary_analyzer(facade)

    result = getattr(facade, method_name)(AnalysisFilters(aggregate_times=False))

    assert result == []


def test_get_marginal_metrics_compute_reciprocal_cpik_and_strip_distribution():
    facade = AnalyzerFacade(_build_synthetic_model(has_revenue=False))
    _attach_fake_summary_analyzer(facade)

    roi_rows = facade.get_marginal_roi(AnalysisFilters(channels=["search"]))
    cpik_rows = facade.get_marginal_cpik(AnalysisFilters(channels=["search"]))

    assert all("distribution" not in r for r in roi_rows)
    assert all("distribution" not in r for r in cpik_rows)
    roi_by_metric = {r["metric"]: r["marginal_roi"] for r in roi_rows}
    cpik_by_metric = {r["metric"]: r["marginal_cpik"] for r in cpik_rows}

    assert cpik_by_metric["mean"] == pytest.approx(1.0 / roi_by_metric["mean"])
    assert cpik_by_metric["median"] == pytest.approx(1.0 / roi_by_metric["median"])
    # Reciprocal swaps lower/upper credible bounds
    assert cpik_by_metric["ci_lo"] == pytest.approx(1.0 / roi_by_metric["ci_hi"])
    assert cpik_by_metric["ci_hi"] == pytest.approx(1.0 / roi_by_metric["ci_lo"])


def test_get_contribution_metrics_defaults_include_non_paid_and_supports_false_override():
    facade = AnalyzerFacade(_build_synthetic_model(has_revenue=False))
    _attach_fake_summary_analyzer(facade)

    with_non_paid = facade.get_contribution_metrics(AnalysisFilters())
    paid_only = facade.get_contribution_metrics(AnalysisFilters(include_non_paid=False))
    by_time = facade.get_contribution_metrics_by_time(AnalysisFilters())

    assert "email" in {r["channel"] for r in with_non_paid}
    assert "email" not in {r["channel"] for r in paid_only}
    assert "baseline" in {r["channel"] for r in paid_only}
    assert {r["time"] for r in by_time} == set(TIMES)


def test_get_alpha_summary_includes_all_supported_channel_families():
    posterior = SimpleNamespace(
        alpha_m=SimpleNamespace(values=np.array([[[0.4]], [[0.6]]])),
        alpha_rf=SimpleNamespace(values=np.array([[[0.7]], [[0.9]]])),
        alpha_om=SimpleNamespace(values=np.array([[[0.2]], [[0.4]]])),
        alpha_orf=SimpleNamespace(values=np.array([[[0.1]], [[0.3]]])),
    )
    facade = AnalyzerFacade(
        SimpleNamespace(
            input_data=SimpleNamespace(
                media_channel=xr.DataArray(["search"], dims=("media_channel",)),
                rf_channel=xr.DataArray(["youtube"], dims=("rf_channel",)),
                organic_media_channel=xr.DataArray(
                    ["email"], dims=("organic_media_channel",)
                ),
                organic_rf_channel=xr.DataArray(
                    ["podcast"], dims=("organic_rf_channel",)
                ),
            ),
            inference_data=SimpleNamespace(posterior=posterior),
        )
    )

    rows = facade.get_alpha_summary(AnalysisFilters())

    assert {(row["channel"], row["channel_type"]) for row in rows} == {
        ("search", "media"),
        ("youtube", "rf"),
        ("email", "organic_media"),
        ("podcast", "organic_rf"),
    }
    assert all("alpha_mean" in row for row in rows)


def test_get_adstock_decay_returns_posterior_only():
    facade = AnalyzerFacade(SimpleNamespace(input_data=SimpleNamespace()))
    fake_analyzer = mock.Mock()
    fake_analyzer.adstock_decay.return_value = pd.DataFrame(
        {
            "channel": ["search", "search"],
            "distribution": ["prior", "posterior"],
            "mean": [0.5, 1.5],
            "ci_lo": [0.2, 1.0],
            "ci_hi": [0.8, 2.0],
        }
    )
    facade._analyzers._primary = fake_analyzer

    rows = facade.get_adstock_decay(AnalysisFilters(channels=["search"]))

    assert rows == [{"channel": "search", "mean": 1.5, "ci_lo": 1.0, "ci_hi": 2.0}]


def test_get_response_curves_returns_numeric_curve_rows():
    facade = AnalyzerFacade(
        SimpleNamespace(
            input_data=SimpleNamespace(),
            expand_selected_time_dims=mock.Mock(return_value=["2024-01-01"]),
        )
    )
    fake_analyzer = mock.Mock()
    fake_analyzer.response_curves.return_value = xr.Dataset(
        data_vars={
            "spend": (
                ("spend_multiplier", "channel"),
                np.array([[100.0, 50.0], [200.0, 100.0]]),
            ),
            "incremental_outcome": (
                ("spend_multiplier", "channel", "metric"),
                np.array(
                    [
                        [[10.0, 8.0, 12.0], [5.0, 4.0, 6.0]],
                        [[20.0, 16.0, 24.0], [10.0, 8.0, 12.0]],
                    ]
                ),
            ),
        },
        coords={
            "spend_multiplier": [1.0, 2.0],
            "channel": ["search", "tv"],
            "metric": ["mean", "ci_lo", "ci_hi"],
        },
    )
    facade._analyzers._primary = fake_analyzer

    rows = facade.get_response_curves(
        AnalysisFilters(
            channels=["tv"],
            start_date="2024-01-01",
            end_date="2024-01-31",
            use_kpi=True,
        )
    )

    assert rows == [
        {
            "spend_multiplier": 1.0,
            "channel": "tv",
            "metric": "mean",
            "spend": 50.0,
            "incremental_outcome": 5.0,
        },
        {
            "spend_multiplier": 1.0,
            "channel": "tv",
            "metric": "ci_lo",
            "spend": 50.0,
            "incremental_outcome": 4.0,
        },
        {
            "spend_multiplier": 1.0,
            "channel": "tv",
            "metric": "ci_hi",
            "spend": 50.0,
            "incremental_outcome": 6.0,
        },
        {
            "spend_multiplier": 2.0,
            "channel": "tv",
            "metric": "mean",
            "spend": 100.0,
            "incremental_outcome": 10.0,
        },
        {
            "spend_multiplier": 2.0,
            "channel": "tv",
            "metric": "ci_lo",
            "spend": 100.0,
            "incremental_outcome": 8.0,
        },
        {
            "spend_multiplier": 2.0,
            "channel": "tv",
            "metric": "ci_hi",
            "spend": 100.0,
            "incremental_outcome": 12.0,
        },
    ]
    assert fake_analyzer.response_curves.call_args.kwargs["selected_times"] == [
        "2024-01-01"
    ]
    assert fake_analyzer.response_curves.call_args.kwargs["use_kpi"] is True


def test_get_response_curve_summary_returns_pivoted_numeric_summary():
    facade = AnalyzerFacade(
        SimpleNamespace(
            input_data=SimpleNamespace(),
            expand_selected_time_dims=mock.Mock(return_value=None),
        )
    )
    fake_analyzer = mock.Mock()
    fake_analyzer.response_curves.return_value = xr.Dataset(
        data_vars={
            "spend": (
                ("spend_multiplier", "channel"),
                np.array([[100.0, 50.0], [200.0, 100.0]]),
            ),
            "incremental_outcome": (
                ("spend_multiplier", "channel", "metric"),
                np.array(
                    [
                        [[10.0, 8.0, 12.0], [5.0, 4.0, 6.0]],
                        [[20.0, 16.0, 24.0], [10.0, 8.0, 12.0]],
                    ]
                ),
            ),
        },
        coords={
            "spend_multiplier": [1.0, 2.0],
            "channel": ["search", "tv"],
            "metric": ["mean", "ci_lo", "ci_hi"],
        },
    )
    facade._analyzers._primary = fake_analyzer

    rows = facade.get_response_curve_summary(AnalysisFilters(channels=["tv"]))

    assert rows == [
        {
            "channel": "tv",
            "spend": 50.0,
            "spend_multiplier": 1.0,
            "mean": 5.0,
            "ci_lo": 4.0,
            "ci_hi": 6.0,
        },
        {
            "channel": "tv",
            "spend": 100.0,
            "spend_multiplier": 2.0,
            "mean": 10.0,
            "ci_lo": 8.0,
            "ci_hi": 12.0,
        },
    ]


def test_interpolate_with_extrapolation_handles_single_point_and_edges():
    single = ResponseCurveEngine._interpolate_with_extrapolation(
        np.array([1.0, 2.0]),
        pd.Series([3.0]),
        pd.Series([7.0]),
    )
    extrapolated = ResponseCurveEngine._interpolate_with_extrapolation(
        np.array([0.0, 1.0, 3.0]),
        pd.Series([1.0, 2.0]),
        pd.Series([10.0, 20.0]),
    )

    assert np.allclose(single, [7.0, 7.0])
    assert np.allclose(extrapolated, [0.0, 10.0, 30.0])


def test_interpolate_with_extrapolation_requires_points():
    with pytest.raises(ValueError, match="requires at least one point"):
        ResponseCurveEngine._interpolate_with_extrapolation(
            np.array([1.0]),
            pd.Series(dtype=float),
            pd.Series(dtype=float),
        )


def test_resolve_base_spend_supports_media_and_rf_channels_and_rejects_unknown():
    facade = AnalyzerFacade(_build_synthetic_model())

    # search: (100 + 200) / 2 = 150.0; youtube: (40 + 60) / 2 = 50.0
    assert facade.resolve_base_spend("search", AnalysisFilters()) == pytest.approx(
        150.0
    )
    assert facade.resolve_base_spend("youtube", AnalysisFilters()) == pytest.approx(
        50.0
    )
    with pytest.raises(ValueError, match="No spend data"):
        facade.resolve_base_spend("missing_channel", AnalysisFilters())


def test_spend_response_forwards_slice_and_interpolates():
    facade = AnalyzerFacade(_build_synthetic_model())
    fake_analyzer = mock.Mock()
    fake_analyzer.response_curves.return_value = xr.Dataset(
        data_vars={
            "spend": (("spend_multiplier", "channel"), np.array([[200.0], [400.0]])),
            "incremental_outcome": (
                ("spend_multiplier", "channel", "metric"),
                np.array([[[20.0, 18.0, 22.0]], [[40.0, 36.0, 44.0]]]),
            ),
        },
        coords={
            "spend_multiplier": [0.0, 1.0],
            "channel": ["search"],
            "metric": ["mean", "ci_lo", "ci_hi"],
        },
    )
    facade._analyzers._primary = fake_analyzer

    rows = facade.spend_response(
        "search",
        [150.0],
        AnalysisFilters(
            geos=["us"],
            start_date=date(2024, 1, 1),
            end_date=date(2024, 1, 8),
            use_kpi=True,
        ),
    )

    assert rows == [{"mean": 15.0, "ci_lo": 13.5, "ci_hi": 16.5}]
    fake_analyzer.response_curves.assert_called_once()
    assert fake_analyzer.response_curves.call_args.kwargs["use_kpi"] is True
    assert fake_analyzer.response_curves.call_args.kwargs["selected_geos"] == ["us"]
    assert fake_analyzer.response_curves.call_args.kwargs["selected_times"] is None


def test_spend_response_rejects_empty_and_non_positive_mean_spend():
    mmm = _build_synthetic_model()
    mmm.input_data.media_spend = xr.DataArray(
        [[[0.0], [0.0]]],
        coords={"geo": GEOS, "time": TIMES, "media_channel": ["search"]},
        dims=("geo", "time", "media_channel"),
    )
    facade = AnalyzerFacade(mmm)

    with pytest.raises(ValueError, match="At least one spend value"):
        facade.spend_response("search", [], AnalysisFilters())
    with pytest.raises(ValueError, match="positive mean spend"):
        facade.spend_response("search", [10.0], AnalysisFilters())


def test_get_model_fit_returns_wide_schema_with_geo_and_date_filters():
    facade = AnalyzerFacade(_build_synthetic_model(has_revenue=False))
    _attach_fake_summary_analyzer(facade)
    filters = AnalysisFilters(
        geos=["us"], start_date=date(2024, 1, 1), end_date=date(2024, 1, 1)
    )

    rows = facade.get_model_fit(filters)

    assert len(rows) == 1
    assert list(rows[0].keys()) == [
        "time",
        "expected",
        "expected_ci_lo",
        "expected_ci_hi",
        "actual",
        "baseline",
        "baseline_ci_lo",
        "baseline_ci_hi",
        "residual",
    ]
    row = rows[0]
    assert row["time"] == "2024-01-01"
    assert row["expected"] == pytest.approx(10.0)
    assert row["actual"] == pytest.approx(11.0)
    assert row["baseline"] == pytest.approx(4.0)
    assert row["residual"] == pytest.approx(1.0)


def test_get_reach_frequency_filters_channels_and_reuses_cache():
    facade = AnalyzerFacade(_build_synthetic_model(has_revenue=False))
    fake_analyzer = mock.Mock()
    fake_analyzer.optimal_freq.return_value = xr.Dataset(
        data_vars={
            "roi": (
                ("rf_channel", "frequency", "metric"),
                np.array([[[1.5, 1.2, 1.8]], [[2.0, 1.7, 2.3]]]),
            ),
            "optimal_frequency": (
                ("rf_channel", "metric"),
                np.array([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]),
            ),
        },
        coords={
            "rf_channel": ["youtube", "tv"],
            "frequency": [1.0],
            "metric": ["mean", "ci_lo", "ci_hi"],
        },
    )
    facade._analyzers._primary = fake_analyzer

    all_rows = facade.get_reach_frequency(AnalysisFilters())
    yt_rows = facade.get_reach_frequency(AnalysisFilters(channels=["youtube"]))

    assert len(all_rows) == 2
    assert yt_rows == [
        {
            "channel": "youtube",
            "frequency": 1.0,
            "roi": 1.5,
            "ci_lo": 1.2,
            "ci_hi": 1.8,
            "optimal_frequency": 1.0,
        }
    ]
    fake_analyzer.optimal_freq.assert_called_once()


def test_the_funnel_breakdown_refuses_a_revenue_objective_before_it_computes_anything():
    """A full-funnel model with no revenue_per_kpi refuses use_kpi=False before
    invoking any analyzer."""
    mmm = _build_synthetic_model(has_revenue=False)
    med = SimpleNamespace(
        input_data=SimpleNamespace(
            get_all_paid_channels=lambda: np.asarray(["search"])
        ),
        model_context=object(),
        inference_data=object(),
    )
    facade = AnalyzerFacade(mmm, {"email": med})
    fake_primary = mock.Mock()
    fake_direct = mock.Mock()
    facade._analyzers._primary = fake_primary
    facade._analyzers._direct = fake_direct

    with pytest.raises(ObjectiveNotAvailableError) as refused:
        facade.get_funnel_channel_breakdown(AnalysisFilters(use_kpi=False))

    assert refused.value.error_code == "objective_not_available"
    fake_primary.incremental_outcome.assert_not_called()
    fake_direct.incremental_outcome.assert_not_called()


def test_get_roi_over_time_and_cpik_over_time_delegate_to_summary_engine():
    mmm = _build_synthetic_model(has_revenue=True)
    mmm.model_spec = SimpleNamespace(changepoints={"search": ["2024-01-08"]})
    facade = AnalyzerFacade(mmm)
    _attach_fake_summary_analyzer(facade)

    roi_rows = facade.get_roi_over_time(AnalysisFilters())
    cpik_rows = facade.get_cpik_over_time(AnalysisFilters())

    assert len(roi_rows) == 8
    assert {r["channel"] for r in roi_rows} == {"search"}
    assert {r["interval"] for r in roi_rows} == {0, 1}
    assert all("roi" in r for r in roi_rows)

    assert len(cpik_rows) == 8
    assert {r["channel"] for r in cpik_rows} == {"search"}
    assert {r["interval"] for r in cpik_rows} == {0, 1}
    assert all("cpik" in r for r in cpik_rows)
