"""Real-model numerical parity integration tests for P0/P1 compute engines.

Compares ``PosteriorSummaryEngine``, ``ResponseCurveEngine``, and
``InputDatasetReader`` directly against fresh upstream Meridian
``Analyzer`` / ``AnalyzerFullFunnel`` / ``MediaSummary`` / ``ModelFit`` and
unfiltered ``dataset_mapper`` + ``filter_records`` across all six
``models/_validation/`` variants.
"""

from __future__ import annotations

import functools
import math
import warnings
from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from google_meridian_mcp_server.domain.filters import AnalysisFilters
from google_meridian_mcp_server.meridian.dataset_mapper import (
    _df_to_records,
    extract_channel_data,
    extract_training_datasets,
    filter_records,
)
from google_meridian_mcp_server.meridian.full_funnel import analyzer as ff_analyzer_mod
from google_meridian_mcp_server.meridian.full_funnel.decomposition import (
    ALL_CHANNELS,
    FunnelSplit,
    adjust_baseline_summary,
    adjust_model_fit_baseline,
    compute_funnel_split,
    relabel_mediator_rows,
)
from google_meridian_mcp_server.meridian.full_funnel.visualizers import (
    FullFunnelModelFit,
)
from google_meridian_mcp_server.meridian.loaded_model import LoadedModel
from scripts.validation.fixtures import (
    ensure_fixture_model,
    ensure_full_funnel_fixture,
)

pytestmark = pytest.mark.integration

VALIDATION_MODELS = (
    "geo-revenue",
    "national-revenue",
    "geo-kpi-rpk",
    "geo-kpi-only",
    "geo-revenue-media-only",
    "geo-full-funnel",
)

RTOL = 1e-5
ATOL = 1e-6


@dataclass
class _ModelBundle:
    model_id: str
    mmm: Any
    mediators: dict[str, Any]
    loaded: LoadedModel
    upstream_primary: Any
    upstream_direct: Any
    upstream_single_mediators: dict[str, Any]


def _build_bundle(model_id: str) -> _ModelBundle:
    from meridian.analysis import analyzer as analyzer_mod

    if model_id == "geo-full-funnel":
        mmm, mediators = ensure_full_funnel_fixture(model_id)
    else:
        mmm = ensure_fixture_model(model_id)
        mediators = {}

    loaded = LoadedModel(model_id, mmm, mediators)

    if mediators:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="The `meridian` argument is deprecated",
                category=DeprecationWarning,
            )
            upstream_primary = ff_analyzer_mod.AnalyzerFullFunnel(
                meridian=mmm, mediator_models=dict(mediators)
            )
            upstream_single_mediators = {
                name: ff_analyzer_mod.AnalyzerFullFunnel(
                    meridian=mmm, mediator_models={name: med}
                )
                for name, med in sorted(mediators.items())
            }
        upstream_direct = analyzer_mod.Analyzer(
            model_context=mmm.model_context,
            inference_data=mmm.inference_data,
        )
    else:
        upstream_primary = analyzer_mod.Analyzer(
            model_context=mmm.model_context,
            inference_data=mmm.inference_data,
        )
        upstream_direct = upstream_primary
        upstream_single_mediators = {}

    return _ModelBundle(
        model_id=model_id,
        mmm=mmm,
        mediators=mediators,
        loaded=loaded,
        upstream_primary=upstream_primary,
        upstream_direct=upstream_direct,
        upstream_single_mediators=upstream_single_mediators,
    )


@pytest.fixture(scope="module")
def bundles() -> dict[str, _ModelBundle]:
    return {model_id: _build_bundle(model_id) for model_id in VALIDATION_MODELS}


# -- Shared helper functions ---------------------------------------------------


def _subset_filters(loaded: LoadedModel) -> AnalysisFilters:
    """Build a non-trivial date (+ geo on geo models) filter slice."""
    times = loaded.metadata.get_time_values()
    geos = loaded.metadata.geo_names()
    start = date.fromisoformat(times[2][:10])
    end = date.fromisoformat(times[-3][:10])
    selected_geos = [geos[0]] if len(geos) > 1 else []
    return AnalysisFilters(start_date=start, end_date=end, geos=selected_geos)


def _expand_slice(
    loaded: LoadedModel, filters: AnalysisFilters
) -> tuple[list[str] | None, list[str] | None, bool]:
    selected_geos = list(filters.geos) or None
    selected_times = (
        loaded.mmm.expand_selected_time_dims(
            filters.start_date.isoformat() if filters.start_date else None,
            filters.end_date.isoformat() if filters.end_date else None,
        )
        if filters.start_date is not None or filters.end_date is not None
        else None
    )
    use_kpi = loaded.metadata.resolve_use_kpi(filters)
    return selected_geos, selected_times, use_kpi


def _strip_posterior_ds(ds: xr.Dataset | xr.DataArray) -> xr.Dataset | xr.DataArray:
    if hasattr(ds, "coords") and "distribution" in ds.coords:
        return ds.sel(distribution="posterior", drop=True)
    return ds


def _ds_to_df(ds: xr.Dataset) -> pd.DataFrame:
    ds = _strip_posterior_ds(ds)
    assert isinstance(ds, xr.Dataset)
    if not ds.data_vars:
        return pd.DataFrame()
    frames = [ds[vn].to_dataframe(name=vn).reset_index() for vn in ds.data_vars]
    out = frames[0]
    for frame in frames[1:]:
        out = out.merge(frame, how="outer")
    if "distribution" in out.columns:
        out = out.drop(columns=["distribution"])
    return out


def _da_to_df(da: xr.DataArray, var_name: str) -> pd.DataFrame:
    da = _strip_posterior_ds(da)
    assert isinstance(da, xr.DataArray)
    df = da.to_dataframe(name=var_name).reset_index()
    if "distribution" in df.columns:
        df = df.drop(columns=["distribution"])
    return df


def _upstream_funnel_split(
    bundle: _ModelBundle,
    filters: AnalysisFilters,
    *,
    aggregate_times: bool,
) -> FunnelSplit:
    selected_geos, selected_times, use_kpi = _expand_slice(bundle.loaded, filters)
    meta = bundle.loaded.metadata
    return compute_funnel_split(
        direct_analyzer=bundle.upstream_direct,
        full_analyzer=bundle.upstream_primary,
        single_mediator_analyzers=bundle.upstream_single_mediators,
        paid_channels=meta.paid_channels(),
        all_channels=meta.all_channels(),
        mediator_channels={n: meta.mediator_channels(n) for n in meta.mediator_names},
        selected_times=selected_times,
        selected_geos=selected_geos,
        use_kpi=use_kpi,
        aggregate_times=aggregate_times,
    )


def _upstream_with_paid_split(
    ds: xr.Dataset,
    split: FunnelSplit,
    *,
    include_roi: bool,
) -> xr.Dataset:
    ds = _strip_posterior_ds(ds)
    assert isinstance(ds, xr.Dataset)
    aggregated = "time" not in ds["incremental_outcome"].dims
    channels = [str(c) for c in ds.channel.values]
    metrics = [str(m) for m in ds.metric.values]
    mean_idx = metrics.index("mean")
    paid = list(split.direct)

    def by_channel(values: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for ch in channels:
            if ch in values:
                out[ch] = np.asarray(values[ch], dtype=float)
            elif ch == ALL_CHANNELS:
                out[ch] = sum((np.asarray(values[p], dtype=float) for p in paid), 0.0)
            else:
                out[ch] = None
        return out

    def to_da(values: dict[str, Any]) -> xr.DataArray:
        if aggregated:
            dims = ("channel", "metric")
            shape = (len(channels), len(metrics))
            coords: dict[str, Any] = {"channel": channels, "metric": metrics}
        else:
            n_times = ds.sizes["time"]
            dims = ("time", "channel", "metric")
            shape = (n_times, len(channels), len(metrics))
            coords = {
                "time": ds["time"].values,
                "channel": channels,
                "metric": metrics,
            }
        data = np.full(shape, np.nan)
        for ci, ch in enumerate(channels):
            if values[ch] is None:
                continue
            if aggregated:
                data[ci, mean_idx] = float(values[ch])
            else:
                data[:, ci, mean_idx] = values[ch]
        return xr.DataArray(data, dims=dims, coords=coords)

    direct = by_channel(split.direct)
    indirect = by_channel(split.indirect)
    ds = ds.assign(
        incremental_outcome_direct=to_da(direct),
        incremental_outcome_indirect=to_da(indirect),
    )
    if include_roi and aggregated:
        spend = {ch: np.float64(ds["spend"].sel(channel=ch).values) for ch in channels}

        def roi(values: dict[str, Any]) -> dict[str, Any]:
            with np.errstate(divide="ignore", invalid="ignore"):
                ratios = {
                    ch: None if values[ch] is None else np.divide(values[ch], spend[ch])
                    for ch in channels
                }
            return {
                ch: None if v is None else np.where(np.isfinite(v), v, np.nan)
                for ch, v in ratios.items()
            }

        ds = ds.assign(
            roi_direct=to_da(roi(direct)),
            roi_indirect=to_da(roi(indirect)),
        )
    return ds


def _reshape_upstream_model_fit(df: pd.DataFrame) -> pd.DataFrame:
    by_type = {
        fit_type: df[df["type"] == fit_type].set_index("time")
        for fit_type in ("expected", "baseline", "actual")
    }
    out = pd.DataFrame(index=by_type["expected"].index)
    out["expected"] = by_type["expected"]["mean"]
    out["expected_ci_lo"] = by_type["expected"]["ci_lo"]
    out["expected_ci_hi"] = by_type["expected"]["ci_hi"]
    out["actual"] = by_type["actual"]["mean"]
    out["baseline"] = by_type["baseline"]["mean"]
    out["baseline_ci_lo"] = by_type["baseline"]["ci_lo"]
    out["baseline_ci_hi"] = by_type["baseline"]["ci_hi"]
    out = out.reset_index()
    out["residual"] = out["actual"] - out["expected"]
    return out[
        [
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
    ]


def _assert_df_parity(
    actual: pd.DataFrame,
    expected: pd.DataFrame,
    *,
    context: str,
    rtol: float = RTOL,
    atol: float = ATOL,
) -> None:
    assert list(actual.columns) == list(expected.columns), (
        f"{context}: column mismatch: {list(actual.columns)} != {list(expected.columns)}"
    )
    assert len(actual) == len(expected), (
        f"{context}: row count mismatch: {len(actual)} != {len(expected)}"
    )
    for col in actual.columns:
        a_ser = actual[col].reset_index(drop=True)
        e_ser = expected[col].reset_index(drop=True)
        if col in ("time", "media_time"):
            a_vals = [str(v)[:10] if pd.notna(v) else None for v in a_ser]
            e_vals = [str(v)[:10] if pd.notna(v) else None for v in e_ser]
            assert a_vals == e_vals, f"{context} [{col}]: {a_vals} != {e_vals}"
        elif pd.api.types.is_numeric_dtype(a_ser) or pd.api.types.is_numeric_dtype(
            e_ser
        ):
            a_num = pd.to_numeric(a_ser, errors="raise").to_numpy(dtype=float)
            e_num = pd.to_numeric(e_ser, errors="raise").to_numpy(dtype=float)
            np.testing.assert_allclose(
                a_num,
                e_num,
                rtol=rtol,
                atol=atol,
                equal_nan=True,
                err_msg=f"{context} [{col}] numeric mismatch",
            )
        else:
            a_vals = [None if pd.isna(v) else str(v) for v in a_ser]
            e_vals = [None if pd.isna(v) else str(v) for v in e_ser]
            assert a_vals == e_vals, f"{context} [{col}]: {a_vals} != {e_vals}"


def _assert_records_exact_equal(
    actual_records: list[dict[str, Any]],
    expected_records: list[dict[str, Any]],
    *,
    context: str,
) -> None:
    assert len(actual_records) == len(expected_records), (
        f"{context}: row count {len(actual_records)} != {len(expected_records)}"
    )
    if not actual_records:
        return
    assert list(actual_records[0].keys()) == list(expected_records[0].keys()), (
        f"{context}: keys {list(actual_records[0].keys())} != {list(expected_records[0].keys())}"
    )
    for idx, (a_row, e_row) in enumerate(
        zip(actual_records, expected_records, strict=True)
    ):
        for key in a_row:
            av, ev = a_row[key], e_row[key]
            if av is None and ev is None:
                continue
            if isinstance(av, float) and isinstance(ev, float):
                if math.isnan(av) and math.isnan(ev):
                    continue
                assert av == ev, f"{context} row {idx} [{key}]: {av!r} != {ev!r}"
            else:
                assert av == ev, f"{context} row {idx} [{key}]: {av!r} != {ev!r}"


# -- 1. PosteriorSummaryEngine Parity ------------------------------------------


@pytest.mark.parametrize("model_id", VALIDATION_MODELS)
@pytest.mark.parametrize("use_subset", [False, True], ids=["full", "subset"])
def test_posterior_summary_engine_paid_all_baseline_and_derived_parity(
    bundles: dict[str, _ModelBundle],
    model_id: str,
    use_subset: bool,
) -> None:
    bundle = bundles[model_id]
    loaded = bundle.loaded
    filters = _subset_filters(loaded) if use_subset else AnalysisFilters()
    selected_geos, selected_times, use_kpi = _expand_slice(loaded, filters)
    tag = f"{model_id}({'subset' if use_subset else 'full'})"

    # Upstream reference datasets
    up_paid = bundle.upstream_primary.summary_metrics(
        selected_geos=selected_geos,
        selected_times=selected_times,
        marginal_roi_by_reach=True,
        use_kpi=use_kpi,
        confidence_level=0.9,
        include_non_paid_channels=False,
        aggregate_times=True,
    )
    up_all = bundle.upstream_primary.summary_metrics(
        selected_geos=selected_geos,
        selected_times=selected_times,
        use_kpi=use_kpi,
        confidence_level=0.9,
        include_non_paid_channels=True,
        aggregate_times=True,
    )
    up_base = bundle.upstream_primary.baseline_summary_metrics(
        selected_geos=selected_geos,
        selected_times=selected_times,
        aggregate_times=True,
        use_kpi=use_kpi,
        confidence_level=0.9,
    )

    if loaded.metadata.is_full_funnel:
        up_split = _upstream_funnel_split(bundle, filters, aggregate_times=True)
        up_paid_split = _upstream_with_paid_split(up_paid, up_split, include_roi=True)
        up_all = relabel_mediator_rows(up_all, up_split, loaded.metadata.rest_labels)
        up_base = adjust_baseline_summary(up_base, up_split.rest_total)
    else:
        up_paid_split = up_paid

    # 1a. paid_summary_df
    _assert_df_parity(
        loaded.summaries.paid_summary_df(filters),
        _ds_to_df(up_paid_split),
        context=f"{tag}.paid_summary_df",
    )

    # 1b. all_summary_metrics (xarray Dataset)
    got_all = loaded.summaries.all_summary_metrics(filters)
    exp_all = _strip_posterior_ds(up_all)
    assert isinstance(exp_all, xr.Dataset)
    assert set(got_all.data_vars) == set(exp_all.data_vars), f"{tag}.all_summary vars"
    assert [str(c) for c in got_all.coords["channel"].values] == [
        str(c) for c in exp_all.coords["channel"].values
    ]
    assert [str(m) for m in got_all.coords["metric"].values] == [
        str(m) for m in exp_all.coords["metric"].values
    ]
    for vn in got_all.data_vars:
        np.testing.assert_allclose(
            np.asarray(got_all[vn].values, dtype=float),
            np.asarray(exp_all[vn].values, dtype=float),
            rtol=RTOL,
            atol=ATOL,
            equal_nan=True,
            err_msg=f"{tag}.all_summary_metrics[{vn}]",
        )

    # 1c. baseline_summary_df
    _assert_df_parity(
        loaded.summaries.baseline_summary_df(filters),
        _ds_to_df(up_base),
        context=f"{tag}.baseline_summary_df",
    )

    # 1d. roi_df
    if loaded.metadata.is_full_funnel:
        exp_roi_df = _ds_to_df(up_paid_split[["roi", "roi_direct", "roi_indirect"]])
    else:
        exp_roi_df = _da_to_df(up_paid["roi"], "roi")
    _assert_df_parity(
        loaded.summaries.roi_df(filters),
        exp_roi_df,
        context=f"{tag}.roi_df",
    )

    # 1e. cpik_df
    _assert_df_parity(
        loaded.summaries.cpik_df(filters),
        _da_to_df(up_paid["cpik"], "cpik"),
        context=f"{tag}.cpik_df",
    )

    # 1f. marginal_roi_df
    _assert_df_parity(
        loaded.summaries.marginal_roi_df(filters),
        _da_to_df(up_paid["mroi"], "marginal_roi"),
        context=f"{tag}.marginal_roi_df",
    )

    # 1g. marginal_cpik_df
    up_mroi = _strip_posterior_ds(up_paid["mroi"])
    with np.errstate(divide="ignore", invalid="ignore"):
        up_mcpik = xr.where(up_mroi == 0, np.inf, 1.0 / up_mroi).rename("marginal_cpik")
    ci_lo = up_mcpik.sel(metric="ci_lo")
    ci_hi = up_mcpik.sel(metric="ci_hi")
    lower_bound = xr.apply_ufunc(np.minimum, ci_lo, ci_hi)
    upper_bound = xr.apply_ufunc(np.maximum, ci_lo, ci_hi)
    up_mcpik.loc[{"metric": "ci_lo"}] = lower_bound
    up_mcpik.loc[{"metric": "ci_hi"}] = upper_bound
    _assert_df_parity(
        loaded.summaries.marginal_cpik_df(filters),
        _da_to_df(up_mcpik, "marginal_cpik"),
        context=f"{tag}.marginal_cpik_df",
    )


@pytest.mark.parametrize("model_id", VALIDATION_MODELS)
@pytest.mark.parametrize("use_subset", [False, True], ids=["full", "subset"])
@pytest.mark.parametrize("aggregate_times", [True, False], ids=["agg", "by_time"])
def test_posterior_summary_engine_contribution_metrics_parity(
    bundles: dict[str, _ModelBundle],
    model_id: str,
    use_subset: bool,
    aggregate_times: bool,
) -> None:
    from meridian.analysis import visualizer as visualizer_mod

    bundle = bundles[model_id]
    loaded = bundle.loaded
    filters = _subset_filters(loaded) if use_subset else AnalysisFilters()
    selected_geos, selected_times, use_kpi = _expand_slice(loaded, filters)
    tag = (
        f"{model_id}({'subset' if use_subset else 'full'},"
        f"{'agg' if aggregate_times else 'by_time'})"
    )

    class _RefMediaSummary(visualizer_mod.MediaSummary):
        def __init__(self) -> None:
            super().__init__(
                bundle.mmm,
                confidence_level=0.9,
                selected_times=selected_times,
                use_kpi=use_kpi,
            )
            self._analyzer = bundle.upstream_primary
            self._selected_geos = selected_geos

        @functools.lru_cache(maxsize=16)
        def get_all_summary_metrics(self, aggregate_times: bool = True) -> xr.Dataset:
            ds = self._analyzer.summary_metrics(
                selected_geos=self._selected_geos,
                selected_times=self._selected_times,
                use_kpi=self._use_kpi,
                confidence_level=self._confidence_level,
                include_non_paid_channels=True,
                non_media_baseline_values=self._non_media_baseline_values,
                aggregate_times=aggregate_times,
            )
            if loaded.metadata.is_full_funnel:
                split = _upstream_funnel_split(
                    bundle, filters, aggregate_times=aggregate_times
                )
                return relabel_mediator_rows(ds, split, loaded.metadata.rest_labels)
            return ds

    ref_ms = _RefMediaSummary()
    expected_df = ref_ms.contribution_metrics(
        selected_channels=None,
        include_non_paid=True,
        aggregate_times=aggregate_times,
    )
    if loaded.metadata.is_full_funnel:
        split = _upstream_funnel_split(bundle, filters, aggregate_times=aggregate_times)
        direct, indirect = split.direct, split.indirect
        expected_df = expected_df.copy()
        if aggregate_times:
            expected_df["incremental_outcome_direct"] = [
                float(direct[c]) if c in direct else None
                for c in expected_df["channel"]
            ]
            expected_df["incremental_outcome_indirect"] = [
                float(indirect[c]) if c in indirect else None
                for c in expected_df["channel"]
            ]
        else:
            split_times = list(selected_times or loaded.metadata.get_time_values())
            t_index = {t[:10]: i for i, t in enumerate(split_times)}
            pairs = list(zip(expected_df["channel"], expected_df["time"], strict=True))
            expected_df["incremental_outcome_direct"] = [
                float(np.asarray(direct[c])[t_index[str(t)[:10]]])
                if c in direct
                else None
                for c, t in pairs
            ]
            expected_df["incremental_outcome_indirect"] = [
                float(np.asarray(indirect[c])[t_index[str(t)[:10]]])
                if c in indirect
                else None
                for c, t in pairs
            ]

    actual_df = loaded.summaries.contribution_metrics(
        filters, aggregate_times=aggregate_times
    )
    _assert_df_parity(actual_df, expected_df, context=f"{tag}.contribution_metrics")


@pytest.mark.parametrize("model_id", VALIDATION_MODELS)
@pytest.mark.parametrize("mode", ["full", "geo_or_date_subset"])
def test_posterior_summary_engine_model_fit_parity(
    bundles: dict[str, _ModelBundle],
    model_id: str,
    mode: str,
) -> None:
    from meridian.analysis import visualizer as visualizer_mod

    bundle = bundles[model_id]
    loaded = bundle.loaded
    filters = _subset_filters(loaded) if mode != "full" else AnalysisFilters()
    selected_geos, selected_times, use_kpi = _expand_slice(loaded, filters)
    tag = f"{model_id}({mode}).model_fit"

    if loaded.metadata.is_full_funnel:
        ref_fit = FullFunnelModelFit(
            bundle.mmm,
            bundle.upstream_primary,
            use_kpi=use_kpi,
            confidence_level=0.9,
        )
    else:
        ref_fit = visualizer_mod.ModelFit(
            bundle.mmm,
            use_kpi=use_kpi,
            confidence_level=0.9,
        )

    raw_df = ref_fit._transform_data_to_dataframe(
        selected_times=selected_times,
        selected_geos=selected_geos,
    )
    expected_df = _reshape_upstream_model_fit(raw_df)
    if loaded.metadata.is_full_funnel:
        split = _upstream_funnel_split(bundle, filters, aggregate_times=False)
        split_times = list(selected_times or loaded.metadata.get_time_values())
        t_index = {t[:10]: i for i, t in enumerate(split_times)}
        rest = np.asarray(split.rest_total, dtype=float)
        aligned_rest = rest[[t_index[str(t)[:10]] for t in expected_df["time"]]]
        expected_df = adjust_model_fit_baseline(expected_df, aligned_rest)

    actual_df = loaded.summaries.model_fit(filters)
    _assert_df_parity(actual_df, expected_df, context=tag)


# -- 2. ResponseCurveEngine Parity ---------------------------------------------


@pytest.mark.parametrize("model_id", VALIDATION_MODELS)
@pytest.mark.parametrize("use_subset", [False, True], ids=["full", "subset"])
def test_response_curve_engine_parity(
    bundles: dict[str, _ModelBundle],
    model_id: str,
    use_subset: bool,
) -> None:
    bundle = bundles[model_id]
    loaded = bundle.loaded
    filters = _subset_filters(loaded) if use_subset else AnalysisFilters()
    selected_geos, selected_times, use_kpi = _expand_slice(loaded, filters)
    tag = f"{model_id}({'subset' if use_subset else 'full'})"

    # 2a. response_curves
    up_ds = bundle.upstream_primary.response_curves(
        selected_geos=selected_geos,
        selected_times=selected_times,
        use_kpi=use_kpi,
        confidence_level=0.9,
    )
    up_df = _ds_to_df(up_ds)
    got_curves = loaded.curves.response_curves(filters)
    _assert_df_parity(got_curves, up_df, context=f"{tag}.response_curves")

    # 2b. response_curve_summary (cache hit path)
    up_summary = (
        up_df[["channel", "spend", "spend_multiplier", "metric", "incremental_outcome"]]
        .pivot(
            index=["channel", "spend", "spend_multiplier"],
            columns="metric",
            values="incremental_outcome",
        )
        .reset_index()
    )
    up_summary.columns.name = None
    got_summary = loaded.curves.response_curve_summary(filters)
    _assert_df_parity(got_summary, up_summary, context=f"{tag}.response_curve_summary")

    # 2c. spend_response normalized by exact spend-period count len(selected_times or input_data.time)
    paid_channels = loaded.metadata.paid_channels()
    ch = paid_channels[0]
    time_units = len(
        selected_times
        if selected_times is not None
        else loaded.metadata.get_time_values()
    )
    base_spend, reported_units = loaded.curves.channel_mean_spend(ch, filters)
    assert reported_units == time_units

    spend_points = [base_spend, base_spend * 1.25]
    got_resp = loaded.curves.spend_response(ch, spend_points, filters)

    max_mult_ceil = max(1, math.ceil(max(spend_points) / base_spend))
    up_sat_ds = bundle.upstream_primary.response_curves(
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
            err_msg=f"{tag}.spend_response[{metric_name}]",
        )


# -- 3. InputDatasetReader Parity ----------------------------------------------


@pytest.mark.parametrize("model_id", VALIDATION_MODELS)
def test_input_dataset_reader_training_and_channel_parity(
    bundles: dict[str, _ModelBundle],
    model_id: str,
) -> None:
    bundle = bundles[model_id]
    loaded = bundle.loaded
    mmm = bundle.mmm

    times = loaded.metadata.get_time_values()
    geos = loaded.metadata.geo_names()
    paid_channels = loaded.metadata.paid_channels()
    start = date.fromisoformat(times[2][:10])
    end = date.fromisoformat(times[5][:10])
    chosen_geos = [geos[0]]
    chosen_channels = [paid_channels[0]]

    filters = AnalysisFilters(
        start_date=start,
        end_date=end,
        geos=chosen_geos,
        channels=chosen_channels,
    )

    # Single-time-axis dataset combinations: exact row & column equality vs unfiltered + filter_records
    for datasets in (["kpi", "controls"], ["media_spend"], ["population", "kpi"]):
        got_df = loaded.datasets.read_training_datasets(datasets, filters)
        got_records = [] if got_df.empty else _df_to_records(got_df)

        unfiltered_records = extract_training_datasets(mmm, datasets)
        expected_records = filter_records(
            unfiltered_records,
            start_date=start,
            end_date=end,
            geos=chosen_geos,
            channels=chosen_channels,
        )
        _assert_records_exact_equal(
            got_records,
            expected_records,
            context=f"{model_id}.training({datasets})",
        )

    # read_channel_data with geo + date + channel filters
    got_ch_df = loaded.datasets.read_channel_data(filters)
    got_ch_records = [] if got_ch_df.empty else _df_to_records(got_ch_df)
    expected_ch_records = filter_records(
        extract_channel_data(mmm),
        start_date=start,
        end_date=end,
        geos=chosen_geos,
        channels=chosen_channels,
    )
    _assert_records_exact_equal(
        got_ch_records,
        expected_ch_records,
        context=f"{model_id}.read_channel_data",
    )

    # Mixed ["kpi", "media"] bounds filter BOTH time and media_time within [start_date, end_date]
    mixed_filters = AnalysisFilters(
        start_date=start,
        end_date=end,
        geos=chosen_geos,
        channels=chosen_channels,
    )
    mixed_df = loaded.datasets.read_training_datasets(["kpi", "media"], mixed_filters)
    assert not mixed_df.empty, f"{model_id}: mixed ['kpi', 'media'] unexpectedly empty"
    assert "time" in mixed_df.columns and "media_time" in mixed_df.columns
    for col in ("time", "media_time"):
        non_null = mixed_df[col].dropna()
        assert not non_null.empty, f"{model_id}: mixed ['kpi', 'media'] {col} all null"
        parsed = [pd.Timestamp(v).date() for v in non_null]
        assert all(start <= d <= end for d in parsed), (
            f"{model_id}: {col} out of bounds [{start}, {end}]: {parsed}"
        )
