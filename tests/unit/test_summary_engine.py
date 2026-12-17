"""Unit tests for PosteriorSummaryEngine lazy posterior tensor-cube slicing."""

from __future__ import annotations

import math
import warnings
from datetime import date
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import xarray as xr

from google_meridian_mcp_server.domain.filters import AnalysisFilters
from google_meridian_mcp_server.domain.result_builder import TableResultBuilder
from google_meridian_mcp_server.meridian.full_funnel.decomposition import (
    ALL_CHANNELS,
    rest_label,
)
from google_meridian_mcp_server.meridian.loaded_model import AnalyzerSet, LoadedModel
from google_meridian_mcp_server.meridian.metadata import ModelMetadataInspector
from google_meridian_mcp_server.meridian.summary_engine import PosteriorSummaryEngine

TIMES = [
    "2024-01-01",
    "2024-01-08",
    "2024-01-15",
    "2024-01-22",
    "2024-01-29",
    "2024-02-05",
]
MEDIA_TIMES = ["2023-12-25", *TIMES]
GEOS = ["g0", "g1", "g2"]


class _RecordingAnalyzer:
    """Deterministic fake Meridian Analyzer recording every call."""

    def __init__(
        self,
        *,
        inc_all_kpi: np.ndarray,
        expected_kpi: np.ndarray,
        baseline_kpi: np.ndarray,
        delta_mroi_kpi: np.ndarray | None = None,
        revenue_per_kpi: np.ndarray | None = None,
        is_national: bool = False,
        fallback_summary_ds: xr.Dataset | None = None,
    ) -> None:
        self.inc_all_kpi = np.asarray(inc_all_kpi, dtype=float)
        self.expected_kpi = np.asarray(expected_kpi, dtype=float)
        self.baseline_kpi = np.asarray(baseline_kpi, dtype=float)
        self.delta_mroi_kpi = (
            np.asarray(delta_mroi_kpi, dtype=float)
            if delta_mroi_kpi is not None
            else self.inc_all_kpi[..., :2] * 0.008
        )
        self.rpk = (
            None
            if revenue_per_kpi is None
            else np.asarray(revenue_per_kpi, dtype=float)
        )
        self.is_national = is_national
        self.fallback_summary_ds = fallback_summary_ds

        self.inc_calls: list[dict[str, Any]] = []
        self.expected_calls: list[dict[str, Any]] = []
        self.baseline_calls: list[dict[str, Any]] = []
        self.summary_calls: list[dict[str, Any]] = []

    def _maybe_warn_national(self, *, aggregate_geos: bool, selected_geos: Any) -> None:
        if self.is_national and (not aggregate_geos or selected_geos is not None):
            warnings.warn(
                "The `aggregate_geos` argument is ignored in the national model. "
                "It will be reset to `True`.",
                UserWarning,
                stacklevel=2,
            )

    def _scale(self, arr: np.ndarray, *, use_kpi: bool) -> np.ndarray:
        if use_kpi or self.rpk is None:
            return arr
        if arr.ndim == 5:
            return arr * self.rpk[None, None, :, :, None]
        return arr * self.rpk[None, None, :, :]

    def incremental_outcome(self, **kwargs: Any) -> np.ndarray:
        self.inc_calls.append(dict(kwargs))
        self._maybe_warn_national(
            aggregate_geos=kwargs.get("aggregate_geos", True),
            selected_geos=kwargs.get("selected_geos"),
        )
        use_kpi = bool(kwargs.get("use_kpi", False))
        include_non_paid = bool(kwargs.get("include_non_paid_channels", True))
        if kwargs.get("scaling_factor1") == 1.01:
            base = self.delta_mroi_kpi
        else:
            n_paid = self.delta_mroi_kpi.shape[-1]
            base = (
                self.inc_all_kpi if include_non_paid else self.inc_all_kpi[..., :n_paid]
            )
        return self._scale(base, use_kpi=use_kpi)

    def expected_outcome(self, **kwargs: Any) -> np.ndarray:
        self.expected_calls.append(dict(kwargs))
        self._maybe_warn_national(
            aggregate_geos=kwargs.get("aggregate_geos", True),
            selected_geos=kwargs.get("selected_geos"),
        )
        return self._scale(
            self.expected_kpi, use_kpi=bool(kwargs.get("use_kpi", False))
        )

    def _calculate_baseline_expected_outcome(self, **kwargs: Any) -> np.ndarray:
        self.baseline_calls.append(dict(kwargs))
        self._maybe_warn_national(
            aggregate_geos=kwargs.get("aggregate_geos", True),
            selected_geos=kwargs.get("selected_geos"),
        )
        return self._scale(
            self.baseline_kpi, use_kpi=bool(kwargs.get("use_kpi", False))
        )

    def summary_metrics(self, **kwargs: Any) -> xr.Dataset:
        self.summary_calls.append(dict(kwargs))
        assert self.fallback_summary_ds is not None
        return self.fallback_summary_ds


def _build_synthetic_mmm(
    *,
    geos: list[str] = GEOS,
    populations: list[int] | None = None,
    paid_media: list[str] | None = None,
    rf_channels: list[str] | None = None,
    organic_media: list[str] | None = None,
    kpi: np.ndarray | None = None,
    revenue_per_kpi: np.ndarray | None = None,
    kpi_type: str = "non_revenue",
    media_spend: np.ndarray | None = None,
    rf_spend: np.ndarray | None = None,
    media: np.ndarray | None = None,
    reach: np.ndarray | None = None,
    frequency: np.ndarray | None = None,
    organic_media_arr: np.ndarray | None = None,
    is_national: bool = False,
    changepoints: dict[str, list[str]] | None = None,
) -> SimpleNamespace:
    rng = np.random.default_rng(42)
    g_n = len(geos)
    t_n = len(TIMES)
    mt_n = len(MEDIA_TIMES)

    media_ch = ["ch0", "ch1"] if paid_media is None else list(paid_media)
    rf_ch = [] if rf_channels is None else list(rf_channels)
    org_ch = ["org0"] if organic_media is None else list(organic_media)
    paid_all = media_ch + rf_ch
    all_ch = paid_all + org_ch

    if populations is None:
        # Deliberately NOT sorted by population to catch geo-index vs metadata order bugs.
        populations = (
            [100, 500, 250][:g_n] if g_n <= 3 else [100 * (i + 1) for i in range(g_n)]
        )

    if kpi is None:
        kpi = rng.uniform(800.0, 1200.0, size=(g_n, t_n))
    if media is None and media_ch:
        media = rng.uniform(500.0, 1500.0, size=(g_n, mt_n, len(media_ch)))
    if media_spend is None and media_ch:
        media_spend = rng.uniform(50.0, 150.0, size=(g_n, t_n, len(media_ch)))
    if organic_media_arr is None and org_ch:
        organic_media_arr = rng.uniform(100.0, 300.0, size=(g_n, mt_n, len(org_ch)))

    def _da(
        val: np.ndarray | None, dims: tuple[str, ...], coords: dict[str, Any]
    ) -> xr.DataArray | None:
        if val is None:
            return None
        return xr.DataArray(val, dims=dims, coords=coords)

    rpk_da = (
        _da(revenue_per_kpi, ("geo", "time"), {"geo": geos, "time": TIMES})
        if revenue_per_kpi is not None
        else None
    )
    media_spend_da: Any
    if media_spend is None:
        media_spend_da = None
    elif np.asarray(media_spend).ndim == 1:
        media_spend_da = xr.DataArray(
            media_spend, dims=("media_channel",), coords={"media_channel": media_ch}
        )
    else:
        media_spend_da = _da(
            media_spend,
            ("geo", "time", "media_channel"),
            {"geo": geos, "time": TIMES, "media_channel": media_ch},
        )

    rf_spend_da: Any = None
    if rf_spend is not None:
        if np.asarray(rf_spend).ndim == 1:
            rf_spend_da = xr.DataArray(
                rf_spend, dims=("rf_channel",), coords={"rf_channel": rf_ch}
            )
        else:
            rf_spend_da = _da(
                rf_spend,
                ("geo", "time", "rf_channel"),
                {"geo": geos, "time": TIMES, "rf_channel": rf_ch},
            )

    def _expand_selected_time_dims(
        start_date: str | None = None, end_date: str | None = None
    ) -> list[str] | None:
        if start_date is None and end_date is None:
            return None
        start_idx = 0
        end_idx = len(TIMES) - 1
        if start_date is not None:
            if start_date not in TIMES:
                raise ValueError(
                    f"start_date '{start_date}' not in model time coordinates."
                )
            start_idx = TIMES.index(start_date)
        if end_date is not None:
            if end_date not in TIMES:
                raise ValueError(
                    f"end_date '{end_date}' not in model time coordinates."
                )
            end_idx = TIMES.index(end_date)
        if start_idx > end_idx:
            raise ValueError("start_date must be <= end_date")
        if start_idx == 0 and end_idx == len(TIMES) - 1:
            return None
        return TIMES[start_idx : end_idx + 1]

    input_data = SimpleNamespace(
        time=xr.DataArray(TIMES, dims=("time",), coords={"time": TIMES}),
        media_time=xr.DataArray(
            MEDIA_TIMES, dims=("media_time",), coords={"media_time": MEDIA_TIMES}
        ),
        geo=xr.DataArray(geos, dims=("geo",), coords={"geo": geos}),
        population=xr.DataArray(populations, dims=("geo",), coords={"geo": geos}),
        kpi=_da(kpi, ("geo", "time"), {"geo": geos, "time": TIMES}),
        revenue_per_kpi=rpk_da,
        kpi_type=kpi_type,
        media_channel=(
            xr.DataArray(
                media_ch, dims=("media_channel",), coords={"media_channel": media_ch}
            )
            if media_ch
            else None
        ),
        rf_channel=(
            xr.DataArray(rf_ch, dims=("rf_channel",), coords={"rf_channel": rf_ch})
            if rf_ch
            else None
        ),
        organic_media_channel=(
            xr.DataArray(
                org_ch,
                dims=("organic_media_channel",),
                coords={"organic_media_channel": org_ch},
            )
            if org_ch
            else None
        ),
        organic_rf_channel=None,
        non_media_channel=None,
        control_variable=None,
        media=(
            _da(
                media,
                ("geo", "media_time", "media_channel"),
                {"geo": geos, "media_time": MEDIA_TIMES, "media_channel": media_ch},
            )
            if media is not None
            else None
        ),
        media_spend=media_spend_da,
        reach=(
            _da(
                reach,
                ("geo", "media_time", "rf_channel"),
                {"geo": geos, "media_time": MEDIA_TIMES, "rf_channel": rf_ch},
            )
            if reach is not None
            else None
        ),
        frequency=(
            _da(
                frequency,
                ("geo", "media_time", "rf_channel"),
                {"geo": geos, "media_time": MEDIA_TIMES, "rf_channel": rf_ch},
            )
            if frequency is not None
            else None
        ),
        rf_spend=rf_spend_da,
        organic_media=(
            _da(
                organic_media_arr,
                ("geo", "media_time", "organic_media_channel"),
                {
                    "geo": geos,
                    "media_time": MEDIA_TIMES,
                    "organic_media_channel": org_ch,
                },
            )
            if organic_media_arr is not None
            else None
        ),
        organic_reach=None,
        organic_frequency=None,
        non_media_treatments=None,
        controls=None,
        get_all_paid_channels=lambda: np.asarray(paid_all),
        get_all_channels=lambda: np.asarray(all_ch),
    )
    posterior = SimpleNamespace(sizes={"chain": 2, "draw": 20})
    return SimpleNamespace(
        is_national=is_national,
        input_data=input_data,
        model_spec=SimpleNamespace(changepoints=changepoints),
        model_context=object(),
        inference_data=SimpleNamespace(posterior=posterior),
        expand_selected_time_dims=_expand_selected_time_dims,
    )


def _make_draws(
    seed: int = 7, *, g_n: int = 3, t_n: int = 6, m_paid: int = 2, m_non_paid: int = 1
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    c_n, d_n = 2, 20
    inc_all = rng.uniform(20.0, 80.0, size=(c_n, d_n, g_n, t_n, m_paid + m_non_paid))
    baseline = rng.uniform(400.0, 600.0, size=(c_n, d_n, g_n, t_n))
    expected = baseline + inc_all.sum(axis=-1)
    delta_mroi = inc_all[..., :m_paid] * rng.uniform(
        0.006, 0.012, size=(1, 1, 1, 1, m_paid)
    )
    return inc_all, expected, baseline, delta_mroi


def _make_engine(
    mmm: Any,
    primary: Any,
    *,
    mediators: dict[str, Any] | None = None,
    direct: Any = None,
    single_mediators: dict[str, Any] | None = None,
) -> PosteriorSummaryEngine:
    analyzers = AnalyzerSet(mmm, mediators)
    analyzers._primary = primary
    if direct is not None:
        analyzers._direct = direct
    if single_mediators is not None:
        analyzers._single_mediator.update(single_mediators)
    metadata = ModelMetadataInspector(mmm, mediators)
    return PosteriorSummaryEngine(mmm, analyzers, metadata)


def test_cube_computed_once_across_slices_and_roi_skips_mroi_and_cpik_passes() -> None:
    inc_all, expected, baseline, delta_mroi = _make_draws()
    rpk = np.linspace(1.5, 4.0, len(GEOS) * len(TIMES)).reshape(len(GEOS), len(TIMES))
    mmm = _build_synthetic_mmm(revenue_per_kpi=rpk, kpi_type="non_revenue")
    analyzer = _RecordingAnalyzer(
        inc_all_kpi=inc_all,
        expected_kpi=expected,
        baseline_kpi=baseline,
        delta_mroi_kpi=delta_mroi,
        revenue_per_kpi=rpk,
    )
    engine = _make_engine(mmm, analyzer)

    full_roi = engine.roi_df(AnalysisFilters())
    slice1_roi = engine.roi_df(
        AnalysisFilters(
            geos=["g1", "g2"],
            start_date=date(2024, 1, 8),
            end_date=date(2024, 1, 22),
        )
    )
    slice2_roi = engine.roi_df(
        AnalysisFilters(
            geos=["g0"],
            start_date=date(2024, 1, 15),
            end_date=date(2024, 2, 5),
        )
    )

    assert len(analyzer.inc_calls) == 1
    assert analyzer.inc_calls[0] == {
        "use_posterior": True,
        "use_kpi": False,
        "include_non_paid_channels": True,
        "selected_geos": None,
        "selected_times": None,
        "aggregate_geos": False,
        "aggregate_times": False,
    }
    assert all(c["use_posterior"] is True for c in analyzer.inc_calls)
    assert all(c.get("scaling_factor1") != 1.01 for c in analyzer.inc_calls)
    assert all(c["use_kpi"] is False for c in analyzer.inc_calls)
    assert len(analyzer.expected_calls) == 1
    assert analyzer.baseline_calls == []
    assert list(full_roi.columns) == ["channel", "metric", "roi"]
    assert not slice2_roi.empty

    # Verify exact numerical parity for slice 1 (geos g1=1, g2=2; times 1..3).
    inc_rev = inc_all * rpk[None, None, :, :, None]
    inc_s1 = inc_rev[:, :, [1, 2], 1:4, :2].sum(axis=(2, 3))
    spend_s1 = np.asarray(mmm.input_data.media_spend)[[1, 2], 1:4, :].sum(axis=(0, 1))
    roi_draws_ch0 = inc_s1[..., 0] / spend_s1[0]
    row = slice1_roi[
        (slice1_roi["channel"] == "ch0") & (slice1_roi["metric"] == "mean")
    ]
    assert float(row["roi"].iloc[0]) == pytest.approx(float(np.mean(roi_draws_ch0)))

    # Calling marginal_roi_df and marginal_cpik_df triggers delta_mroi ONCE, still not inc_kpi.
    mroi_df = engine.marginal_roi_df(AnalysisFilters())
    mcpik_df = engine.marginal_cpik_df(AnalysisFilters())
    assert len(analyzer.inc_calls) == 2
    assert analyzer.inc_calls[1]["scaling_factor0"] == 1.0
    assert analyzer.inc_calls[1]["scaling_factor1"] == 1.01
    assert analyzer.inc_calls[1]["by_reach"] is True
    assert analyzer.inc_calls[1]["use_kpi"] is False
    assert list(mroi_df.columns) == ["channel", "metric", "marginal_roi"]
    assert list(mcpik_df.columns) == ["channel", "metric", "marginal_cpik"]

    # Verify marginal_cpik swaps ci_lo / ci_hi via min/max of 1/mroi.
    mroi_ch0 = mroi_df[mroi_df["channel"] == "ch0"].set_index("metric")["marginal_roi"]
    mcpik_ch0 = mcpik_df[mcpik_df["channel"] == "ch0"].set_index("metric")[
        "marginal_cpik"
    ]
    assert mcpik_ch0["mean"] == pytest.approx(1.0 / mroi_ch0["mean"])
    assert mcpik_ch0["ci_lo"] == pytest.approx(1.0 / mroi_ch0["ci_hi"])
    assert mcpik_ch0["ci_hi"] == pytest.approx(1.0 / mroi_ch0["ci_lo"])
    assert mcpik_ch0["ci_lo"] <= mcpik_ch0["ci_hi"]


def test_all_channels_summed_per_draw_before_quantiles_and_masks_mroi_effectiveness() -> (
    None
):
    c_n, d_n, g_n, t_n = 2, 20, 3, 6
    delta = np.linspace(-30.0, 30.0, c_n * d_n).reshape(c_n, d_n, 1, 1)
    inc_all = np.zeros((c_n, d_n, g_n, t_n, 3), dtype=float)
    # Anti-correlated paid channels so sum-of-quantiles != quantile-of-sum!
    inc_all[..., 0] = 50.0 + delta
    inc_all[..., 1] = 50.0 - delta
    inc_all[..., 2] = 15.0 + 0.2 * delta
    # Varying expected draws so draw-by-draw division != posterior-mean denominator.
    expected = (
        500.0
        + 4.0 * delta
        + np.arange(g_n)[None, None, :, None] * 10.0
        + np.zeros((1, 1, 1, t_n))
    )
    baseline = expected - inc_all.sum(axis=-1)
    delta_mroi = np.ones((c_n, d_n, g_n, t_n, 2), dtype=float) * 0.5

    rpk = np.ones((g_n, t_n), dtype=float)
    mmm = _build_synthetic_mmm(revenue_per_kpi=rpk, kpi_type="revenue")
    analyzer = _RecordingAnalyzer(
        inc_all_kpi=inc_all,
        expected_kpi=expected,
        baseline_kpi=baseline,
        delta_mroi_kpi=delta_mroi,
        revenue_per_kpi=rpk,
    )
    engine = _make_engine(mmm, analyzer)

    cl = 0.8
    ds = engine.paid_summary_metrics(AnalysisFilters(), confidence_level=cl)
    assert "distribution" not in ds.coords
    assert "cpm" in ds.data_vars
    assert "CPM" not in ds.data_vars

    # All Channels per-draw sum is identically 100.0 * G * T = 1800.0 on EVERY draw!
    expected_all_total = 100.0 * g_n * t_n
    all_io = ds["incremental_outcome"].sel(channel=ALL_CHANNELS)
    assert float(all_io.sel(metric="mean")) == pytest.approx(expected_all_total)
    assert float(all_io.sel(metric="median")) == pytest.approx(expected_all_total)
    assert float(all_io.sel(metric="ci_lo")) == pytest.approx(expected_all_total)
    assert float(all_io.sel(metric="ci_hi")) == pytest.approx(expected_all_total)

    # Confirm individual channel ci_lo < ci_hi, proving quantile-after-sum differs from sum-of-quantiles.
    ch0_lo = float(ds["incremental_outcome"].sel(channel="ch0", metric="ci_lo"))
    ch1_lo = float(ds["incremental_outcome"].sel(channel="ch1", metric="ci_lo"))
    assert ch0_lo + ch1_lo < expected_all_total

    # pct_of_contribution divides per-draw inc by posterior MEAN expected_outcome (0..100).
    mean_exp = float(np.mean(expected.sum(axis=(2, 3)), axis=(0, 1)))
    ch0_draws = inc_all[..., 0].sum(axis=(2, 3))
    expected_pct_draws = ch0_draws / mean_exp * 100.0
    assert float(
        ds["pct_of_contribution"].sel(channel="ch0", metric="ci_lo")
    ) == pytest.approx(
        float(np.quantile(expected_pct_draws, (1 - cl) / 2, axis=(0, 1)))
    )
    # Must differ from draw-by-draw division.
    wrong_pct_draws = ch0_draws / expected.sum(axis=(2, 3)) * 100.0
    assert float(
        ds["pct_of_contribution"].sel(channel="ch0", metric="ci_lo")
    ) != pytest.approx(float(np.quantile(wrong_pct_draws, (1 - cl) / 2, axis=(0, 1))))

    # effectiveness, mroi, and mcpik are NaN for All Channels; cpm, roi, cpik keep All Channels.
    assert np.isnan(ds["effectiveness"].sel(channel=ALL_CHANNELS).values).all()
    assert np.isnan(ds["mroi"].sel(channel=ALL_CHANNELS).values).all()
    assert np.isnan(ds["mcpik"].sel(channel=ALL_CHANNELS).values).all()
    assert np.isfinite(ds["effectiveness"].sel(channel="ch0").values).all()
    assert np.isfinite(ds["mroi"].sel(channel="ch0").values).all()
    assert np.isfinite(ds["mcpik"].sel(channel="ch0").values).all()

    total_spend = float(np.asarray(mmm.input_data.media_spend).sum())
    total_imp = float(np.asarray(mmm.input_data.media)[:, -len(TIMES) :, :].sum())
    assert float(ds["cpm"].sel(channel=ALL_CHANNELS)) == pytest.approx(
        total_spend / total_imp * 1000.0
    )
    assert float(ds["roi"].sel(channel=ALL_CHANNELS, metric="mean")) == pytest.approx(
        expected_all_total / total_spend
    )
    assert float(ds["cpik"].sel(channel=ALL_CHANNELS, metric="mean")) == pytest.approx(
        total_spend / expected_all_total
    )

    # aggregate_times=False omits roi, mroi, effectiveness, cpik, mcpik and returns empty metric DFs.
    by_time = AnalysisFilters(aggregate_times=False)
    ds_t = engine.paid_summary_metrics(by_time)
    for omitted in ("roi", "mroi", "effectiveness", "cpik", "mcpik"):
        assert omitted not in ds_t.data_vars
    all_t = engine.all_summary_metrics(by_time)
    assert "effectiveness" not in all_t.data_vars
    assert engine.roi_df(by_time).empty
    assert engine.cpik_df(by_time).empty
    assert engine.marginal_roi_df(by_time).empty
    assert engine.marginal_cpik_df(by_time).empty


def test_non_revenue_varying_rpk_uses_kpi_tensor_for_cpik() -> None:
    inc_all, expected, baseline, delta_mroi = _make_draws(seed=11)
    # Strongly varying spatial + temporal revenue_per_kpi (from 2.0 to 20.0).
    rpk = np.array(
        [
            [2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
            [8.0, 9.0, 10.0, 11.0, 12.0, 13.0],
            [14.0, 15.0, 16.0, 17.0, 18.0, 20.0],
        ]
    )
    mmm = _build_synthetic_mmm(revenue_per_kpi=rpk, kpi_type="non_revenue")
    analyzer = _RecordingAnalyzer(
        inc_all_kpi=inc_all,
        expected_kpi=expected,
        baseline_kpi=baseline,
        delta_mroi_kpi=delta_mroi,
        revenue_per_kpi=rpk,
    )
    engine = _make_engine(mmm, analyzer)

    flt = AnalysisFilters(
        geos=["g0", "g2"],
        start_date=date(2024, 1, 8),
        end_date=date(2024, 1, 29),
    )
    roi_df = engine.roi_df(flt)
    cpik_df = engine.cpik_df(flt)
    paid_df = engine.paid_summary_df(flt)

    geo_idx = [0, 2]
    time_idx = [1, 2, 3, 4]
    spend_s = np.take(
        np.take(np.asarray(mmm.input_data.media_spend), geo_idx, axis=0),
        time_idx,
        axis=1,
    ).sum(axis=(0, 1))
    spend_with_tot = np.append(spend_s, spend_s.sum())

    inc_kpi_s = np.take(
        np.take(inc_all[..., :2], geo_idx, axis=2), time_idx, axis=3
    ).sum(axis=(2, 3))
    inc_kpi_tot = np.concatenate(
        [inc_kpi_s, inc_kpi_s.sum(axis=-1, keepdims=True)], axis=-1
    )

    delta_kpi_s = np.take(np.take(delta_mroi, geo_idx, axis=2), time_idx, axis=3).sum(
        axis=(2, 3)
    )
    delta_rev = delta_mroi * rpk[None, None, :, :, None]
    delta_rev_s = np.take(np.take(delta_rev, geo_idx, axis=2), time_idx, axis=3).sum(
        axis=(2, 3)
    )

    inc_rev = inc_all[..., :2] * rpk[None, None, :, :, None]
    inc_rev_s = np.take(np.take(inc_rev, geo_idx, axis=2), time_idx, axis=3).sum(
        axis=(2, 3)
    )
    inc_rev_tot = np.concatenate(
        [inc_rev_s, inc_rev_s.sum(axis=-1, keepdims=True)], axis=-1
    )

    expected_roi_mean = np.mean(inc_rev_tot / spend_with_tot, axis=(0, 1))
    expected_cpik_mean = np.mean(spend_with_tot / inc_kpi_tot, axis=(0, 1))
    wrong_cpik_rev_mean = np.mean(spend_with_tot / inc_rev_tot, axis=(0, 1))
    expected_mcpik_mean = np.mean((spend_s * 0.01) / delta_kpi_s, axis=(0, 1))
    wrong_mcpik_rev_mean = np.mean((spend_s * 0.01) / delta_rev_s, axis=(0, 1))

    for i, ch in enumerate(["ch0", "ch1", ALL_CHANNELS]):
        got_roi = float(
            roi_df[(roi_df["channel"] == ch) & (roi_df["metric"] == "mean")][
                "roi"
            ].iloc[0]
        )
        got_cpik = float(
            cpik_df[(cpik_df["channel"] == ch) & (cpik_df["metric"] == "mean")][
                "cpik"
            ].iloc[0]
        )
        assert got_roi == pytest.approx(float(expected_roi_mean[i]))
        assert got_cpik == pytest.approx(float(expected_cpik_mean[i]))
        assert got_cpik != pytest.approx(float(wrong_cpik_rev_mean[i]))
        got_mcpik = float(
            paid_df[(paid_df["channel"] == ch) & (paid_df["metric"] == "mean")][
                "mcpik"
            ].iloc[0]
        )
        if ch == ALL_CHANNELS:
            assert np.isnan(got_mcpik)
        else:
            assert got_mcpik == pytest.approx(float(expected_mcpik_mean[i]))
            assert got_mcpik != pytest.approx(float(wrong_mcpik_rev_mean[i]))


def test_zero_spend_slice_with_carryover_produces_clean_nonfinite() -> None:
    inc_all, expected, baseline, delta_mroi = _make_draws(seed=19)
    rpk = np.full((len(GEOS), len(TIMES)), 2.0)
    media_spend = np.full((len(GEOS), len(TIMES), 2), 100.0)
    media_spend[:, 4:, 0] = (
        0.0  # Zero spend for ch0 in last 2 weeks, while carryover inc > 0.
    )
    media = np.full((len(GEOS), len(MEDIA_TIMES), 2), 1000.0)
    media[:, -2:, 0] = 0.0  # Zero impressions in last 2 weeks as well.

    mmm = _build_synthetic_mmm(
        revenue_per_kpi=rpk,
        kpi_type="non_revenue",
        media_spend=media_spend,
        media=media,
    )
    analyzer = _RecordingAnalyzer(
        inc_all_kpi=inc_all,
        expected_kpi=expected,
        baseline_kpi=baseline,
        delta_mroi_kpi=delta_mroi,
        revenue_per_kpi=rpk,
    )
    engine = _make_engine(mmm, analyzer)

    flt = AnalysisFilters(start_date=date(2024, 1, 29), end_date=date(2024, 2, 5))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        paid_df = engine.paid_summary_df(flt)
        roi_df = engine.roi_df(flt)
        mroi_df = engine.marginal_roi_df(flt)
        mcpik_df = engine.marginal_cpik_df(flt)

    assert caught == []
    ch0_roi = roi_df[(roi_df["channel"] == "ch0") & (roi_df["metric"] == "mean")][
        "roi"
    ].iloc[0]
    assert not math.isfinite(float(ch0_roi))
    ch0_mroi = mroi_df[(mroi_df["channel"] == "ch0") & (mroi_df["metric"] == "mean")][
        "marginal_roi"
    ].iloc[0]
    assert not math.isfinite(float(ch0_mroi))
    assert not mcpik_df.empty

    # TableResultBuilder.from_dataframe must serialize every non-finite value to None.
    for df in (paid_df, roi_df, mroi_df, mcpik_df):
        payload = TableResultBuilder.from_dataframe(df, model_id="m1")
        for row in payload["rows"]:
            for cell in row:
                if isinstance(cell, float):
                    assert math.isfinite(cell)

    roi_payload = TableResultBuilder.from_dataframe(roi_df, model_id="m1")
    roi_col = roi_payload["columns"].index("roi")
    ch_col = roi_payload["columns"].index("channel")
    met_col = roi_payload["columns"].index("metric")
    ch0_mean_rows = [
        r for r in roi_payload["rows"] if r[ch_col] == "ch0" and r[met_col] == "mean"
    ]
    assert len(ch0_mean_rows) == 1
    assert ch0_mean_rows[0][roi_col] is None


def test_contribution_metrics_backsolves_baseline_and_sorts() -> None:
    inc_all, expected, baseline, delta_mroi = _make_draws(seed=23)
    # Give distinct channel means so sort order is unambiguous.
    inc_all[..., 0] = 30.0
    inc_all[..., 1] = 90.0
    inc_all[..., 2] = 10.0
    baseline[:] = 200.0
    expected[:] = baseline + inc_all.sum(axis=-1)

    rpk = np.ones((len(GEOS), len(TIMES)))
    mmm = _build_synthetic_mmm(revenue_per_kpi=rpk, kpi_type="revenue")
    analyzer = _RecordingAnalyzer(
        inc_all_kpi=inc_all,
        expected_kpi=expected,
        baseline_kpi=baseline,
        delta_mroi_kpi=delta_mroi,
        revenue_per_kpi=rpk,
    )
    engine = _make_engine(mmm, analyzer)

    df = engine.contribution_metrics(AnalysisFilters(), aggregate_times=True)
    assert list(df.columns) == ["channel", "incremental_outcome", "pct_of_contribution"]
    assert df["channel"].tolist() == ["baseline", "ch1", "ch0", "org0"]
    assert df["incremental_outcome"].is_monotonic_decreasing
    assert (df["pct_of_contribution"] >= 0.0).all()
    assert (df["pct_of_contribution"] <= 1.0).all()
    assert float(df["pct_of_contribution"].sum()) == pytest.approx(1.0)
    bl_row = df[df["channel"] == "baseline"].iloc[0]
    assert float(bl_row["incremental_outcome"]) == pytest.approx(
        200.0 * len(GEOS) * len(TIMES)
    )
    assert float(bl_row["pct_of_contribution"]) == pytest.approx(200.0 / 330.0)

    # Channel filtering keeps baseline row always.
    filtered = engine.contribution_metrics(
        AnalysisFilters(channels=["ch0"]), aggregate_times=True
    )
    assert set(filtered["channel"].tolist()) == {"baseline", "ch0"}
    assert filtered["incremental_outcome"].is_monotonic_decreasing

    # include_non_paid=False excludes org0 and does not trigger mroi/mcpik passes.
    paid_only = engine.contribution_metrics(
        AnalysisFilters(include_non_paid=False), aggregate_times=True
    )
    assert "org0" not in paid_only["channel"].tolist()
    assert "baseline" in paid_only["channel"].tolist()
    assert len(analyzer.inc_calls) == 1
    assert all(c.get("scaling_factor1") != 1.01 for c in analyzer.inc_calls)

    # aggregate_times=False sorts by ['time', 'incremental_outcome'] [True, False].
    by_time = engine.contribution_metrics(AnalysisFilters(), aggregate_times=False)
    assert list(by_time.columns) == [
        "time",
        "channel",
        "incremental_outcome",
        "pct_of_contribution",
    ]
    for t_val, grp in by_time.groupby("time", sort=False):
        assert grp["incremental_outcome"].is_monotonic_decreasing
    assert by_time["time"].tolist() == sorted(by_time["time"].tolist())


def test_model_fit_sums_per_geo_cis_not_geo_summed_draw_quantiles() -> None:
    c_n, d_n, g_n, t_n = 2, 20, 3, 6
    delta = np.linspace(-80.0, 80.0, c_n * d_n).reshape(c_n, d_n, 1)
    expected = np.zeros((c_n, d_n, g_n, t_n), dtype=float)
    baseline = np.zeros((c_n, d_n, g_n, t_n), dtype=float)
    # Geo 0 and Geo 1 are perfectly anti-correlated; geo-summed draws have tiny spread,
    # whereas per-geo CIs summed across geos preserve the wide bands of visualizer.ModelFit.
    for t in range(t_n):
        expected[:, :, 0, t] = 200.0 + t * 5.0 + delta[:, :, 0]
        expected[:, :, 1, t] = 200.0 + t * 5.0 - delta[:, :, 0]
        expected[:, :, 2, t] = 100.0 + 0.05 * delta[:, :, 0]
        baseline[:, :, 0, t] = 120.0 + 0.5 * delta[:, :, 0]
        baseline[:, :, 1, t] = 120.0 - 0.5 * delta[:, :, 0]
        baseline[:, :, 2, t] = 60.0 + 0.02 * delta[:, :, 0]

    inc_all = np.ones((c_n, d_n, g_n, t_n, 3))
    kpi = np.full((g_n, t_n), 180.0)
    rpk = np.full((g_n, t_n), 1.0)
    mmm = _build_synthetic_mmm(kpi=kpi, revenue_per_kpi=rpk, kpi_type="revenue")
    analyzer = _RecordingAnalyzer(
        inc_all_kpi=inc_all,
        expected_kpi=expected,
        baseline_kpi=baseline,
        revenue_per_kpi=rpk,
    )
    engine = _make_engine(mmm, analyzer)

    cl = 0.9
    df = engine.model_fit(AnalysisFilters(), confidence_level=cl)
    assert list(df.columns) == [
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
    assert df["time"].tolist() == TIMES

    # Exact per-geo CI sum vs wrong geo-summed-draw quantile.
    per_geo_lo = np.quantile(expected, (1 - cl) / 2, axis=(0, 1)).sum(axis=0)
    per_geo_hi = np.quantile(expected, (1 + cl) / 2, axis=(0, 1)).sum(axis=0)
    wrong_sum_lo = np.quantile(expected.sum(axis=2), (1 - cl) / 2, axis=(0, 1))
    wrong_sum_hi = np.quantile(expected.sum(axis=2), (1 + cl) / 2, axis=(0, 1))

    np.testing.assert_allclose(df["expected_ci_lo"].to_numpy(), per_geo_lo)
    np.testing.assert_allclose(df["expected_ci_hi"].to_numpy(), per_geo_hi)
    # Assert per-geo CI band is strictly wider than geo-summed draw quantile band!
    assert (per_geo_lo < wrong_sum_lo - 50.0).all()
    assert (per_geo_hi > wrong_sum_hi + 50.0).all()

    bl_per_geo_lo = np.quantile(baseline, (1 - cl) / 2, axis=(0, 1)).sum(axis=0)
    bl_per_geo_hi = np.quantile(baseline, (1 + cl) / 2, axis=(0, 1)).sum(axis=0)
    np.testing.assert_allclose(df["baseline_ci_lo"].to_numpy(), bl_per_geo_lo)
    np.testing.assert_allclose(df["baseline_ci_hi"].to_numpy(), bl_per_geo_hi)
    np.testing.assert_allclose(
        df["residual"].to_numpy(), df["actual"].to_numpy() - df["expected"].to_numpy()
    )

    # Filtered geo + date slice also sums per-geo CIs cleanly.
    sliced = engine.model_fit(
        AnalysisFilters(
            geos=["g0", "g1"],
            start_date=date(2024, 1, 8),
            end_date=date(2024, 1, 22),
        ),
        confidence_level=cl,
    )
    assert sliced["time"].tolist() == TIMES[1:4]
    exp_s = expected[:, :, [0, 1], 1:4]
    np.testing.assert_allclose(
        sliced["expected_ci_lo"].to_numpy(),
        np.quantile(exp_s, (1 - cl) / 2, axis=(0, 1)).sum(axis=0),
    )


def test_national_model_suppresses_warning_invalid_geo_or_date_raises_and_1d_spend_falls_back() -> (
    None
):
    # 1. National model emits zero warnings.
    inc_all, expected, baseline, delta_mroi = _make_draws(seed=31, g_n=1)
    rpk = np.ones((1, len(TIMES)))
    nat_mmm = _build_synthetic_mmm(
        geos=["national_geo"],
        populations=[1000],
        revenue_per_kpi=rpk,
        kpi_type="revenue",
        is_national=True,
    )
    nat_analyzer = _RecordingAnalyzer(
        inc_all_kpi=inc_all,
        expected_kpi=expected,
        baseline_kpi=baseline,
        delta_mroi_kpi=delta_mroi,
        revenue_per_kpi=rpk,
        is_national=True,
    )
    nat_engine = _make_engine(nat_mmm, nat_analyzer)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        assert not nat_engine.paid_summary_df(AnalysisFilters()).empty
        assert not nat_engine.baseline_summary_df(AnalysisFilters()).empty
        assert not nat_engine.model_fit(AnalysisFilters()).empty
    assert caught == []

    # 2. Unknown geo or non-member date raises ValueError.
    with pytest.raises(ValueError, match="geo"):
        nat_engine.roi_df(AnalysisFilters(geos=["nonexistent_geo"]))
    with pytest.raises(ValueError, match="start_date"):
        nat_engine.roi_df(AnalysisFilters(start_date=date(2024, 1, 2)))
    with pytest.raises(ValueError, match="end_date"):
        nat_engine.roi_df(AnalysisFilters(end_date=date(2024, 2, 9)))

    # 2b. Full-range date filters where expand_selected_time_dims returns None succeed.
    earliest = date.fromisoformat(TIMES[0])
    latest = date.fromisoformat(TIMES[-1])
    unfiltered_roi = nat_engine.roi_df(AnalysisFilters())
    unfiltered_fit = nat_engine.model_fit(AnalysisFilters())
    for full_range_filter in (
        AnalysisFilters(start_date=earliest, end_date=latest),
        AnalysisFilters(start_date=earliest),
        AnalysisFilters(end_date=latest),
    ):
        assert (
            nat_mmm.expand_selected_time_dims(
                full_range_filter.start_date.isoformat()
                if full_range_filter.start_date
                else None,
                full_range_filter.end_date.isoformat()
                if full_range_filter.end_date
                else None,
            )
            is None
        )
        got_roi = nat_engine.roi_df(full_range_filter)
        np.testing.assert_allclose(
            got_roi["roi"].to_numpy(), unfiltered_roi["roi"].to_numpy()
        )
        got_fit = nat_engine.model_fit(full_range_filter)
        assert got_fit["time"].tolist() == TIMES
        np.testing.assert_allclose(
            got_fit["expected"].to_numpy(), unfiltered_fit["expected"].to_numpy()
        )

    # 2c. An explicit empty list from expand_selected_time_dims still raises ValueError.
    empty_mmm = _build_synthetic_mmm(
        geos=["national_geo"],
        populations=[1000],
        revenue_per_kpi=rpk,
        kpi_type="revenue",
        is_national=True,
    )
    empty_mmm.expand_selected_time_dims = lambda _start, _end: []
    empty_engine = _make_engine(empty_mmm, nat_analyzer)
    with pytest.raises(ValueError, match="matched no model time periods"):
        empty_engine.roi_df(AnalysisFilters(start_date=earliest, end_date=latest))

    # 3. 1D spend (ndim == 1) delegates to analyzers.primary.summary_metrics.
    fallback_ds = xr.Dataset(
        data_vars={
            "roi": (
                ("channel", "metric", "distribution"),
                np.array(
                    [
                        [[1.0, 2.5], [1.0, 2.4], [0.5, 2.0], [1.5, 3.0]],
                        [[1.0, 1.5], [1.0, 1.4], [0.5, 1.0], [1.5, 2.0]],
                        [[1.0, 2.0], [1.0, 1.9], [0.5, 1.5], [1.5, 2.5]],
                    ]
                ),
            )
        },
        coords={
            "channel": ["ch0", "ch1", ALL_CHANNELS],
            "metric": ["mean", "median", "ci_lo", "ci_hi"],
            "distribution": ["prior", "posterior"],
        },
    )
    mmm_1d = _build_synthetic_mmm(
        revenue_per_kpi=np.ones((len(GEOS), len(TIMES))),
        kpi_type="revenue",
        media_spend=np.array([100.0, 200.0]),  # 1D spend!
    )
    inc_3g, exp_3g, bl_3g, dm_3g = _make_draws(seed=33, g_n=3)
    analyzer_1d = _RecordingAnalyzer(
        inc_all_kpi=inc_3g,
        expected_kpi=exp_3g,
        baseline_kpi=bl_3g,
        delta_mroi_kpi=dm_3g,
        fallback_summary_ds=fallback_ds,
    )
    engine_1d = _make_engine(mmm_1d, analyzer_1d)
    roi_1d = engine_1d.roi_df(AnalysisFilters())

    assert len(analyzer_1d.summary_calls) == 1
    assert analyzer_1d.inc_calls == []
    assert "distribution" not in roi_1d.columns
    ch0_mean = float(
        roi_1d[(roi_1d["channel"] == "ch0") & (roi_1d["metric"] == "mean")]["roi"].iloc[
            0
        ]
    )
    assert ch0_mean == pytest.approx(2.5)


def test_full_funnel_split_and_decomposition_strip_distribution_coord() -> None:
    c_n, d_n, g_n, t_n = 2, 20, 3, 6
    # Channels: paid=[ch0, ch1], organic mediators=[M1, M2].
    # ch0 drives M1 and M2; ch1 drives NO mediator (undriven, with float residue!).
    direct_all_draws = np.zeros((c_n, d_n, g_n, t_n, 4), dtype=float)
    direct_all_draws[..., 0] = 10.0  # ch0 direct
    direct_all_draws[..., 1] = 5.0  # ch1 direct
    direct_all_draws[..., 2] = 6.0  # M1 organic total
    direct_all_draws[..., 3] = 4.0  # M2 organic total

    ff_m1_draws = np.zeros((c_n, d_n, g_n, t_n, 2), dtype=float)
    ff_m1_draws[..., 0] = 13.0  # ch0 +3.0 through M1
    ff_m1_draws[..., 1] = 5.0 + 1e-7  # float residue on undriven ch1

    ff_m2_draws = np.zeros((c_n, d_n, g_n, t_n, 2), dtype=float)
    ff_m2_draws[..., 0] = 11.5  # ch0 +1.5 through M2
    ff_m2_draws[..., 1] = 5.0 - 2e-7  # float residue on undriven ch1

    primary_all_draws = direct_all_draws.copy()
    primary_all_draws[..., 0] = 14.5  # ch0 total = 10 + 3.0 + 1.5
    primary_all_draws[..., 1] = 5.0 + 3e-7  # float residue on undriven ch1

    baseline_draws = np.full((c_n, d_n, g_n, t_n), 50.0)
    expected_draws = np.full((c_n, d_n, g_n, t_n), 75.0)
    delta_mroi = np.ones((c_n, d_n, g_n, t_n, 2)) * 0.2

    rpk = np.ones((g_n, t_n))
    stage2 = _build_synthetic_mmm(
        paid_media=["ch0", "ch1"],
        organic_media=["M1", "M2"],
        kpi=np.full((g_n, t_n), 75.0),
        revenue_per_kpi=rpk,
        kpi_type="revenue",
        media_spend=np.full((g_n, t_n, 2), 10.0),
    )
    med1 = _build_synthetic_mmm(paid_media=["ch0"], organic_media=[])
    med2 = _build_synthetic_mmm(paid_media=["ch0"], organic_media=[])

    primary = _RecordingAnalyzer(
        inc_all_kpi=primary_all_draws,
        expected_kpi=expected_draws,
        baseline_kpi=baseline_draws,
        delta_mroi_kpi=delta_mroi,
        revenue_per_kpi=rpk,
    )
    direct = _RecordingAnalyzer(
        inc_all_kpi=direct_all_draws,
        expected_kpi=expected_draws,
        baseline_kpi=baseline_draws,
        delta_mroi_kpi=delta_mroi,
        revenue_per_kpi=rpk,
    )
    single_m1 = _RecordingAnalyzer(
        inc_all_kpi=np.concatenate([ff_m1_draws, direct_all_draws[..., 2:]], axis=-1),
        expected_kpi=expected_draws,
        baseline_kpi=baseline_draws,
        delta_mroi_kpi=delta_mroi,
        revenue_per_kpi=rpk,
    )
    single_m2 = _RecordingAnalyzer(
        inc_all_kpi=np.concatenate([ff_m2_draws, direct_all_draws[..., 2:]], axis=-1),
        expected_kpi=expected_draws,
        baseline_kpi=baseline_draws,
        delta_mroi_kpi=delta_mroi,
        revenue_per_kpi=rpk,
    )

    loaded = LoadedModel("ff-test", stage2, {"M1": med1, "M2": med2})
    assert isinstance(loaded.summaries, PosteriorSummaryEngine)
    loaded.analyzers._primary = primary
    loaded.analyzers._direct = direct
    loaded.analyzers._single_mediator = {"M1": single_m1, "M2": single_m2}
    engine = loaded.summaries

    # Multiple slices compute (G, T, M) mean cubes ONCE.
    s_full = engine.funnel_split(AnalysisFilters(), aggregate_times=True)
    s_slice = engine.funnel_split(
        AnalysisFilters(
            geos=["g0"], start_date=date(2024, 1, 8), end_date=date(2024, 1, 15)
        ),
        aggregate_times=False,
    )
    assert len(direct.inc_calls) == 1
    assert len(primary.inc_calls) == 1
    assert len(single_m1.inc_calls) == 1
    assert len(single_m2.inc_calls) == 1
    assert direct.inc_calls[0]["aggregate_geos"] is False
    assert direct.inc_calls[0]["aggregate_times"] is False

    # Undriven channel carries EXACT 0.0 indirect (zero float residue).
    assert s_full.indirect["ch1"] == 0.0
    assert s_full.mediators["M1"].indirect_by_channel["ch1"] == 0.0
    assert s_full.mediators["M2"].indirect_by_channel["ch1"] == 0.0
    assert s_full.mediators["M1"].rest == pytest.approx(
        3.0 * g_n * t_n
    )  # (6 - 3) * G * T
    assert s_full.mediators["M2"].rest == pytest.approx(
        2.5 * g_n * t_n
    )  # (4 - 1.5) * G * T
    assert np.asarray(s_slice.indirect["ch1"]).tolist() == [0.0, 0.0]

    # all_summary_metrics invokes relabel_mediator_rows and strips distribution.
    all_ds = engine.all_summary_metrics(AnalysisFilters())
    assert "distribution" not in all_ds.coords
    assert rest_label("M1") in all_ds.channel.values
    assert rest_label("M2") in all_ds.channel.values
    assert "M1" not in all_ds.channel.values
    assert float(
        all_ds["incremental_outcome"].sel(channel=rest_label("M1"), metric="mean")
    ) == pytest.approx(3.0 * g_n * t_n)
    assert np.isnan(
        float(
            all_ds["incremental_outcome"].sel(channel=rest_label("M1"), metric="ci_lo")
        )
    )

    # baseline_summary_df invokes adjust_baseline_summary and strips distribution.
    bl_df = engine.baseline_summary_df(AnalysisFilters())
    assert "distribution" not in bl_df.columns
    bl_by_met = bl_df.set_index("metric")["baseline_outcome"]
    expected_adj_bl = (50.0 - 5.5) * g_n * t_n  # rest_total = (3.0 + 2.5) * G * T
    assert float(bl_by_met["mean"]) == pytest.approx(expected_adj_bl)
    assert np.isnan(float(bl_by_met["median"]))
    assert np.isnan(float(bl_by_met["ci_lo"]))
    assert np.isnan(float(bl_by_met["ci_hi"]))

    # roi_df, paid_summary_df, contribution_metrics, model_fit, breakdown_df strip distribution.
    roi_df = engine.roi_df(AnalysisFilters())
    assert "distribution" not in roi_df.columns
    assert {"roi", "roi_direct", "roi_indirect"} <= set(roi_df.columns)

    paid_df = engine.paid_summary_df(AnalysisFilters())
    assert "distribution" not in paid_df.columns
    assert {"incremental_outcome_direct", "incremental_outcome_indirect"} <= set(
        paid_df.columns
    )

    contrib_df = engine.contribution_metrics(AnalysisFilters(), aggregate_times=True)
    assert "distribution" not in contrib_df.columns
    assert rest_label("M1") in contrib_df["channel"].tolist()
    assert {"incremental_outcome_direct", "incremental_outcome_indirect"} <= set(
        contrib_df.columns
    )

    fit_df = engine.model_fit(AnalysisFilters())
    assert "distribution" not in fit_df.columns
    np.testing.assert_allclose(
        fit_df["baseline"].to_numpy(), np.full(t_n, (50.0 - 5.5) * g_n)
    )
    assert fit_df["baseline_ci_lo"].isna().all()
    assert fit_df["baseline_ci_hi"].isna().all()

    breakdown_df = engine.funnel_channel_breakdown_df(AnalysisFilters())
    assert list(breakdown_df.columns) == [
        "channel",
        "component",
        "mediator",
        "incremental_outcome",
        "share_of_channel_total",
    ]
    assert set(breakdown_df["component"]) == {"direct", "indirect", "brand_equity_rest"}


def test_roi_over_time_df_exact_interval_math_and_ordering() -> None:
    geos = ["geo_0", "geo_1"]
    paid_channels = ["TV", "Search"]
    g_n, t_n = len(geos), len(TIMES)
    inc_all, expected, baseline, delta_mroi = _make_draws(
        seed=31, g_n=g_n, t_n=t_n, m_paid=2, m_non_paid=1
    )
    rpk = np.linspace(1.5, 3.5, g_n * t_n).reshape(g_n, t_n)
    media_spend = np.linspace(100.0, 220.0, g_n * t_n * 2).reshape(g_n, t_n, 2)
    mmm = _build_synthetic_mmm(
        geos=geos,
        paid_media=paid_channels,
        revenue_per_kpi=rpk,
        kpi_type="non_revenue",
        media_spend=media_spend,
        changepoints={"TV": [TIMES[3]]},
    )
    analyzer = _RecordingAnalyzer(
        inc_all_kpi=inc_all,
        expected_kpi=expected,
        baseline_kpi=baseline,
        delta_mroi_kpi=delta_mroi,
        revenue_per_kpi=rpk,
    )
    engine = _make_engine(mmm, analyzer)

    cl = 0.9
    df = engine.roi_over_time_df(AnalysisFilters(), confidence_level=cl)
    assert list(df.columns) == [
        "channel",
        "interval",
        "start_date",
        "end_date",
        "metric",
        "roi",
    ]
    assert set(df["channel"]) == {"TV"}
    assert "Search" not in df["channel"].tolist()
    assert df["interval"].tolist() == [0, 0, 0, 0, 1, 1, 1, 1]
    assert df["metric"].tolist() == ["mean", "median", "ci_lo", "ci_hi"] * 2

    inc_rev = inc_all * rpk[None, None, :, :, None]
    for interval_idx, t_slice, start_d, end_d in [
        (0, [0, 1, 2], TIMES[0], TIMES[2]),
        (1, [3, 4, 5], TIMES[3], TIMES[5]),
    ]:
        sub = df[df["interval"] == interval_idx]
        assert set(sub["start_date"]) == {start_d}
        assert set(sub["end_date"]) == {end_d}
        by_met = sub.set_index("metric")["roi"]
        draws = inc_rev[:, :, :, t_slice, 0].sum(axis=(2, 3)) / float(
            media_spend[:, t_slice, 0].sum()
        )
        assert float(by_met["mean"]) == pytest.approx(float(np.mean(draws)))
        assert float(by_met["median"]) == pytest.approx(float(np.median(draws)))
        assert float(by_met["ci_lo"]) == pytest.approx(
            float(np.quantile(draws, (1.0 - cl) / 2.0))
        )
        assert float(by_met["ci_hi"]) == pytest.approx(
            float(np.quantile(draws, (1.0 + cl) / 2.0))
        )

    # Geo filtering slices only geo_0.
    geo0_df = engine.roi_over_time_df(
        AnalysisFilters(geos=["geo_0"]), confidence_level=cl
    )
    geo0_int0 = geo0_df[(geo0_df["interval"] == 0) & (geo0_df["metric"] == "mean")][
        "roi"
    ].iloc[0]
    draws_g0 = inc_rev[:, :, 0, [0, 1, 2], 0].sum(axis=2) / float(
        media_spend[0, [0, 1, 2], 0].sum()
    )
    assert float(geo0_int0) == pytest.approx(float(np.mean(draws_g0)))
    assert float(geo0_int0) != pytest.approx(
        float(df[(df["interval"] == 0) & (df["metric"] == "mean")]["roi"].iloc[0])
    )


def test_cpik_over_time_df_exact_math_and_zero_spend_interval() -> None:
    geos = ["geo_0", "geo_1"]
    paid_channels = ["TV", "Search"]
    g_n, t_n = len(geos), len(TIMES)
    inc_all, expected, baseline, delta_mroi = _make_draws(
        seed=37, g_n=g_n, t_n=t_n, m_paid=2, m_non_paid=1
    )
    rpk = np.linspace(2.0, 10.0, g_n * t_n).reshape(g_n, t_n)
    media_spend = np.full((g_n, t_n, 2), 120.0)
    media_spend[:, :3, 0] = 0.0  # Zero spend in interval 0 for TV.
    mmm = _build_synthetic_mmm(
        geos=geos,
        paid_media=paid_channels,
        revenue_per_kpi=rpk,
        kpi_type="non_revenue",
        media_spend=media_spend,
        changepoints={"TV": [TIMES[3]]},
    )
    analyzer = _RecordingAnalyzer(
        inc_all_kpi=inc_all,
        expected_kpi=expected,
        baseline_kpi=baseline,
        delta_mroi_kpi=delta_mroi,
        revenue_per_kpi=rpk,
    )
    engine = _make_engine(mmm, analyzer)

    cl = 0.9
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        roi_df = engine.roi_over_time_df(AnalysisFilters(), confidence_level=cl)
        cpik_df = engine.cpik_over_time_df(AnalysisFilters(), confidence_level=cl)

    assert caught == []
    assert list(cpik_df.columns) == [
        "channel",
        "interval",
        "start_date",
        "end_date",
        "metric",
        "cpik",
    ]

    # Interval 0 has zero spend -> roi_over_time produces non-finite values serialized to None.
    roi_int0 = roi_df[roi_df["interval"] == 0]["roi"]
    assert all(not math.isfinite(float(v)) for v in roi_int0)
    roi_payload = TableResultBuilder.from_dataframe(roi_df, model_id="m1")
    int_col = roi_payload["columns"].index("interval")
    roi_col = roi_payload["columns"].index("roi")
    int0_rows = [r for r in roi_payload["rows"] if r[int_col] == 0]
    assert len(int0_rows) == 4
    assert all(r[roi_col] is None for r in int0_rows)

    # Interval 1 CPIK matches interval_spend / interval_inc_kpi quantiles (KPI, not revenue).
    sub = cpik_df[cpik_df["interval"] == 1].set_index("metric")["cpik"]
    spend_int1 = float(media_spend[:, [3, 4, 5], 0].sum())
    inc_kpi_int1 = inc_all[:, :, :, [3, 4, 5], 0].sum(axis=(2, 3))
    cpik_draws = spend_int1 / inc_kpi_int1
    assert float(sub["mean"]) == pytest.approx(float(np.mean(cpik_draws)))
    assert float(sub["median"]) == pytest.approx(float(np.median(cpik_draws)))
    assert float(sub["ci_lo"]) == pytest.approx(
        float(np.quantile(cpik_draws, (1.0 - cl) / 2.0))
    )
    assert float(sub["ci_hi"]) == pytest.approx(
        float(np.quantile(cpik_draws, (1.0 + cl) / 2.0))
    )


def test_over_time_channel_filter_static_vs_unknown() -> None:
    geos = ["geo_0", "geo_1"]
    paid_channels = ["TV", "Search"]
    g_n, t_n = len(geos), len(TIMES)
    inc_all, expected, baseline, delta_mroi = _make_draws(
        seed=41, g_n=g_n, t_n=t_n, m_paid=2, m_non_paid=1
    )
    rpk = np.ones((g_n, t_n))
    mmm = _build_synthetic_mmm(
        geos=geos,
        paid_media=paid_channels,
        revenue_per_kpi=rpk,
        kpi_type="non_revenue",
        changepoints={"TV": [TIMES[3]]},
    )
    analyzer = _RecordingAnalyzer(
        inc_all_kpi=inc_all,
        expected_kpi=expected,
        baseline_kpi=baseline,
        delta_mroi_kpi=delta_mroi,
        revenue_per_kpi=rpk,
    )
    engine = _make_engine(mmm, analyzer)

    static_roi = engine.roi_over_time_df(AnalysisFilters(channels=["Search"]))
    assert static_roi.empty
    assert list(static_roi.columns) == [
        "channel",
        "interval",
        "start_date",
        "end_date",
        "metric",
        "roi",
    ]

    static_cpik = engine.cpik_over_time_df(AnalysisFilters(channels=["Search"]))
    assert static_cpik.empty
    assert list(static_cpik.columns) == [
        "channel",
        "interval",
        "start_date",
        "end_date",
        "metric",
        "cpik",
    ]

    with pytest.raises(ValueError, match="NonExistent"):
        engine.roi_over_time_df(AnalysisFilters(channels=["NonExistent"]))

    with pytest.raises(ValueError, match="NonExistent"):
        engine.cpik_over_time_df(AnalysisFilters(channels=["NonExistent"]))
