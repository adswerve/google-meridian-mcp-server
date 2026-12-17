"""Posterior-only tensor-cube summary engine for Meridian models."""

from __future__ import annotations

import dataclasses
import warnings
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd
import xarray as xr

from google_meridian_mcp_server.domain.filters import AnalysisFilters
from google_meridian_mcp_server.meridian.full_funnel.decomposition import (
    ALL_CHANNELS,
    FunnelSplit,
    MediatorSplit,
    adjust_baseline_summary,
    adjust_model_fit_baseline,
    relabel_mediator_rows,
    rest_label,
)
from google_meridian_mcp_server.meridian.metadata import ModelMetadataInspector

if TYPE_CHECKING:
    from google_meridian_mcp_server.meridian.loaded_model import AnalyzerSet

_METRICS = ("mean", "median", "ci_lo", "ci_hi")
_MROI_INCREMENTAL_INCREASE = 0.01
_BASELINE_CHANNEL = "baseline"


@dataclasses.dataclass
class _PosteriorCube:
    """Lazily populated full-grid posterior draws for one ``use_kpi`` objective."""

    use_kpi: bool
    inc_all: np.ndarray | None = None
    expected: np.ndarray | None = None
    baseline: np.ndarray | None = None
    delta_mroi_paid: np.ndarray | None = None
    inc_kpi_paid: np.ndarray | None = None
    delta_mroi_kpi_paid: np.ndarray | None = None


@dataclasses.dataclass(frozen=True)
class _FunnelSplitCube:
    """Cached ``(G, T, M)`` posterior-mean arrays for exact full-funnel slicing."""

    direct_all: np.ndarray
    total: np.ndarray
    single_mediators: dict[str, np.ndarray]


def _stats(
    arr: np.ndarray,
    *,
    confidence_level: float = 0.9,
    include_median: bool = True,
) -> np.ndarray:
    """Compute central tendency and credible interval along ``(chain, draw)``."""
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = np.mean(arr, axis=(0, 1))
        ci_lo = np.quantile(arr, (1.0 - confidence_level) / 2.0, axis=(0, 1))
        ci_hi = np.quantile(arr, (1.0 + confidence_level) / 2.0, axis=(0, 1))
        if include_median:
            median = np.median(arr, axis=(0, 1))
            return np.stack([mean, median, ci_lo, ci_hi], axis=-1)
        return np.stack([mean, ci_lo, ci_hi], axis=-1)


def _append_all_channels(arr: np.ndarray) -> np.ndarray:
    """Append the sum across channels as the trailing ``All Channels`` entry."""
    return np.concatenate([arr, np.sum(arr, axis=-1, keepdims=True)], axis=-1)


def _as_value(x: Any) -> float | np.ndarray:
    arr = np.asarray(x, dtype=float)
    return float(arr) if arr.ndim == 0 else arr


class PosteriorSummaryEngine:
    """Caches full-grid posterior draw cubes and computes exact Meridian reductions."""

    def __init__(
        self,
        mmm: Any,
        analyzers: AnalyzerSet,
        metadata: ModelMetadataInspector,
    ) -> None:
        self._mmm = mmm
        self._analyzers = analyzers
        self._metadata = metadata
        self._cubes: dict[bool, _PosteriorCube] = {}
        self._funnel_cubes: dict[bool, _FunnelSplitCube] = {}
        self._spend_grid: np.ndarray | None = None
        self._impressions_grid: np.ndarray | None = None

    # -- Internal helpers -------------------------------------------------------

    @contextmanager
    def _suppress_national_geo_warnings(self) -> Iterator[None]:
        if not self._metadata.is_national():
            yield
            return
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r".*national model.*",
                category=UserWarning,
            )
            yield

    def _kpi_type(self) -> str | None:
        raw = getattr(self._mmm.input_data, "kpi_type", None)
        return str(raw).lower() if raw is not None else None

    def _raw_geo_names(self) -> list[str]:
        geos = getattr(self._mmm.input_data, "geo", None)
        if geos is not None:
            raw = np.asarray(geos).reshape(-1).tolist()
            return [str(v) for v in raw]
        return self._metadata.geo_names()

    def _has_non_3d_spend(self) -> bool:
        input_data = self._mmm.input_data
        for attr in ("media_spend", "rf_spend"):
            arr = getattr(input_data, attr, None)
            if arr is not None and np.asarray(arr).ndim != 3:
                return True
        return False

    def _resolve_slice(
        self, filters: AnalysisFilters
    ) -> tuple[
        list[int] | None,
        list[int] | None,
        list[str] | None,
        list[str] | None,
        list[str],
    ]:
        """Validate ``filters.geos`` and date range and resolve axis indices."""
        raw_geos = self._raw_geo_names()
        geo_to_idx = {g: i for i, g in enumerate(raw_geos)}
        valid_geos = set(self._metadata.geo_names()) or set(raw_geos)

        geo_idx: list[int] | None = None
        selected_geos: list[str] | None = list(filters.geos) or None
        if selected_geos is not None:
            unknown = [
                g for g in selected_geos if g not in valid_geos or g not in geo_to_idx
            ]
            if unknown:
                raise ValueError(
                    f"Unknown geo(s): {unknown}. Available geos: {self._metadata.geo_names()}"
                )
            geo_idx = [geo_to_idx[g] for g in selected_geos]

        raw_times = self._metadata.get_time_values()
        time_to_idx = {t: i for i, t in enumerate(raw_times)}
        prefix_to_idx = {t[:10]: i for i, t in enumerate(raw_times)}

        time_idx: list[int] | None = None
        selected_times: list[str] | None = None
        time_labels = list(raw_times)
        if filters.start_date is not None or filters.end_date is not None:
            selected_times = self._mmm.expand_selected_time_dims(
                filters.start_date.isoformat() if filters.start_date else None,
                filters.end_date.isoformat() if filters.end_date else None,
            )
            if selected_times is not None:
                if not selected_times:
                    raise ValueError(
                        "Selected time range matched no model time periods."
                    )
                resolved: list[int] = []
                for raw_t in selected_times:
                    t_str = str(raw_t)
                    idx = time_to_idx.get(t_str)
                    if idx is None:
                        idx = prefix_to_idx.get(t_str[:10])
                    if idx is None:
                        raise ValueError(
                            f"Selected time '{t_str}' is not present in model time coordinates."
                        )
                    resolved.append(idx)
                time_idx = resolved
                time_labels = [raw_times[i] for i in resolved]

        return geo_idx, time_idx, selected_geos, selected_times, time_labels

    @staticmethod
    def _slice_grid(
        arr: np.ndarray,
        geo_idx: list[int] | None,
        time_idx: list[int] | None,
        *,
        geo_axis: int,
        aggregate_geos: bool,
        aggregate_times: bool,
    ) -> np.ndarray:
        """Slice ``(geo, time)`` axes with ``np.take`` and optionally sum them."""
        out = arr
        if geo_idx is not None:
            out = np.take(out, geo_idx, axis=geo_axis)
        if time_idx is not None:
            out = np.take(out, time_idx, axis=geo_axis + 1)
        if aggregate_geos and aggregate_times:
            return out.sum(axis=(geo_axis, geo_axis + 1))
        if aggregate_geos:
            return out.sum(axis=geo_axis)
        if aggregate_times:
            return out.sum(axis=geo_axis + 1)
        return out

    def _normalize_draws(self, arr: Any, *, expected_ndim: int) -> np.ndarray:
        out = np.asarray(arr, dtype=float)
        if out.ndim == expected_ndim - 1 and self._metadata.is_national():
            out = np.expand_dims(out, axis=2)
        return out

    def _get_cube(self, use_kpi: bool) -> _PosteriorCube:
        cube = self._cubes.get(use_kpi)
        if cube is None:
            cube = _PosteriorCube(use_kpi=use_kpi)
            self._cubes[use_kpi] = cube
        return cube

    def _get_inc_all(self, cube: _PosteriorCube) -> np.ndarray:
        if cube.inc_all is None:
            with self._suppress_national_geo_warnings():
                raw = self._analyzers.primary.incremental_outcome(
                    use_posterior=True,
                    use_kpi=cube.use_kpi,
                    include_non_paid_channels=True,
                    selected_geos=None,
                    selected_times=None,
                    aggregate_geos=False,
                    aggregate_times=False,
                )
            cube.inc_all = self._normalize_draws(raw, expected_ndim=5)
        return cube.inc_all

    def _get_expected(self, cube: _PosteriorCube) -> np.ndarray:
        if cube.expected is None:
            with self._suppress_national_geo_warnings():
                raw = self._analyzers.primary.expected_outcome(
                    use_posterior=True,
                    use_kpi=cube.use_kpi,
                    selected_geos=None,
                    selected_times=None,
                    aggregate_geos=False,
                    aggregate_times=False,
                )
            cube.expected = self._normalize_draws(raw, expected_ndim=4)
        return cube.expected

    def _get_baseline(self, cube: _PosteriorCube) -> np.ndarray:
        if cube.baseline is None:
            with self._suppress_national_geo_warnings():
                raw = self._analyzers.primary._calculate_baseline_expected_outcome(
                    use_posterior=True,
                    use_kpi=cube.use_kpi,
                    selected_geos=None,
                    selected_times=None,
                    aggregate_geos=False,
                    aggregate_times=False,
                )
            cube.baseline = self._normalize_draws(raw, expected_ndim=4)
        return cube.baseline

    def _get_delta_mroi_paid(self, cube: _PosteriorCube) -> np.ndarray:
        if cube.delta_mroi_paid is None:
            with self._suppress_national_geo_warnings():
                raw = self._analyzers.primary.incremental_outcome(
                    use_posterior=True,
                    use_kpi=cube.use_kpi,
                    scaling_factor0=1.0,
                    scaling_factor1=1.0 + _MROI_INCREMENTAL_INCREASE,
                    by_reach=True,
                    include_non_paid_channels=False,
                    selected_geos=None,
                    selected_times=None,
                    aggregate_geos=False,
                    aggregate_times=False,
                )
            cube.delta_mroi_paid = self._normalize_draws(raw, expected_ndim=5)
        return cube.delta_mroi_paid

    def _get_inc_kpi_paid(self, cube: _PosteriorCube) -> np.ndarray:
        if cube.inc_kpi_paid is None:
            n_paid = len(self._metadata.paid_channels())
            needs_separate_kpi = (
                not cube.use_kpi
                and self._kpi_type() != "revenue"
                and self._metadata.has_revenue_per_kpi()
            )
            if not needs_separate_kpi:
                cube.inc_kpi_paid = self._get_inc_all(cube)[..., :n_paid]
            elif True in self._cubes and self._cubes[True].inc_all is not None:
                cube.inc_kpi_paid = self._cubes[True].inc_all[..., :n_paid]
            else:
                with self._suppress_national_geo_warnings():
                    raw = self._analyzers.primary.incremental_outcome(
                        use_posterior=True,
                        use_kpi=True,
                        include_non_paid_channels=False,
                        selected_geos=None,
                        selected_times=None,
                        aggregate_geos=False,
                        aggregate_times=False,
                    )
                cube.inc_kpi_paid = self._normalize_draws(raw, expected_ndim=5)
        return cube.inc_kpi_paid

    def _get_delta_mroi_kpi_paid(self, cube: _PosteriorCube) -> np.ndarray:
        if cube.delta_mroi_kpi_paid is None:
            needs_separate_kpi = (
                not cube.use_kpi
                and self._kpi_type() != "revenue"
                and self._metadata.has_revenue_per_kpi()
            )
            if not needs_separate_kpi:
                cube.delta_mroi_kpi_paid = self._get_delta_mroi_paid(cube)
            elif True in self._cubes and self._cubes[True].delta_mroi_paid is not None:
                cube.delta_mroi_kpi_paid = self._cubes[True].delta_mroi_paid
            else:
                with self._suppress_national_geo_warnings():
                    raw = self._analyzers.primary.incremental_outcome(
                        use_posterior=True,
                        use_kpi=True,
                        scaling_factor0=1.0,
                        scaling_factor1=1.0 + _MROI_INCREMENTAL_INCREASE,
                        by_reach=True,
                        include_non_paid_channels=False,
                        selected_geos=None,
                        selected_times=None,
                        aggregate_geos=False,
                        aggregate_times=False,
                    )
                cube.delta_mroi_kpi_paid = self._normalize_draws(raw, expected_ndim=5)
        return cube.delta_mroi_kpi_paid

    def _get_spend_grid(self) -> np.ndarray:
        if self._spend_grid is None:
            input_data = self._mmm.input_data
            n_times = len(self._metadata.get_time_values())
            parts: list[np.ndarray] = []
            for attr in ("media_spend", "rf_spend"):
                val = getattr(input_data, attr, None)
                if val is not None:
                    arr = np.asarray(val, dtype=float)
                    if arr.shape[1] > n_times:
                        arr = arr[:, -n_times:, :]
                    parts.append(arr)
            if not parts:
                raise ValueError(
                    "Model input_data has neither media_spend nor rf_spend."
                )
            self._spend_grid = np.concatenate(parts, axis=-1)
        return self._spend_grid

    def _get_impressions_grid(self) -> np.ndarray:
        if self._impressions_grid is None:
            input_data = self._mmm.input_data
            n_times = len(self._metadata.get_time_values())
            parts: list[np.ndarray] = []

            media = getattr(input_data, "media", None)
            if media is not None:
                parts.append(np.asarray(media, dtype=float)[:, -n_times:, :])

            reach = getattr(input_data, "reach", None)
            frequency = getattr(input_data, "frequency", None)
            if reach is not None and frequency is not None:
                parts.append(
                    np.asarray(reach, dtype=float)[:, -n_times:, :]
                    * np.asarray(frequency, dtype=float)[:, -n_times:, :]
                )

            organic_media = getattr(input_data, "organic_media", None)
            if organic_media is not None:
                parts.append(np.asarray(organic_media, dtype=float)[:, -n_times:, :])

            organic_reach = getattr(input_data, "organic_reach", None)
            organic_freq = getattr(input_data, "organic_frequency", None)
            if organic_reach is not None and organic_freq is not None:
                parts.append(
                    np.asarray(organic_reach, dtype=float)[:, -n_times:, :]
                    * np.asarray(organic_freq, dtype=float)[:, -n_times:, :]
                )

            non_media = getattr(input_data, "non_media_treatments", None)
            if non_media is not None:
                parts.append(np.asarray(non_media, dtype=float)[:, -n_times:, :])

            if not parts:
                raise ValueError("Model input_data has no impression/treatment arrays.")
            self._impressions_grid = np.concatenate(parts, axis=-1)
        return self._impressions_grid

    def _get_actual_grid(self, use_kpi: bool) -> np.ndarray:
        input_data = self._mmm.input_data
        kpi = np.asarray(input_data.kpi, dtype=float)
        rpk = getattr(input_data, "revenue_per_kpi", None)
        if use_kpi or rpk is None:
            return kpi
        return kpi * np.asarray(rpk, dtype=float)

    def _get_funnel_cube(self, use_kpi: bool) -> _FunnelSplitCube:
        f_cube = self._funnel_cubes.get(use_kpi)
        if f_cube is None:
            all_channels = self._metadata.all_channels()
            paid_channels = self._metadata.paid_channels()
            n_paid = len(paid_channels)

            with self._suppress_national_geo_warnings():
                direct_raw = self._analyzers.direct.incremental_outcome(
                    use_posterior=True,
                    use_kpi=use_kpi,
                    include_non_paid_channels=True,
                    selected_geos=None,
                    selected_times=None,
                    aggregate_geos=False,
                    aggregate_times=False,
                )
            direct_draws = self._normalize_draws(direct_raw, expected_ndim=5)
            if direct_draws.shape[-1] != len(all_channels):
                raise ValueError(
                    f"incremental_outcome returned {direct_draws.shape[-1]} channel "
                    f"columns, expected {len(all_channels)} ({all_channels})"
                )
            direct_all_mean = direct_draws.mean(axis=(0, 1))

            # Reuse primary's full-grid posterior cube for total paid incremental mean.
            primary_draws = self._get_inc_all(self._get_cube(use_kpi))
            if primary_draws.shape[-1] < n_paid:
                raise ValueError(
                    f"incremental_outcome returned {primary_draws.shape[-1]} channel "
                    f"columns, expected at least {n_paid} ({paid_channels})"
                )
            total_mean = primary_draws[..., :n_paid].mean(axis=(0, 1))

            single_mediators: dict[str, np.ndarray] = {}
            for name in sorted(self._metadata.mediator_names):
                single_analyzer = self._analyzers.single_mediator(name)
                if single_analyzer is self._analyzers.primary:
                    single_mediators[name] = total_mean
                    continue
                with self._suppress_national_geo_warnings():
                    med_raw = single_analyzer.incremental_outcome(
                        use_posterior=True,
                        use_kpi=use_kpi,
                        include_non_paid_channels=False,
                        selected_geos=None,
                        selected_times=None,
                        aggregate_geos=False,
                        aggregate_times=False,
                    )
                med_draws = self._normalize_draws(med_raw, expected_ndim=5)
                if med_draws.shape[-1] != n_paid:
                    raise ValueError(
                        f"incremental_outcome returned {med_draws.shape[-1]} channel "
                        f"columns, expected {n_paid} ({paid_channels})"
                    )
                single_mediators[name] = med_draws.mean(axis=(0, 1))

            f_cube = _FunnelSplitCube(
                direct_all=direct_all_mean,
                total=total_mean,
                single_mediators=single_mediators,
            )
            self._funnel_cubes[use_kpi] = f_cube
        return f_cube

    @staticmethod
    def _strip_distribution(data: Any) -> Any:
        if hasattr(data, "coords") and "distribution" in data.coords:
            return data.sel(distribution="posterior", drop=True)
        return data

    @staticmethod
    def _filter_channels(data: Any, channels: Sequence[str]) -> Any:
        if not channels:
            return data
        if hasattr(data, "coords") and "channel" in data.coords:
            available = {
                str(v) for v in np.asarray(data.coords["channel"]).reshape(-1).tolist()
            }
            selected = [ch for ch in channels if ch in available]
            if not selected:
                return data.isel(channel=slice(0, 0))
            return data.sel(channel=selected)
        return data

    @classmethod
    def _dataset_to_dataframe(cls, ds: xr.Dataset) -> pd.DataFrame:
        ds = cls._strip_distribution(ds)
        if not ds.data_vars:
            return pd.DataFrame()
        frames = [ds[vn].to_dataframe(name=vn).reset_index() for vn in ds.data_vars]
        result = frames[0]
        for frame in frames[1:]:
            result = result.merge(frame, how="outer")
        if "distribution" in result.columns:
            result = result.drop(columns=["distribution"])
        return result

    @classmethod
    def _dataarray_to_dataframe(
        cls, da: xr.DataArray, *, var_name: str
    ) -> pd.DataFrame:
        da = cls._strip_distribution(da)
        df = da.to_dataframe(name=var_name).reset_index()
        if "distribution" in df.columns:
            df = df.drop(columns=["distribution"])
        return df

    # -- Public xarray Dataset methods -----------------------------------------

    def paid_summary_metrics(
        self,
        filters: AnalysisFilters,
        *,
        confidence_level: float = 0.9,
        include_mroi: bool = True,
        include_cpik: bool = True,
        include_mcpik: bool = True,
    ) -> xr.Dataset:
        """Posterior paid summary metrics matching ``Analyzer.summary_metrics``."""
        geo_idx, time_idx, selected_geos, selected_times, time_labels = (
            self._resolve_slice(filters)
        )
        use_kpi = self._metadata.resolve_use_kpi(filters)

        if self._has_non_3d_spend():
            with self._suppress_national_geo_warnings():
                ds = self._analyzers.primary.summary_metrics(
                    selected_geos=selected_geos,
                    selected_times=selected_times,
                    marginal_roi_by_reach=True,
                    use_kpi=use_kpi,
                    confidence_level=confidence_level,
                    include_non_paid_channels=False,
                    aggregate_times=filters.aggregate_times,
                )
            return self._strip_distribution(ds)

        cube = self._get_cube(use_kpi)
        paid_channels = self._metadata.paid_channels()
        n_paid = len(paid_channels)
        channel_coords = [*paid_channels, ALL_CHANNELS]
        agg_t = filters.aggregate_times

        base_dims: tuple[str, ...] = ("channel",) if agg_t else ("time", "channel")
        stat_dims: tuple[str, ...] = (*base_dims, "metric")
        coords: dict[str, Any] = (
            {"channel": channel_coords, "metric": list(_METRICS)}
            if agg_t
            else {
                "time": time_labels,
                "channel": channel_coords,
                "metric": list(_METRICS),
            }
        )

        inc_paid = self._slice_grid(
            self._get_inc_all(cube)[..., :n_paid],
            geo_idx,
            time_idx,
            geo_axis=2,
            aggregate_geos=True,
            aggregate_times=agg_t,
        )
        inc_with_total = _append_all_channels(inc_paid)

        expected_slice = self._slice_grid(
            self._get_expected(cube),
            geo_idx,
            time_idx,
            geo_axis=2,
            aggregate_geos=True,
            aggregate_times=agg_t,
        )
        mean_expected = np.mean(expected_slice, axis=(0, 1))

        spend_slice = self._slice_grid(
            self._get_spend_grid(),
            geo_idx,
            time_idx,
            geo_axis=0,
            aggregate_geos=True,
            aggregate_times=agg_t,
        )
        spend_with_total = _append_all_channels(spend_slice)

        imp_slice = self._slice_grid(
            self._get_impressions_grid()[..., :n_paid],
            geo_idx,
            time_idx,
            geo_axis=0,
            aggregate_geos=True,
            aggregate_times=agg_t,
        )
        imp_with_total = _append_all_channels(imp_slice)

        with np.errstate(divide="ignore", invalid="ignore"):
            pct_of_impressions = imp_with_total / imp_with_total[..., -1:] * 100.0
            pct_of_spend = spend_with_total / spend_with_total[..., -1:] * 100.0
            cpm = spend_with_total / imp_with_total * 1000.0
            inc_stats = _stats(
                inc_with_total, confidence_level=confidence_level, include_median=True
            )
            pct_contrib_stats = _stats(
                inc_with_total / mean_expected[..., None] * 100.0,
                confidence_level=confidence_level,
                include_median=True,
            )

        data_vars: dict[str, tuple[tuple[str, ...], np.ndarray]] = {
            "impressions": (base_dims, imp_with_total),
            "pct_of_impressions": (base_dims, pct_of_impressions),
            "spend": (base_dims, spend_with_total),
            "pct_of_spend": (base_dims, pct_of_spend),
            "cpm": (base_dims, cpm),
            "incremental_outcome": (stat_dims, inc_stats),
            "pct_of_contribution": (stat_dims, pct_contrib_stats),
        }

        if agg_t:
            with np.errstate(divide="ignore", invalid="ignore"):
                roi_stats = _stats(
                    inc_with_total / spend_with_total,
                    confidence_level=confidence_level,
                    include_median=True,
                )
                eff_stats = _stats(
                    inc_with_total / imp_with_total,
                    confidence_level=confidence_level,
                    include_median=True,
                )
            eff_stats[..., -1, :] = np.nan
            data_vars["roi"] = (stat_dims, roi_stats)
            data_vars["effectiveness"] = (stat_dims, eff_stats)

            if include_mroi:
                delta_mroi = self._slice_grid(
                    self._get_delta_mroi_paid(cube),
                    geo_idx,
                    time_idx,
                    geo_axis=2,
                    aggregate_geos=True,
                    aggregate_times=True,
                )
                delta_with_total = _append_all_channels(delta_mroi)
                with np.errstate(divide="ignore", invalid="ignore"):
                    mroi_stats = _stats(
                        delta_with_total
                        / (spend_with_total * _MROI_INCREMENTAL_INCREASE),
                        confidence_level=confidence_level,
                        include_median=True,
                    )
                mroi_stats[..., -1, :] = np.nan
                data_vars["mroi"] = (stat_dims, mroi_stats)

            if include_cpik:
                inc_kpi = self._slice_grid(
                    self._get_inc_kpi_paid(cube),
                    geo_idx,
                    time_idx,
                    geo_axis=2,
                    aggregate_geos=True,
                    aggregate_times=True,
                )
                inc_kpi_with_total = _append_all_channels(inc_kpi)
                with np.errstate(divide="ignore", invalid="ignore"):
                    cpik_stats = _stats(
                        spend_with_total / inc_kpi_with_total,
                        confidence_level=confidence_level,
                        include_median=True,
                    )
                data_vars["cpik"] = (stat_dims, cpik_stats)

            if include_mcpik:
                delta_mcpik = self._slice_grid(
                    self._get_delta_mroi_kpi_paid(cube),
                    geo_idx,
                    time_idx,
                    geo_axis=2,
                    aggregate_geos=True,
                    aggregate_times=True,
                )
                delta_kpi_with_total = _append_all_channels(delta_mcpik)
                with np.errstate(divide="ignore", invalid="ignore"):
                    mcpik_stats = _stats(
                        (spend_with_total * _MROI_INCREMENTAL_INCREASE)
                        / delta_kpi_with_total,
                        confidence_level=confidence_level,
                        include_median=True,
                    )
                mcpik_stats[..., -1, :] = np.nan
                data_vars["mcpik"] = (stat_dims, mcpik_stats)

        return xr.Dataset(
            data_vars=data_vars, coords=coords, attrs={"use_kpi": use_kpi}
        )

    def all_summary_metrics(
        self,
        filters: AnalysisFilters,
        *,
        confidence_level: float = 0.9,
    ) -> xr.Dataset:
        """Posterior all-channel summary metrics (with full-funnel relabeling)."""
        geo_idx, time_idx, _, _, time_labels = self._resolve_slice(filters)
        use_kpi = self._metadata.resolve_use_kpi(filters)
        cube = self._get_cube(use_kpi)

        all_channels = self._metadata.all_channels()
        channel_coords = [*all_channels, ALL_CHANNELS]
        agg_t = filters.aggregate_times

        base_dims: tuple[str, ...] = ("channel",) if agg_t else ("time", "channel")
        stat_dims: tuple[str, ...] = (*base_dims, "metric")
        coords: dict[str, Any] = (
            {"channel": channel_coords, "metric": list(_METRICS)}
            if agg_t
            else {
                "time": time_labels,
                "channel": channel_coords,
                "metric": list(_METRICS),
            }
        )

        inc_all = self._slice_grid(
            self._get_inc_all(cube),
            geo_idx,
            time_idx,
            geo_axis=2,
            aggregate_geos=True,
            aggregate_times=agg_t,
        )
        inc_with_total = _append_all_channels(inc_all)

        expected_slice = self._slice_grid(
            self._get_expected(cube),
            geo_idx,
            time_idx,
            geo_axis=2,
            aggregate_geos=True,
            aggregate_times=agg_t,
        )
        mean_expected = np.mean(expected_slice, axis=(0, 1))

        with np.errstate(divide="ignore", invalid="ignore"):
            inc_stats = _stats(
                inc_with_total, confidence_level=confidence_level, include_median=True
            )
            pct_contrib_stats = _stats(
                inc_with_total / mean_expected[..., None] * 100.0,
                confidence_level=confidence_level,
                include_median=True,
            )

        data_vars: dict[str, tuple[tuple[str, ...], np.ndarray]] = {
            "incremental_outcome": (stat_dims, inc_stats),
            "pct_of_contribution": (stat_dims, pct_contrib_stats),
        }

        if agg_t:
            imp_all = self._slice_grid(
                self._get_impressions_grid(),
                geo_idx,
                time_idx,
                geo_axis=0,
                aggregate_geos=True,
                aggregate_times=True,
            )
            imp_with_total = _append_all_channels(imp_all)
            with np.errstate(divide="ignore", invalid="ignore"):
                eff_stats = _stats(
                    inc_with_total / imp_with_total,
                    confidence_level=confidence_level,
                    include_median=True,
                )
            eff_stats[..., -1, :] = np.nan
            data_vars["effectiveness"] = (stat_dims, eff_stats)

        ds = xr.Dataset(data_vars=data_vars, coords=coords, attrs={"use_kpi": use_kpi})
        if self._metadata.is_full_funnel:
            split = self.funnel_split(filters, aggregate_times=agg_t)
            ds_with_dist = ds.expand_dims(distribution=["posterior"])
            relabelled = relabel_mediator_rows(
                ds_with_dist, split, self._metadata.rest_labels
            )
            ds = relabelled.sel(distribution="posterior", drop=True)
        return ds

    def baseline_summary_metrics(
        self,
        filters: AnalysisFilters,
        *,
        confidence_level: float = 0.9,
    ) -> xr.Dataset:
        """Posterior baseline summary metrics (with full-funnel rest adjustment)."""
        geo_idx, time_idx, _, _, time_labels = self._resolve_slice(filters)
        use_kpi = self._metadata.resolve_use_kpi(filters)
        cube = self._get_cube(use_kpi)
        agg_t = filters.aggregate_times

        expected_slice = self._slice_grid(
            self._get_expected(cube),
            geo_idx,
            time_idx,
            geo_axis=2,
            aggregate_geos=True,
            aggregate_times=agg_t,
        )
        baseline_slice = self._slice_grid(
            self._get_baseline(cube),
            geo_idx,
            time_idx,
            geo_axis=2,
            aggregate_geos=True,
            aggregate_times=agg_t,
        )
        mean_expected = np.mean(expected_slice, axis=(0, 1))

        with np.errstate(divide="ignore", invalid="ignore"):
            bl_stats = _stats(
                baseline_slice, confidence_level=confidence_level, include_median=True
            )
            pct_stats = _stats(
                baseline_slice / mean_expected * 100.0,
                confidence_level=confidence_level,
                include_median=True,
            )

        dims: tuple[str, ...] = ("metric",) if agg_t else ("time", "metric")
        coords: dict[str, Any] = (
            {"channel": _BASELINE_CHANNEL, "metric": list(_METRICS)}
            if agg_t
            else {
                "time": time_labels,
                "channel": _BASELINE_CHANNEL,
                "metric": list(_METRICS),
            }
        )
        ds = xr.Dataset(
            data_vars={
                "baseline_outcome": (dims, bl_stats),
                "pct_of_contribution": (dims, pct_stats),
            },
            coords=coords,
        )
        if self._metadata.is_full_funnel:
            split = self.funnel_split(filters, aggregate_times=agg_t)
            ds_with_dist = ds.expand_dims(distribution=["posterior"])
            adjusted = adjust_baseline_summary(ds_with_dist, split.rest_total)
            ds = adjusted.sel(distribution="posterior", drop=True)
        return ds

    def with_paid_split(
        self,
        ds: xr.Dataset,
        filters: AnalysisFilters,
        *,
        include_roi: bool,
    ) -> xr.Dataset:
        """Posterior-only dataset + direct/indirect (and ROI) split on metric=mean."""
        aggregated = "time" not in ds["incremental_outcome"].dims
        split = self.funnel_split(filters, aggregate_times=aggregated)
        ds = self._strip_distribution(ds)
        channels = [str(c) for c in ds.channel.values]
        metrics = [str(m) for m in ds.metric.values]
        mean_idx = metrics.index("mean")
        paid = list(split.direct)

        def by_channel(values: dict[str, float | np.ndarray]) -> dict[str, Any]:
            out: dict[str, Any] = {}
            for ch in channels:
                if ch in values:
                    out[ch] = np.asarray(values[ch], dtype=float)
                elif ch == ALL_CHANNELS:
                    out[ch] = sum(
                        (np.asarray(values[p], dtype=float) for p in paid), 0.0
                    )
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
            spend = {
                ch: np.float64(ds["spend"].sel(channel=ch).values) for ch in channels
            }

            def roi(values: dict[str, Any]) -> dict[str, Any]:
                with np.errstate(divide="ignore", invalid="ignore"):
                    ratios = {
                        ch: None
                        if values[ch] is None
                        else np.divide(values[ch], spend[ch])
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

    # -- Public DataFrame methods ----------------------------------------------

    def paid_summary_df(
        self,
        filters: AnalysisFilters,
        *,
        confidence_level: float = 0.9,
    ) -> pd.DataFrame:
        ds = self.paid_summary_metrics(
            filters,
            confidence_level=confidence_level,
            include_mroi=True,
            include_cpik=True,
            include_mcpik=True,
        )
        if self._metadata.is_full_funnel:
            ds = self.with_paid_split(ds, filters, include_roi="roi" in ds.data_vars)
        ds = self._filter_channels(ds, filters.channels)
        return self._dataset_to_dataframe(ds)

    def baseline_summary_df(
        self,
        filters: AnalysisFilters,
        *,
        confidence_level: float = 0.9,
    ) -> pd.DataFrame:
        ds = self.baseline_summary_metrics(filters, confidence_level=confidence_level)
        return self._dataset_to_dataframe(ds)

    def roi_df(
        self,
        filters: AnalysisFilters,
        *,
        confidence_level: float = 0.9,
    ) -> pd.DataFrame:
        ds = self.paid_summary_metrics(
            filters,
            confidence_level=confidence_level,
            include_mroi=False,
            include_cpik=False,
            include_mcpik=False,
        )
        if "roi" not in ds.data_vars:
            return pd.DataFrame()
        if self._metadata.is_full_funnel:
            ds = self.with_paid_split(ds, filters, include_roi=True)
            sub = self._filter_channels(
                ds[["roi", "roi_direct", "roi_indirect"]], filters.channels
            )
            return self._dataset_to_dataframe(sub)
        da = self._filter_channels(ds["roi"], filters.channels)
        return self._dataarray_to_dataframe(da, var_name="roi")

    def cpik_df(
        self,
        filters: AnalysisFilters,
        *,
        confidence_level: float = 0.9,
    ) -> pd.DataFrame:
        ds = self.paid_summary_metrics(
            filters,
            confidence_level=confidence_level,
            include_mroi=False,
            include_cpik=True,
            include_mcpik=False,
        )
        if "cpik" not in ds.data_vars:
            return pd.DataFrame()
        da = self._filter_channels(ds["cpik"], filters.channels)
        return self._dataarray_to_dataframe(da, var_name="cpik")

    def marginal_roi_df(
        self,
        filters: AnalysisFilters,
        *,
        confidence_level: float = 0.9,
    ) -> pd.DataFrame:
        ds = self.paid_summary_metrics(
            filters,
            confidence_level=confidence_level,
            include_mroi=True,
            include_cpik=False,
            include_mcpik=False,
        )
        if "mroi" not in ds.data_vars:
            return pd.DataFrame()
        da = self._filter_channels(ds["mroi"], filters.channels)
        return self._dataarray_to_dataframe(da, var_name="marginal_roi")

    def marginal_cpik_df(
        self,
        filters: AnalysisFilters,
        *,
        confidence_level: float = 0.9,
    ) -> pd.DataFrame:
        ds = self.paid_summary_metrics(
            filters,
            confidence_level=confidence_level,
            include_mroi=True,
            include_cpik=False,
            include_mcpik=False,
        )
        if "mroi" not in ds.data_vars:
            return pd.DataFrame()
        with np.errstate(divide="ignore", invalid="ignore"):
            marginal_cpik = xr.where(ds["mroi"] == 0, np.inf, 1.0 / ds["mroi"]).rename(
                "marginal_cpik"
            )
        if "metric" in marginal_cpik.coords:
            metric_values = {
                str(v)
                for v in np.asarray(marginal_cpik.coords["metric"]).reshape(-1).tolist()
            }
            if {"ci_lo", "ci_hi"} <= metric_values:
                ci_lo = marginal_cpik.sel(metric="ci_lo")
                ci_hi = marginal_cpik.sel(metric="ci_hi")
                lower_bound = xr.apply_ufunc(np.minimum, ci_lo, ci_hi)
                upper_bound = xr.apply_ufunc(np.maximum, ci_lo, ci_hi)
                marginal_cpik.loc[{"metric": "ci_lo"}] = lower_bound
                marginal_cpik.loc[{"metric": "ci_hi"}] = upper_bound
        da = self._filter_channels(marginal_cpik, filters.channels)
        return self._dataarray_to_dataframe(da, var_name="marginal_cpik")

    def _interval_metric_df(
        self,
        filters: AnalysisFilters,
        *,
        metric_kind: Literal["roi", "cpik"],
        confidence_level: float = 0.9,
    ) -> pd.DataFrame:
        if self._has_non_3d_spend():
            raise ValueError(
                "roi_over_time/cpik_over_time requires 3-D (geo, time, channel) spend arrays"
            )
        geo_idx, _, _, _, _ = self._resolve_slice(filters)
        paid_channels = self._metadata.paid_channels()
        paid_set = set(paid_channels)
        if filters.channels:
            unknown = [ch for ch in filters.channels if ch not in paid_set]
            if unknown:
                raise ValueError(
                    f"Unknown or non-paid channel(s): {unknown}. "
                    f"Available paid channels: {paid_channels}"
                )

        use_kpi = (
            self._metadata.resolve_use_kpi(filters) if metric_kind == "roi" else True
        )
        intervals_by_channel = self._metadata.get_changepoint_intervals()
        wanted = set(filters.channels) if filters.channels else None
        selected_channels = [
            ch
            for ch in intervals_by_channel
            if ch in paid_set and (wanted is None or ch in wanted)
        ]
        columns = [
            "channel",
            "interval",
            "start_date",
            "end_date",
            "metric",
            metric_kind,
        ]
        if not selected_channels:
            return pd.DataFrame(columns=columns)

        n_paid = len(paid_channels)
        if metric_kind == "roi":
            inc = self._get_inc_all(self._get_cube(use_kpi))[..., :n_paid]
        else:
            inc = self._get_inc_kpi_paid(self._get_cube(True))
        spend = self._get_spend_grid()

        if geo_idx is not None:
            inc = np.take(inc, geo_idx, axis=2)
            spend = np.take(spend, geo_idx, axis=0)
        inc_geo = inc.sum(axis=2)
        spend_geo = spend.sum(axis=0)

        paid_index = {ch: i for i, ch in enumerate(paid_channels)}
        rows: list[dict[str, Any]] = []
        for ch in selected_channels:
            ci = paid_index[ch]
            for interval_idx, start_date, end_date, t_indices in intervals_by_channel[
                ch
            ]:
                interval_inc = inc_geo[:, :, t_indices, ci].sum(axis=2)
                interval_spend = float(spend_geo[t_indices, ci].sum())
                with np.errstate(divide="ignore", invalid="ignore"):
                    draws = (
                        interval_inc / interval_spend
                        if metric_kind == "roi"
                        else interval_spend / interval_inc
                    )
                    stat_vals = _stats(
                        draws,
                        confidence_level=confidence_level,
                        include_median=True,
                    )
                for metric_name, val in zip(_METRICS, stat_vals, strict=True):
                    rows.append(
                        {
                            "channel": ch,
                            "interval": int(interval_idx),
                            "start_date": start_date,
                            "end_date": end_date,
                            "metric": metric_name,
                            metric_kind: float(val),
                        }
                    )

        if not rows:
            return pd.DataFrame(columns=columns)
        return pd.DataFrame(rows, columns=columns)

    def roi_over_time_df(
        self,
        filters: AnalysisFilters,
        *,
        confidence_level: float = 0.9,
    ) -> pd.DataFrame:
        """Posterior ROI per changepoint interval for channels with changepoints."""
        return self._interval_metric_df(
            filters, metric_kind="roi", confidence_level=confidence_level
        )

    def cpik_over_time_df(
        self,
        filters: AnalysisFilters,
        *,
        confidence_level: float = 0.9,
    ) -> pd.DataFrame:
        """Posterior CPIK per changepoint interval for channels with changepoints."""
        return self._interval_metric_df(
            filters, metric_kind="cpik", confidence_level=confidence_level
        )

    def contribution_metrics(
        self,
        filters: AnalysisFilters,
        *,
        aggregate_times: bool,
        confidence_level: float = 0.9,
    ) -> pd.DataFrame:
        """Waterfall contribution table matching ``MediaSummary.contribution_metrics``."""
        eff_filters = (
            filters
            if filters.aggregate_times == aggregate_times
            else filters.model_copy(update={"aggregate_times": aggregate_times})
        )
        include_non_paid = (
            filters.include_non_paid if filters.include_non_paid is not None else True
        )
        if include_non_paid:
            ds = self.all_summary_metrics(
                eff_filters, confidence_level=confidence_level
            )
        else:
            ds = self.paid_summary_metrics(
                eff_filters,
                confidence_level=confidence_level,
                include_mroi=False,
                include_cpik=False,
                include_mcpik=False,
            )

        selected_channels: list[str] | None = None
        if filters.channels:
            if self._metadata.is_full_funnel:
                labels = self._metadata.rest_labels
                selected_channels = [labels.get(c, c) for c in filters.channels]
            else:
                selected_channels = list(filters.channels)

        mean_ds = ds[["incremental_outcome", "pct_of_contribution"]].sel(
            metric="mean", drop=True
        )
        if selected_channels:
            ch_ds = mean_ds.sel(channel=selected_channels)
        else:
            ch_ds = mean_ds.drop_sel(channel=ALL_CHANNELS)

        contribution_df = ch_ds.to_dataframe().reset_index()
        contribution_df["pct_of_contribution"] = contribution_df[
            "pct_of_contribution"
        ].div(100.0)

        total_media_outcome = ds["incremental_outcome"].sel(
            channel=ALL_CHANNELS, metric="mean"
        )
        total_media_pct = (
            ds["pct_of_contribution"].sel(channel=ALL_CHANNELS, metric="mean") / 100.0
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            total_outcome = total_media_outcome / total_media_pct
            baseline_pct = 1.0 - total_media_pct
            baseline_outcome = total_outcome * baseline_pct

        if aggregate_times:
            baseline_df = pd.DataFrame(
                {
                    "channel": _BASELINE_CHANNEL,
                    "incremental_outcome": float(baseline_outcome.item()),
                    "pct_of_contribution": float(baseline_pct.item()),
                },
                index=[0],
            )
        else:
            baseline_df = pd.DataFrame(
                {
                    "time": ds["time"].values,
                    "channel": _BASELINE_CHANNEL,
                    "incremental_outcome": np.asarray(
                        baseline_outcome.values, dtype=float
                    ),
                    "pct_of_contribution": np.asarray(baseline_pct.values, dtype=float),
                }
            )

        combined_df = pd.concat([baseline_df, contribution_df], ignore_index=True)
        if aggregate_times:
            combined_df = combined_df.sort_values(
                by="incremental_outcome", ascending=False
            ).reset_index(drop=True)
        else:
            combined_df = combined_df.sort_values(
                by=["time", "incremental_outcome"], ascending=[True, False]
            ).reset_index(drop=True)

        if self._metadata.is_full_funnel:
            split = self.funnel_split(eff_filters, aggregate_times=aggregate_times)
            direct, indirect = split.direct, split.indirect
            if aggregate_times:
                combined_df["incremental_outcome_direct"] = [
                    float(direct[c]) if c in direct else None
                    for c in combined_df["channel"]
                ]
                combined_df["incremental_outcome_indirect"] = [
                    float(indirect[c]) if c in indirect else None
                    for c in combined_df["channel"]
                ]
            else:
                time_labels = [str(t) for t in ds["time"].values]
                time_index = {t[:10]: i for i, t in enumerate(time_labels)}

                def _pick(
                    values: dict[str, float | np.ndarray], channel: str, time_val: Any
                ) -> float | None:
                    if channel not in values:
                        return None
                    return float(
                        np.asarray(values[channel])[time_index[str(time_val)[:10]]]
                    )

                pairs = list(
                    zip(combined_df["channel"], combined_df["time"], strict=True)
                )
                combined_df["incremental_outcome_direct"] = [
                    _pick(direct, c, t) for c, t in pairs
                ]
                combined_df["incremental_outcome_indirect"] = [
                    _pick(indirect, c, t) for c, t in pairs
                ]

        return combined_df

    def model_fit(
        self,
        filters: AnalysisFilters,
        *,
        confidence_level: float = 0.9,
    ) -> pd.DataFrame:
        """Expected vs actual vs baseline fit matching ``visualizer.ModelFit``.

        Computes per-geo ``(mean, ci_lo, ci_hi)`` first and sums across selected geos
        to preserve exact national CI parity with ``ModelFit._transform_data_to_dataframe``.
        """
        geo_idx, time_idx, _, _, time_labels = self._resolve_slice(filters)
        use_kpi = self._metadata.resolve_use_kpi(filters)
        cube = self._get_cube(use_kpi)

        exp_draws = self._slice_grid(
            self._get_expected(cube),
            geo_idx,
            time_idx,
            geo_axis=2,
            aggregate_geos=False,
            aggregate_times=False,
        )
        bl_draws = self._slice_grid(
            self._get_baseline(cube),
            geo_idx,
            time_idx,
            geo_axis=2,
            aggregate_geos=False,
            aggregate_times=False,
        )

        # Sum per-geo (mean, ci_lo, ci_hi) across geos to match visualizer.ModelFit.
        exp_nat = _stats(
            exp_draws, confidence_level=confidence_level, include_median=False
        ).sum(axis=0)
        bl_nat = _stats(
            bl_draws, confidence_level=confidence_level, include_median=False
        ).sum(axis=0)

        actual_nat = self._slice_grid(
            self._get_actual_grid(use_kpi),
            geo_idx,
            time_idx,
            geo_axis=0,
            aggregate_geos=True,
            aggregate_times=False,
        )

        df = pd.DataFrame(
            {
                "time": list(time_labels),
                "expected": exp_nat[:, 0],
                "expected_ci_lo": exp_nat[:, 1],
                "expected_ci_hi": exp_nat[:, 2],
                "actual": actual_nat,
                "baseline": bl_nat[:, 0],
                "baseline_ci_lo": bl_nat[:, 1],
                "baseline_ci_hi": bl_nat[:, 2],
                "residual": actual_nat - exp_nat[:, 0],
            }
        )

        if self._metadata.is_full_funnel:
            split = self.funnel_split(filters, aggregate_times=False)
            df = adjust_model_fit_baseline(
                df, np.asarray(split.rest_total, dtype=float)
            )
        return df

    def funnel_split(
        self,
        filters: AnalysisFilters,
        *,
        aggregate_times: bool = True,
    ) -> FunnelSplit:
        """Exact posterior-mean full-funnel split sliced from cached ``(G, T, M)`` cubes."""
        geo_idx, time_idx, _, _, _ = self._resolve_slice(filters)
        use_kpi = self._metadata.resolve_use_kpi(filters)
        f_cube = self._get_funnel_cube(use_kpi)

        paid_channels = self._metadata.paid_channels()
        all_channels = self._metadata.all_channels()

        direct_all_s = self._slice_grid(
            f_cube.direct_all,
            geo_idx,
            time_idx,
            geo_axis=0,
            aggregate_geos=True,
            aggregate_times=aggregate_times,
        )
        direct_all_map = {
            c: _as_value(direct_all_s[..., i]) for i, c in enumerate(all_channels)
        }
        direct = {c: direct_all_map[c] for c in paid_channels}

        total_s = self._slice_grid(
            f_cube.total,
            geo_idx,
            time_idx,
            geo_axis=0,
            aggregate_geos=True,
            aggregate_times=aggregate_times,
        )
        total = {c: _as_value(total_s[..., i]) for i, c in enumerate(paid_channels)}

        mediators: dict[str, MediatorSplit] = {}
        for name in sorted(self._metadata.mediator_names):
            ff_m_s = self._slice_grid(
                f_cube.single_mediators[name],
                geo_idx,
                time_idx,
                geo_axis=0,
                aggregate_geos=True,
                aggregate_times=aggregate_times,
            )
            ff_m = {c: _as_value(ff_m_s[..., i]) for i, c in enumerate(paid_channels)}
            driving = set(self._metadata.mediator_channels(name))
            indirect = {
                c: _as_value(
                    np.asarray(ff_m[c]) - np.asarray(direct[c])
                    if c in driving
                    else np.zeros_like(np.asarray(direct[c], dtype=float))
                )
                for c in paid_channels
            }
            built = _as_value(sum((np.asarray(v) for v in indirect.values()), 0.0))
            organic = direct_all_map[name]
            mediators[name] = MediatorSplit(
                name=name,
                organic_total=organic,
                built_by_media=built,
                rest=_as_value(np.asarray(organic) - np.asarray(built)),
                indirect_by_channel=indirect,
            )

        driven = {
            c for name in mediators for c in self._metadata.mediator_channels(name)
        }
        return FunnelSplit(
            direct=direct,
            total=total,
            mediators=mediators,
            undriven=frozenset(c for c in paid_channels if c not in driven),
        )

    @staticmethod
    def _breakdown_row(
        channel: str,
        component: str,
        mediator: str | None,
        value: float,
        channel_total: float | None,
    ) -> dict[str, Any]:
        return {
            "channel": channel,
            "component": component,
            "mediator": mediator,
            "incremental_outcome": value,
            "share_of_channel_total": value / channel_total if channel_total else None,
        }

    def funnel_channel_breakdown_df(self, filters: AnalysisFilters) -> pd.DataFrame:
        """Direct, per-mediator indirect, and brand-equity rest rows."""
        split = self.funnel_split(filters, aggregate_times=True)
        wanted = set(filters.channels)
        rows: list[dict[str, Any]] = []
        for ch in self._metadata.paid_channels():
            total = float(split.total[ch])
            keep_channel = not wanted or ch in wanted
            if keep_channel:
                rows.append(
                    self._breakdown_row(
                        ch, "direct", None, float(split.direct[ch]), total
                    )
                )
            for med in self._metadata.mediator_names:
                if not (keep_channel or med in wanted):
                    continue
                value = float(split.mediators[med].indirect_by_channel[ch])
                rows.append(self._breakdown_row(ch, "indirect", med, value, total))
        for med in self._metadata.mediator_names:
            if not wanted or med in wanted:
                rows.append(
                    self._breakdown_row(
                        rest_label(med),
                        "brand_equity_rest",
                        med,
                        float(split.mediators[med].rest),
                        None,
                    )
                )
        if not rows:
            return pd.DataFrame(
                columns=[
                    "channel",
                    "component",
                    "mediator",
                    "incremental_outcome",
                    "share_of_channel_total",
                ]
            )
        return pd.DataFrame(rows)
