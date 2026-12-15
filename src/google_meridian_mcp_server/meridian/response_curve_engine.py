"""Bounded response-curve and static-dynamics caching engines for Meridian models."""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import xarray as xr

from google_meridian_mcp_server.domain.filters import AnalysisFilters
from google_meridian_mcp_server.meridian.metadata import ModelMetadataInspector

if TYPE_CHECKING:
    from google_meridian_mcp_server.meridian.counterfactual_engine import (
        CounterfactualEngine,
    )
    from google_meridian_mcp_server.meridian.loaded_model import AnalyzerSet

_MISSING = object()
_SATURATION_GRID_POINTS = 50


def _lru_get(cache: OrderedDict[Any, Any], key: Any) -> Any:
    if key in cache:
        cache.move_to_end(key)
        return cache[key]
    return _MISSING


def _lru_put(cache: OrderedDict[Any, Any], key: Any, value: Any, max_size: int) -> None:
    if max_size <= 0:
        return
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > max_size:
        cache.popitem(last=False)


def _strip_distribution_df(df: pd.DataFrame) -> pd.DataFrame:
    if "distribution" not in df.columns:
        return df
    out = df
    if (out["distribution"] == "posterior").any():
        out = out[out["distribution"] == "posterior"].copy()
    return out.drop(columns=["distribution"])


def _to_curve_df(ds: Any) -> pd.DataFrame:
    """Normalize a ``response_curves`` output (xarray Dataset or DataFrame) to DataFrame."""
    if isinstance(ds, pd.DataFrame):
        return _strip_distribution_df(ds.copy())
    if hasattr(ds, "data_vars") and isinstance(ds.data_vars, Mapping):
        if hasattr(ds, "coords") and "distribution" in ds.coords:
            ds = ds.sel(distribution="posterior", drop=True)
        if not ds.data_vars:
            return pd.DataFrame()
        frames = [ds[vn].to_dataframe(name=vn).reset_index() for vn in ds.data_vars]
        df = frames[0]
        for frame in frames[1:]:
            df = df.merge(frame, how="outer")
        return _strip_distribution_df(df)
    return _strip_distribution_df(ds.to_dataframe().reset_index())


def _expand_selected_times(mmm: Any, filters: AnalysisFilters) -> list[str] | None:
    """Expand date filters via ``mmm.expand_selected_time_dims``.

    Distinguishes ``None`` (valid full model range) from ``[]`` (no matching
    periods -> ``ValueError``).
    """
    if filters.start_date is None and filters.end_date is None:
        return None
    selected_times = mmm.expand_selected_time_dims(
        filters.start_date.isoformat() if filters.start_date else None,
        filters.end_date.isoformat() if filters.end_date else None,
    )
    if selected_times is not None and len(selected_times) == 0:
        raise ValueError("Selected time range matched no model time periods.")
    return selected_times


class ResponseCurveEngine:
    """Direct input-spend lookup and bounded LRU caching for response curves."""

    def __init__(
        self,
        mmm: Any,
        analyzers: AnalyzerSet,
        metadata: ModelMetadataInspector,
        *,
        counterfactuals: CounterfactualEngine | None = None,
        max_cached_slices: int = 16,
    ) -> None:
        self._mmm = mmm
        self._analyzers = analyzers
        self._metadata = metadata
        self._counterfactuals = counterfactuals
        self._max_cached_slices = max_cached_slices
        self._curve_cache: OrderedDict[tuple[Any, ...], pd.DataFrame] = OrderedDict()

    # -- Internal slice & spend helpers ----------------------------------------

    def _raw_geo_names(self) -> list[str]:
        geos = getattr(self._mmm.input_data, "geo", None)
        if geos is not None:
            raw = np.asarray(geos).reshape(-1).tolist()
            return [str(v) for v in raw]
        return self._metadata.geo_names()

    def _validate_geos(
        self, filters: AnalysisFilters, *, require_indices: bool
    ) -> tuple[list[str] | None, list[int] | None]:
        selected_geos: list[str] | None = list(filters.geos) or None
        if selected_geos is None:
            return None, None
        raw_geos = self._raw_geo_names()
        if not raw_geos and not require_indices:
            return selected_geos, None
        geo_to_idx = {g: i for i, g in enumerate(raw_geos)}
        valid_geos = set(self._metadata.geo_names()) or set(raw_geos)
        unknown = [
            g for g in selected_geos if g not in valid_geos or g not in geo_to_idx
        ]
        if unknown:
            raise ValueError(
                f"Unknown geo(s): {unknown}. Available geos: {self._metadata.geo_names() or raw_geos}"
            )
        return selected_geos, [geo_to_idx[g] for g in selected_geos]

    def _resolve_spend_slice(
        self, filters: AnalysisFilters
    ) -> tuple[
        list[int] | None, list[int] | None, list[str] | None, list[str] | None, int
    ]:
        selected_geos, geo_idx = self._validate_geos(filters, require_indices=True)
        selected_times = _expand_selected_times(self._mmm, filters)

        raw_times = self._metadata.get_time_values()
        if selected_times is None:
            time_idx = None
            time_units = len(raw_times)
        else:
            time_to_idx = {t: i for i, t in enumerate(raw_times)}
            prefix_to_idx = {t[:10]: i for i, t in enumerate(raw_times)}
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
            time_units = len(resolved)

        if time_units <= 0:
            raise ValueError(
                "At least one time unit is required for saturation analysis."
            )
        return geo_idx, time_idx, selected_geos, selected_times, time_units

    def _channel_mean_spend_with_slice(
        self, channel: str, filters: AnalysisFilters
    ) -> tuple[float, int, list[str] | None, list[str] | None]:
        geo_idx, time_idx, selected_geos, selected_times, time_units = (
            self._resolve_spend_slice(filters)
        )
        input_data = self._mmm.input_data
        data_inputs = self._metadata.get_data_inputs()
        media_channels = data_inputs["media"]
        rf_channels = data_inputs["rf_media"]

        if channel in media_channels:
            spend_da = getattr(input_data, "media_spend", None)
            ch_idx = media_channels.index(channel)
            ch_dim = "media_channel"
        elif channel in rf_channels:
            spend_da = getattr(input_data, "rf_spend", None)
            ch_idx = rf_channels.index(channel)
            ch_dim = "rf_channel"
        else:
            raise ValueError(f"No spend data is available for channel '{channel}'.")

        if spend_da is None:
            raise ValueError(f"No spend data is available for channel '{channel}'.")

        if (
            hasattr(spend_da, "dims")
            and len(spend_da.dims) == 3
            and set(spend_da.dims) == {"geo", "time", ch_dim}
            and spend_da.dims != ("geo", "time", ch_dim)
        ):
            spend_da = spend_da.transpose("geo", "time", ch_dim)

        arr = np.asarray(spend_da, dtype=float)
        n_times = len(self._metadata.get_time_values())
        if arr.ndim == 3:
            if arr.shape[1] > n_times:
                arr = arr[:, -n_times:, :]
            grid = arr[:, :, ch_idx]
            if geo_idx is not None:
                grid = np.take(grid, geo_idx, axis=0)
            if time_idx is not None:
                grid = np.take(grid, time_idx, axis=1)
            total_spend = float(np.nansum(grid))
        elif arr.ndim == 1:
            total_spend = float(arr[ch_idx])
        elif arr.ndim == 2:
            grid = arr[:, ch_idx]
            if time_idx is not None:
                grid = np.take(grid, time_idx, axis=0)
            total_spend = float(np.nansum(grid))
        else:
            raise ValueError(
                f"Unsupported spend array shape {arr.shape} for channel '{channel}'."
            )

        return total_spend / time_units, time_units, selected_geos, selected_times

    def _build_curve_df(
        self,
        spend_multipliers: Sequence[float] | None,
        *,
        selected_geos: Sequence[str] | None,
        selected_times: Sequence[str] | None,
        use_kpi: bool,
        confidence_level: float,
    ) -> pd.DataFrame:
        if (
            self._counterfactuals is not None
            and self._counterfactuals.supports_fast_path()
        ):
            from meridian import constants
            from meridian.analysis import analyzer as analyzer_mod

            mult_list = (
                list(np.arange(0, 2.2, 0.2))
                if spend_multipliers is None
                else list(spend_multipliers)
            )
            mult_1d = np.asarray(mult_list, dtype=np.float64)
            ctx = getattr(self._mmm, "model_context", None)
            if ctx is not None:
                include_media = int(ctx.n_media_channels) > 0
                include_rf = int(ctx.n_rf_channels) > 0
                channels = list(ctx.input_data.get_all_paid_channels())
            else:
                data_inputs = self._metadata.get_data_inputs()
                include_media = bool(data_inputs["media"])
                include_rf = bool(data_inputs["rf_media"])
                channels = list(self._mmm.input_data.get_all_paid_channels())

            hist_spend = np.asarray(
                self._analyzers.primary.get_aggregated_spend(
                    selected_geos=selected_geos,
                    selected_times=selected_times,
                    include_media=include_media,
                    include_rf=include_rf,
                ),
                dtype=np.float64,
            )
            mult_grid = np.broadcast_to(
                mult_1d[:, None], (len(mult_1d), len(channels))
            ).copy()
            draws = self._counterfactuals.evaluate_multipliers(
                None,
                mult_grid,
                selected_geos=selected_geos,
                selected_times=selected_times,
                use_kpi=use_kpi,
                optimal_frequency=None,
                return_draws=True,
            )
            incremental_outcome = np.array(
                analyzer_mod.get_central_tendency_and_ci(
                    draws,
                    confidence_level,
                    axis=(1, 2),
                    include_median=False,
                ),
                dtype=np.float64,
                copy=True,
            )
            zero_mask = mult_1d == 0.0
            if np.any(zero_mask):
                incremental_outcome[zero_mask, :, :] = 0.0

            spend = np.outer(mult_1d, hist_spend)
            ds = xr.Dataset(
                data_vars={
                    constants.SPEND: (
                        [constants.SPEND_MULTIPLIER, constants.CHANNEL],
                        spend,
                    ),
                    constants.INCREMENTAL_OUTCOME: (
                        [
                            constants.SPEND_MULTIPLIER,
                            constants.CHANNEL,
                            constants.METRIC,
                        ],
                        incremental_outcome,
                    ),
                },
                coords={
                    constants.CHANNEL: channels,
                    constants.METRIC: [
                        constants.MEAN,
                        constants.CI_LO,
                        constants.CI_HI,
                    ],
                    constants.SPEND_MULTIPLIER: mult_list,
                },
                attrs={constants.CONFIDENCE_LEVEL: confidence_level},
            )
            return _to_curve_df(ds)

        if spend_multipliers is None:
            ds = self._analyzers.primary.response_curves(
                selected_geos=selected_geos,
                selected_times=selected_times,
                use_kpi=use_kpi,
                confidence_level=confidence_level,
            )
        else:
            ds = self._analyzers.primary.response_curves(
                spend_multipliers=list(spend_multipliers),
                selected_geos=selected_geos,
                selected_times=selected_times,
                use_kpi=use_kpi,
                confidence_level=confidence_level,
            )
        return _to_curve_df(ds)

    def _get_standard_curve_df(
        self, filters: AnalysisFilters, *, confidence_level: float = 0.9
    ) -> pd.DataFrame:
        use_kpi = self._metadata.resolve_use_kpi(filters)
        selected_geos, _ = self._validate_geos(filters, require_indices=False)
        selected_times = _expand_selected_times(self._mmm, filters)
        key = (
            use_kpi,
            confidence_level,
            tuple(selected_geos) if selected_geos is not None else None,
            tuple(selected_times) if selected_times is not None else None,
            "standard",
        )
        cached = _lru_get(self._curve_cache, key)
        if cached is not _MISSING:
            return cached

        df = self._build_curve_df(
            None,
            selected_geos=selected_geos,
            selected_times=selected_times,
            use_kpi=use_kpi,
            confidence_level=confidence_level,
        )
        _lru_put(self._curve_cache, key, df, self._max_cached_slices)
        return df

    @staticmethod
    def _filter_df_channels(df: pd.DataFrame, channels: Sequence[str]) -> pd.DataFrame:
        if not channels or "channel" not in df.columns:
            return df.reset_index(drop=True).copy()
        return df[df["channel"].isin(channels)].reset_index(drop=True).copy()

    @staticmethod
    def _interpolate_with_extrapolation(
        x: np.ndarray, xp: np.ndarray | pd.Series, fp: np.ndarray | pd.Series
    ) -> np.ndarray:
        xp_values = np.asarray(xp, dtype=float)
        fp_values = np.asarray(fp, dtype=float)
        if xp_values.size == 0 or fp_values.size == 0:
            raise ValueError(
                "Response-curve interpolation requires at least one point."
            )
        if xp_values.size == 1:
            return np.full(x.shape, fp_values[0], dtype=float)

        order = np.argsort(xp_values)
        xp_values = xp_values[order]
        fp_values = fp_values[order]

        interpolated = np.interp(x, xp_values, fp_values)
        left_mask = x < xp_values[0]
        right_mask = x > xp_values[-1]

        if left_mask.any():
            left_slope = (fp_values[1] - fp_values[0]) / (xp_values[1] - xp_values[0])
            interpolated[left_mask] = (
                fp_values[0] + (x[left_mask] - xp_values[0]) * left_slope
            )
        if right_mask.any():
            right_slope = (fp_values[-1] - fp_values[-2]) / (
                xp_values[-1] - xp_values[-2]
            )
            interpolated[right_mask] = (
                fp_values[-1] + (x[right_mask] - xp_values[-1]) * right_slope
            )

        return interpolated

    # -- Public API -------------------------------------------------------------

    def channel_mean_spend(
        self, channel: str, filters: AnalysisFilters
    ) -> tuple[float, int]:
        """Return ``(mean_spend_per_time_unit, time_units)`` over the selected slice."""
        mean_spend, time_units, _, _ = self._channel_mean_spend_with_slice(
            channel, filters
        )
        return mean_spend, time_units

    def resolve_base_spend(self, channel: str, filters: AnalysisFilters) -> float:
        """Historical average spend per time unit for ``channel`` over the slice."""
        mean_spend, _ = self.channel_mean_spend(channel, filters)
        return mean_spend

    def response_curves(
        self,
        filters: AnalysisFilters,
        *,
        confidence_level: float = 0.9,
    ) -> pd.DataFrame:
        """Cached standard 11-point response curves filtered to ``filters.channels``."""
        df = self._get_standard_curve_df(filters, confidence_level=confidence_level)
        return self._filter_df_channels(df, filters.channels)

    def response_curve_summary(
        self,
        filters: AnalysisFilters,
        *,
        confidence_level: float = 0.9,
    ) -> pd.DataFrame:
        """Pivoted response curve summary reusing the cached standard 11-point curve."""
        df = self._get_standard_curve_df(filters, confidence_level=confidence_level)
        sub = self._filter_df_channels(df, filters.channels)
        if sub.empty:
            return pd.DataFrame()
        pivoted = (
            sub[
                [
                    "channel",
                    "spend",
                    "spend_multiplier",
                    "metric",
                    "incremental_outcome",
                ]
            ]
            .pivot(
                index=["channel", "spend", "spend_multiplier"],
                columns="metric",
                values="incremental_outcome",
            )
            .reset_index()
        )
        pivoted.columns.name = None
        return pivoted

    def spend_response(
        self,
        channel: str,
        spend_values: Sequence[float],
        filters: AnalysisFilters,
        *,
        confidence_level: float = 0.9,
    ) -> list[dict[str, float]]:
        """Outcome ``(mean, ci_lo, ci_hi)`` at each spend point via cached 50-pt curves."""
        spend_arr = np.asarray(spend_values, dtype=float)
        if spend_arr.size == 0:
            raise ValueError("At least one spend value is required.")

        use_kpi = self._metadata.resolve_use_kpi(filters)
        mean_spend, time_units, selected_geos, selected_times = (
            self._channel_mean_spend_with_slice(channel, filters)
        )
        if mean_spend <= 0:
            raise ValueError(f"Channel '{channel}' must have a positive mean spend.")

        max_spend = float(spend_arr.max())
        if not math.isfinite(max_spend):
            raise ValueError("Spend values must be finite.")
        max_mult_ceil = max(1, math.ceil(max_spend / mean_spend))

        key = (
            use_kpi,
            confidence_level,
            tuple(selected_geos) if selected_geos is not None else None,
            tuple(selected_times) if selected_times is not None else None,
            "saturation",
            max_mult_ceil,
        )
        curve_df = _lru_get(self._curve_cache, key)
        if curve_df is _MISSING:
            spend_multipliers = list(
                np.linspace(0.0, float(max_mult_ceil), _SATURATION_GRID_POINTS)
            )
            curve_df = self._build_curve_df(
                spend_multipliers,
                selected_geos=selected_geos,
                selected_times=selected_times,
                use_kpi=use_kpi,
                confidence_level=confidence_level,
            )
            _lru_put(self._curve_cache, key, curve_df, self._max_cached_slices)

        ch_df = curve_df[curve_df["channel"] == channel]
        if ch_df.empty:
            raise ValueError(
                f"No response curve data is available for channel '{channel}'."
            )

        interpolated: dict[str, np.ndarray] = {}
        for metric_name in ("mean", "ci_lo", "ci_hi"):
            metric_df = ch_df[ch_df["metric"] == metric_name]
            xp = metric_df["spend"].to_numpy(dtype=float) / time_units
            fp = metric_df["incremental_outcome"].to_numpy(dtype=float) / time_units
            interpolated[metric_name] = self._interpolate_with_extrapolation(
                spend_arr, xp, fp
            )

        return [
            {
                "mean": float(interpolated["mean"][i]),
                "ci_lo": float(interpolated["ci_lo"][i]),
                "ci_hi": float(interpolated["ci_hi"][i]),
            }
            for i in range(spend_arr.size)
        ]


class StaticDynamicsCache:
    """Bounded per-model cache for adstock decay, alpha summary, RF, and mediator lift."""

    def __init__(
        self,
        analyzers: AnalyzerSet,
        metadata: ModelMetadataInspector,
        *,
        counterfactuals: CounterfactualEngine | None = None,
        max_cached_slices: int = 16,
    ) -> None:
        self._analyzers = analyzers
        self._metadata = metadata
        self._counterfactuals = counterfactuals
        self._mmm = getattr(metadata, "_mmm", None) or getattr(analyzers, "_mmm", None)
        self._max_cached_slices = max_cached_slices
        self._adstock_cache: OrderedDict[float, pd.DataFrame] = OrderedDict()
        self._alpha_rows: list[dict[str, Any]] | None = None
        self._rf_cache: OrderedDict[tuple[Any, ...], pd.DataFrame] = OrderedDict()
        self._mediator_lift_cache: OrderedDict[
            tuple[Any, ...], list[dict[str, Any]]
        ] = OrderedDict()

    def adstock_decay(
        self,
        filters: AnalysisFilters,
        *,
        confidence_level: float = 0.9,
    ) -> pd.DataFrame:
        """Cached posterior adstock decay curves keyed by ``confidence_level``."""
        df = _lru_get(self._adstock_cache, confidence_level)
        if df is _MISSING:
            raw = self._analyzers.primary.adstock_decay(
                confidence_level=confidence_level
            )
            if isinstance(raw, pd.DataFrame):
                df = raw.copy()
            else:
                df = raw.to_dataframe().reset_index()
            df = _strip_distribution_df(df)
            _lru_put(self._adstock_cache, confidence_level, df, self._max_cached_slices)

        if filters.channels and "channel" in df.columns:
            return (
                df[df["channel"].isin(filters.channels)].reset_index(drop=True).copy()
            )
        return df.reset_index(drop=True).copy()

    def alpha_summary(self, filters: AnalysisFilters) -> list[dict[str, Any]]:
        """Cached posterior alpha summary across all channel families."""
        if self._alpha_rows is None:
            posterior = self._mmm.inference_data.posterior
            input_data = self._mmm.input_data
            rows: list[dict[str, Any]] = []

            alpha_sources = [
                ("alpha_m", "media_channel", "media"),
                ("alpha_rf", "rf_channel", "rf"),
                ("alpha_om", "organic_media_channel", "organic_media"),
                ("alpha_orf", "organic_rf_channel", "organic_rf"),
            ]

            for alpha_attr, coord_attr, ch_type in alpha_sources:
                if not hasattr(posterior, alpha_attr):
                    continue

                alpha_vals = getattr(posterior, alpha_attr).values
                flat = alpha_vals.reshape(-1, alpha_vals.shape[-1])

                channels = getattr(input_data, coord_attr, None)
                if channels is None:
                    continue
                channel_names = list(np.asarray(channels))

                for i, ch_name in enumerate(channel_names):
                    samples = flat[:, i]
                    rows.append(
                        {
                            "channel": str(ch_name),
                            "channel_type": ch_type,
                            "alpha_mean": float(np.mean(samples)),
                            "alpha_median": float(np.median(samples)),
                            "alpha_std": float(np.std(samples)),
                        }
                    )

            self._alpha_rows = rows

        if filters.channels:
            wanted = set(filters.channels)
            return [dict(row) for row in self._alpha_rows if row["channel"] in wanted]
        return [dict(row) for row in self._alpha_rows]

    def reach_frequency(
        self,
        filters: AnalysisFilters,
        *,
        confidence_level: float = 0.9,
    ) -> pd.DataFrame:
        """Cached optimal reach & frequency table sliced by ``filters.channels``."""
        use_kpi = self._metadata.resolve_use_kpi(filters)
        selected_geos = list(filters.geos) or None
        selected_times = _expand_selected_times(self._mmm, filters)
        key = (
            use_kpi,
            confidence_level,
            tuple(selected_geos) if selected_geos is not None else None,
            tuple(selected_times) if selected_times is not None else None,
        )
        merged = _lru_get(self._rf_cache, key)
        if merged is _MISSING:
            if (
                self._counterfactuals is not None
                and self._counterfactuals.supports_fast_path()
            ):
                _, ds = self._counterfactuals.evaluate_optimal_frequency(
                    None,
                    selected_geos=selected_geos,
                    selected_times=selected_times,
                    use_kpi=use_kpi,
                    confidence_level=confidence_level,
                    return_grid=True,
                )
                assert ds is not None
            else:
                ds = self._analyzers.primary.optimal_freq(
                    selected_geos=selected_geos,
                    selected_times=selected_times,
                    use_kpi=use_kpi,
                    confidence_level=confidence_level,
                )
            roi = ds["roi"].to_dataframe(name="roi").reset_index()
            roi_wide = (
                roi.pivot(
                    index=["rf_channel", "frequency"], columns="metric", values="roi"
                )
                .reset_index()
                .rename(columns={"mean": "roi"})
            )
            optimal = (
                ds["optimal_frequency"]
                .to_dataframe(name="optimal_frequency")
                .reset_index()
            )
            if "metric" in optimal.columns:
                optimal = optimal[optimal["metric"] == "mean"].drop(columns="metric")
            merged = roi_wide.merge(optimal, on="rf_channel").rename(
                columns={"rf_channel": "channel"}
            )
            ordered = [
                "channel",
                "frequency",
                "roi",
                "ci_lo",
                "ci_hi",
                "optimal_frequency",
            ]
            merged = merged.reindex(columns=[c for c in ordered if c in merged.columns])
            merged.columns.name = None
            _lru_put(self._rf_cache, key, merged, self._max_cached_slices)

        if filters.channels:
            return (
                merged[merged["channel"].isin(filters.channels)]
                .reset_index(drop=True)
                .copy()
            )
        return merged.reset_index(drop=True).copy()

    def mediator_lift(
        self,
        filters: AnalysisFilters,
        *,
        confidence_level: float = 0.9,
    ) -> list[dict[str, Any]]:
        """Cached stage-1 posterior lift per mediator and driving paid channel."""
        selected_geos = list(filters.geos) or None
        selected_times = _expand_selected_times(self._mmm, filters)
        geos_key = tuple(selected_geos) if selected_geos is not None else None
        times_key = tuple(selected_times) if selected_times is not None else None

        wanted = set(filters.channels)
        rows: list[dict[str, Any]] = []
        for mediator_name in self._metadata.mediator_names:
            all_med_channels = self._metadata.mediator_channels(mediator_name)
            selected_channels = (
                all_med_channels
                if (not wanted or mediator_name in wanted)
                else [c for c in all_med_channels if c in wanted]
            )
            if not selected_channels:
                continue

            key = (mediator_name, confidence_level, geos_key, times_key)
            med_rows = _lru_get(self._mediator_lift_cache, key)
            if med_rows is _MISSING:
                ds = self._analyzers.stage1(mediator_name).summary_metrics(
                    selected_geos=selected_geos,
                    selected_times=selected_times,
                    use_kpi=True,
                    include_non_paid_channels=False,
                    confidence_level=confidence_level,
                )
                post = (
                    ds.sel(distribution="posterior")
                    if "distribution" in ds.coords
                    else ds
                )
                med_rows = []
                for ch in all_med_channels:
                    io = post["incremental_outcome"].sel(channel=ch)
                    med_rows.append(
                        {
                            "mediator": mediator_name,
                            "channel": ch,
                            "incremental_units": float(io.sel(metric="mean")),
                            "incremental_units_ci_lo": float(io.sel(metric="ci_lo")),
                            "incremental_units_ci_hi": float(io.sel(metric="ci_hi")),
                            "spend": float(post["spend"].sel(channel=ch)),
                            "cost_per_incremental_unit": float(
                                post["cpik"].sel(channel=ch, metric="mean")
                            ),
                        }
                    )
                _lru_put(
                    self._mediator_lift_cache, key, med_rows, self._max_cached_slices
                )

            selected_set = set(selected_channels)
            rows.extend(dict(r) for r in med_rows if r["channel"] in selected_set)

        return rows
