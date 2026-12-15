"""Shared streaming counterfactual evaluation engine for Meridian models."""

from __future__ import annotations

import functools
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import xarray as xr

if TYPE_CHECKING:
    from google_meridian_mcp_server.meridian.loaded_model import AnalyzerSet
    from google_meridian_mcp_server.meridian.metadata import ModelMetadataInspector

_MULT_CHUNK = 64
_VALID_SATURATION = frozenset({"hill", "none"})
_VALID_DECAY = frozenset({"geometric", "binomial"})


@functools.lru_cache(maxsize=1)
def _get_hill_kernels() -> tuple[Callable[..., Any], Callable[..., Any]]:
    """Lazily build and cache the two float64 JAX JIT Hill kernels."""
    import jax
    import jax.numpy as jnp

    @jax.jit
    def _eval_hill_chunk_mean(
        m_pow_s: jax.Array,
        a_pow_s: jax.Array,
        ec_pow_s: jax.Array,
        w_bnt: jax.Array,
    ) -> jax.Array:
        num = m_pow_s[:, :, None, :] * a_pow_s[None, :, :, :]
        hill = num / (num + ec_pow_s[None, :, None, :])
        return jnp.einsum("kbnm,bnm->km", hill, w_bnt)

    @jax.jit
    def _eval_hill_chunk_draws(
        m_pow_s: jax.Array,
        a_pow_s: jax.Array,
        ec_pow_s: jax.Array,
        w_bnt: jax.Array,
    ) -> jax.Array:
        num = m_pow_s[:, :, None, :] * a_pow_s[None, :, :, :]
        hill = num / (num + ec_pow_s[None, :, None, :])
        return jnp.einsum("kbnm,bnm->kbm", hill, w_bnt)

    return _eval_hill_chunk_mean, _eval_hill_chunk_draws


def _is_int(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _resolve_channel_specs(
    spec_value: Any, n_channels: int, valid: frozenset[str]
) -> tuple[str, ...] | None:
    if n_channels == 0:
        return ()
    if isinstance(spec_value, str):
        return (spec_value,) * n_channels if spec_value in valid else None
    if isinstance(spec_value, Sequence) and len(spec_value) == n_channels:
        items = tuple(spec_value)
        if all(isinstance(s, str) and s in valid for s in items):
            return items
    return None


def _get_dist_group(mmm: Any, use_posterior: bool) -> Any:
    inf_data = getattr(mmm, "inference_data", None)
    if inf_data is None:
        return None
    return getattr(inf_data, "posterior" if use_posterior else "prior", None)


def _flat_param(dist_group: Any, name: str, total_draws: int, *tail: int) -> np.ndarray:
    return np.asarray(dist_group[name].values, dtype=np.float64).reshape(
        total_draws, *tail
    )


def _flat_ec_pow_slope(
    dist_group: Any,
    ec_name: str,
    slope_name: str,
    total_draws: int,
    n_channels: int,
    hill_idx: list[int],
) -> np.ndarray:
    """Compute ``ec ** slope`` in posterior native dtype to match Meridian's
    ``adstock_hill.compute_hill_powers`` bit-for-bit, then cast to float64."""
    ec_raw = np.asarray(dist_group[ec_name].values).reshape(total_draws, n_channels)[
        :, hill_idx
    ]
    slope_raw = np.asarray(dist_group[slope_name].values).reshape(
        total_draws, n_channels
    )[:, hill_idx]
    return np.asarray(ec_raw**slope_raw, dtype=np.float64)


def _sanitize_multipliers(
    multipliers: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    is_nan = np.isnan(multipliers)
    is_zero = multipliers == 0.0
    safe_m = np.where(np.isfinite(multipliers) & (multipliers > 0.0), multipliers, 0.0)
    return safe_m, is_zero, is_nan


def _apply_zero_and_nan(
    out: np.ndarray,
    is_zero: np.ndarray,
    is_nan: np.ndarray,
    *,
    has_draw_axis: bool,
) -> np.ndarray:
    if has_draw_axis:
        out = np.where(is_zero[:, None, :], 0.0, out)
        return np.where(is_nan[:, None, :], np.nan, out)
    out = np.where(is_zero, 0.0, out)
    return np.where(is_nan, np.nan, out)


def _model_supports_fast_path(
    mmm: Any, *, use_posterior: bool, require_no_rf: bool = False
) -> bool:
    """Validate that one Meridian model supports the streaming fast path."""
    try:
        ctx = getattr(mmm, "model_context", None)
        if ctx is None:
            return False
        n_media, n_rf = ctx.n_media_channels, ctx.n_rf_channels
        if not (_is_int(n_media) and _is_int(n_rf)):
            return False
        if (require_no_rf and n_rf > 0) or (n_media == 0 and n_rf == 0):
            return False
        if not (_is_int(ctx.n_times) and _is_int(ctx.n_media_times)):
            return False
        _ = (
            ctx.model_spec.max_lag,
            ctx.model_spec.hill_before_adstock,
            ctx.kpi_transformer.population_scaled_stdev,
            ctx.population,
        )
        changepoints = getattr(ctx.model_spec, "changepoints", None)
        if isinstance(changepoints, Mapping) and bool(changepoints):
            return False
        if n_media > 0 and ctx.media_tensors.media_transformer is None:
            return False
        if n_rf > 0 and (
            ctx.rf_tensors.reach_transformer is None or ctx.rf_tensors.frequency is None
        ):
            return False

        media_sat = _resolve_channel_specs(
            ctx.saturation_spec.media, int(n_media), _VALID_SATURATION
        )
        rf_sat = _resolve_channel_specs(
            ctx.saturation_spec.rf, int(n_rf), _VALID_SATURATION
        )
        media_dec = _resolve_channel_specs(
            ctx.adstock_decay_spec.media, int(n_media), _VALID_DECAY
        )
        rf_dec = _resolve_channel_specs(
            ctx.adstock_decay_spec.rf, int(n_rf), _VALID_DECAY
        )
        if None in (media_sat, rf_sat, media_dec, rf_dec):
            return False

        dist_group = _get_dist_group(mmm, use_posterior)
        if dist_group is None or not isinstance(
            getattr(dist_group, "data_vars", None), Mapping
        ):
            return False
        data_vars = dist_group.data_vars

        if n_media > 0:
            req = ["alpha_m", "beta_gm"] + (
                ["ec_m", "slope_m"] if "hill" in media_sat else []  # type: ignore[operator]
            )
            if not all(name in data_vars for name in req):
                return False
        if n_rf > 0:
            req = ["alpha_rf", "beta_grf"] + (
                ["ec_rf", "slope_rf"] if "hill" in rf_sat else []  # type: ignore[operator]
            )
            if not all(name in data_vars for name in req):
                return False
        return True
    except (AttributeError, TypeError, ValueError, KeyError):
        return False


def _compute_adstock_weights(
    alpha: np.ndarray,
    *,
    max_lag: int,
    n_in_times: int,
    decay_functions: str | Sequence[str],
) -> Any:
    """Compute normalized decay weights via Meridian's compute_decay_weights."""
    from meridian import backend
    from meridian.model import adstock_hill

    window_size = min(int(max_lag) + 1, int(n_in_times))
    l_range = backend.arange(window_size - 1, -1, -1, dtype=backend.float_dtype)
    return adstock_hill.compute_decay_weights(
        alpha=backend.to_tensor(alpha, dtype=backend.float_dtype),
        l_range=l_range,
        window_size=window_size,
        decay_functions=decay_functions,
        normalize=True,
    )


def _forward_adstock(
    media: np.ndarray,
    alpha: np.ndarray,
    *,
    max_lag: int,
    n_out_times: int,
    decay_functions: str | Sequence[str],
) -> np.ndarray:
    """Apply exact Meridian forward adstock via backend.adstock_process."""
    from meridian import backend

    n_in_times = int(media.shape[-2])
    window_size = min(int(max_lag) + 1, n_in_times)
    req = int(n_out_times) + window_size - 1
    if n_in_times > req:
        media_eff = media[..., -req:, :]
    elif n_in_times < req:
        pad = np.zeros(
            media.shape[:-2] + (req - n_in_times, media.shape[-1]), dtype=np.float64
        )
        media_eff = np.concatenate([pad, media], axis=-2)
    else:
        media_eff = media

    weights = _compute_adstock_weights(
        alpha, max_lag=max_lag, n_in_times=n_in_times, decay_functions=decay_functions
    )
    out = backend.adstock_process(
        media=backend.to_tensor(media_eff, dtype=backend.float_dtype),
        weights=weights,
        n_times_output=int(n_out_times),
    )
    return np.asarray(out, dtype=np.float64)


def _adstock_adjoint_weights(
    w_out: np.ndarray, weights: np.ndarray, n_in_times: int
) -> np.ndarray:
    """Exact linear adjoint of Meridian adstock matching padding/trimming rules."""
    n_batch, n_geos, n_out_times, n_channels = w_out.shape
    window_size = int(weights.shape[-1])
    req = n_out_times + window_size - 1

    w_eff = np.zeros((n_batch, n_geos, req, n_channels), dtype=np.float64)
    for i in range(window_size):
        w_eff[:, :, i : i + n_out_times, :] += w_out * weights[:, None, None, :, i]

    if n_in_times < req:
        return w_eff[:, :, req - n_in_times :, :]
    if n_in_times > req:
        pad = np.zeros(
            (n_batch, n_geos, n_in_times - req, n_channels), dtype=np.float64
        )
        return np.concatenate([pad, w_eff], axis=2)
    return w_eff


def _resolve_effective_use_kpi(ctx: Any, use_kpi: bool) -> bool:
    from meridian import constants

    if use_kpi and ctx.input_data.kpi_type == constants.REVENUE:
        return False
    return bool(use_kpi or ctx.input_data.revenue_per_kpi is None)


def _resolve_n_out_times(ctx: Any, n_in_times: int) -> int:
    return int(ctx.n_times) if n_in_times == int(ctx.n_media_times) else n_in_times


def _build_kpi_weight(
    ctx: Any, inputs: Any, n_out_times: int, *, use_kpi: bool
) -> np.ndarray:
    """Build (n_geos, n_out_times) masked linear KPI/revenue outcome weights."""
    pop = np.asarray(ctx.population, dtype=np.float64)
    stdev = float(np.asarray(ctx.kpi_transformer.population_scaled_stdev))
    n_geos = pop.shape[0]
    if _resolve_effective_use_kpi(ctx, use_kpi):
        kpi_weight = np.broadcast_to(
            (pop * stdev)[:, None], (n_geos, n_out_times)
        ).copy()
    else:
        rpk = (
            inputs.tensors.revenue_per_kpi
            if inputs.tensors.revenue_per_kpi is not None
            else ctx.revenue_per_kpi
        )
        kpi_weight = (pop * stdev)[:, None] * np.asarray(rpk, dtype=np.float64)

    if inputs.geo_indices is not None:
        geo_mask = np.zeros(n_geos, dtype=bool)
        geo_mask[np.asarray(inputs.geo_indices, dtype=np.intp)] = True
        kpi_weight[~geo_mask, :] = 0.0
    if inputs.time_indices is not None:
        time_mask = np.zeros(n_out_times, dtype=bool)
        time_mask[np.asarray(inputs.time_indices, dtype=np.intp)] = True
        kpi_weight[:, ~time_mask] = 0.0
    return kpi_weight


class CounterfactualEngine:
    """Shared streaming counterfactual evaluator for response curves and optimization."""

    def __init__(
        self,
        mmm: Any,
        analyzers: AnalyzerSet,
        metadata: ModelMetadataInspector,
    ) -> None:
        self._mmm = mmm
        self._analyzers = analyzers
        self._metadata = metadata

    def supports_fast_path(
        self,
        *,
        new_data: Any | None = None,
        by_reach: bool = True,
        use_posterior: bool = True,
    ) -> bool:
        """Return True when exact linear/separable evaluation is safe for this model."""
        del new_data
        if not by_reach:
            return False
        is_ff = bool(getattr(self._metadata, "is_full_funnel", False))
        if not _model_supports_fast_path(
            self._mmm, use_posterior=use_posterior, require_no_rf=is_ff
        ):
            return False
        if not is_ff:
            return True

        mediators: Mapping[str, Any] = getattr(self._analyzers, "_mediators", {})
        if not mediators:
            return False
        ctx_2s = self._mmm.model_context
        data_vars_2s = _get_dist_group(self._mmm, use_posterior).data_vars
        for med_name, med_mmm in mediators.items():
            if not _model_supports_fast_path(
                med_mmm, use_posterior=use_posterior, require_no_rf=True
            ):
                return False
            try:
                _ = ctx_2s.get_media_scaling_factor(med_name)
                ch_params = ctx_2s.get_channel_parameters(med_name)
                sat_map = ctx_2s.model_spec.saturation_spec
                med_sat = sat_map if isinstance(sat_map, str) else sat_map.get(med_name)
                if med_sat != "none" or ch_params.decay_spec not in _VALID_DECAY:
                    return False
                if (
                    f"alpha_{ch_params.prefix}" not in data_vars_2s
                    or f"beta_g{ch_params.prefix}" not in data_vars_2s
                ):
                    return False
            except (AttributeError, TypeError, ValueError, KeyError):
                return False
        return True

    def evaluate_multipliers(
        self,
        filled_data: Any | None,
        multipliers: np.ndarray,
        *,
        selected_geos: Sequence[str] | None,
        selected_times: Sequence[str] | None,
        use_posterior: bool = True,
        use_kpi: bool = False,
        optimal_frequency: np.ndarray | None = None,
        return_draws: bool = False,
        batch_size: int = 100,
    ) -> np.ndarray:
        """Evaluate incremental outcome for a (K, n_paid) multiplier grid."""
        from meridian import constants
        from meridian.analysis import tensors

        mult = np.asarray(multipliers, dtype=np.float64)
        ctx = self._mmm.model_context
        n_media, n_rf = int(ctx.n_media_channels), int(ctx.n_rf_channels)
        n_paid = n_media + n_rf
        if mult.ndim != 2 or mult.shape[1] != n_paid:
            raise ValueError(
                f"multipliers must have shape (K, {n_paid}), got {mult.shape}"
            )

        filtered = (
            filled_data.filter_fields(list(constants.PAID_DATA))
            if filled_data is not None
            else None
        )
        inputs = tensors.DataTensorsBuilder(ctx).build_unscaled_inputs(
            new_data=filtered,
            required_tensors_names=constants.PAID_DATA,
            optimal_frequency=optimal_frequency,
            selected_geos=selected_geos,
            selected_times=selected_times,
        )
        ref_tensor = (
            inputs.tensors.media
            if inputs.tensors.media is not None
            else inputs.tensors.reach
        )
        if ref_tensor is None:
            raise ValueError("Model has neither media nor RF tensors.")
        n_out_times = _resolve_n_out_times(ctx, int(ref_tensor.shape[1]))

        dist_group = _get_dist_group(self._mmm, use_posterior)
        n_chains, n_draws = (
            int(dist_group.sizes["chain"]),
            int(dist_group.sizes["draw"]),
        )
        total_draws = n_chains * n_draws
        step = max(1, int(batch_size) * n_chains)

        kpi_weight = _build_kpi_weight(ctx, inputs, n_out_times, use_kpi=use_kpi)
        out_shape = (
            (mult.shape[0], total_draws, n_paid)
            if return_draws
            else (mult.shape[0], n_paid)
        )
        result = np.zeros(out_shape, dtype=np.float64)

        if n_media > 0:
            media_scaled = np.asarray(
                ctx.media_tensors.media_transformer.forward(inputs.tensors.media),
                dtype=np.float64,
            )
            beta_gm = _flat_param(
                dist_group, "beta_gm", total_draws, ctx.n_geos, n_media
            )
            result[..., :n_media] = self._eval_media_stage_multipliers(
                ctx=ctx,
                dist_group=dist_group,
                media_scaled=media_scaled,
                multipliers=mult[:, :n_media],
                n_out_times=n_out_times,
                w_out_fn=lambda b0, b1: (
                    kpi_weight[None, :, :, None] * beta_gm[b0:b1, :, None, :]
                ),
                total_draws=total_draws,
                step=step,
                return_draws=return_draws,
            )

        if n_rf > 0:
            result[..., n_media:] = self._eval_rf_multipliers(
                ctx=ctx,
                dist_group=dist_group,
                inputs=inputs,
                kpi_weight=kpi_weight,
                m_rf=mult[:, n_media:],
                n_out_times=n_out_times,
                total_draws=total_draws,
                step=step,
                return_draws=return_draws,
            )

        if self._metadata.is_full_funnel:
            self._eval_full_funnel_indirect(
                filtered_stage2_data=filtered,
                multipliers=mult,
                kpi_weight_2s=kpi_weight,
                dist_2s=dist_group,
                n_out_times=n_out_times,
                total_draws=total_draws,
                step=step,
                use_posterior=use_posterior,
                return_draws=return_draws,
                accumulator=result,
            )

        return (
            result.reshape(mult.shape[0], n_chains, n_draws, n_paid)
            if return_draws
            else result
        )

    def evaluate_optimal_frequency(
        self,
        filled_data: Any | None,
        *,
        selected_geos: Sequence[str] | None,
        selected_times: Sequence[str] | None,
        use_posterior: bool = True,
        use_kpi: bool = False,
        max_frequency: float | None = None,
        confidence_level: float = 0.9,
        return_grid: bool = False,
    ) -> tuple[np.ndarray, xr.Dataset | None]:
        """Compute optimal RF frequencies (and optional ROI grid Dataset)."""
        from meridian import constants
        from meridian.analysis import analyzer as analyzer_mod
        from meridian.analysis import tensors

        ctx = self._mmm.model_context
        n_rf = int(ctx.n_rf_channels)
        if n_rf == 0:
            raise ValueError(
                "The model does not have any reach and frequency channels."
            )

        opt_new_data: Any = None
        if filled_data is not None:
            rf_imp = filled_data.rf_impressions
            if (
                rf_imp is None
                and filled_data.reach is not None
                and filled_data.frequency is not None
            ):
                rf_imp = filled_data.reach * filled_data.frequency
            opt_new_data = tensors.DataTensors(
                rf_impressions=rf_imp,
                rf_spend=filled_data.rf_spend,
                revenue_per_kpi=filled_data.revenue_per_kpi,
                time=filled_data.time,
            )

        inputs = tensors.DataTensorsBuilder(ctx).build_unscaled_inputs(
            new_data=opt_new_data,
            required_tensors_names=[
                constants.RF_IMPRESSIONS,
                constants.RF_SPEND,
                constants.REVENUE_PER_KPI,
            ],
            optimal_frequency=1.0,
            selected_geos=selected_geos,
            selected_times=selected_times,
        )

        # optimal_frequency=1.0 places unscaled rf_impressions in inputs.tensors.reach.
        rf_imp_scaled = np.asarray(
            ctx.rf_tensors.reach_transformer.forward(inputs.tensors.reach),
            dtype=np.float64,
        )
        n_out_times = _resolve_n_out_times(ctx, int(rf_imp_scaled.shape[1]))
        kpi_weight = _build_kpi_weight(ctx, inputs, n_out_times, use_kpi=use_kpi)

        rf_spend = np.asarray(inputs.tensors.rf_spend, dtype=np.float64)
        if inputs.geo_indices is not None:
            rf_spend = rf_spend[np.asarray(inputs.geo_indices, dtype=np.intp), :, :]
        if inputs.time_indices is not None:
            rf_spend = rf_spend[:, np.asarray(inputs.time_indices, dtype=np.intp), :]
        rf_spend_agg = rf_spend.sum(axis=(0, 1))

        dist_group = _get_dist_group(self._mmm, use_posterior)
        n_chains, n_draws = (
            int(dist_group.sizes["chain"]),
            int(dist_group.sizes["draw"]),
        )
        total_draws = n_chains * n_draws
        alpha_rf = _flat_param(dist_group, "alpha_rf", total_draws, n_rf)
        beta_grf = _flat_param(dist_group, "beta_grf", total_draws, ctx.n_geos, n_rf)

        base_inc = np.empty((total_draws, n_rf), dtype=np.float64)
        step = max(1, 100 * n_chains)
        for b0 in range(0, total_draws, step):
            b1 = min(b0 + step, total_draws)
            adstocked = _forward_adstock(
                rf_imp_scaled,
                alpha_rf[b0:b1],
                max_lag=ctx.model_spec.max_lag,
                n_out_times=n_out_times,
                decay_functions=ctx.adstock_decay_spec.rf,
            )
            base_inc[b0:b1] = np.einsum(
                "bgtc,bgc,gt->bc", adstocked, beta_grf[b0:b1], kpi_weight
            )

        # Derive max_freq from model_context (never filled_data.frequency).
        max_freq = (
            float(max_frequency)
            if max_frequency is not None
            else float(np.max(np.asarray(ctx.rf_tensors.frequency, dtype=np.float64)))
        )
        freq_grid = np.arange(1.0, max_freq, 0.1, dtype=np.float64)

        rf_sat = _resolve_channel_specs(ctx.saturation_spec.rf, n_rf, _VALID_SATURATION)
        assert rf_sat is not None
        hill_idx = [i for i, s in enumerate(rf_sat) if s == "hill"]

        sel_over_f = np.ones((len(freq_grid), total_draws, n_rf), dtype=np.float64)
        if hill_idx:
            slope_rf = _flat_param(dist_group, "slope_rf", total_draws, n_rf)[
                :, hill_idx
            ]
            f_pow = freq_grid[:, None, None] ** slope_rf[None, :, :]
            ec_pow = _flat_ec_pow_slope(
                dist_group, "ec_rf", "slope_rf", total_draws, n_rf, hill_idx
            )[None, :, :]
            sel_over_f[:, :, hill_idx] = (f_pow / (f_pow + ec_pow)) / freq_grid[
                :, None, None
            ]

        roi_draws = (
            sel_over_f * (base_inc / rf_spend_agg[None, :])[None, :, :]
        ).reshape(len(freq_grid), n_chains, n_draws, n_rf)
        opt_freq = np.asarray(
            freq_grid[np.nanargmax(roi_draws.mean(axis=(1, 2)), axis=0)],
            dtype=np.float64,
        )
        if not return_grid:
            return opt_freq, None

        metric_grid = analyzer_mod.get_central_tendency_and_ci(
            roi_draws,
            confidence_level=confidence_level,
            axis=(1, 2),
            include_median=True,
        )
        rf_channels = (
            ctx.input_data.rf_channel.values
            if ctx.input_data.rf_channel is not None
            else np.asarray([], dtype=object)
        )
        dataset = xr.Dataset(
            data_vars={
                constants.ROI: (
                    [constants.FREQUENCY, constants.RF_CHANNEL, constants.METRIC],
                    metric_grid,
                ),
                constants.OPTIMAL_FREQUENCY: ([constants.RF_CHANNEL], opt_freq),
            },
            coords={
                constants.FREQUENCY: freq_grid,
                constants.RF_CHANNEL: rf_channels,
                constants.METRIC: [
                    constants.MEAN,
                    constants.MEDIAN,
                    constants.CI_LO,
                    constants.CI_HI,
                ],
            },
            attrs={
                constants.CONFIDENCE_LEVEL: confidence_level,
                constants.USE_POSTERIOR: use_posterior,
                constants.IS_REVENUE_KPI: not _resolve_effective_use_kpi(ctx, use_kpi),
            },
        )
        return opt_freq, dataset

    def _eval_media_stage_multipliers(
        self,
        *,
        ctx: Any,
        dist_group: Any,
        media_scaled: np.ndarray,
        multipliers: np.ndarray,
        n_out_times: int,
        w_out_fn: Callable[[int, int], np.ndarray],
        total_draws: int,
        step: int,
        return_draws: bool,
    ) -> np.ndarray:
        """Stream posterior draws to evaluate media multipliers for one model stage."""
        import jax.numpy as jnp

        n_mult, n_media = multipliers.shape
        n_in_times = int(media_scaled.shape[1])
        hill_first = bool(ctx.model_spec.hill_before_adstock)
        max_lag = int(ctx.model_spec.max_lag)
        decay_spec = ctx.adstock_decay_spec.media

        sat_specs = _resolve_channel_specs(
            ctx.saturation_spec.media, n_media, _VALID_SATURATION
        )
        assert sat_specs is not None
        hill_idx = [i for i, s in enumerate(sat_specs) if s == "hill"]
        lin_idx = [i for i, s in enumerate(sat_specs) if s == "none"]

        safe_m, is_zero, is_nan = _sanitize_multipliers(multipliers)
        alpha_flat = _flat_param(dist_group, "alpha_m", total_draws, n_media)
        ec_pow_flat = (
            _flat_ec_pow_slope(
                dist_group, "ec_m", "slope_m", total_draws, n_media, hill_idx
            )
            if hill_idx
            else None
        )
        slope_flat = (
            _flat_param(dist_group, "slope_m", total_draws, n_media)[:, hill_idx]
            if hill_idx
            else None
        )

        out = np.zeros(
            (n_mult, total_draws, n_media) if return_draws else (n_mult, n_media),
            dtype=np.float64,
        )
        lin_base_sum = np.zeros(len(lin_idx), dtype=np.float64)
        hill_mean_fn, hill_draws_fn = _get_hill_kernels() if hill_idx else (None, None)

        for b0 in range(0, total_draws, step):
            b1 = min(b0 + step, total_draws)
            alpha_b = alpha_flat[b0:b1]
            w_out_b = w_out_fn(b0, b1)

            if hill_first:
                weights_b = np.asarray(
                    _compute_adstock_weights(
                        alpha_b,
                        max_lag=max_lag,
                        n_in_times=n_in_times,
                        decay_functions=decay_spec,
                    ),
                    dtype=np.float64,
                )
                w_eff = _adstock_adjoint_weights(w_out_b, weights_b, n_in_times)
                active_gt = np.any(w_eff != 0.0, axis=(0, 3))
                if not np.any(active_gt):
                    continue
                w_bnt = w_eff[:, active_gt, :]
                a_bnt = media_scaled[active_gt, :][None, :, :]
            else:
                a_eff = _forward_adstock(
                    media_scaled,
                    alpha_b,
                    max_lag=max_lag,
                    n_out_times=n_out_times,
                    decay_functions=decay_spec,
                )
                active_gt = np.any(w_out_b != 0.0, axis=(0, 3))
                if not np.any(active_gt):
                    continue
                w_bnt = w_out_b[:, active_gt, :]
                a_bnt = a_eff[:, active_gt, :]

            if lin_idx:
                lin_base_b = (w_bnt[:, :, lin_idx] * a_bnt[:, :, lin_idx]).sum(axis=1)
                if return_draws:
                    out[:, b0:b1, lin_idx] = (
                        safe_m[:, None, lin_idx] * lin_base_b[None, :, :]
                    )
                else:
                    lin_base_sum += lin_base_b.sum(axis=0)

            if hill_idx:
                assert ec_pow_flat is not None and slope_flat is not None
                slope_b = slope_flat[b0:b1]
                a_pow_s = jnp.asarray(
                    np.maximum(a_bnt[:, :, hill_idx], 0.0) ** slope_b[:, None, :],
                    dtype=jnp.float64,
                )
                ec_pow_s = jnp.asarray(ec_pow_flat[b0:b1], dtype=jnp.float64)
                w_hill = jnp.asarray(w_bnt[:, :, hill_idx], dtype=jnp.float64)

                for k0 in range(0, n_mult, _MULT_CHUNK):
                    k1 = min(k0 + _MULT_CHUNK, n_mult)
                    m_pow_s = jnp.asarray(
                        safe_m[k0:k1, :][:, hill_idx][:, None, :]
                        ** slope_b[None, :, :],
                        dtype=jnp.float64,
                    )
                    if return_draws:
                        assert hill_draws_fn is not None
                        out[k0:k1, b0:b1, hill_idx] = np.asarray(
                            hill_draws_fn(m_pow_s, a_pow_s, ec_pow_s, w_hill),
                            dtype=np.float64,
                        )
                    else:
                        assert hill_mean_fn is not None
                        out[k0:k1, hill_idx] += np.asarray(
                            hill_mean_fn(m_pow_s, a_pow_s, ec_pow_s, w_hill),
                            dtype=np.float64,
                        )

        if not return_draws:
            if lin_idx:
                out[:, lin_idx] = (
                    safe_m[:, lin_idx] * (lin_base_sum / total_draws)[None, :]
                )
            if hill_idx:
                out[:, hill_idx] /= total_draws

        return _apply_zero_and_nan(out, is_zero, is_nan, has_draw_axis=return_draws)

    def _eval_rf_multipliers(
        self,
        *,
        ctx: Any,
        dist_group: Any,
        inputs: Any,
        kpi_weight: np.ndarray,
        m_rf: np.ndarray,
        n_out_times: int,
        total_draws: int,
        step: int,
        return_draws: bool,
    ) -> np.ndarray:
        """Evaluate paid RF once at m=1.0 and scale linearly by reach multiplier."""
        n_rf = m_rf.shape[1]
        reach_scaled = np.asarray(
            ctx.rf_tensors.reach_transformer.forward(inputs.tensors.reach),
            dtype=np.float64,
        )
        freq = np.asarray(inputs.tensors.frequency, dtype=np.float64)
        n_geos, n_in_times, _ = reach_scaled.shape

        rf_sat = _resolve_channel_specs(ctx.saturation_spec.rf, n_rf, _VALID_SATURATION)
        assert rf_sat is not None
        hill_idx = [i for i, s in enumerate(rf_sat) if s == "hill"]

        alpha_flat = _flat_param(dist_group, "alpha_rf", total_draws, n_rf)
        beta_flat = _flat_param(dist_group, "beta_grf", total_draws, n_geos, n_rf)
        ec_pow_flat = (
            _flat_ec_pow_slope(
                dist_group, "ec_rf", "slope_rf", total_draws, n_rf, hill_idx
            )
            if hill_idx
            else None
        )
        slope_flat = (
            _flat_param(dist_group, "slope_rf", total_draws, n_rf)[:, hill_idx]
            if hill_idx
            else None
        )
        safe_m, is_zero, is_nan = _sanitize_multipliers(m_rf)

        rf_base = np.empty((total_draws, n_rf), dtype=np.float64)
        for b0 in range(0, total_draws, step):
            b1 = min(b0 + step, total_draws)
            sel_freq = np.broadcast_to(
                freq[None, :, :, :], (b1 - b0, n_geos, n_in_times, n_rf)
            ).copy()
            if hill_idx:
                assert ec_pow_flat is not None and slope_flat is not None
                f_h = np.maximum(freq[:, :, hill_idx], 0.0)
                slope_b = slope_flat[b0:b1]
                f_pow = f_h[None, :, :, :] ** slope_b[:, None, None, :]
                ec_pow = ec_pow_flat[b0:b1, None, None, :]
                sel_freq[:, :, :, hill_idx] = f_pow / (f_pow + ec_pow)

            rf_adstocked = _forward_adstock(
                reach_scaled[None, :, :, :] * sel_freq,
                alpha_flat[b0:b1],
                max_lag=ctx.model_spec.max_lag,
                n_out_times=n_out_times,
                decay_functions=ctx.adstock_decay_spec.rf,
            )
            rf_base[b0:b1] = np.einsum(
                "bgtc,bgc,gt->bc", rf_adstocked, beta_flat[b0:b1], kpi_weight
            )

        out = (
            safe_m[:, None, :] * rf_base[None, :, :]
            if return_draws
            else safe_m * rf_base.mean(axis=0)[None, :]
        )
        return _apply_zero_and_nan(out, is_zero, is_nan, has_draw_axis=return_draws)

    def _eval_full_funnel_indirect(
        self,
        *,
        filtered_stage2_data: Any | None,
        multipliers: np.ndarray,
        kpi_weight_2s: np.ndarray,
        dist_2s: Any,
        n_out_times: int,
        total_draws: int,
        step: int,
        use_posterior: bool,
        return_draws: bool,
        accumulator: np.ndarray,
    ) -> None:
        """Accumulate Stage-1 -> Stage-2 mediator indirect effects via exact adjoint."""
        from meridian import constants
        from meridian.analysis import tensors

        from google_meridian_mcp_server.meridian.full_funnel.analyzer import (
            _map_new_data_to_mediator,
        )

        ff_analyzer = self._analyzers.primary
        ctx_2s = self._mmm.model_context
        paid_2s = [str(c) for c in ctx_2s.input_data.get_all_paid_channels()]

        for med_name in ff_analyzer._mediators:
            med_mmm = ff_analyzer._mediator_models[med_name]
            ctx_1s = med_mmm.model_context
            dist_1s = _get_dist_group(med_mmm, use_posterior)

            mapped_1s = _map_new_data_to_mediator(filtered_stage2_data, ctx_2s, ctx_1s)
            inputs_1s = tensors.DataTensorsBuilder(ctx_1s).build_unscaled_inputs(
                new_data=mapped_1s, required_tensors_names=(constants.MEDIA,)
            )
            media_scaled_1s = np.asarray(
                ctx_1s.media_tensors.media_transformer.forward(inputs_1s.tensors.media),
                dtype=np.float64,
            )
            n_media_1s = int(ctx_1s.n_media_channels)
            paid_1s = [str(c) for c in ctx_1s.input_data.get_all_paid_channels()]
            s2_indices = [paid_2s.index(ch) for ch in paid_1s]

            scale_factor_g = np.asarray(
                ctx_2s.get_media_scaling_factor(med_name), dtype=np.float64
            )
            ch_params = ctx_2s.get_channel_parameters(med_name)
            alpha_med = np.asarray(
                dist_2s[f"alpha_{ch_params.prefix}"].values[..., ch_params.index],
                dtype=np.float64,
            ).reshape(total_draws)
            beta_g_med = np.asarray(
                dist_2s[f"beta_g{ch_params.prefix}"].values[..., ch_params.index],
                dtype=np.float64,
            ).reshape(total_draws, ctx_2s.n_geos)
            beta_gm_1s = _flat_param(
                dist_1s, "beta_gm", total_draws, ctx_1s.n_geos, n_media_1s
            )

            pop_1s = np.asarray(ctx_1s.population, dtype=np.float64)
            stdev_1s = float(np.asarray(ctx_1s.kpi_transformer.population_scaled_stdev))
            stage1_scale = ((pop_1s * stdev_1s) / scale_factor_g)[None, :, None, None]

            def _w_indirect_batch(
                b0: int,
                b1: int,
                *,
                _alpha_med: np.ndarray = alpha_med,
                _beta_g_med: np.ndarray = beta_g_med,
                _beta_gm_1s: np.ndarray = beta_gm_1s,
                _decay: Any = ch_params.decay_spec,
                _s1_scale: np.ndarray = stage1_scale,
            ) -> np.ndarray:
                w_med_out = (
                    kpi_weight_2s[None, :, :, None] * _beta_g_med[b0:b1, :, None, None]
                )
                med_weights = np.asarray(
                    _compute_adstock_weights(
                        _alpha_med[b0:b1, None],
                        max_lag=ctx_2s.model_spec.max_lag,
                        n_in_times=n_out_times,
                        decay_functions=_decay,
                    ),
                    dtype=np.float64,
                )
                w_med_in = _adstock_adjoint_weights(
                    w_med_out, med_weights, n_in_times=n_out_times
                )
                return w_med_in * _s1_scale * _beta_gm_1s[b0:b1, :, None, :]

            accumulator[..., s2_indices] += self._eval_media_stage_multipliers(
                ctx=ctx_1s,
                dist_group=dist_1s,
                media_scaled=media_scaled_1s,
                multipliers=multipliers[:, s2_indices],
                n_out_times=n_out_times,
                w_out_fn=_w_indirect_batch,
                total_draws=total_draws,
                step=step,
                return_draws=return_draws,
            )
