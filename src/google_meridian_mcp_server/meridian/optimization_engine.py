"""Fast optimization engine with fused grid/response-curve pass and LRU grid cache."""

from __future__ import annotations

import dataclasses
from collections import OrderedDict
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
import xarray as xr

if TYPE_CHECKING:
    from google_meridian_mcp_server.meridian.counterfactual_engine import (
        CounterfactualEngine,
    )
    from google_meridian_mcp_server.meridian.loaded_model import AnalyzerSet
    from google_meridian_mcp_server.meridian.metadata import ModelMetadataInspector


def _best_effort(fn: Callable[[], Any]) -> Any:
    try:
        return fn()
    except Exception:  # noqa: BLE001 - response curves are best-effort enrichment
        return None


def _wrap_rc(
    channels: Any,
    rc_mult_1d: np.ndarray,
    hist_spend: np.ndarray,
    rc_inc: np.ndarray,
    conf: float,
) -> xr.Dataset:
    from meridian import constants as c

    rc = np.array(rc_inc, dtype=np.float64, copy=True)
    rc[rc_mult_1d == 0.0, :] = 0.0
    return xr.Dataset(
        data_vars={
            c.SPEND: (
                [c.SPEND_MULTIPLIER, c.CHANNEL],
                np.outer(rc_mult_1d, hist_spend),
            ),
            c.INCREMENTAL_OUTCOME: (
                [c.SPEND_MULTIPLIER, c.CHANNEL, c.METRIC],
                rc[:, :, None],
            ),
        },
        coords={
            c.CHANNEL: channels,
            c.METRIC: [c.MEAN],
            c.SPEND_MULTIPLIER: rc_mult_1d,
        },
        attrs={c.CONFIDENCE_LEVEL: conf},
    )


def _rc_multipliers(
    n_paid: int,
    spend: np.ndarray,
    hist_spend: np.ndarray,
    round_factor: int,
    sc_lo: Any,
    sc_hi: Any,
) -> tuple[np.ndarray, np.ndarray]:
    from meridian import constants as c
    from meridian.analysis import optimizer as opt_mod

    rounded = np.round(spend, round_factor).astype(int)
    ratio = np.divide(
        rounded, hist_spend, out=np.zeros_like(hist_spend, float), where=hist_spend != 0
    )
    _, ub = opt_mod._get_spend_bounds(n_paid, sc_lo, sc_hi)
    ub_scaled = (ub.repeat(n_paid) if len(ub) == 1 else ub) * ratio
    limit = max(float(np.max(ub_scaled)) + c.SPEND_CONSTRAINT_PADDING, 2.0)
    m1 = np.arange(0, limit, c.RESPONSE_CURVE_STEP_SIZE)
    return m1, np.broadcast_to(m1[:, None], (len(m1), n_paid)).copy()


def _spend_and_mult_grids(
    hist_spend: np.ndarray, lb: np.ndarray, ub: np.ndarray, step: int
) -> tuple[np.ndarray, np.ndarray]:
    n_paid = len(hist_spend)
    n_rows = int((np.max(np.subtract(ub, lb)) // step) + 1)
    sg = np.full((n_rows, n_paid), np.nan, dtype=np.float64)
    for i in range(n_paid):
        col = np.arange(lb[i], ub[i] + step, step)
        sg[: len(col), i] = col
    base = np.divide(
        sg, hist_spend, out=np.zeros_like(sg, float), where=hist_spend != 0
    )
    return sg, np.where(np.isnan(sg), np.nan, base)


@dataclasses.dataclass(frozen=True)
class OptimizationRunOutput:
    """Output of an OptimizationEngine run, matching OptimizationResults fields."""

    nonoptimized_data: xr.Dataset
    optimized_data: xr.Dataset
    response_curves: xr.Dataset | None
    optimization_grid: Any
    new_data: Any | None


class OptimizationEngine:
    """Runs budget optimization via CounterfactualEngine with an LRU grid cache."""

    def __init__(
        self,
        mmm: Any,
        analyzers: AnalyzerSet,
        metadata: ModelMetadataInspector,
        counterfactuals: CounterfactualEngine,
        *,
        max_cached_grids: int = 8,
    ) -> None:
        self._mmm = mmm
        self._analyzers = analyzers
        self._metadata = metadata
        self._counterfactuals = counterfactuals
        self._max_cached_grids = max_cached_grids
        self._grid_cache: OrderedDict[
            tuple[Any, ...], tuple[Any, np.ndarray | None]
        ] = OrderedDict()

    def _lookup(
        self, key: tuple[Any, ...], lb: np.ndarray, ub: np.ndarray
    ) -> tuple[Any, np.ndarray | None] | None:
        if key not in self._grid_cache:
            return None
        grid, opt_freq_np = self._grid_cache[key]
        try:
            grid.check_optimization_bounds(lower_bound=lb, upper_bound=ub)
        except ValueError:
            return None
        self._grid_cache.move_to_end(key)
        return grid, opt_freq_np

    def _store(
        self, key: tuple[Any, ...], grid: Any, opt_freq_np: np.ndarray | None
    ) -> None:
        if self._max_cached_grids <= 0:
            return
        self._grid_cache[key] = (grid, opt_freq_np)
        self._grid_cache.move_to_end(key)
        while len(self._grid_cache) > self._max_cached_grids:
            self._grid_cache.popitem(last=False)

    def run(
        self, kwargs: dict[str, Any], *, enrich_curves: bool = True
    ) -> OptimizationRunOutput:
        from meridian import backend
        from meridian import constants as c
        from meridian.analysis import optimizer as opt_mod
        from meridian.analysis import tensors

        raw_new = kwargs.get("new_data")
        use_post = kwargs.get("use_posterior", True)
        analyzer = self._analyzers.primary
        opt = opt_mod.BudgetOptimizer(self._mmm, analyzer=analyzer)
        has_cp = getattr(analyzer, "_has_changepoints", False)
        if (
            not self._counterfactuals.supports_fast_path(
                new_data=raw_new, use_posterior=use_post
            )
            or (isinstance(has_cp, bool) and has_cp)
            or self._metadata.has_changepoints()
            or kwargs.get("changepoint_effect") is not None
            or kwargs.get("optimization_grid") is not None
        ):
            res = opt.optimize(**kwargs)
            rc = _best_effort(res.get_response_curves) if enrich_curves else None
            return OptimizationRunOutput(
                res.nonoptimized_data,
                res.optimized_data,
                rc,
                res.optimization_grid,
                res.new_data,
            )

        sel_geos = kwargs.get("selected_geos")
        start, end = kwargs.get("start_date"), kwargs.get("end_date")
        if kwargs.get("selected_times") is not None:
            ds, de = kwargs["selected_times"]
            start, end = start or ds, end or de
        fixed = kwargs.get("fixed_budget", True)
        budget = kwargs.get("budget")
        pct = kwargs.get("pct_of_spend")
        t_roi, t_mroi = kwargs.get("target_roi"), kwargs.get("target_mroi")
        gtol = kwargs.get("gtol", 0.0001)
        use_opt_f = kwargs.get("use_optimal_frequency", True)
        max_f = kwargs.get("max_frequency")
        conf = kwargs.get("confidence_level", c.DEFAULT_CONFIDENCE_LEVEL)
        bs = kwargs.get("batch_size", c.DEFAULT_BATCH_SIZE)

        opt._validate_model_fit(use_post)
        opt_mod._validate_budget(fixed, budget, t_roi, t_mroi)
        if sel_geos is not None and not sel_geos:
            raise ValueError("`selected_geos` must not be empty.")

        use_kpi = analyzer._use_kpi(kwargs.get("use_kpi", False))
        eff_max_f = max_f if use_opt_f else None
        def_c = (
            c.SPEND_CONSTRAINT_DEFAULT_FIXED_BUDGET
            if fixed
            else c.SPEND_CONSTRAINT_DEFAULT_FLEXIBLE_BUDGET
        )
        sc_lo = (
            def_c
            if kwargs.get("spend_constraint_lower") is None
            else kwargs["spend_constraint_lower"]
        )
        sc_hi = (
            def_c
            if kwargs.get("spend_constraint_upper") is None
            else kwargs["spend_constraint_upper"]
        )

        ctx = analyzer.model_context
        is_hist = raw_new is None
        new_data = raw_new if raw_new is not None else tensors.DataTensors()
        filled = new_data.validate_and_fill_missing_data(
            required_tensors_names=c.PERFORMANCE_DATA + (c.TIME,), model_context=ctx
        )
        sel_times = opt_mod._expand_selected_times(ctx, start, end, filled)
        hist_spend = np.asarray(
            analyzer.get_aggregated_spend(
                new_data=filled.filter_fields(c.PAID_CHANNELS + c.SPEND_DATA),
                selected_geos=sel_geos,
                selected_times=sel_times,
                include_media=ctx.n_media_channels > 0,
                include_rf=ctx.n_rf_channels > 0,
            ).data,
            dtype=np.float64,
        )
        channels = ctx.input_data.get_all_paid_channels()
        n_paid = len(channels)
        eff_budget = budget or float(np.sum(hist_spend))
        valid_pct = opt_mod._validate_pct_of_spend(n_paid, hist_spend, pct)
        spend = eff_budget * valid_pct
        rf = opt_mod.get_round_factor(eff_budget, gtol)
        lb, ub = opt_mod.get_optimization_bounds(n_paid, spend, rf, sc_lo, sc_hi)

        rc_m1, rc_m2 = (
            _rc_multipliers(n_paid, spend, hist_spend, rf, sc_lo, sc_hi)
            if enrich_curves
            else (None, None)
        )
        key = (
            use_kpi,
            use_post,
            tuple(sorted(sel_geos)) if sel_geos else None,
            tuple(sel_times) if sel_times is not None else None,
            rf,
            use_opt_f,
            eff_max_f,
        )
        paid = filled.filter_fields(c.PAID_DATA + (c.TIME,))
        hit = self._lookup(key, lb, ub) if is_hist else None
        ev_kw: dict[str, Any] = dict(
            selected_geos=sel_geos,
            selected_times=sel_times,
            use_posterior=use_post,
            use_kpi=use_kpi,
            return_draws=False,
            batch_size=bs,
        )

        rc_ds: xr.Dataset | None = None
        if hit is not None:
            grid, opt_f_np = hit
            if enrich_curves:
                assert rc_m1 is not None and rc_m2 is not None
                rc_ds = _best_effort(
                    lambda: _wrap_rc(
                        channels,
                        rc_m1,
                        hist_spend,
                        self._counterfactuals.evaluate_multipliers(
                            paid, rc_m2, optimal_frequency=opt_f_np, **ev_kw
                        ),
                        conf,
                    )
                )
        else:
            if ctx.n_rf_channels > 0 and use_opt_f:
                opt_f_np, _ = self._counterfactuals.evaluate_optimal_frequency(
                    filled,
                    selected_geos=sel_geos,
                    selected_times=sel_times,
                    use_posterior=use_post,
                    use_kpi=use_kpi,
                    max_frequency=eff_max_f,
                    confidence_level=conf,
                    return_grid=False,
                )
                opt_f_t = backend.to_tensor(opt_f_np, dtype=backend.float_dtype)
            else:
                opt_f_np, opt_f_t = None, None
            step = int(10 ** (-rf))
            sg, mg = _spend_and_mult_grids(hist_spend, lb, ub, step)
            if enrich_curves:
                assert rc_m1 is not None and rc_m2 is not None
                comb = self._counterfactuals.evaluate_multipliers(
                    paid,
                    np.vstack([mg, rc_m2]),
                    optimal_frequency=opt_f_np,
                    **ev_kw,
                )
                inc_g, rc_inc = comb[: sg.shape[0]].copy(), comb[sg.shape[0] :]
                rc_ds = _best_effort(
                    lambda: _wrap_rc(channels, rc_m1, hist_spend, rc_inc, conf)
                )
            else:
                inc_g = self._counterfactuals.evaluate_multipliers(
                    paid, mg, optimal_frequency=opt_f_np, **ev_kw
                )
            if ctx.n_rf_channels > 0:
                inc_g = backend.stabilize_rf_roi_grid(sg, inc_g, ctx.n_rf_channels)
            grid = opt_mod.OptimizationGrid(
                _grid_dataset=opt._create_grid_dataset(sg, step, inc_g),
                historical_spend=hist_spend,
                use_kpi=use_kpi,
                use_posterior=use_post,
                use_optimal_frequency=use_opt_f,
                max_frequency=eff_max_f,
                start_date=start,
                end_date=end,
                gtol=gtol,
                round_factor=rf,
                optimal_frequency=opt_f_t,
                selected_geos=sel_geos,
                selected_times=sel_times,
            )
            if is_hist:
                self._store(key, grid, opt_f_np)

        if fixed:
            scenario: Any = opt_mod.FixedBudgetScenario(total_budget=budget)
        elif t_roi is not None:
            scenario = opt_mod.FlexibleBudgetScenario(c.ROI, t_roi)
        else:
            scenario = opt_mod.FlexibleBudgetScenario(c.MROI, t_mroi)
        spend_ds = grid.optimize(scenario, pct, sc_lo, sc_hi)
        use_hb = budget is None or bool(
            np.isclose(budget, np.sum(grid.historical_spend))
        )
        ds_kw: dict[str, Any] = dict(
            new_data=new_data.filter_fields(c.PAID_DATA + (c.TIME,)),
            use_posterior=use_post,
            use_kpi=use_kpi,
            hist_spend=grid.historical_spend,
            selected_geos=sel_geos,
            start_date=start,
            end_date=end,
            confidence_level=conf,
            batch_size=bs,
            use_historical_budget=use_hb,
        )
        nonopt = opt._create_budget_dataset(spend=spend_ds.non_optimized, **ds_kw)
        attrs: dict[str, Any] = {c.FIXED_BUDGET: fixed}
        if t_roi is not None:
            attrs[c.TARGET_ROI] = t_roi
        elif t_mroi is not None:
            attrs[c.TARGET_MROI] = t_mroi
        opt_ds = opt._create_budget_dataset(
            spend=spend_ds.optimized,
            optimal_frequency=grid.optimal_frequency,
            attrs=attrs,
            **ds_kw,
        )
        if not fixed:
            opt_mod._raise_warning_if_target_constraints_not_met(t_roi, t_mroi, opt_ds)
        return OptimizationRunOutput(nonopt, opt_ds, rc_ds, grid, new_data)
