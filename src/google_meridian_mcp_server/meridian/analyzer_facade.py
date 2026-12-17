"""Thin delegation facade over LoadedModel analysis engines."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, Sequence
from typing import Any

import xarray as xr

from google_meridian_mcp_server.domain.filters import AnalysisFilters
from google_meridian_mcp_server.meridian.dataset_mapper import dataset_to_records
from google_meridian_mcp_server.meridian.full_funnel.decomposition import FunnelSplit
from google_meridian_mcp_server.meridian.interrogator import MeridianInterrogator
from google_meridian_mcp_server.meridian.loaded_model import LoadedModel
from google_meridian_mcp_server.meridian.response_curve_engine import (
    ResponseCurveEngine,
    StaticDynamicsCache,
)
from google_meridian_mcp_server.meridian.summary_engine import PosteriorSummaryEngine

_MAX_MEMOIZED_SPLITS = 16


class AnalyzerFacade(MeridianInterrogator):
    """Thin delegation facade over ``LoadedModel`` summary, curve, and dynamics engines."""

    def __init__(
        self,
        mmm: LoadedModel | Any,
        mediators: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(mmm, mediators)
        if self._loaded is not None:
            self._summaries = self._loaded.summaries
            self._curves = self._loaded.curves
            self._dynamics = self._loaded.dynamics
        else:
            self._summaries = PosteriorSummaryEngine(
                self._mmm, self._analyzers, self._metadata
            )
            self._curves = ResponseCurveEngine(
                self._mmm, self._analyzers, self._metadata
            )
            self._dynamics = StaticDynamicsCache(self._analyzers, self._metadata)
        self._funnel_split_memo: OrderedDict[tuple[Any, ...], FunnelSplit] = (
            OrderedDict()
        )

    def _ensure_summaries(self) -> PosteriorSummaryEngine:
        summaries = getattr(self, "_summaries", None)
        if summaries is None:
            summaries = PosteriorSummaryEngine(
                self._mmm, self._ensure_analyzers(), self._ensure_metadata()
            )
            self._summaries = summaries
        return summaries

    def _ensure_curves(self) -> ResponseCurveEngine:
        curves = getattr(self, "_curves", None)
        if curves is None:
            curves = ResponseCurveEngine(
                self._mmm, self._ensure_analyzers(), self._ensure_metadata()
            )
            self._curves = curves
        return curves

    def _ensure_dynamics(self) -> StaticDynamicsCache:
        dynamics = getattr(self, "_dynamics", None)
        if dynamics is None:
            dynamics = StaticDynamicsCache(
                self._ensure_analyzers(), self._ensure_metadata()
            )
            self._dynamics = dynamics
        return dynamics

    # -- Shared filter helpers --------------------------------------------------

    def _expand_selected_times(self, filters: AnalysisFilters) -> list[str] | None:
        if filters.start_date is None and filters.end_date is None:
            return None
        return self._mmm.expand_selected_time_dims(
            filters.start_date.isoformat() if filters.start_date else None,
            filters.end_date.isoformat() if filters.end_date else None,
        )

    @staticmethod
    def _selected_geos(filters: AnalysisFilters) -> list[str] | None:
        return list(filters.geos) or None

    def _split_times(self, filters: AnalysisFilters) -> list[str]:
        """Time labels a non-aggregated funnel split is indexed by."""
        selected = self._expand_selected_times(filters)
        return list(self.get_time_values() if selected is None else selected)

    def _funnel_split(
        self, filters: AnalysisFilters, *, aggregate_times: bool
    ) -> FunnelSplit:
        """Posterior-mean direct / indirect / rest split for this filter slice."""
        use_kpi = self.resolve_use_kpi(filters)
        selected_times = self._expand_selected_times(filters)
        key = (
            use_kpi,
            tuple(filters.geos),
            tuple(selected_times) if selected_times is not None else None,
            aggregate_times,
        )
        memo = getattr(self, "_funnel_split_memo", None)
        if memo is None:
            memo = OrderedDict()
            self._funnel_split_memo = memo
        if key in memo:
            memo.move_to_end(key)
            return memo[key]
        split = self._ensure_summaries().funnel_split(
            filters, aggregate_times=aggregate_times
        )
        memo[key] = split
        memo.move_to_end(key)
        while len(memo) > _MAX_MEMOIZED_SPLITS:
            memo.popitem(last=False)
        return split

    def _with_paid_split(
        self, ds: xr.Dataset, filters: AnalysisFilters, *, include_roi: bool
    ) -> xr.Dataset:
        """Delegate full-funnel paid direct/indirect split to PosteriorSummaryEngine."""
        return self._ensure_summaries().with_paid_split(
            ds, filters, include_roi=include_roi
        )

    # -- Channel summary methods ------------------------------------------------

    def get_paid_summary_metrics(self, filters: AnalysisFilters) -> list[dict]:
        return dataset_to_records(self._ensure_summaries().paid_summary_df(filters))

    def get_baseline_summary_metrics(self, filters: AnalysisFilters) -> list[dict]:
        return dataset_to_records(self._ensure_summaries().baseline_summary_df(filters))

    def get_roi(self, filters: AnalysisFilters) -> list[dict]:
        return dataset_to_records(self._ensure_summaries().roi_df(filters))

    def get_cpik(self, filters: AnalysisFilters) -> list[dict]:
        return dataset_to_records(self._ensure_summaries().cpik_df(filters))

    def get_marginal_roi(self, filters: AnalysisFilters) -> list[dict]:
        return dataset_to_records(self._ensure_summaries().marginal_roi_df(filters))

    def get_marginal_cpik(self, filters: AnalysisFilters) -> list[dict]:
        return dataset_to_records(self._ensure_summaries().marginal_cpik_df(filters))

    def get_roi_over_time(self, filters: AnalysisFilters) -> list[dict]:
        return dataset_to_records(self._ensure_summaries().roi_over_time_df(filters))

    def get_cpik_over_time(self, filters: AnalysisFilters) -> list[dict]:
        return dataset_to_records(self._ensure_summaries().cpik_over_time_df(filters))

    # -- Contribution methods ---------------------------------------------------

    def get_contribution_metrics(self, filters: AnalysisFilters) -> list[dict]:
        return dataset_to_records(
            self._ensure_summaries().contribution_metrics(
                filters, aggregate_times=filters.aggregate_times
            )
        )

    def get_contribution_metrics_by_time(self, filters: AnalysisFilters) -> list[dict]:
        return dataset_to_records(
            self._ensure_summaries().contribution_metrics(
                filters, aggregate_times=False
            )
        )

    # -- Response dynamics methods ----------------------------------------------

    def get_adstock_decay(self, filters: AnalysisFilters) -> list[dict]:
        return dataset_to_records(self._ensure_dynamics().adstock_decay(filters))

    def get_alpha_summary(self, filters: AnalysisFilters) -> list[dict]:
        return self._ensure_dynamics().alpha_summary(filters)

    # -- Response curves & spend scenario methods -------------------------------

    def resolve_base_spend(self, channel: str, filters: AnalysisFilters) -> float:
        """Historical average spend per time unit for ``channel`` over the slice."""
        return self._ensure_curves().resolve_base_spend(channel, filters)

    def spend_response(
        self, channel: str, spend_points: Sequence[float], filters: AnalysisFilters
    ) -> list[dict]:
        """Outcome ``(mean, ci_lo, ci_hi)`` at each spend point."""
        return self._ensure_curves().spend_response(channel, spend_points, filters)

    def get_response_curves(self, filters: AnalysisFilters) -> list[dict]:
        return dataset_to_records(self._ensure_curves().response_curves(filters))

    def get_response_curve_summary(self, filters: AnalysisFilters) -> list[dict]:
        return dataset_to_records(self._ensure_curves().response_curve_summary(filters))

    # -- Full-funnel breakdown methods ------------------------------------------

    def get_funnel_channel_breakdown(self, filters: AnalysisFilters) -> list[dict]:
        return dataset_to_records(
            self._ensure_summaries().funnel_channel_breakdown_df(filters)
        )

    def get_funnel_mediator_lift(self, filters: AnalysisFilters) -> list[dict]:
        return self._ensure_dynamics().mediator_lift(filters)

    # -- Reach & frequency methods ----------------------------------------------

    def get_reach_frequency(self, filters: AnalysisFilters) -> list[dict]:
        return dataset_to_records(self._ensure_dynamics().reach_frequency(filters))

    # -- Model fit methods ------------------------------------------------------

    def get_model_fit(self, filters: AnalysisFilters) -> list[dict]:
        return dataset_to_records(self._ensure_summaries().model_fit(filters))
