"""Service layer for grouped analysis operations.

Task 10: routes every public method through a subprocess ``runner`` (a
``SyncSubprocessExecutor``) instead of calling the Meridian facade/catalog
in-process. Only PURE validation stays here (output_type membership,
dataset-selection normalization/validation, filter normalization, result
caching, and the pure ``get_model_overview`` decoration). Model-dependent
validation (revenue/RF/geo guards) and the actual facade calls now live
worker-side in ``execution/analysis_ops.py``.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

from google_meridian_mcp_server.domain.applicability import Key, insert_note, narrow
from google_meridian_mcp_server.domain.errors import (
    DatasetNotAvailableError,
    InvalidOutputTypeError,
)
from google_meridian_mcp_server.domain.filters import (
    CHANNEL_SUMMARY_TYPE_ORDER,
    CHANNEL_SUMMARY_TYPES,
    CONTRIBUTION_TYPE_ORDER,
    CONTRIBUTION_TYPES,
    FUNNEL_BREAKDOWN_TYPE_ORDER,
    FUNNEL_BREAKDOWN_TYPES,
    RESPONSE_CURVE_TYPE_ORDER,
    RESPONSE_CURVE_TYPES,
    RESPONSE_DYNAMICS_TYPE_ORDER,
    RESPONSE_DYNAMICS_TYPES,
    REVENUE_ONLY_CHANNEL_SUMMARY_TYPES,
    TRAINING_DATASETS,
    AnalysisFilters,
    normalize_filters,
)
from google_meridian_mcp_server.persistence.cache import ResultCache
from google_meridian_mcp_server.services.model_catalog_service import (
    lookup_catalog_entry,
)

log = logging.getLogger(__name__)


class AnalysisService:
    """Orchestrates grouped analysis queries via the subprocess runner.

    Pure validation (output_type membership, dataset selection) and result
    caching happen here without spawning a worker. Model-dependent guards
    and the actual Meridian facade calls happen worker-side.
    """

    def __init__(
        self,
        runner: Any,
        result_cache: ResultCache | None = None,
        discovery: Any | None = None,
    ) -> None:
        self._runner = runner
        self._cache = result_cache
        self._discovery = discovery

    @staticmethod
    def _filter_key(filters: AnalysisFilters) -> dict[str, Any]:
        return filters.model_dump(mode="json")

    def _narrowed(
        self,
        filters: AnalysisFilters | dict | None,
        key: Key,
        extra: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, str]]:
        """Build the worker payload from filters this key can actually honor.

        Narrowing happens BEFORE ``_filter_key`` so the cache key and the
        worker payload are both honest, and two requests differing only in
        an inapplicable filter share one cache entry.
        """
        effective, ignored = narrow(normalize_filters(filters), key)
        params: dict[str, Any] = dict(extra or {})
        params["filters"] = self._filter_key(effective)
        return params, ignored

    @staticmethod
    def _normalize_dataset_selection(
        model_id: str, dataset: str | Sequence[str]
    ) -> list[str]:
        if isinstance(dataset, str):
            normalized = [dataset]
        else:
            normalized = []
            for value in dataset:
                if value not in normalized:
                    normalized.append(value)

        if not normalized:
            raise DatasetNotAvailableError(model_id, "")

        invalid_datasets = [
            value for value in normalized if value not in TRAINING_DATASETS
        ]
        if invalid_datasets:
            raise DatasetNotAvailableError(model_id, invalid_datasets[0])

        return normalized

    async def _cached(
        self,
        name: str,
        model_id: str,
        params: dict[str, Any],
    ) -> dict[str, Any]:
        """Cache and dispatch under one name.

        ``name`` doubles as both the cache namespace and the runner
        operation, so the tool name is spelled once at the call site
        instead of three times. Every filter-taking call site passes
        ``key[0]``; ``get_model_overview`` has no key tuple and passes its
        literal directly.
        """
        cache_params = params
        entry = None
        if self._discovery is not None:
            entry = await lookup_catalog_entry(self._discovery, model_id)
            # Cache key only -- the worker never needs the version.
            cache_params = {**params, "model_version": entry.model_version}
        if self._cache:
            hit = self._cache.get(name, model_id, cache_params)
            if hit is not None:
                log.debug("Cache hit: %s / %s", name, model_id)
                return hit

        if entry is not None:
            result = await self._runner.run(name, model_id, params, catalog_entry=entry)
        else:
            result = await self._runner.run(name, model_id, params)

        if self._cache:
            self._cache.put(name, model_id, cache_params, result)
        return result

    async def get_training_data(
        self,
        model_id: str,
        dataset: str | Sequence[str],
        filters: AnalysisFilters | dict | None,
    ) -> dict[str, Any]:
        normalized_filters = normalize_filters(filters)
        datasets = self._normalize_dataset_selection(model_id, dataset)
        key = ("get_training_data", None)
        params, ignored = self._narrowed(
            normalized_filters, key, {"datasets": datasets}
        )
        result = await self._cached(key[0], model_id, params)
        return insert_note(result, key, ignored)

    async def get_channel_data(
        self, model_id: str, filters: AnalysisFilters | dict | None
    ) -> dict[str, Any]:
        key = ("get_channel_data", None)
        params, ignored = self._narrowed(filters, key)
        result = await self._cached(key[0], model_id, params)
        return insert_note(result, key, ignored)

    async def get_model_overview(self, model_id: str) -> dict[str, Any]:
        raw = await self._cached("get_model_overview", model_id, {})
        return self._decorate_overview(model_id, raw)

    @classmethod
    def _decorate_overview(
        cls, model_id: str, raw_overview: dict[str, Any]
    ) -> dict[str, Any]:
        overview = dict(raw_overview)

        has_revenue = overview.get("has_revenue_per_kpi", False)
        has_changepoints = bool(overview.get("has_changepoints", False))
        channel_summary_types = [
            output_type
            for output_type in CHANNEL_SUMMARY_TYPE_ORDER
            if (has_revenue or output_type not in REVENUE_ONLY_CHANNEL_SUMMARY_TYPES)
            and (
                has_changepoints
                or output_type not in {"roi_over_time", "cpik_over_time"}
            )
        ]
        if has_changepoints:
            if has_revenue and "roi_over_time" not in channel_summary_types:
                channel_summary_types.append("roi_over_time")
            if "cpik_over_time" not in channel_summary_types:
                channel_summary_types.append("cpik_over_time")

        run_optimization_options: dict[str, Any] = {
            "channels": overview.get("media_channels", [])
            + overview.get("rf_channels", []),
            "geos": overview.get("geo_names", []),
            "use_kpi_togglable": overview.get("has_revenue_per_kpi", False),
            "scenarios": ["fixed_budget", "target_roas", "target_mroas"],
            "has_changepoints": has_changepoints,
        }
        if has_changepoints:
            run_optimization_options["changepoint_channels"] = list(
                (overview.get("changepoints") or {}).keys()
            )
            run_optimization_options["changepoint_effects"] = [
                "latest",
                "history",
                "interval",
                "intervals",
            ]

        overview["available_tool_options"] = {
            "get_training_data": {
                "dataset": overview["available_training_datasets"],
            },
            "get_channel_summary": {
                "output_type": channel_summary_types,
            },
            "get_contribution": {
                "output_type": list(CONTRIBUTION_TYPE_ORDER),
            },
            "get_adstock_decay": {
                "output_type": list(RESPONSE_DYNAMICS_TYPE_ORDER),
            },
            "get_response_curves": {
                "output_type": list(RESPONSE_CURVE_TYPE_ORDER),
            },
            "get_channel_data": {},
            "get_model_fit": {},
            "get_spend_scenario": {
                "channel": overview.get("media_channels", [])
                + overview.get("rf_channels", []),
            },
            "run_optimization": run_optimization_options,
        }
        if overview.get("rf_channels"):
            overview["available_tool_options"]["get_reach_frequency"] = {}
        if overview.get("funnel") == "full_funnel":
            mediators = [m["name"] for m in overview["full_funnel"]["mediators"]]
            overview["available_tool_options"]["get_funnel_breakdown"] = {
                "output_type": list(FUNNEL_BREAKDOWN_TYPE_ORDER),
                "channels": overview.get("media_channels", [])
                + overview.get("rf_channels", [])
                + mediators,
                "mediators": mediators,
            }
        return {"model_id": model_id, **overview}

    async def get_channel_summary(
        self,
        model_id: str,
        output_type: str,
        filters: AnalysisFilters | dict | None,
    ) -> dict[str, Any]:
        if output_type not in CHANNEL_SUMMARY_TYPES:
            raise InvalidOutputTypeError(output_type, sorted(CHANNEL_SUMMARY_TYPES))
        key = ("get_channel_summary", output_type)
        params, ignored = self._narrowed(filters, key, {"output_type": output_type})
        result = await self._cached(key[0], model_id, params)
        return insert_note(result, key, ignored)

    async def get_contribution(
        self,
        model_id: str,
        output_type: str,
        filters: AnalysisFilters | dict | None,
    ) -> dict[str, Any]:
        if output_type not in CONTRIBUTION_TYPES:
            raise InvalidOutputTypeError(output_type, sorted(CONTRIBUTION_TYPES))
        key = ("get_contribution", output_type)
        params, ignored = self._narrowed(filters, key, {"output_type": output_type})
        result = await self._cached(key[0], model_id, params)
        return insert_note(result, key, ignored)

    async def get_adstock_decay(
        self,
        model_id: str,
        output_type: str,
        filters: AnalysisFilters | dict | None,
    ) -> dict[str, Any]:
        if output_type not in RESPONSE_DYNAMICS_TYPES:
            raise InvalidOutputTypeError(output_type, sorted(RESPONSE_DYNAMICS_TYPES))
        key = ("get_adstock_decay", output_type)
        params, ignored = self._narrowed(filters, key, {"output_type": output_type})
        result = await self._cached(key[0], model_id, params)
        return insert_note(result, key, ignored)

    async def get_response_curves(
        self,
        model_id: str,
        output_type: str,
        filters: AnalysisFilters | dict | None,
    ) -> dict[str, Any]:
        if output_type not in RESPONSE_CURVE_TYPES:
            raise InvalidOutputTypeError(output_type, sorted(RESPONSE_CURVE_TYPES))
        key = ("get_response_curves", output_type)
        params, ignored = self._narrowed(filters, key, {"output_type": output_type})
        result = await self._cached(key[0], model_id, params)
        return insert_note(result, key, ignored)

    async def get_funnel_breakdown(
        self,
        model_id: str,
        output_type: str,
        filters: AnalysisFilters | dict | None,
    ) -> dict[str, Any]:
        if output_type not in FUNNEL_BREAKDOWN_TYPES:
            raise InvalidOutputTypeError(output_type, sorted(FUNNEL_BREAKDOWN_TYPES))
        key = ("get_funnel_breakdown", output_type)
        params, ignored = self._narrowed(filters, key, {"output_type": output_type})
        result = await self._cached(key[0], model_id, params)
        return insert_note(result, key, ignored)

    async def get_reach_frequency(
        self, model_id: str, filters: AnalysisFilters | dict | None
    ) -> dict[str, Any]:
        key = ("get_reach_frequency", None)
        params, ignored = self._narrowed(filters, key)
        result = await self._cached(key[0], model_id, params)
        return insert_note(result, key, ignored)

    async def get_model_fit(
        self, model_id: str, filters: AnalysisFilters | dict | None
    ) -> dict[str, Any]:
        key = ("get_model_fit", None)
        params, ignored = self._narrowed(filters, key)
        result = await self._cached(key[0], model_id, params)
        return insert_note(result, key, ignored)

    async def get_spend_scenario(
        self,
        model_id: str,
        channel: str,
        spend_increase: float,
        base_spend: float | None,
        filters: AnalysisFilters | dict | None,
    ) -> dict[str, Any]:
        key = ("get_spend_scenario", None)
        params, ignored = self._narrowed(
            filters,
            key,
            {
                "channel": channel,
                "spend_increase": spend_increase,
                "base_spend": base_spend,
            },
        )
        result = await self._cached(key[0], model_id, params)
        return insert_note(result, key, ignored)
