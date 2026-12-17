"""Worker-side Meridian op dispatch (imported only inside worker subprocesses).

Each op below is the MODEL-DEPENDENT HALF of the corresponding
``AnalysisService`` method (or ``OptimizationService`` submit-time
validation, for ``preflight_optimization``): the pre-cache model
validation guards, the ``LoadedModel`` engine call, and result shaping.
The PURE half (cache lookups, ``available_tool_options`` decoration,
compute-tier scoring) stays server-side and is layered back on by the caller.

Filters always arrive from the server as a plain dict (JSON round-trip);
``AnalysisDispatcher.dispatch`` normalizes them once at entry before
handing ``AnalysisFilters`` to the target engine.
"""

from __future__ import annotations

from typing import Any, ClassVar

from google_meridian_mcp_server.domain.errors import (
    InvalidOutputTypeError,
    MeridianMcpError,
    MetricNotSupportedError,
    MissingModelDataError,
)
from google_meridian_mcp_server.domain.filters import (
    CONTRIBUTION_TYPES,
    FUNNEL_BREAKDOWN_TYPES,
    RESPONSE_CURVE_TYPES,
    RESPONSE_DYNAMICS_TYPES,
    REVENUE_ONLY_CHANNEL_SUMMARY_TYPES,
    AnalysisFilters,
    normalize_filters,
)
from google_meridian_mcp_server.domain.models import ModelCatalogEntry
from google_meridian_mcp_server.domain.optimization import (
    FutureOptimizationConfig,
    OptimizationConfig,
    to_optimize_kwargs,
)
from google_meridian_mcp_server.domain.result_builder import (
    SpendScenarioFormatter,
    TableResultBuilder,
)
from google_meridian_mcp_server.execution import routing


class AnalysisDispatcher:
    """Routes worker analysis operations directly to ``LoadedModel`` engines."""

    DEFAULT_OPERATIONS: ClassVar[dict[str, str]] = {
        "get_contribution": "_get_contribution",
        "get_channel_summary": "_get_channel_summary",
        "get_adstock_decay": "_get_adstock_decay",
        "get_response_curves": "_get_response_curves",
        "get_funnel_breakdown": "_get_funnel_breakdown",
        "get_reach_frequency": "_get_reach_frequency",
        "get_model_fit": "_get_model_fit",
        "get_model_overview": "_get_model_overview",
        "get_channel_data": "_get_channel_data",
        "get_training_data": "_get_training_data",
        "get_spend_scenario": "_get_spend_scenario",
        "preflight_optimization": "_preflight_optimization",
    }

    _CHANNEL_SUMMARY_METHODS: ClassVar[dict[str, str]] = {
        "baseline_summary_metrics": "baseline_summary_df",
        "paid_summary_metrics": "paid_summary_df",
        "roi": "roi_df",
        "cpik": "cpik_df",
        "marginal_roi": "marginal_roi_df",
        "marginal_cpik": "marginal_cpik_df",
        "roi_over_time": "roi_over_time_df",
        "cpik_over_time": "cpik_over_time_df",
    }

    _RESPONSE_CURVE_METHODS: ClassVar[dict[str, str]] = {
        "response_curves": "response_curves",
        "response_curve_summary": "response_curve_summary",
    }

    def __init__(self, catalog: Any) -> None:
        self._catalog = catalog

    def dispatch(
        self,
        operation: str,
        model_id: str,
        params: dict[str, Any],
        *,
        entry: ModelCatalogEntry | None = None,
    ) -> dict[str, Any]:
        handler_name = self.DEFAULT_OPERATIONS.get(operation)
        if handler_name is None:
            raise InvalidOutputTypeError(operation, sorted(self.DEFAULT_OPERATIONS))
        filters = normalize_filters(params.get("filters"))
        loaded = self._catalog.get_model(model_id, entry=entry)
        return getattr(self, handler_name)(loaded, model_id, params, filters)

    def _get_contribution(
        self,
        loaded: Any,
        model_id: str,
        params: dict[str, Any],
        filters: AnalysisFilters,
    ) -> dict[str, Any]:
        output_type = params["output_type"]
        if output_type not in CONTRIBUTION_TYPES:
            raise InvalidOutputTypeError(output_type, sorted(CONTRIBUTION_TYPES))
        aggregate_times = (
            filters.aggregate_times if output_type == "contribution_metrics" else False
        )
        try:
            df = loaded.summaries.contribution_metrics(
                filters, aggregate_times=aggregate_times
            )
        except MeridianMcpError:
            raise
        except Exception as exc:  # noqa: BLE001 - worker boundary
            raise MissingModelDataError(model_id, str(exc)) from exc
        return TableResultBuilder.from_dataframe(
            df, model_id=model_id, output_type=output_type
        )

    def _get_channel_summary(
        self,
        loaded: Any,
        model_id: str,
        params: dict[str, Any],
        filters: AnalysisFilters,
    ) -> dict[str, Any]:
        output_type = params["output_type"]
        method_name = self._CHANNEL_SUMMARY_METHODS.get(output_type)
        if method_name is None:
            raise InvalidOutputTypeError(
                output_type, sorted(self._CHANNEL_SUMMARY_METHODS)
            )
        if (
            output_type in REVENUE_ONLY_CHANNEL_SUMMARY_TYPES
            and not loaded.metadata.has_revenue_per_kpi()
        ):
            raise MetricNotSupportedError(
                model_id,
                output_type,
                "model has no revenue_per_kpi; ROI metrics require revenue",
            )
        if (
            output_type in {"roi_over_time", "cpik_over_time"}
            and not loaded.metadata.has_changepoints()
        ):
            raise MetricNotSupportedError(
                model_id,
                output_type,
                "model has no changepoints; time-varying ROI/CPIK requires ModelSpec.changepoints",
            )
        try:
            df = getattr(loaded.summaries, method_name)(filters)
        except MeridianMcpError:
            raise
        except Exception as exc:  # noqa: BLE001 - worker boundary
            raise MissingModelDataError(model_id, str(exc)) from exc
        return TableResultBuilder.from_dataframe(
            df, model_id=model_id, output_type=output_type
        )

    def _get_adstock_decay(
        self,
        loaded: Any,
        model_id: str,
        params: dict[str, Any],
        filters: AnalysisFilters,
    ) -> dict[str, Any]:
        output_type = params["output_type"]
        if output_type not in RESPONSE_DYNAMICS_TYPES:
            raise InvalidOutputTypeError(output_type, sorted(RESPONSE_DYNAMICS_TYPES))
        if output_type == "adstock_decay":
            try:
                df = loaded.dynamics.adstock_decay(filters)
            except MeridianMcpError:
                raise
            except Exception as exc:  # noqa: BLE001 - worker boundary
                raise MissingModelDataError(model_id, str(exc)) from exc
            return TableResultBuilder.from_dataframe(
                df, model_id=model_id, output_type=output_type
            )
        try:
            rows = loaded.dynamics.alpha_summary(filters)
        except MeridianMcpError:
            raise
        except Exception as exc:  # noqa: BLE001 - worker boundary
            raise MissingModelDataError(model_id, str(exc)) from exc
        return TableResultBuilder.from_records(
            rows, model_id=model_id, output_type=output_type
        )

    def _get_response_curves(
        self,
        loaded: Any,
        model_id: str,
        params: dict[str, Any],
        filters: AnalysisFilters,
    ) -> dict[str, Any]:
        output_type = params["output_type"]
        method_name = self._RESPONSE_CURVE_METHODS.get(output_type)
        if method_name is None:
            raise InvalidOutputTypeError(output_type, sorted(RESPONSE_CURVE_TYPES))
        try:
            df = getattr(loaded.curves, method_name)(filters)
        except MeridianMcpError:
            raise
        except Exception as exc:  # noqa: BLE001 - worker boundary
            raise MissingModelDataError(model_id, str(exc)) from exc
        return TableResultBuilder.from_dataframe(
            df, model_id=model_id, output_type=output_type
        )

    def _get_funnel_breakdown(
        self,
        loaded: Any,
        model_id: str,
        params: dict[str, Any],
        filters: AnalysisFilters,
    ) -> dict[str, Any]:
        output_type = params["output_type"]
        if output_type not in FUNNEL_BREAKDOWN_TYPES:
            raise InvalidOutputTypeError(output_type, sorted(FUNNEL_BREAKDOWN_TYPES))
        if not loaded.metadata.is_full_funnel:
            raise MetricNotSupportedError(
                model_id,
                output_type,
                "model is not a full-funnel model: it has no mediators/ folder of "
                "brand-mediator models",
            )
        # The tools' own rows label a mediator "<m> (brand equity, rest)"; accept that
        # label as the mediator's name, as get_contribution does.
        by_label = {label: name for name, label in loaded.metadata.rest_labels.items()}
        channels = list(dict.fromkeys(by_label.get(c, c) for c in filters.channels))
        filters = filters.model_copy(update={"channels": channels})
        valid = loaded.metadata.paid_channels() + list(loaded.metadata.mediator_names)
        unknown = [c for c in filters.channels if c not in valid]
        if unknown:
            raise MissingModelDataError(
                model_id,
                f"unknown channel(s) {', '.join(unknown)}; valid: {', '.join(valid)}",
            )
        if output_type == "channel_breakdown":
            try:
                df = loaded.summaries.funnel_channel_breakdown_df(filters)
            except MeridianMcpError:
                raise
            except Exception as exc:  # noqa: BLE001 - worker boundary
                raise MissingModelDataError(model_id, str(exc)) from exc
            return TableResultBuilder.from_dataframe(
                df, model_id=model_id, output_type=output_type
            )
        try:
            rows = loaded.dynamics.mediator_lift(filters)
        except MeridianMcpError:
            raise
        except Exception as exc:  # noqa: BLE001 - worker boundary
            raise MissingModelDataError(model_id, str(exc)) from exc
        return TableResultBuilder.from_records(
            rows, model_id=model_id, output_type=output_type
        )

    def _get_reach_frequency(
        self,
        loaded: Any,
        model_id: str,
        params: dict[str, Any],
        filters: AnalysisFilters,
    ) -> dict[str, Any]:
        if not loaded.metadata.has_rf_channels():
            raise MetricNotSupportedError(
                model_id,
                "reach_frequency",
                "model has no reach & frequency channels",
            )
        try:
            df = loaded.dynamics.reach_frequency(filters)
        except MeridianMcpError:
            raise
        except Exception as exc:  # noqa: BLE001 - worker boundary
            raise MissingModelDataError(model_id, str(exc)) from exc
        return TableResultBuilder.from_dataframe(df, model_id=model_id)

    def _get_model_fit(
        self,
        loaded: Any,
        model_id: str,
        params: dict[str, Any],
        filters: AnalysisFilters,
    ) -> dict[str, Any]:
        if filters.geos:
            valid_geos = set(loaded.metadata.geo_names())
            unknown = [geo for geo in filters.geos if geo not in valid_geos]
            if unknown:
                raise MissingModelDataError(
                    model_id, f"unknown geo(s): {', '.join(unknown)}"
                )
        try:
            df = loaded.summaries.model_fit(filters)
        except MeridianMcpError:
            raise
        except Exception as exc:  # noqa: BLE001 - worker boundary
            raise MissingModelDataError(model_id, str(exc)) from exc
        return TableResultBuilder.from_dataframe(df, model_id=model_id)

    def _get_model_overview(
        self,
        loaded: Any,
        model_id: str,
        params: dict[str, Any],
        filters: AnalysisFilters,
    ) -> dict[str, Any]:
        try:
            overview = loaded.metadata.get_model_overview()
        except MeridianMcpError:
            raise
        except Exception as exc:  # noqa: BLE001 - worker boundary
            raise MissingModelDataError(model_id, str(exc)) from exc
        # Raw overview only -- `available_tool_options` decoration is pure and
        # stays server-side.
        return {"model_id": model_id, **overview}

    def _get_channel_data(
        self,
        loaded: Any,
        model_id: str,
        params: dict[str, Any],
        filters: AnalysisFilters,
    ) -> dict[str, Any]:
        try:
            df = loaded.datasets.read_channel_data(filters)
        except MeridianMcpError:
            raise
        except Exception as exc:  # noqa: BLE001 - worker boundary
            raise MissingModelDataError(model_id, str(exc)) from exc
        return TableResultBuilder.from_dataframe(df, model_id=model_id)

    def _get_training_data(
        self,
        loaded: Any,
        model_id: str,
        params: dict[str, Any],
        filters: AnalysisFilters,
    ) -> dict[str, Any]:
        datasets: list[str] = params["datasets"]
        try:
            df = loaded.datasets.read_training_datasets(datasets, filters)
        except MeridianMcpError:
            raise
        except Exception as exc:  # noqa: BLE001 - worker boundary
            raise MissingModelDataError(model_id, str(exc)) from exc
        return TableResultBuilder.from_dataframe(
            df,
            model_id=model_id,
            dataset=datasets[0] if len(datasets) == 1 else None,
            datasets=datasets,
        )

    def _get_spend_scenario(
        self,
        loaded: Any,
        model_id: str,
        params: dict[str, Any],
        filters: AnalysisFilters,
    ) -> dict[str, Any]:
        channel = params["channel"]
        spend_increase = params["spend_increase"]
        base_spend = params.get("base_spend")

        data_inputs = loaded.metadata.get_data_inputs()
        if channel in data_inputs["media"]:
            channel_type = "paid_media"
        elif channel in data_inputs["rf_media"]:
            channel_type = "rf"
        else:
            raise MissingModelDataError(
                model_id,
                f"channel '{channel}' is not a paid media or RF channel",
            )

        if base_spend is not None and base_spend <= 0:
            raise MissingModelDataError(
                model_id, "base_spend must be a positive number"
            )

        outcome_mode = "kpi" if loaded.metadata.resolve_use_kpi(filters) else "revenue"

        try:
            resolved_base = (
                base_spend
                if base_spend is not None
                else loaded.curves.resolve_base_spend(channel, filters)
            )
            new_spend = resolved_base + spend_increase
            outcomes = loaded.curves.spend_response(
                channel, [resolved_base, new_spend], filters
            )
        except MeridianMcpError:
            raise
        except Exception as exc:  # noqa: BLE001 - worker boundary
            raise MissingModelDataError(model_id, str(exc)) from exc

        return SpendScenarioFormatter.build(
            model_id=model_id,
            channel=channel,
            channel_type=channel_type,
            outcome_mode=outcome_mode,
            base_spend=resolved_base,
            spend_increase=spend_increase,
            new_spend=new_spend,
            base_outcome=outcomes[0],
            new_outcome=outcomes[1],
        )

    def _preflight_optimization(
        self,
        loaded: Any,
        model_id: str,
        params: dict[str, Any],
        filters: AnalysisFilters,
    ) -> dict[str, Any]:
        config_dict = params["config"]
        optimizer = loaded.optimizer

        validation_error: dict[str, Any] | None = None
        use_kpi: bool | None = None
        try:
            if config_dict.get("kind") == "future":
                config = FutureOptimizationConfig.model_validate(config_dict)
                # The one resolution of the objective, before anything reads it: a
                # revenue objective the model cannot give is refused here, ahead of
                # the fingerprint, the reuse lookup and the queue.
                use_kpi = optimizer.resolve_use_kpi(config)
                optimizer.validate_changepoint_effect(config)
                optimizer.validate_future(config)  # pure guards, no optimize()
            else:
                config = OptimizationConfig.model_validate(config_dict)
                use_kpi = optimizer.resolve_use_kpi(config)
                optimizer.validate_changepoint_effect(config)
                to_optimize_kwargs(
                    config,
                    channel_order=optimizer.channel_order(),
                    use_kpi=use_kpi,
                )
        except MeridianMcpError as exc:
            validation_error = exc.to_payload()
        except Exception as exc:  # pydantic ValidationError or ValueError
            validation_error = {
                "error_code": "invalid_optimization_config",
                "message": str(exc),
                "details": {},
            }

        return {
            "channel_order": optimizer.channel_order(),
            "has_revenue_per_kpi": optimizer.has_revenue_per_kpi(),
            # None when the request was refused before its objective was resolved.
            "use_kpi": use_kpi,
            "size_features": routing.model_size_features(loaded.metadata),
            "validation_error": validation_error,
        }


def run_operation(
    catalog: Any,
    operation: str,
    model_id: str,
    params: dict[str, Any],
    *,
    entry: ModelCatalogEntry | None = None,
) -> dict[str, Any]:
    return AnalysisDispatcher(catalog).dispatch(
        operation, model_id, params, entry=entry
    )
