"""Worker-side Meridian op dispatch (imported only inside worker subprocesses).

Each op below is the MODEL-DEPENDENT HALF of the corresponding
``AnalysisService`` method (or ``OptimizationService`` submit-time
validation, for ``preflight_optimization``): the pre-cache model
validation guards, the facade call, and result shaping. The PURE half
(cache lookups, `available_tool_options` decoration, compute-tier
scoring) stays server-side and is layered back on by the caller.

Filters always arrive from the server as a plain dict (JSON round-trip),
so every op that touches filters rehydrates them via ``normalize_filters``
before handing them to a facade method -- facade methods are typed
``(self, filters: AnalysisFilters)`` and do attribute access.
"""

from __future__ import annotations

import math
from datetime import date, datetime
from typing import Any, Callable

import numpy as np

from google_meridian_mcp_server.domain.errors import (
    InvalidOutputTypeError,
    MeridianMcpError,
    MetricNotSupportedError,
    MissingModelDataError,
)
from google_meridian_mcp_server.domain.filters import (
    REVENUE_ONLY_CHANNEL_SUMMARY_TYPES,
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
from google_meridian_mcp_server.meridian.dataset_mapper import (
    extract_channel_data,
    extract_training_datasets,
    filter_records,
)

CHANNEL_SUMMARY_DISPATCH = {
    "baseline_summary_metrics": "get_baseline_summary_metrics",
    "paid_summary_metrics": "get_paid_summary_metrics",
    "roi": "get_roi",
    "cpik": "get_cpik",
    "marginal_roi": "get_marginal_roi",
    "marginal_cpik": "get_marginal_cpik",
}

CONTRIBUTION_DISPATCH = {
    "contribution_metrics": "get_contribution_metrics",
    "contribution_metrics_by_time": "get_contribution_metrics_by_time",
}

RESPONSE_DYNAMICS_DISPATCH = {
    "adstock_decay": "get_adstock_decay",
    "alpha_summary": "get_alpha_summary",
}

RESPONSE_CURVE_DISPATCH = {
    "response_curves": "get_response_curves",
    "response_curve_summary": "get_response_curve_summary",
}

FUNNEL_BREAKDOWN_DISPATCH = {
    "channel_breakdown": "get_funnel_channel_breakdown",
    "mediator_lift": "get_funnel_mediator_lift",
}


def sanitize_nan(obj: Any) -> Any:
    """Recursively replace non-finite floats (nan/inf/-inf) with None, and
    coerce any other type ``json.dump`` cannot handle into one it can.

    Applied to the WHOLE response payload (including error details) right
    before the strict (``allow_nan=False``) JSON dump at the IPC boundary.

    Belt-and-suspenders: handles ``np.floating``/``np.integer``/``np.bool_``
    (a stray unconverted numpy scalar would otherwise crash `json.dump`
    outright, NaN or not), ``np.ndarray`` (recursively sanitized via
    ``.tolist()``), tuples (json.dump serializes them as lists, but a NaN
    inside one would slip past a dict/list-only check and crash the dump),
    ``datetime``/``date`` (-> ISO 8601 string), and ``bytes`` (-> utf-8,
    lossily, since raw bytes aren't JSON-representable at all).
    """
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (float, np.floating)):
        value = float(obj)
        return value if math.isfinite(value) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return [sanitize_nan(v) for v in obj.tolist()]
    if isinstance(obj, (datetime, date)):
        return obj.isoformat()
    if isinstance(obj, bytes):
        return obj.decode("utf-8", "replace")
    if isinstance(obj, dict):
        return {k: sanitize_nan(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_nan(v) for v in obj]
    return obj


def _catalog_call(
    method: Callable[..., Any],
    model_id: str,
    entry: ModelCatalogEntry | None,
) -> Any:
    if entry is None:
        return method(model_id)
    return method(model_id, entry=entry)


def _dispatch_facade_query(
    catalog: Any,
    model_id: str,
    params: dict,
    dispatch: dict[str, str],
    *,
    entry: ModelCatalogEntry | None = None,
) -> dict:
    facade = _catalog_call(catalog.get_facade, model_id, entry)
    filters = normalize_filters(params["filters"])
    output_type = params["output_type"]
    if output_type not in dispatch:
        raise InvalidOutputTypeError(output_type, sorted(dispatch))
    method_name = dispatch[output_type]
    try:
        rows = getattr(facade, method_name)(filters)
    except MeridianMcpError:
        raise  # typed errors keep their own code (e.g. invalid_full_funnel_model)
    except Exception as exc:  # worker boundary
        raise MissingModelDataError(model_id, str(exc)) from exc
    return TableResultBuilder.from_records(
        rows, model_id=model_id, output_type=output_type
    )


def _get_contribution(
    catalog: Any,
    model_id: str,
    params: dict,
    *,
    entry: ModelCatalogEntry | None = None,
) -> dict:
    return _dispatch_facade_query(
        catalog, model_id, params, CONTRIBUTION_DISPATCH, entry=entry
    )


def _get_channel_summary(
    catalog: Any,
    model_id: str,
    params: dict,
    *,
    entry: ModelCatalogEntry | None = None,
) -> dict:
    output_type = params["output_type"]
    if output_type in REVENUE_ONLY_CHANNEL_SUMMARY_TYPES:
        interrogator = _catalog_call(catalog.get_interrogator, model_id, entry)
        if not interrogator.has_revenue_per_kpi():
            raise MetricNotSupportedError(
                model_id,
                output_type,
                "model has no revenue_per_kpi; ROI metrics require revenue",
            )
    return _dispatch_facade_query(
        catalog, model_id, params, CHANNEL_SUMMARY_DISPATCH, entry=entry
    )


def _get_adstock_decay(
    catalog: Any,
    model_id: str,
    params: dict,
    *,
    entry: ModelCatalogEntry | None = None,
) -> dict:
    return _dispatch_facade_query(
        catalog, model_id, params, RESPONSE_DYNAMICS_DISPATCH, entry=entry
    )


def _get_response_curves(
    catalog: Any,
    model_id: str,
    params: dict,
    *,
    entry: ModelCatalogEntry | None = None,
) -> dict:
    return _dispatch_facade_query(
        catalog, model_id, params, RESPONSE_CURVE_DISPATCH, entry=entry
    )


def _get_funnel_breakdown(
    catalog: Any,
    model_id: str,
    params: dict,
    *,
    entry: ModelCatalogEntry | None = None,
) -> dict:
    output_type = params["output_type"]
    if output_type not in FUNNEL_BREAKDOWN_DISPATCH:
        raise InvalidOutputTypeError(output_type, sorted(FUNNEL_BREAKDOWN_DISPATCH))
    facade = _catalog_call(catalog.get_facade, model_id, entry)
    if not facade.is_full_funnel:
        raise MetricNotSupportedError(
            model_id,
            output_type,
            "model is not a full-funnel model: it has no mediators/ folder of "
            "brand-mediator models",
        )
    filters = normalize_filters(params["filters"])
    # The tools' own rows label a mediator "<m> (brand equity, rest)"; accept that
    # label as the mediator's name, as get_contribution does.
    by_label = {label: name for name, label in facade.rest_labels.items()}
    channels = list(dict.fromkeys(by_label.get(c, c) for c in filters.channels))
    filters = filters.model_copy(update={"channels": channels})
    params = {**params, "filters": filters}
    valid = facade.paid_channels() + list(facade.mediator_names)
    unknown = [c for c in filters.channels if c not in valid]
    if unknown:
        raise MissingModelDataError(
            model_id,
            f"unknown channel(s) {', '.join(unknown)}; valid: {', '.join(valid)}",
        )
    return _dispatch_facade_query(
        catalog, model_id, params, FUNNEL_BREAKDOWN_DISPATCH, entry=entry
    )


def _get_reach_frequency(
    catalog: Any,
    model_id: str,
    params: dict,
    *,
    entry: ModelCatalogEntry | None = None,
) -> dict:
    interrogator = _catalog_call(catalog.get_interrogator, model_id, entry)
    if not interrogator.has_rf_channels():
        raise MetricNotSupportedError(
            model_id,
            "reach_frequency",
            "model has no reach & frequency channels",
        )
    facade = _catalog_call(catalog.get_facade, model_id, entry)
    filters = normalize_filters(params["filters"])
    try:
        rows = facade.get_reach_frequency(filters)
    except MeridianMcpError:
        raise  # typed errors keep their own code (e.g. invalid_full_funnel_model)
    except Exception as exc:  # worker boundary
        raise MissingModelDataError(model_id, str(exc)) from exc
    return TableResultBuilder.from_records(rows, model_id=model_id)


def _get_model_fit(
    catalog: Any,
    model_id: str,
    params: dict,
    *,
    entry: ModelCatalogEntry | None = None,
) -> dict:
    filters = normalize_filters(params["filters"])
    if filters.geos:
        valid_geos = set(
            _catalog_call(catalog.get_interrogator, model_id, entry).geo_names()
        )
        unknown = [geo for geo in filters.geos if geo not in valid_geos]
        if unknown:
            raise MissingModelDataError(
                model_id, f"unknown geo(s): {', '.join(unknown)}"
            )
    facade = _catalog_call(catalog.get_facade, model_id, entry)
    try:
        rows = facade.get_model_fit(filters)
    except MeridianMcpError:
        raise  # typed errors keep their own code (e.g. invalid_full_funnel_model)
    except Exception as exc:  # worker boundary
        raise MissingModelDataError(model_id, str(exc)) from exc
    return TableResultBuilder.from_records(rows, model_id=model_id)


def _get_model_overview(
    catalog: Any,
    model_id: str,
    params: dict,
    *,
    entry: ModelCatalogEntry | None = None,
) -> dict:
    interrogator = _catalog_call(catalog.get_interrogator, model_id, entry)
    try:
        overview = interrogator.get_model_overview()
    except MeridianMcpError:
        raise  # typed errors keep their own code (e.g. invalid_full_funnel_model)
    except Exception as exc:  # worker boundary
        raise MissingModelDataError(model_id, str(exc)) from exc
    # Raw overview only -- `available_tool_options` decoration is pure and
    # stays server-side (Task 10).
    return {"model_id": model_id, **overview}


def _get_channel_data(
    catalog: Any,
    model_id: str,
    params: dict,
    *,
    entry: ModelCatalogEntry | None = None,
) -> dict:
    filters = normalize_filters(params["filters"])
    try:
        rows = extract_channel_data(_catalog_call(catalog.resolve, model_id, entry))
    except MeridianMcpError:
        raise  # typed errors keep their own code (e.g. invalid_full_funnel_model)
    except Exception as exc:  # worker boundary
        raise MissingModelDataError(model_id, str(exc)) from exc
    rows = filter_records(
        rows,
        start_date=filters.start_date,
        end_date=filters.end_date,
        geos=filters.geos,
        channels=filters.channels,
    )
    return TableResultBuilder.from_records(rows, model_id=model_id)


def _get_training_data(
    catalog: Any,
    model_id: str,
    params: dict,
    *,
    entry: ModelCatalogEntry | None = None,
) -> dict:
    filters = normalize_filters(params["filters"])
    datasets: list[str] = params["datasets"]
    try:
        rows = extract_training_datasets(
            _catalog_call(catalog.resolve, model_id, entry), datasets
        )
    except MeridianMcpError:
        raise  # typed errors keep their own code (e.g. invalid_full_funnel_model)
    except Exception as exc:  # worker boundary
        raise MissingModelDataError(model_id, str(exc)) from exc
    rows = filter_records(
        rows,
        start_date=filters.start_date,
        end_date=filters.end_date,
        geos=filters.geos,
        channels=filters.channels,
    )
    return TableResultBuilder.from_records(
        rows,
        model_id=model_id,
        dataset=datasets[0] if len(datasets) == 1 else None,
        datasets=datasets,
    )


def _get_spend_scenario(
    catalog: Any,
    model_id: str,
    params: dict,
    *,
    entry: ModelCatalogEntry | None = None,
) -> dict:
    filters = normalize_filters(params["filters"])
    facade = _catalog_call(catalog.get_facade, model_id, entry)
    channel = params["channel"]
    spend_increase = params["spend_increase"]
    base_spend = params.get("base_spend")

    data_inputs = facade.get_data_inputs()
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
        raise MissingModelDataError(model_id, "base_spend must be a positive number")

    outcome_mode = "kpi" if facade.resolve_use_kpi(filters) else "revenue"

    try:
        resolved_base = (
            base_spend
            if base_spend is not None
            else facade.resolve_base_spend(channel, filters)
        )
        new_spend = resolved_base + spend_increase
        outcomes = facade.spend_response(channel, [resolved_base, new_spend], filters)
    except MeridianMcpError:
        raise  # typed errors keep their own code (e.g. invalid_full_funnel_model)
    except Exception as exc:  # worker boundary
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
    catalog: Any,
    model_id: str,
    params: dict,
    *,
    entry: ModelCatalogEntry | None = None,
) -> dict:
    config_dict = params["config"]
    facade = _catalog_call(catalog.get_optimizer_facade, model_id, entry)

    validation_error: dict[str, Any] | None = None
    use_kpi: bool | None = None
    try:
        if config_dict.get("kind") == "future":
            config = FutureOptimizationConfig.model_validate(config_dict)
            # The one resolution of the objective, before anything reads it: a
            # revenue objective the model cannot give is refused here, ahead of
            # the fingerprint, the reuse lookup and the queue.
            use_kpi = facade.resolve_use_kpi(config)
            facade.validate_future(config)  # pure guards, no optimize()
        else:
            config = OptimizationConfig.model_validate(config_dict)
            use_kpi = facade.resolve_use_kpi(config)
            to_optimize_kwargs(
                config,
                channel_order=facade.channel_order(),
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
        "channel_order": facade.channel_order(),
        "has_revenue_per_kpi": facade.has_revenue_per_kpi(),
        # None when the request was refused before its objective was resolved.
        "use_kpi": use_kpi,
        "size_features": routing.model_size_features(facade),
        "validation_error": validation_error,
    }


ANALYSIS_OPS: dict[str, Callable[..., dict]] = {
    "get_contribution": _get_contribution,
    "get_channel_summary": _get_channel_summary,
    "get_adstock_decay": _get_adstock_decay,
    "get_response_curves": _get_response_curves,
    "get_funnel_breakdown": _get_funnel_breakdown,
    "get_reach_frequency": _get_reach_frequency,
    "get_model_fit": _get_model_fit,
    "get_model_overview": _get_model_overview,
    "get_channel_data": _get_channel_data,
    "get_training_data": _get_training_data,
    "get_spend_scenario": _get_spend_scenario,
    "preflight_optimization": _preflight_optimization,
}


def run_operation(
    catalog: Any,
    operation: str,
    model_id: str,
    params: dict,
    *,
    entry: ModelCatalogEntry | None = None,
) -> dict:
    fn = ANALYSIS_OPS.get(operation)
    if fn is None:
        raise InvalidOutputTypeError(operation, sorted(ANALYSIS_OPS))
    return fn(catalog, model_id, params, entry=entry)
