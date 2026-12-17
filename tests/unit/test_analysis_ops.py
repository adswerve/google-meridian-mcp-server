"""Unit tests for the worker-side AnalysisDispatcher (execution/analysis_ops.py).

These tests use fakes only -- no real Meridian model is loaded. They check
AnalysisDispatcher routing to LoadedModel engines, filter normalization,
explicit catalog entry propagation, model-validation guards, and worker IPC.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import xarray as xr

from google_meridian_mcp_server.domain.errors import (
    InvalidOutputTypeError,
    MeridianMcpError,
    MetricNotSupportedError,
    MissingModelDataError,
)
from google_meridian_mcp_server.domain.filters import AnalysisFilters
from google_meridian_mcp_server.domain.models import ModelCatalogEntry
from google_meridian_mcp_server.domain.result_builder import TableResultBuilder
from google_meridian_mcp_server.execution import analysis_ops, worker
from google_meridian_mcp_server.execution.analysis_ops import AnalysisDispatcher


class FakeSummaries:
    def contribution_metrics(self, filters, *, aggregate_times):
        assert isinstance(filters, AnalysisFilters)
        if aggregate_times:
            return pd.DataFrame([{"channel": "tv", "mean": 1.0}])
        return pd.DataFrame([{"channel": "tv", "time": "2024-01-01", "mean": 1.0}])

    def model_fit(self, filters):
        assert isinstance(filters, AnalysisFilters)
        return pd.DataFrame([{"time": "2024-01-01", "actual": 1.0, "expected": 1.1}])

    def roi_df(self, filters):
        assert isinstance(filters, AnalysisFilters)
        return pd.DataFrame([{"channel": "tv", "mean": 2.0}])

    def baseline_summary_df(self, filters):
        assert isinstance(filters, AnalysisFilters)
        return pd.DataFrame([{"channel": "baseline", "mean": 1.0}])

    def roi_over_time_df(self, filters):
        assert isinstance(filters, AnalysisFilters)
        return pd.DataFrame(
            [
                {
                    "channel": "tv",
                    "interval": 0,
                    "start_date": "2024-01-01",
                    "end_date": "2024-06-30",
                    "metric": "mean",
                    "roi": 2.0,
                }
            ]
        )

    def cpik_over_time_df(self, filters):
        assert isinstance(filters, AnalysisFilters)
        return pd.DataFrame(
            [
                {
                    "channel": "tv",
                    "interval": 0,
                    "start_date": "2024-01-01",
                    "end_date": "2024-06-30",
                    "metric": "mean",
                    "cpik": 0.5,
                }
            ]
        )


class FakeDynamics:
    def reach_frequency(self, filters):
        assert isinstance(filters, AnalysisFilters)
        return pd.DataFrame([{"channel": "tv", "mean": 1.0}])


class FakeMetadata:
    def __init__(self, **overrides):
        self._overrides = overrides

    def has_revenue_per_kpi(self):
        return self._overrides.get("has_revenue_per_kpi", True)

    def has_rf_channels(self):
        return self._overrides.get("has_rf_channels", True)

    def has_changepoints(self):
        return self._overrides.get("has_changepoints", False)

    def geo_names(self):
        return self._overrides.get("geo_names", ["US-CA", "US-NY"])

    def get_model_overview(self):
        return {"model_type": "geo", "geo_names": ["US-CA"]}


class FakeLoadedModel:
    def __init__(
        self,
        *,
        summaries=None,
        curves=None,
        dynamics=None,
        datasets=None,
        metadata=None,
        optimizer=None,
        **metadata_overrides,
    ):
        self.summaries = summaries or FakeSummaries()
        self.curves = curves
        self.dynamics = dynamics or FakeDynamics()
        self.datasets = datasets
        self.metadata = metadata or FakeMetadata(**metadata_overrides)
        self.optimizer = optimizer


class FakeCatalog:
    def __init__(self, loaded=None, **metadata_overrides):
        self._loaded = loaded or FakeLoadedModel(**metadata_overrides)

    def get_model(self, model_id, *, entry=None):
        return self._loaded


def test_dispatch_rehydrates_filters_and_shapes_result():
    out = AnalysisDispatcher(FakeCatalog()).dispatch(
        "get_contribution",
        "m1",
        {"output_type": "contribution_metrics", "filters": {}},
    )
    assert out["output_type"] == "contribution_metrics" and out["rows"]


def test_run_operation_delegates_to_analysis_dispatcher():
    out = analysis_ops.run_operation(
        FakeCatalog(),
        "get_contribution",
        "m1",
        {"output_type": "contribution_metrics", "filters": {}},
    )
    assert out["output_type"] == "contribution_metrics" and out["rows"]


def test_unknown_op_raises():
    with pytest.raises(MeridianMcpError):
        AnalysisDispatcher(FakeCatalog()).dispatch("nope", "m1", {})


# --- generic dispatch coverage across engine-backed ops ----------------------


class _RecordingEngine:
    def __init__(self, *, returns_records: set[str] | None = None):
        self.calls: list[str] = []
        self._returns_records = returns_records or set()

    def __getattr__(self, name: str):
        def _method(filters, **kwargs):
            assert isinstance(filters, AnalysisFilters)
            self.calls.append(name)
            row = {"method": name, "filters": filters.model_dump(mode="json")}
            if name in self._returns_records:
                return [row]
            return pd.DataFrame([row])

        return _method


class _GenericDispatchCatalog:
    def __init__(self, loaded):
        self._loaded = loaded

    def get_model(self, model_id, *, entry=None):
        return self._loaded


@pytest.mark.parametrize(
    ("operation", "output_type", "engine_attr", "expected_method"),
    [
        ("get_channel_summary", "roi", "summaries", "roi_df"),
        ("get_channel_summary", "paid_summary_metrics", "summaries", "paid_summary_df"),
        (
            "get_channel_summary",
            "baseline_summary_metrics",
            "summaries",
            "baseline_summary_df",
        ),
        ("get_channel_summary", "cpik", "summaries", "cpik_df"),
        ("get_channel_summary", "marginal_roi", "summaries", "marginal_roi_df"),
        ("get_channel_summary", "marginal_cpik", "summaries", "marginal_cpik_df"),
        ("get_channel_summary", "roi_over_time", "summaries", "roi_over_time_df"),
        ("get_channel_summary", "cpik_over_time", "summaries", "cpik_over_time_df"),
        (
            "get_contribution",
            "contribution_metrics",
            "summaries",
            "contribution_metrics",
        ),
        (
            "get_contribution",
            "contribution_metrics_by_time",
            "summaries",
            "contribution_metrics",
        ),
        ("get_adstock_decay", "adstock_decay", "dynamics", "adstock_decay"),
        ("get_adstock_decay", "alpha_summary", "dynamics", "alpha_summary"),
        ("get_response_curves", "response_curves", "curves", "response_curves"),
        (
            "get_response_curves",
            "response_curve_summary",
            "curves",
            "response_curve_summary",
        ),
    ],
)
def test_dispatch_ops_route_to_expected_engine_method(
    operation: str, output_type: str, engine_attr: str, expected_method: str
):
    summaries = _RecordingEngine()
    dynamics = _RecordingEngine(returns_records={"alpha_summary"})
    curves = _RecordingEngine()
    loaded = FakeLoadedModel(
        summaries=summaries,
        dynamics=dynamics,
        curves=curves,
        has_changepoints=True,
    )

    out = AnalysisDispatcher(_GenericDispatchCatalog(loaded)).dispatch(
        operation,
        "m1",
        {"output_type": output_type, "filters": {"channels": ["tv"]}},
    )

    engine = getattr(loaded, engine_attr)
    assert engine.calls == [expected_method]
    assert out["output_type"] == output_type
    assert out["columns"] == ["method", "filters"]
    assert out["rows"][0][0] == expected_method
    assert out["rows"][0][1]["channels"] == ["tv"]


@pytest.mark.parametrize(
    ("operation", "output_type", "engine_attr", "failing_method"),
    [
        ("get_channel_summary", "roi", "summaries", "roi_df"),
        (
            "get_contribution",
            "contribution_metrics",
            "summaries",
            "contribution_metrics",
        ),
        ("get_adstock_decay", "alpha_summary", "dynamics", "alpha_summary"),
        ("get_adstock_decay", "adstock_decay", "dynamics", "adstock_decay"),
        (
            "get_response_curves",
            "response_curve_summary",
            "curves",
            "response_curve_summary",
        ),
    ],
)
def test_dispatch_ops_wrap_engine_exceptions_as_missing_model_data(
    operation: str, output_type: str, engine_attr: str, failing_method: str
):
    class _BoomEngine:
        def __getattr__(self, name):
            if name == failing_method:

                def _boom(*args, **kwargs):
                    raise RuntimeError("missing rows")

                return _boom
            raise AttributeError(name)

    loaded = FakeLoadedModel(**{engine_attr: _BoomEngine()})
    catalog = _GenericDispatchCatalog(loaded)
    with pytest.raises(MissingModelDataError, match="missing rows"):
        AnalysisDispatcher(catalog).dispatch(
            operation, "m1", {"output_type": output_type, "filters": {}}
        )


def test_channel_summary_revenue_guard_raises_when_no_revenue():
    catalog = FakeCatalog(has_revenue_per_kpi=False)
    with pytest.raises(MetricNotSupportedError):
        AnalysisDispatcher(catalog).dispatch(
            "get_channel_summary",
            "m1",
            {"output_type": "roi", "filters": {}},
        )


def test_channel_summary_non_revenue_type_bypasses_guard():
    catalog = FakeCatalog(has_revenue_per_kpi=False)
    out = AnalysisDispatcher(catalog).dispatch(
        "get_channel_summary",
        "m1",
        {"output_type": "baseline_summary_metrics", "filters": {}},
    )
    assert out["output_type"] == "baseline_summary_metrics"


@pytest.mark.parametrize("output_type", ["roi_over_time", "cpik_over_time"])
def test_get_channel_summary_over_time_rejects_model_without_changepoints(
    output_type: str,
):
    catalog = FakeCatalog(has_changepoints=False, has_revenue_per_kpi=True)
    with pytest.raises(MetricNotSupportedError, match="changepoints"):
        AnalysisDispatcher(catalog).dispatch(
            "get_channel_summary",
            "m1",
            {"output_type": output_type, "filters": {}},
        )


def test_get_channel_summary_roi_over_time_rejects_kpi_only_model():
    catalog = FakeCatalog(has_changepoints=True, has_revenue_per_kpi=False)
    with pytest.raises(MetricNotSupportedError):
        AnalysisDispatcher(catalog).dispatch(
            "get_channel_summary",
            "m1",
            {"output_type": "roi_over_time", "filters": {}},
        )
    out = AnalysisDispatcher(catalog).dispatch(
        "get_channel_summary",
        "m1",
        {"output_type": "cpik_over_time", "filters": {}},
    )
    assert out["output_type"] == "cpik_over_time"
    assert out["row_count"] == 1


def test_reach_frequency_guard_raises_when_no_rf_channels():
    catalog = FakeCatalog(has_rf_channels=False)
    with pytest.raises(MetricNotSupportedError):
        AnalysisDispatcher(catalog).dispatch(
            "get_reach_frequency", "m1", {"filters": {}}
        )


def test_reach_frequency_returns_columnar_when_rf_present():
    catalog = FakeCatalog(has_rf_channels=True)
    out = AnalysisDispatcher(catalog).dispatch(
        "get_reach_frequency", "m1", {"filters": {}}
    )
    assert out["row_count"] == 1
    assert "channel" in out["columns"]


def test_model_fit_unknown_geo_raises():
    catalog = FakeCatalog(geo_names=["US-CA"])
    with pytest.raises(MissingModelDataError):
        AnalysisDispatcher(catalog).dispatch(
            "get_model_fit",
            "m1",
            {"filters": {"geos": ["US-ZZ"]}},
        )


def test_model_fit_accepts_known_geo_and_returns_columnar():
    catalog = FakeCatalog(geo_names=["US-CA"])
    out = AnalysisDispatcher(catalog).dispatch(
        "get_model_fit", "m1", {"filters": {"geos": ["US-CA"]}}
    )
    assert out["row_count"] == 1
    assert "actual" in out["columns"] and "expected" in out["columns"]


def test_model_overview_returns_raw_overview_without_decoration():
    out = AnalysisDispatcher(FakeCatalog()).dispatch("get_model_overview", "m1", {})
    assert out["model_id"] == "m1"
    assert out["model_type"] == "geo"
    assert "available_tool_options" not in out


class _RealMetadataCatalog:
    """Wraps a real ModelMetadataInspector over an xr-based fake model."""

    def __init__(self, model):
        self._model = model

    def get_model(self, model_id, *, entry=None):
        from google_meridian_mcp_server.meridian.metadata import ModelMetadataInspector

        return SimpleNamespace(metadata=ModelMetadataInspector(self._model))


def _build_overview_model():
    time = xr.DataArray(
        ["2024-01-01", "2024-01-08"],
        coords={"time": ["2024-01-01", "2024-01-08"]},
        dims=("time",),
    )
    geo = xr.DataArray(["us", "ca"], coords={"geo": ["us", "ca"]}, dims=("geo",))
    population = xr.DataArray([100, 200], coords={"geo": ["us", "ca"]}, dims=("geo",))
    media_channel = xr.DataArray(
        ["search", "tv"],
        coords={"media_channel": ["search", "tv"]},
        dims=("media_channel",),
    )
    rf_channel = xr.DataArray(
        ["youtube"], coords={"rf_channel": ["youtube"]}, dims=("rf_channel",)
    )
    non_media_channel = xr.DataArray(
        ["promo"], coords={"non_media_channel": ["promo"]}, dims=("non_media_channel",)
    )
    organic_media_channel = xr.DataArray(
        ["email"],
        coords={"organic_media_channel": ["email"]},
        dims=("organic_media_channel",),
    )
    organic_rf_channel = xr.DataArray(
        ["podcast"],
        coords={"organic_rf_channel": ["podcast"]},
        dims=("organic_rf_channel",),
    )
    control_variable = xr.DataArray(
        ["price"], coords={"control_variable": ["price"]}, dims=("control_variable",)
    )
    kpi = xr.DataArray(
        [[10.0, 12.0]],
        coords={"geo": ["us"], "time": ["2024-01-01", "2024-01-08"]},
        dims=("geo", "time"),
    )
    return SimpleNamespace(
        is_national=False,
        input_data=SimpleNamespace(
            time=time,
            geo=geo,
            population=population,
            media_channel=media_channel,
            rf_channel=rf_channel,
            non_media_channel=non_media_channel,
            organic_media_channel=organic_media_channel,
            organic_rf_channel=organic_rf_channel,
            control_variable=control_variable,
            kpi=kpi,
            revenue_per_kpi=object(),
            media=object(),
            media_spend=object(),
            reach=object(),
            frequency=object(),
            rf_spend=object(),
            organic_media=object(),
            organic_reach=object(),
            organic_frequency=object(),
            non_media_treatments=object(),
            controls=object(),
        ),
    )


def test_model_overview_exposes_model_setup_from_real_metadata_inspector():
    catalog = _RealMetadataCatalog(_build_overview_model())

    out = AnalysisDispatcher(catalog).dispatch("get_model_overview", "m1", {})

    assert out["model_id"] == "m1"
    assert out["model_type"] == "geo"
    assert out["time"] == {
        "start": "2024-01-01",
        "end": "2024-01-08",
        "count": 2,
        "values": ["2024-01-01", "2024-01-08"],
    }
    assert out["geo_names"] == ["ca", "us"]
    assert out["total_population"] == 300
    assert out["media_channels"] == ["search", "tv"]
    assert out["rf_channels"] == ["youtube"]
    assert out["total_channels"] == 3
    assert out["data_inputs"]["organic_media"] == ["email"]
    assert out["data_inputs"]["organic_rf_media"] == ["podcast"]
    assert out["data_schema"]["rf_media"]["spend"] == ["youtube_rf_spend"]
    assert "search_spend" in out["input_column_names"]
    assert "youtube_frequency" in out["input_column_names"]
    assert out["available_training_datasets"] == [
        "kpi",
        "revenue_per_kpi",
        "population",
        "media",
        "media_spend",
        "reach",
        "frequency",
        "rf_spend",
        "organic_media",
        "organic_reach",
        "organic_frequency",
        "non_media_treatments",
        "controls",
    ]
    assert out["metric_views"] == ["kpi", "revenue"]
    assert "available_tool_options" not in out


class _FakePosterior:
    sizes = {"chain": 2, "draw": 100}


class _FakeInferenceData:
    posterior = _FakePosterior()


class _FakeMmm:
    inference_data = _FakeInferenceData()


class FakeOptimizerFacade:
    _mmm = _FakeMmm()

    def __init__(self, *, valid=True, kind="historical"):
        self._valid = valid
        self._kind = kind

    def channel_order(self):
        return ["tv", "search"]

    def has_revenue_per_kpi(self):
        return True

    def resolve_use_kpi(self, config):
        return False

    def get_data_inputs(self):
        return {"media": ["tv", "search"], "rf_media": []}

    def geo_names(self):
        return ["US-CA", "US-NY"]

    def get_time_values(self):
        return ["2024-01-01", "2024-01-08"]

    def get_time_dates(self):
        from datetime import date

        return (date(2024, 1, 1), date(2024, 1, 8))

    def validate_changepoint_effect(self, config):
        from google_meridian_mcp_server.meridian.optimizer_facade import OptimizerFacade

        return OptimizerFacade.validate_changepoint_effect(self, config)

    def validate_future(self, config):
        if not self._valid:
            raise ValueError("future config invalid")


class FakeOptimizerCatalog:
    def __init__(self, facade):
        self._facade = facade

    def get_model(self, model_id, *, entry=None):
        return SimpleNamespace(optimizer=self._facade, metadata=self._facade)


def test_preflight_optimization_returns_expected_keys_for_valid_historical_config():
    catalog = FakeOptimizerCatalog(FakeOptimizerFacade())
    out = AnalysisDispatcher(catalog).dispatch(
        "preflight_optimization",
        "m1",
        {"config": {"scenario": {"type": "fixed_budget"}}},
    )
    assert out["channel_order"] == ["tv", "search"]
    assert out["has_revenue_per_kpi"] is True
    assert out["use_kpi"] is False
    assert out["size_features"] == {
        "n_geos": 2,
        "n_time_units": 2,
        "n_channels": 2,
        "n_posterior_samples": 200,
    }
    assert out["validation_error"] is None


def test_preflight_optimization_reports_validation_error_for_invalid_future_config():
    catalog = FakeOptimizerCatalog(FakeOptimizerFacade(valid=False))
    out = AnalysisDispatcher(catalog).dispatch(
        "preflight_optimization",
        "m1",
        {
            "config": {
                "kind": "future",
                "scenario": {"type": "fixed_budget"},
                "future": {"start_date": "2099-01-01", "horizon": 4},
            }
        },
    )
    assert out["validation_error"] is not None
    assert out["validation_error"]["error_code"] == "invalid_optimization_config"
    assert out["channel_order"] == ["tv", "search"]


@pytest.mark.parametrize("kind", ["historical", "future"])
@pytest.mark.parametrize(
    "changepoint_effect",
    [
        {"mode": "interval", "date": "2023-12-31"},
        {"mode": "interval", "date": "2024-01-09"},
        {"mode": "intervals", "dates": {"unknown_ch": "2024-01-01"}},
        {"mode": "intervals", "dates": {"tv": "2024-01-09"}},
    ],
)
def test_preflight_rejects_out_of_range_changepoint_date_and_unknown_channel(
    kind, changepoint_effect
):
    catalog = FakeOptimizerCatalog(FakeOptimizerFacade())
    config = {
        "scenario": {"type": "fixed_budget"},
        "changepoint_effect": changepoint_effect,
    }
    if kind == "future":
        config["kind"] = "future"
        config["future"] = {"start_date": "2099-01-01", "horizon": 4}
    out = AnalysisDispatcher(catalog).dispatch(
        "preflight_optimization",
        "m1",
        {"config": config},
    )
    assert out["validation_error"] is not None
    assert out["validation_error"]["error_code"] == "invalid_optimization_config"


def test_invalid_output_type_raises_invalid_output_type_not_keyerror():
    with pytest.raises(InvalidOutputTypeError) as excinfo:
        AnalysisDispatcher(FakeCatalog()).dispatch(
            "get_contribution",
            "m1",
            {"output_type": "bogus_type", "filters": {}},
        )
    assert "contribution_metrics" in excinfo.value.details["valid_types"]


# --- get_channel_data / get_training_data (InputDatasetReader-backed ops) ----


class FakeDatasetsCatalog:
    def __init__(self, datasets_reader):
        self._loaded = SimpleNamespace(datasets=datasets_reader)

    def get_model(self, model_id, *, entry=None):
        return self._loaded


def test_get_channel_data_reads_dataframe_directly_with_normalized_filters():
    captured = {}

    class _Datasets:
        def read_channel_data(self, filters):
            assert isinstance(filters, AnalysisFilters)
            captured["filters"] = filters
            return pd.DataFrame(
                [
                    {"channel": "tv", "geo": "US-CA", "spend": 10.0},
                    {"channel": "search", "geo": "US-NY", "spend": 20.0},
                ]
            )

    out = AnalysisDispatcher(FakeDatasetsCatalog(_Datasets())).dispatch(
        "get_channel_data",
        "m1",
        {"filters": {"geos": ["US-CA"]}},
    )
    assert out["model_id"] == "m1"
    assert out["row_count"] == 2
    assert "channel" in out["columns"]
    assert captured["filters"].geos == ["US-CA"]


def test_get_training_data_reports_datasets_and_single_dataset():
    class _Datasets:
        def read_training_datasets(self, datasets, filters):
            assert isinstance(filters, AnalysisFilters)
            assert datasets == ["kpi"]
            return pd.DataFrame([{"time": "2024-01-01", "geo": "US-CA", "kpi": 1.0}])

    out = AnalysisDispatcher(FakeDatasetsCatalog(_Datasets())).dispatch(
        "get_training_data",
        "m1",
        {"datasets": ["kpi"], "filters": {}},
    )
    assert out["datasets"] == ["kpi"]
    assert out["dataset"] == "kpi"
    assert out["row_count"] == 1


def test_get_training_data_multiple_datasets_omits_dataset_field():
    class _Datasets:
        def read_training_datasets(self, datasets, filters):
            assert isinstance(filters, AnalysisFilters)
            assert datasets == ["kpi", "media"]
            return pd.DataFrame([{"time": "2024-01-01", "kpi": 1.0, "media": 2.0}])

    out = AnalysisDispatcher(FakeDatasetsCatalog(_Datasets())).dispatch(
        "get_training_data",
        "m1",
        {"datasets": ["kpi", "media"], "filters": {}},
    )
    assert out["datasets"] == ["kpi", "media"]
    assert "dataset" not in out


# --- get_spend_scenario (guard-heavy) ----------------------------------------


class FakeSpendEngine:
    def __init__(self, *, media=("tv",), rf_media=(), use_kpi=False):
        self._media = list(media)
        self._rf_media = list(rf_media)
        self._use_kpi = use_kpi

    def get_data_inputs(self):
        return {"media": self._media, "rf_media": self._rf_media}

    def resolve_use_kpi(self, filters):
        assert isinstance(filters, AnalysisFilters)
        return self._use_kpi

    def resolve_base_spend(self, channel, filters):
        assert isinstance(filters, AnalysisFilters)
        return 100.0

    def spend_response(self, channel, spends, filters):
        assert isinstance(filters, AnalysisFilters)
        return [
            {"mean": spends[0] * 2.0},
            {"mean": spends[1] * 2.0},
        ]


class FakeSpendCatalog:
    def __init__(self, engine):
        self._loaded = SimpleNamespace(metadata=engine, curves=engine)

    def get_model(self, model_id, *, entry=None):
        return self._loaded


def test_get_spend_scenario_happy_path():
    catalog = FakeSpendCatalog(FakeSpendEngine(media=("tv",)))
    out = AnalysisDispatcher(catalog).dispatch(
        "get_spend_scenario",
        "m1",
        {
            "channel": "tv",
            "spend_increase": 50.0,
            "base_spend": None,
            "filters": {},
        },
    )
    assert out["channel"] == "tv"
    assert out["channel_type"] == "paid_media"
    assert out["outcome_mode"] == "revenue"
    assert out["base_spend"] == 100.0
    assert out["new_spend"] == 150.0
    assert out["base_outcome"]["mean"] == 200.0
    assert out["new_outcome"]["mean"] == 300.0


def test_get_spend_scenario_rf_channel_type():
    catalog = FakeSpendCatalog(FakeSpendEngine(media=(), rf_media=("video",)))
    out = AnalysisDispatcher(catalog).dispatch(
        "get_spend_scenario",
        "m1",
        {
            "channel": "video",
            "spend_increase": 10.0,
            "base_spend": 100.0,
            "filters": {},
        },
    )
    assert out["channel_type"] == "rf"


def test_get_spend_scenario_uses_provided_base_spend_over_resolve():
    catalog = FakeSpendCatalog(FakeSpendEngine(media=("search",)))
    out = AnalysisDispatcher(catalog).dispatch(
        "get_spend_scenario",
        "m1",
        {
            "channel": "search",
            "spend_increase": 20.0,
            "base_spend": 50.0,
            "filters": {},
        },
    )
    assert out["base_spend"] == 50.0
    assert out["new_spend"] == 70.0


def test_get_spend_scenario_summary_contract():
    """get_spend_scenario returns exactly the 15 documented summary keys."""
    expected_keys = frozenset(
        {
            "model_id",
            "channel",
            "channel_type",
            "outcome_mode",
            "base_spend",
            "spend_increase",
            "new_spend",
            "spend_increase_pct",
            "base_outcome",
            "new_outcome",
            "expected_outcome_increase",
            "expected_outcome_increase_pct",
            "efficiency",
            "marginal_efficiency",
            "efficiency_at_new",
        }
    )

    class _Engine:
        def get_data_inputs(self):
            return {"media": ["search"], "rf_media": []}

        def resolve_use_kpi(self, filters):
            return False

        def resolve_base_spend(self, channel, filters):
            return 100.0

        def spend_response(self, channel, points, filters):
            return [
                {"mean": 400.0, "ci_lo": 350.0, "ci_hi": 450.0},
                {"mean": 460.0, "ci_lo": 400.0, "ci_hi": 520.0},
            ]

    engine = _Engine()

    class _Catalog:
        def get_model(self, model_id, *, entry=None):
            return SimpleNamespace(metadata=engine, curves=engine)

    summary = AnalysisDispatcher(_Catalog()).dispatch(
        "get_spend_scenario",
        "test-model",
        {
            "channel": "search",
            "spend_increase": 20.0,
            "base_spend": None,
            "filters": {},
        },
    )

    assert set(summary.keys()) == expected_keys
    assert len(summary) == 15
    assert summary["outcome_mode"] in {"revenue", "kpi"}


def test_get_spend_scenario_unknown_channel_raises():
    catalog = FakeSpendCatalog(FakeSpendEngine(media=("tv",)))
    with pytest.raises(MissingModelDataError):
        AnalysisDispatcher(catalog).dispatch(
            "get_spend_scenario",
            "m1",
            {
                "channel": "ghost",
                "spend_increase": 10.0,
                "base_spend": None,
                "filters": {},
            },
        )


def test_get_spend_scenario_nonpositive_base_spend_raises():
    catalog = FakeSpendCatalog(FakeSpendEngine(media=("tv",)))
    with pytest.raises(MissingModelDataError):
        AnalysisDispatcher(catalog).dispatch(
            "get_spend_scenario",
            "m1",
            {"channel": "tv", "spend_increase": 10.0, "base_spend": 0.0, "filters": {}},
        )


# --- worker.run_analysis IPC contract ----------------------------------------


class _Utf8Summaries:
    def contribution_metrics(self, filters, *, aggregate_times):
        return pd.DataFrame(
            [
                {"geo": "München", "channel": "Réseaux Sociaux", "mean": 1.0},
                {"geo": "東京", "channel": "tv", "mean": 2.0},
            ]
        )


class _Utf8Catalog:
    def get_model(self, model_id, *, entry=None):
        return SimpleNamespace(summaries=_Utf8Summaries())


def _write_request(tmp_path, payload):
    req = tmp_path / "req.json"
    req.write_text(json.dumps(payload), encoding="utf-8")
    return str(req), str(tmp_path / "resp.json")


def test_run_analysis_writes_raw_utf8_not_escapes(tmp_path):
    """Non-ASCII geo and channel names are written as raw UTF-8 bytes."""
    req_path, resp_path = _write_request(
        tmp_path,
        {
            "operation": "get_contribution",
            "model_id": "m1",
            "params": {"output_type": "contribution_metrics", "filters": {}},
        },
    )

    rc = worker.run_analysis(req_path, resp_path, catalog=_Utf8Catalog())

    assert rc == 0
    with open(resp_path, "rb") as f:
        raw = f.read()
    assert "München".encode("utf-8") in raw
    assert "東京".encode("utf-8") in raw
    assert rb"\u00fc" not in raw
    assert rb"\u6771" not in raw
    assert json.loads(raw.decode("utf-8"))["result"]["rows"][0][0] == "München"


class _NanSummaries:
    def contribution_metrics(self, filters, *, aggregate_times):
        assert isinstance(filters, AnalysisFilters)
        return pd.DataFrame([{"channel": "tv", "mean": float("nan")}])


class _NanCatalog:
    def get_model(self, model_id, *, entry=None):
        return SimpleNamespace(summaries=_NanSummaries())


class _BoomCatalog:
    """A catalog whose model lookup raises a plain (non-domain) Exception."""

    def get_model(self, model_id, *, entry=None):
        raise RuntimeError("unexpected boom")


def test_run_analysis_success_writes_ok_payload(tmp_path):
    req_path, resp_path = _write_request(
        tmp_path,
        {
            "operation": "get_contribution",
            "model_id": "m1",
            "params": {"output_type": "contribution_metrics", "filters": {}},
        },
    )
    rc = worker.run_analysis(req_path, resp_path, catalog=FakeCatalog())
    assert rc == 0
    payload = json.loads(Path(resp_path).read_text(encoding="utf-8"))
    assert payload["ok"] is True
    assert payload["result"]["output_type"] == "contribution_metrics"


def test_run_analysis_domain_error_writes_error_payload_rc0(tmp_path):
    req_path, resp_path = _write_request(
        tmp_path,
        {"operation": "nope", "model_id": "m1", "params": {}},
    )
    rc = worker.run_analysis(req_path, resp_path, catalog=FakeCatalog())
    assert rc == 0
    payload = json.loads(Path(resp_path).read_text(encoding="utf-8"))
    assert payload["ok"] is False
    assert payload["error"]["error_code"] == "invalid_output_type"


def test_run_analysis_unexpected_exception_writes_internal_error_rc1(tmp_path):
    req_path, resp_path = _write_request(
        tmp_path,
        {
            "operation": "get_contribution",
            "model_id": "m1",
            "params": {"output_type": "contribution_metrics", "filters": {}},
        },
    )
    rc = worker.run_analysis(req_path, resp_path, catalog=_BoomCatalog())
    assert rc == 1
    payload = json.loads(Path(resp_path).read_text(encoding="utf-8"))
    assert payload["ok"] is False
    assert payload["error"]["error_code"] == "internal_error"


def test_run_analysis_serializes_nan_to_null(tmp_path):
    req_path, resp_path = _write_request(
        tmp_path,
        {
            "operation": "get_contribution",
            "model_id": "m1",
            "params": {"output_type": "contribution_metrics", "filters": {}},
        },
    )
    rc = worker.run_analysis(req_path, resp_path, catalog=_NanCatalog())
    assert rc == 0
    raw = Path(resp_path).read_text(encoding="utf-8")
    assert "NaN" not in raw
    payload = json.loads(raw)
    assert payload["ok"] is True
    assert payload["result"]["rows"] == [["tv", None]]


class _UnserializableSummaries:
    """Returns a value round_measure passes through untouched so orjson fails."""

    def contribution_metrics(self, filters, *, aggregate_times):
        return pd.DataFrame([{"channel": "tv", "mean": object()}])


class _UnserializableCatalog:
    def get_model(self, model_id, *, entry=None):
        return SimpleNamespace(summaries=_UnserializableSummaries())


def test_run_analysis_unserializable_result_falls_back_to_internal_error(tmp_path):
    """F7: unserializable return value writes structured TypeError envelope and rc 1."""
    req_path, resp_path = _write_request(
        tmp_path,
        {
            "operation": "get_contribution",
            "model_id": "m1",
            "params": {"output_type": "contribution_metrics", "filters": {}},
        },
    )
    rc = worker.run_analysis(req_path, resp_path, catalog=_UnserializableCatalog())
    assert rc == 1
    payload = json.loads(Path(resp_path).read_text(encoding="utf-8"))
    assert payload == {
        "ok": False,
        "error": {
            "error_code": "internal_error",
            "message": "TypeError",
            "details": {},
        },
    }


def test_run_analysis_writes_compact_separators(tmp_path):
    req_path, resp_path = _write_request(
        tmp_path,
        {
            "operation": "get_contribution",
            "model_id": "m1",
            "params": {"output_type": "contribution_metrics", "filters": {}},
        },
    )

    rc = worker.run_analysis(req_path, resp_path, catalog=FakeCatalog())

    assert rc == 0
    written = Path(resp_path).read_text(encoding="utf-8")
    assert written == json.dumps(
        json.loads(written), separators=(",", ":"), allow_nan=False
    )


def test_funnel_breakdown_on_single_model_is_metric_not_supported():
    class _Metadata:
        is_full_funnel = False

    class _Catalog:
        def get_model(self, model_id, *, entry=None):
            return SimpleNamespace(metadata=_Metadata())

    with pytest.raises(MetricNotSupportedError, match="not a full-funnel model"):
        AnalysisDispatcher(_Catalog()).dispatch(
            "get_funnel_breakdown",
            "flat",
            {"output_type": "channel_breakdown", "filters": {}},
        )


def test_funnel_breakdown_rejects_unknown_channel():
    class _Metadata:
        is_full_funnel = True
        mediator_names = ["M1"]
        rest_labels = {"M1": "M1 (brand equity, rest)"}

        def paid_channels(self):
            return ["A", "B"]

    class _Catalog:
        def get_model(self, model_id, *, entry=None):
            return SimpleNamespace(metadata=_Metadata())

    with pytest.raises(MissingModelDataError, match="unknown channel"):
        AnalysisDispatcher(_Catalog()).dispatch(
            "get_funnel_breakdown",
            "exp",
            {"output_type": "channel_breakdown", "filters": {"channels": ["Z"]}},
        )


@pytest.mark.parametrize("output_type", ["channel_breakdown", "mediator_lift"])
def test_funnel_breakdown_dispatches_each_output_type_to_its_engine_method(output_type):
    class _Metadata:
        is_full_funnel = True
        mediator_names = ["M1"]
        rest_labels = {"M1": "M1 (brand equity, rest)"}

        def paid_channels(self):
            return ["A", "B"]

    class _Summaries:
        def funnel_channel_breakdown_df(self, filters):
            assert isinstance(filters, AnalysisFilters)
            return pd.DataFrame([{"which": "channel_breakdown"}])

    class _Dynamics:
        def mediator_lift(self, filters):
            assert isinstance(filters, AnalysisFilters)
            return [{"which": "mediator_lift"}]

    class _Catalog:
        def get_model(self, model_id, *, entry=None):
            return SimpleNamespace(
                metadata=_Metadata(), summaries=_Summaries(), dynamics=_Dynamics()
            )

    result = AnalysisDispatcher(_Catalog()).dispatch(
        "get_funnel_breakdown",
        "exp",
        {"output_type": output_type, "filters": {"channels": ["A", "M1"]}},
    )
    assert result["output_type"] == output_type
    assert result["rows"] == [[output_type]]


@pytest.mark.parametrize("output_type", ["channel_breakdown", "mediator_lift"])
def test_funnel_breakdown_accepts_the_brand_equity_label_as_a_channel(output_type):
    seen = {}

    class _Metadata:
        is_full_funnel = True
        mediator_names = ["M1"]
        rest_labels = {"M1": "M1 (brand equity, rest)"}

        def paid_channels(self):
            return ["A", "B"]

    class _Summaries:
        def funnel_channel_breakdown_df(self, filters):
            seen["filters"] = filters
            return pd.DataFrame([{"ok": 1}])

    class _Dynamics:
        def mediator_lift(self, filters):
            seen["filters"] = filters
            return [{"ok": 1}]

    class _Catalog:
        def get_model(self, model_id, *, entry=None):
            return SimpleNamespace(
                metadata=_Metadata(), summaries=_Summaries(), dynamics=_Dynamics()
            )

    result = AnalysisDispatcher(_Catalog()).dispatch(
        "get_funnel_breakdown",
        "exp",
        {
            "output_type": output_type,
            "filters": {"channels": ["M1 (brand equity, rest)", "M1", "A"]},
        },
    )
    assert result["output_type"] == output_type
    assert seen["filters"].channels == ["M1", "A"]


def test_analysis_dispatcher_passes_explicit_entry_and_formats_dataframes_directly(
    monkeypatch,
):
    expected_entry = ModelCatalogEntry(
        model_id="m1",
        display_name="M1",
        source_backend="local",
        source_path="/models/m1.binpb",
        model_format="binpb",
        etag_or_fingerprint="etag-1",
    )

    observed_calls: list[tuple[str, ModelCatalogEntry | None]] = []
    df_builder_calls: list[str] = []
    orig_from_df = TableResultBuilder.from_dataframe

    def spy_from_df(df, **kwargs):
        df_builder_calls.append(
            kwargs.get("output_type") or kwargs.get("dataset") or "table"
        )
        return orig_from_df(df, **kwargs)

    def fail_from_records(*args, **kwargs):
        raise AssertionError("from_records must not be used for DataFrame-backed ops")

    monkeypatch.setattr(
        TableResultBuilder,
        "from_dataframe",
        classmethod(lambda cls, df, **kw: spy_from_df(df, **kw)),
    )
    monkeypatch.setattr(
        TableResultBuilder,
        "from_records",
        classmethod(lambda cls, *a, **kw: fail_from_records(*a, **kw)),
    )

    class _Datasets:
        def read_training_datasets(self, datasets, filters):
            assert isinstance(filters, AnalysisFilters)
            assert datasets == ["kpi"]
            return pd.DataFrame([{"geo": "US-CA", "time": "2024-01-01", "kpi": 42.0}])

        def read_channel_data(self, filters):
            assert isinstance(filters, AnalysisFilters)
            return pd.DataFrame([{"channel": "tv", "geo": "US-CA", "spend": 10.0}])

    class _Summaries:
        def roi_df(self, filters):
            assert isinstance(filters, AnalysisFilters)
            return pd.DataFrame([{"channel": "tv", "metric": "mean", "roi": 2.5}])

        def paid_summary_df(self, filters):
            assert isinstance(filters, AnalysisFilters)
            return pd.DataFrame([{"channel": "tv", "spend": 100.0}])

        def contribution_metrics(self, filters, *, aggregate_times):
            assert isinstance(filters, AnalysisFilters)
            assert aggregate_times is True
            return pd.DataFrame([{"channel": "tv", "incremental_outcome": 50.0}])

    class _Metadata:
        def has_revenue_per_kpi(self):
            return True

    loaded = SimpleNamespace(
        datasets=_Datasets(),
        summaries=_Summaries(),
        metadata=_Metadata(),
    )

    class _Catalog:
        def get_model(self, model_id, *, entry=None):
            observed_calls.append((model_id, entry))
            return loaded

    dispatcher = AnalysisDispatcher(_Catalog())
    assert not hasattr(analysis_ops, "filter_records")
    assert not hasattr(analysis_ops, "sanitize_nan")

    train_out = dispatcher.dispatch(
        "get_training_data",
        "m1",
        {"datasets": ["kpi"], "filters": {"geos": ["US-CA"]}},
        entry=expected_entry,
    )
    chan_out = dispatcher.dispatch(
        "get_channel_data",
        "m1",
        {"filters": {"geos": ["US-CA"]}},
        entry=expected_entry,
    )
    roi_out = dispatcher.dispatch(
        "get_channel_summary",
        "m1",
        {"output_type": "roi", "filters": {}},
        entry=expected_entry,
    )
    paid_out = dispatcher.dispatch(
        "get_channel_summary",
        "m1",
        {"output_type": "paid_summary_metrics", "filters": {}},
        entry=expected_entry,
    )
    contrib_out = dispatcher.dispatch(
        "get_contribution",
        "m1",
        {"output_type": "contribution_metrics", "filters": {}},
        entry=expected_entry,
    )

    assert observed_calls == [("m1", expected_entry)] * 5
    assert len(df_builder_calls) == 5
    assert train_out["dataset"] == "kpi" and train_out["rows"] == [
        ["US-CA", "2024-01-01", 42.0]
    ]
    assert chan_out["rows"] == [["tv", "US-CA", 10.0]]
    assert roi_out["output_type"] == "roi" and roi_out["rows"] == [["tv", "mean", 2.5]]
    assert paid_out["output_type"] == "paid_summary_metrics" and paid_out["rows"] == [
        ["tv", 100.0]
    ]
    assert contrib_out["output_type"] == "contribution_metrics" and contrib_out[
        "rows"
    ] == [["tv", 50.0]]


def test_analysis_ops_has_zero_services_import():
    source_path = Path(analysis_ops.__file__)
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("google_meridian_mcp_server.services")
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            assert not module.startswith("google_meridian_mcp_server.services")
