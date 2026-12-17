"""Unit tests for MeridianInterrogator metadata and data extraction helpers."""

from __future__ import annotations

from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from google_meridian_mcp_server.domain.errors import ObjectiveNotAvailableError
from google_meridian_mcp_server.domain.filters import AnalysisFilters
from google_meridian_mcp_server.meridian.interrogator import MeridianInterrogator
from google_meridian_mcp_server.meridian.loaded_model import LoadedModel
from google_meridian_mcp_server.meridian.metadata import ModelMetadataInspector


def _interrogator(*, revenue, rf_channels):
    input_data = SimpleNamespace(
        revenue_per_kpi=object() if revenue else None,
        rf_channel=(__import__("numpy").array(rf_channels) if rf_channels else None),
        media_channel=None,
        non_media_channel=None,
        organic_media_channel=None,
        organic_rf_channel=None,
        control_variable=None,
    )
    return MeridianInterrogator(SimpleNamespace(input_data=input_data))


def test_has_revenue_per_kpi_reflects_input_data():
    assert _interrogator(revenue=True, rf_channels=[]).has_revenue_per_kpi() is True
    assert _interrogator(revenue=False, rf_channels=[]).has_revenue_per_kpi() is False


def test_has_rf_channels_reflects_rf_coord():
    assert _interrogator(revenue=True, rf_channels=["yt"]).has_rf_channels() is True
    assert _interrogator(revenue=True, rf_channels=[]).has_rf_channels() is False


def test_resolve_use_kpi_defaults_from_revenue_capability():
    revenue = _interrogator(revenue=True, rf_channels=[])
    kpi_only = _interrogator(revenue=False, rf_channels=[])
    # No explicit use_kpi -> revenue model queries revenue (False), kpi-only queries kpi (True).
    assert revenue.resolve_use_kpi(AnalysisFilters()) is False
    assert kpi_only.resolve_use_kpi(AnalysisFilters()) is True
    # Explicit use_kpi is honored, except a revenue objective on a model with no revenue per
    # KPI, which is refused (it used to be answered with KPI figures labelled revenue).
    assert revenue.resolve_use_kpi(AnalysisFilters(use_kpi=True)) is True
    assert revenue.resolve_use_kpi(AnalysisFilters(use_kpi=False)) is False
    assert kpi_only.resolve_use_kpi(AnalysisFilters(use_kpi=True)) is True
    with pytest.raises(ObjectiveNotAvailableError) as refused:
        kpi_only.resolve_use_kpi(AnalysisFilters(use_kpi=False))
    # An analysis is not an optimization, so the refusal says what it was asked for.
    assert str(refused.value) == (
        "This model has no revenue per KPI, so it cannot answer in revenue (use_kpi=false). "
        "Omit use_kpi, or set it to true: on this model both give KPI figures, and in an "
        "optimization a target_roas or target_mroas figure is read as a cost per "
        "incremental KPI (CPIK)."
    )
    assert refused.value.error_code == "objective_not_available"


def _build_full_model(is_national=False):
    time_values = ["2024-01-01", "2024-01-08"]
    geos = ["us", "ca"]

    return SimpleNamespace(
        is_national=is_national,
        input_data=SimpleNamespace(
            time=xr.DataArray(
                time_values, coords={"time": time_values}, dims=("time",)
            ),
            geo=xr.DataArray(geos, coords={"geo": geos}, dims=("geo",)),
            population=xr.DataArray([100, 200], coords={"geo": geos}, dims=("geo",)),
            kpi=xr.DataArray(
                [[10.0, 12.0], [7.0, 9.0]],
                coords={"geo": geos, "time": time_values},
                dims=("geo", "time"),
                name="kpi",
            ),
            revenue_per_kpi=xr.DataArray(
                [[2.0, 2.5], [1.5, 2.0]],
                coords={"geo": geos, "time": time_values},
                dims=("geo", "time"),
                name="revenue_per_kpi",
            ),
            media_channel=xr.DataArray(
                ["search"],
                coords={"media_channel": ["search"]},
                dims=("media_channel",),
            ),
            media=xr.DataArray(
                [[[100.0], [110.0]], [[80.0], [90.0]]],
                coords={
                    "geo": geos,
                    "media_time": time_values,
                    "media_channel": ["search"],
                },
                dims=("geo", "media_time", "media_channel"),
                name="media",
            ),
            media_spend=xr.DataArray(
                [[[50.0], [55.0]], [[40.0], [45.0]]],
                coords={"geo": geos, "time": time_values, "media_channel": ["search"]},
                dims=("geo", "time", "media_channel"),
                name="media_spend",
            ),
            rf_channel=xr.DataArray(
                ["youtube"],
                coords={"rf_channel": ["youtube"]},
                dims=("rf_channel",),
            ),
            reach=xr.DataArray(
                [[[70.0], [75.0]], [[60.0], [65.0]]],
                coords={
                    "geo": geos,
                    "media_time": time_values,
                    "rf_channel": ["youtube"],
                },
                dims=("geo", "media_time", "rf_channel"),
                name="reach",
            ),
            frequency=xr.DataArray(
                [[[1.1], [1.2]], [[1.3], [1.4]]],
                coords={
                    "geo": geos,
                    "media_time": time_values,
                    "rf_channel": ["youtube"],
                },
                dims=("geo", "media_time", "rf_channel"),
                name="frequency",
            ),
            rf_spend=xr.DataArray(
                [[[30.0], [32.0]], [[20.0], [22.0]]],
                coords={"geo": geos, "time": time_values, "rf_channel": ["youtube"]},
                dims=("geo", "time", "rf_channel"),
                name="rf_spend",
            ),
            organic_media_channel=xr.DataArray(
                ["email"],
                coords={"organic_media_channel": ["email"]},
                dims=("organic_media_channel",),
            ),
            organic_media=xr.DataArray(
                [[[12.0], [13.0]], [[9.0], [10.0]]],
                coords={
                    "geo": geos,
                    "media_time": time_values,
                    "organic_media_channel": ["email"],
                },
                dims=("geo", "media_time", "organic_media_channel"),
                name="organic_media",
            ),
            organic_rf_channel=xr.DataArray(
                ["podcast"],
                coords={"organic_rf_channel": ["podcast"]},
                dims=("organic_rf_channel",),
            ),
            organic_reach=xr.DataArray(
                [[[8.0], [9.0]], [[6.0], [7.0]]],
                coords={
                    "geo": geos,
                    "media_time": time_values,
                    "organic_rf_channel": ["podcast"],
                },
                dims=("geo", "media_time", "organic_rf_channel"),
                name="organic_reach",
            ),
            organic_frequency=xr.DataArray(
                [[[1.8], [1.9]], [[1.6], [1.7]]],
                coords={
                    "geo": geos,
                    "media_time": time_values,
                    "organic_rf_channel": ["podcast"],
                },
                dims=("geo", "media_time", "organic_rf_channel"),
                name="organic_frequency",
            ),
            non_media_channel=xr.DataArray(
                ["promo"],
                coords={"non_media_channel": ["promo"]},
                dims=("non_media_channel",),
            ),
            non_media_treatments=xr.DataArray(
                [[[2.0], [3.0]], [[1.0], [2.0]]],
                coords={
                    "geo": geos,
                    "time": time_values,
                    "non_media_channel": ["promo"],
                },
                dims=("geo", "time", "non_media_channel"),
                name="non_media_treatments",
            ),
            control_variable=xr.DataArray(
                ["price"],
                coords={"control_variable": ["price"]},
                dims=("control_variable",),
            ),
            controls=xr.DataArray(
                [[[5.0], [6.0]], [[4.0], [5.0]]],
                coords={
                    "geo": geos,
                    "time": time_values,
                    "control_variable": ["price"],
                },
                dims=("geo", "time", "control_variable"),
                name="controls",
            ),
        ),
    )


def test_is_national_handles_bool_and_callable_values():
    assert (
        MeridianInterrogator(_build_full_model(is_national=True)).is_national() is True
    )
    assert (
        MeridianInterrogator(_build_full_model(is_national=lambda: False)).is_national()
        is False
    )


def test_get_geos_info_returns_empty_frame_when_geo_or_population_missing():
    no_geo = MeridianInterrogator(
        SimpleNamespace(input_data=SimpleNamespace(population=None))
    )
    no_population = MeridianInterrogator(
        SimpleNamespace(input_data=SimpleNamespace(geo=None))
    )

    assert list(no_geo.get_geos_info().columns) == ["geo", "population"]
    assert no_geo.get_geos_info().empty
    assert no_population.get_geos_info().empty


def test_get_available_training_datasets_only_returns_present_inputs():
    model = SimpleNamespace(
        input_data=SimpleNamespace(
            kpi=object(),
            controls=object(),
            revenue_per_kpi=None,
            population=None,
            media=None,
            media_spend=None,
            reach=None,
            frequency=None,
            rf_spend=None,
            organic_media=None,
            organic_reach=None,
            organic_frequency=None,
            non_media_treatments=None,
        )
    )

    assert MeridianInterrogator(model).get_available_training_datasets() == [
        "kpi",
        "controls",
    ]


def test_get_data_schema_and_input_columns_include_kpi_only_when_requested():
    interrogator = MeridianInterrogator(_build_full_model())

    schema_without_kpi = interrogator.get_data_schema(include_kpi=False)
    schema_with_kpi = interrogator.get_data_schema(include_kpi=True)
    columns = interrogator.get_input_column_names(include_kpi=True)

    assert "kpi" not in schema_without_kpi
    assert schema_with_kpi["kpi"] == ["kpi"]
    assert schema_with_kpi["population"] == ["population"]
    assert schema_with_kpi["revenue_per_kpi"] == ["revenue_per_kpi"]
    assert columns[:4] == [
        "search",
        "search_spend",
        "youtube_reach",
        "youtube_frequency",
    ]
    assert len(columns) == len(set(columns))


def test_to_python_converts_numpy_and_datetime_values():
    assert MeridianInterrogator._to_python(np.int64(3)) == 3
    assert MeridianInterrogator._to_python(np.float64(1.5)) == 1.5
    assert MeridianInterrogator._to_python(np.bool_(True)) is True
    assert MeridianInterrogator._to_python(np.datetime64("2024-01-01")).startswith(
        "2024-01-01"
    )
    assert MeridianInterrogator._to_python(pd.Timestamp("2024-01-08")).startswith(
        "2024-01-08"
    )


def test_interrogator_delegates_dates_and_size_features_through_loaded_model():
    mmm = _build_full_model()
    mmm.inference_data = SimpleNamespace(
        posterior=SimpleNamespace(sizes={"chain": 2, "draw": 10})
    )
    loaded = LoadedModel("m1", mmm)
    interrogator = MeridianInterrogator(loaded)

    assert interrogator._metadata is loaded.metadata
    assert interrogator._analyzers is loaded.analyzers
    assert interrogator.get_time_dates() == (date(2024, 1, 1), date(2024, 1, 8))
    assert interrogator.size_features() == {
        "n_geos": 2,
        "n_time_units": 2,
        "n_channels": 2,
        "n_posterior_samples": 20,
    }


def _build_changepoint_model(
    *,
    time_values=None,
    paid_channels=("TV", "Search"),
    model_spec=...,
    model_context=None,
):
    if time_values is None:
        time_values = [
            "2024-01-01",
            "2024-01-08",
            "2024-01-15",
            "2024-01-22",
            "2024-01-29",
            "2024-02-05",
        ]
    geos = ["us"]
    input_data = SimpleNamespace(
        time=xr.DataArray(time_values, coords={"time": time_values}, dims=("time",)),
        geo=xr.DataArray(geos, coords={"geo": geos}, dims=("geo",)),
        population=xr.DataArray([100], coords={"geo": geos}, dims=("geo",)),
        kpi=xr.DataArray(
            [[10.0] * len(time_values)],
            coords={"geo": geos, "time": time_values},
            dims=("geo", "time"),
        ),
        revenue_per_kpi=xr.DataArray(
            [[2.0] * len(time_values)],
            coords={"geo": geos, "time": time_values},
            dims=("geo", "time"),
        ),
        media_channel=xr.DataArray(
            list(paid_channels),
            coords={"media_channel": list(paid_channels)},
            dims=("media_channel",),
        ),
        rf_channel=None,
        non_media_channel=None,
        organic_media_channel=None,
        organic_rf_channel=None,
        control_variable=None,
        get_all_paid_channels=lambda: list(paid_channels),
    )
    attrs = {"is_national": False, "input_data": input_data}
    if model_spec is not ...:
        attrs["model_spec"] = model_spec
    if model_context is not None:
        attrs["model_context"] = model_context
    return SimpleNamespace(**attrs)


def test_metadata_changepoints_absent_or_empty_lists_returns_empty():
    models = [
        _build_changepoint_model(),
        _build_changepoint_model(model_spec=SimpleNamespace(changepoints=None)),
        _build_changepoint_model(model_spec=SimpleNamespace(changepoints={})),
        _build_changepoint_model(model_spec=SimpleNamespace(changepoints={"TV": []})),
        _build_changepoint_model(
            model_context=SimpleNamespace(model_spec=SimpleNamespace(changepoints=None))
        ),
    ]
    for mmm in models:
        inspector = ModelMetadataInspector(mmm)
        interrogator = MeridianInterrogator(mmm)
        assert inspector.has_changepoints() is False
        assert inspector.get_changepoints() == {}
        assert inspector.get_changepoint_intervals() == {}
        assert interrogator.has_changepoints() is False
        assert interrogator.get_changepoints() == {}
        assert interrogator.get_changepoint_intervals() == {}
        overview = inspector.get_model_overview()
        assert overview["has_changepoints"] is False
        assert "changepoints" not in overview


def test_metadata_changepoints_normalizes_deduplicates_and_partitions_intervals():
    mmm = _build_changepoint_model(
        model_spec=SimpleNamespace(
            changepoints={
                "Search": [
                    np.datetime64("2024-01-29"),
                    date(2024, 1, 15),
                    "2024-01-15",
                ],
                "TV": ["2024-01-22"],
                "Empty": [],
            }
        )
    )
    inspector = ModelMetadataInspector(mmm)
    interrogator = MeridianInterrogator(mmm)

    assert inspector.has_changepoints() is True
    assert list(inspector.get_changepoints().keys()) == ["TV", "Search"]
    assert inspector.get_changepoints()["TV"] == ["2024-01-22"]
    assert inspector.get_changepoints()["Search"] == ["2024-01-15", "2024-01-29"]
    assert inspector.get_changepoint_intervals()["TV"] == [
        (0, "2024-01-01", "2024-01-15", [0, 1, 2]),
        (1, "2024-01-22", "2024-02-05", [3, 4, 5]),
    ]
    assert inspector.get_changepoint_intervals()["Search"] == [
        (0, "2024-01-01", "2024-01-08", [0, 1]),
        (1, "2024-01-15", "2024-01-22", [2, 3]),
        (2, "2024-01-29", "2024-02-05", [4, 5]),
    ]

    # Forwarding on MeridianInterrogator
    assert interrogator.has_changepoints() is True
    assert interrogator.get_changepoints() == inspector.get_changepoints()
    assert (
        interrogator.get_changepoint_intervals()
        == inspector.get_changepoint_intervals()
    )

    overview = inspector.get_model_overview()
    assert overview["has_changepoints"] is True
    assert overview["changepoints"]["TV"] == {
        "dates": ["2024-01-22"],
        "intervals": [
            {"interval": 0, "start_date": "2024-01-01", "end_date": "2024-01-15"},
            {"interval": 1, "start_date": "2024-01-22", "end_date": "2024-02-05"},
        ],
    }
    assert list(overview["changepoints"].keys()) == ["TV", "Search"]

    # Fallback to model_context.model_spec, unexpected channel sorting, and skipping empty partitions
    mmm_ctx = _build_changepoint_model(
        model_context=SimpleNamespace(
            model_spec=SimpleNamespace(
                changepoints={
                    "Zeta": ["2024-01-01", "2024-03-01"],
                    "Alpha": ["2024-01-15"],
                    "TV": ["2024-01-22"],
                }
            )
        )
    )
    ctx_inspector = ModelMetadataInspector(mmm_ctx)
    assert list(ctx_inspector.get_changepoints().keys()) == ["TV", "Alpha", "Zeta"]
    # For Zeta: d_t < 2024-01-01 is empty, [2024-01-01, 2024-03-01) has all 6 dates, >= 2024-03-01 is empty
    assert ctx_inspector.get_changepoint_intervals()["Zeta"] == [
        (1, "2024-01-01", "2024-02-05", [0, 1, 2, 3, 4, 5]),
    ]
