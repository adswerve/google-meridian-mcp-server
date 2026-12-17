"""Unit tests for AnalysisService orchestration, validation, caching, and filter narrowing."""

from __future__ import annotations

from datetime import date

import pytest
from pydantic import ValidationError

from google_meridian_mcp_server.domain.errors import (
    DatasetNotAvailableError,
    InvalidOutputTypeError,
)
from google_meridian_mcp_server.domain.filters import AnalysisFilters, normalize_filters
from google_meridian_mcp_server.persistence.cache import ResultCache
from google_meridian_mcp_server.services.analysis_service import AnalysisService

DEFAULT_FILTERS = {
    "start_date": None,
    "end_date": None,
    "geos": [],
    "channels": [],
    "aggregate_times": True,
    "include_non_paid": None,
    "use_kpi": None,
}


class FakeRunner:
    """Stand-in for ``WarmWorkerPool``: records calls, returns a stub."""

    def __init__(self, result_factory=None):
        self.calls: list[tuple[str, str, dict]] = []
        self.catalog_entries: list[object] = []
        self._result_factory = result_factory

    async def run(self, operation, model_id, params, *, catalog_entry=None):
        self.calls.append((operation, model_id, params))
        self.catalog_entries.append(catalog_entry)
        if self._result_factory is not None:
            return self._result_factory(operation, model_id, params)
        return {
            "model_id": model_id,
            "output_type": params.get("output_type"),
            "columns": [],
            "rows": [],
            "row_count": 0,
        }


# --- Filter normalization & immutability ------------------------------------


def test_normalize_filters_valid_defaults_dedup_single_day_and_immutability():
    f_empty = normalize_filters(None)
    assert (
        f_empty.aggregate_times is True
        and f_empty.geos == []
        and f_empty.channels == []
    )

    # Single-day window (start_date == end_date) is valid
    f_day = normalize_filters({"start_date": "2024-06-15", "end_date": "2024-06-15"})
    assert f_day.start_date == date(2024, 6, 15) and f_day.end_date == date(2024, 6, 15)

    f_full = normalize_filters(
        {
            "start_date": "2024-01-01",
            "end_date": "2024-12-31",
            "geos": ["us", "uk"],
            "channels": [" tv ", "search", "tv", ""],
            "aggregate_times": False,
            "include_non_paid": True,
            "use_kpi": True,
        }
    )
    assert f_full.start_date == date(2024, 1, 1) and f_full.end_date == date(
        2024, 12, 31
    )
    assert f_full.geos == ["us", "uk"] and f_full.channels == ["tv", "search"]
    assert f_full.aggregate_times is False
    assert f_full.include_non_paid is True and f_full.use_kpi is True

    f_nulls = normalize_filters({"geos": None, "channels": None})
    assert f_nulls.geos == [] and f_nulls.channels == []

    f_frozen = AnalysisFilters(start_date="2024-01-01")
    with pytest.raises(ValidationError):
        f_frozen.start_date = "2025-01-01"


def test_normalize_filters_rejects_invalid_inputs():
    with pytest.raises(ValidationError, match="unexpected"):
        normalize_filters({"unexpected": True})
    with pytest.raises(ValidationError, match="start_date"):
        normalize_filters({"start_date": "2024-12-31", "end_date": "2024-01-01"})
    with pytest.raises(TypeError):
        normalize_filters({"channels": "search"})
    with pytest.raises(TypeError):
        normalize_filters({"geos": ["us", 3]})


def test_invalid_output_type_error_payload():
    err = InvalidOutputTypeError("bad_type", ["roi", "cpik"])
    assert err.error_code == "invalid_output_type"
    assert "bad_type" in str(err)
    assert err.details["valid_types"] == ["roi", "cpik"]


# --- Tool routing ------------------------------------------------------------


async def test_all_analysis_methods_route_expected_operation_and_params():
    r = FakeRunner()
    svc = AnalysisService(runner=r, result_cache=None)

    await svc.get_contribution("m1", "contribution_metrics", None)
    assert r.calls[-1] == (
        "get_contribution",
        "m1",
        {"output_type": "contribution_metrics", "filters": DEFAULT_FILTERS},
    )

    await svc.get_channel_summary("m1", "roi", {"channels": ["tv"]})
    assert r.calls[-1] == (
        "get_channel_summary",
        "m1",
        {"output_type": "roi", "filters": {**DEFAULT_FILTERS, "channels": ["tv"]}},
    )

    await svc.get_adstock_decay("m1", "adstock_decay", None)
    assert r.calls[-1] == (
        "get_adstock_decay",
        "m1",
        {"output_type": "adstock_decay", "filters": DEFAULT_FILTERS},
    )

    await svc.get_response_curves("m1", "response_curves", None)
    assert r.calls[-1] == (
        "get_response_curves",
        "m1",
        {"output_type": "response_curves", "filters": DEFAULT_FILTERS},
    )

    await svc.get_reach_frequency("m1", None)
    assert r.calls[-1] == ("get_reach_frequency", "m1", {"filters": DEFAULT_FILTERS})

    await svc.get_model_fit("m1", {"geos": ["us"], "use_kpi": True})
    assert r.calls[-1] == (
        "get_model_fit",
        "m1",
        {"filters": {**DEFAULT_FILTERS, "geos": ["us"], "use_kpi": True}},
    )

    await svc.get_channel_data("m1", None)
    assert r.calls[-1] == ("get_channel_data", "m1", {"filters": DEFAULT_FILTERS})

    await svc.get_training_data("m1", ["kpi", "media_spend", "kpi"], None)
    assert r.calls[-1] == (
        "get_training_data",
        "m1",
        {"datasets": ["kpi", "media_spend"], "filters": DEFAULT_FILTERS},
    )

    await svc.get_training_data("m1", "kpi", None)
    assert r.calls[-1][2]["datasets"] == ["kpi"]

    await svc.get_spend_scenario("m1", "search", 20.0, 50.0, None)
    assert r.calls[-1] == (
        "get_spend_scenario",
        "m1",
        {
            "channel": "search",
            "spend_increase": 20.0,
            "base_spend": 50.0,
            "filters": DEFAULT_FILTERS,
        },
    )

    await svc.get_funnel_breakdown("exp", "channel_breakdown", {"channels": ["A"]})
    assert r.calls[-1] == (
        "get_funnel_breakdown",
        "exp",
        {
            "output_type": "channel_breakdown",
            "filters": {**DEFAULT_FILTERS, "channels": ["A"]},
        },
    )
    assert all(entry is None for entry in r.catalog_entries)


# --- Overview decoration (via public get_model_overview) ---------------------


async def test_get_model_overview_decorates_revenue_kpi_only_rf_and_full_funnel():
    # 1. Revenue + RF + geo model
    raw_rev = {
        "model_id": "m1",
        "model_type": "geo",
        "available_training_datasets": ["kpi", "media", "media_spend"],
        "has_revenue_per_kpi": True,
        "media_channels": ["search", "tv"],
        "rf_channels": ["youtube"],
        "geo_names": ["us", "ca"],
    }
    r = FakeRunner(result_factory=lambda op, mid, params: dict(raw_rev))
    out = await AnalysisService(runner=r, result_cache=None).get_model_overview("m1")
    assert r.calls == [("get_model_overview", "m1", {})]
    opts = out["available_tool_options"]
    assert opts["get_training_data"] == {"dataset": ["kpi", "media", "media_spend"]}
    assert opts["get_channel_summary"]["output_type"] == [
        "baseline_summary_metrics",
        "paid_summary_metrics",
        "roi",
        "cpik",
        "marginal_roi",
        "marginal_cpik",
    ]
    assert opts["get_spend_scenario"] == {"channel": ["search", "tv", "youtube"]}
    assert opts["run_optimization"] == {
        "channels": ["search", "tv", "youtube"],
        "geos": ["us", "ca"],
        "use_kpi_togglable": True,
        "scenarios": ["fixed_budget", "target_roas", "target_mroas"],
        "has_changepoints": False,
    }
    assert opts["get_reach_frequency"] == {}
    assert "get_funnel_breakdown" not in opts

    # 2. KPI-only + no RF + missing has_revenue_per_kpi key defaults to False
    raw_kpi = {
        "available_training_datasets": ["kpi"],
        "rf_channels": [],
        "media_channels": ["search"],
        "geo_names": ["us"],
    }
    r_kpi = FakeRunner(result_factory=lambda op, mid, params: dict(raw_kpi))
    out_kpi = await AnalysisService(runner=r_kpi, result_cache=None).get_model_overview(
        "m2"
    )
    kpi_opts = out_kpi["available_tool_options"]
    assert "roi" not in kpi_opts["get_channel_summary"]["output_type"]
    assert "marginal_roi" not in kpi_opts["get_channel_summary"]["output_type"]
    assert "cpik" in kpi_opts["get_channel_summary"]["output_type"]
    assert "get_reach_frequency" not in kpi_opts
    assert kpi_opts["run_optimization"]["use_kpi_togglable"] is False

    # 3. Full-funnel model advertises get_funnel_breakdown; single does not
    raw_ff = {
        **raw_rev,
        "rf_channels": [],
        "media_channels": ["A", "B", "C"],
        "funnel": "full_funnel",
        "full_funnel": {
            "mediators": [
                {
                    "name": "M1",
                    "driven_by": ["A"],
                    "brand_equity_label": "M1 (brand equity, rest)",
                }
            ]
        },
    }
    r_ff = FakeRunner(result_factory=lambda op, mid, params: dict(raw_ff))
    out_ff = await AnalysisService(runner=r_ff, result_cache=None).get_model_overview(
        "exp"
    )
    assert out_ff["available_tool_options"]["get_funnel_breakdown"] == {
        "output_type": ["channel_breakdown", "mediator_lift"],
        "channels": ["A", "B", "C", "M1"],
        "mediators": ["M1"],
    }


async def test_decorate_overview_gates_over_time_summary_types():
    base = {
        "available_training_datasets": ["kpi", "media", "media_spend"],
        "media_channels": ["TV", "Search"],
        "rf_channels": [],
        "geo_names": ["us"],
    }

    # 1. No changepoints + revenue
    raw_no_cp = {**base, "has_revenue_per_kpi": True, "has_changepoints": False}
    out_no_cp = await AnalysisService(
        runner=FakeRunner(result_factory=lambda *_: dict(raw_no_cp)),
        result_cache=None,
    ).get_model_overview("m1")
    opts_no_cp = out_no_cp["available_tool_options"]
    assert "roi_over_time" not in opts_no_cp["get_channel_summary"]["output_type"]
    assert "cpik_over_time" not in opts_no_cp["get_channel_summary"]["output_type"]
    assert opts_no_cp["run_optimization"]["has_changepoints"] is False
    assert "changepoint_channels" not in opts_no_cp["run_optimization"]
    assert "changepoint_effects" not in opts_no_cp["run_optimization"]

    # 2. Changepoints + revenue
    raw_cp_rev = {
        **base,
        "has_revenue_per_kpi": True,
        "has_changepoints": True,
        "changepoints": {
            "TV": {
                "dates": ["2024-01-22"],
                "intervals": [
                    {
                        "interval": 0,
                        "start_date": "2024-01-01",
                        "end_date": "2024-01-15",
                    },
                    {
                        "interval": 1,
                        "start_date": "2024-01-22",
                        "end_date": "2024-02-05",
                    },
                ],
            }
        },
    }
    out_cp_rev = await AnalysisService(
        runner=FakeRunner(result_factory=lambda *_: dict(raw_cp_rev)),
        result_cache=None,
    ).get_model_overview("m2")
    opts_cp_rev = out_cp_rev["available_tool_options"]
    assert "roi_over_time" in opts_cp_rev["get_channel_summary"]["output_type"]
    assert "cpik_over_time" in opts_cp_rev["get_channel_summary"]["output_type"]
    assert opts_cp_rev["run_optimization"]["has_changepoints"] is True
    assert opts_cp_rev["run_optimization"]["changepoint_channels"] == ["TV"]
    assert opts_cp_rev["run_optimization"]["changepoint_effects"] == [
        "latest",
        "history",
        "interval",
        "intervals",
    ]

    # 3. Changepoints + KPI-only (has_revenue_per_kpi=False)
    raw_cp_kpi = {**raw_cp_rev, "has_revenue_per_kpi": False}
    out_cp_kpi = await AnalysisService(
        runner=FakeRunner(result_factory=lambda *_: dict(raw_cp_kpi)),
        result_cache=None,
    ).get_model_overview("m3")
    opts_cp_kpi = out_cp_kpi["available_tool_options"]
    assert "cpik_over_time" in opts_cp_kpi["get_channel_summary"]["output_type"]
    assert "roi_over_time" not in opts_cp_kpi["get_channel_summary"]["output_type"]
    assert opts_cp_kpi["run_optimization"]["has_changepoints"] is True
    assert opts_cp_kpi["run_optimization"]["changepoint_channels"] == ["TV"]


# --- No-spawn validation guards ---------------------------------------------


async def test_pure_validation_short_circuits_without_spawning():
    r = FakeRunner()
    svc = AnalysisService(runner=r, result_cache=None)

    for method in (
        "get_contribution",
        "get_channel_summary",
        "get_adstock_decay",
        "get_response_curves",
        "get_funnel_breakdown",
    ):
        with pytest.raises(InvalidOutputTypeError):
            await getattr(svc, method)("m1", "bogus", None)

    for bad_dataset in (["unknown"], []):
        with pytest.raises(DatasetNotAvailableError):
            await svc.get_training_data("m1", bad_dataset, None)

    # Filter normalization runs before dataset validation
    with pytest.raises(ValidationError):
        await svc.get_training_data("m1", "not_a_dataset", {"start_date": "nonsense"})

    assert r.calls == []


# --- Filter narrowing wiring & cache behavior -------------------------------

WIRING_CASES = [
    (
        "get_channel_summary",
        {"output_type": "baseline_summary_metrics"},
        "channels",
        ["tv"],
    ),
    ("get_channel_summary", {"output_type": "roi"}, "include_non_paid", False),
    (
        "get_contribution",
        {"output_type": "contribution_metrics_by_time"},
        "aggregate_times",
        False,
    ),
    ("get_adstock_decay", {"output_type": "adstock_decay"}, "geos", ["US-CA"]),
    (
        "get_response_curves",
        {"output_type": "response_curves"},
        "include_non_paid",
        True,
    ),
    ("get_reach_frequency", {}, "aggregate_times", False),
    ("get_model_fit", {}, "channels", ["tv"]),
    ("get_channel_data", {}, "use_kpi", True),
    ("get_training_data", {"dataset": "kpi"}, "use_kpi", True),
    (
        "get_spend_scenario",
        {"channel": "search", "spend_increase": 100.0, "base_spend": None},
        "channels",
        ["tv"],
    ),
    ("get_funnel_breakdown", {"output_type": "mediator_lift"}, "use_kpi", True),
    (
        "get_funnel_breakdown",
        {"output_type": "channel_breakdown"},
        "include_non_paid",
        True,
    ),
]


async def test_every_service_method_narrows_inapplicable_and_stays_clean_when_unfiltered():
    for method, kwargs, field, value in WIRING_CASES:
        r = FakeRunner()
        svc = AnalysisService(runner=r, result_cache=None)

        out = await getattr(svc, method)("m1", filters={field: value}, **kwargs)
        _, _, params = r.calls[0]
        assert params["filters"][field] == DEFAULT_FILTERS[field], (method, field)
        assert field in out.get("ignored_filters", {}), (method, field)
        assert len(out["ignored_filters"][field]) > 30, (method, field)

        clean = await getattr(svc, method)("m1", filters=None, **kwargs)
        assert "ignored_filters" not in clean, (method, kwargs)
        if method != "get_adstock_decay":
            assert "scope" not in clean, (method, kwargs)
        else:
            assert clean["scope"] == "national, full training window"


async def test_cache_shares_narrowed_entries_without_note_poisoning_and_separates_applicable():
    cache = ResultCache(enabled=True, ttl_seconds=None)
    r = FakeRunner()
    svc = AnalysisService(runner=r, result_cache=cache)

    # Identical calls hit cache without spawning
    first = await svc.get_contribution("m1", "contribution_metrics", None)
    second = await svc.get_contribution("m1", "contribution_metrics", None)
    assert first == second and len(r.calls) == 1

    # Windowed and unfiltered adstock share one cache entry, each gets its own note, no poisoning
    r_ad = FakeRunner()
    svc_ad = AnalysisService(runner=r_ad, result_cache=ResultCache(enabled=True))
    windowed = await svc_ad.get_adstock_decay(
        "m1",
        "adstock_decay",
        {"start_date": "2024-07-01", "end_date": "2024-09-30", "geos": ["US-CA"]},
    )
    plain = await svc_ad.get_adstock_decay("m1", "adstock_decay", None)
    assert len(r_ad.calls) == 1
    assert set(windowed["ignored_filters"]) == {"start_date", "end_date", "geos"}
    assert windowed["scope"] == "national, full training window"
    assert (
        "ignored_filters" not in plain
        and plain["scope"] == "national, full training window"
    )

    # Applicable filters still produce distinct cache keys
    r_fit = FakeRunner()
    svc_fit = AnalysisService(runner=r_fit, result_cache=ResultCache(enabled=True))
    await svc_fit.get_model_fit("m1", {"use_kpi": True})
    await svc_fit.get_model_fit("m1", {"use_kpi": False})
    assert len(r_fit.calls) == 2
