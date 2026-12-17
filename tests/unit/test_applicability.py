"""Unit tests for the filter applicability table and its helpers.

The table is the single source of truth for which AnalysisFilters fields
each (tool, output_type) can honor. Every test asserts WHICH filter and
WHICH reason -- never merely that a note appeared.
"""

from __future__ import annotations

from datetime import date

import pytest

from google_meridian_mcp_server.domain import applicability as ap
from google_meridian_mcp_server.domain.filters import AnalysisFilters

EXPECTED_APPLICABILITY = {
    ("get_channel_summary", "baseline_summary_metrics"): {
        "start_date",
        "end_date",
        "geos",
        "aggregate_times",
        "use_kpi",
    },
    ("get_channel_summary", "paid_summary_metrics"): {
        "start_date",
        "end_date",
        "geos",
        "aggregate_times",
        "use_kpi",
        "channels",
    },
    ("get_channel_summary", "roi"): {
        "start_date",
        "end_date",
        "geos",
        "aggregate_times",
        "use_kpi",
        "channels",
    },
    ("get_channel_summary", "cpik"): {
        "start_date",
        "end_date",
        "geos",
        "aggregate_times",
        "use_kpi",
        "channels",
    },
    ("get_channel_summary", "marginal_roi"): {
        "start_date",
        "end_date",
        "geos",
        "aggregate_times",
        "use_kpi",
        "channels",
    },
    ("get_channel_summary", "marginal_cpik"): {
        "start_date",
        "end_date",
        "geos",
        "aggregate_times",
        "use_kpi",
        "channels",
    },
    ("get_channel_summary", "roi_over_time"): {
        "geos",
        "channels",
        "use_kpi",
    },
    ("get_channel_summary", "cpik_over_time"): {
        "geos",
        "channels",
    },
    ("get_contribution", "contribution_metrics"): {
        "start_date",
        "end_date",
        "geos",
        "aggregate_times",
        "use_kpi",
        "channels",
        "include_non_paid",
    },
    ("get_contribution", "contribution_metrics_by_time"): {
        "start_date",
        "end_date",
        "geos",
        "use_kpi",
        "channels",
        "include_non_paid",
    },
    ("get_adstock_decay", "adstock_decay"): {"channels"},
    ("get_adstock_decay", "alpha_summary"): {"channels"},
    ("get_response_curves", "response_curves"): {
        "start_date",
        "end_date",
        "geos",
        "use_kpi",
        "channels",
    },
    ("get_response_curves", "response_curve_summary"): {
        "start_date",
        "end_date",
        "geos",
        "use_kpi",
        "channels",
    },
    ("get_reach_frequency", None): {
        "start_date",
        "end_date",
        "geos",
        "use_kpi",
        "channels",
    },
    ("get_model_fit", None): {"start_date", "end_date", "geos", "use_kpi"},
    ("get_channel_data", None): {"start_date", "end_date", "geos", "channels"},
    ("get_training_data", None): {"start_date", "end_date", "geos", "channels"},
    ("get_spend_scenario", None): {"start_date", "end_date", "geos", "use_kpi"},
    ("get_funnel_breakdown", "channel_breakdown"): {
        "start_date",
        "end_date",
        "geos",
        "channels",
        "use_kpi",
    },
    ("get_funnel_breakdown", "mediator_lift"): {
        "start_date",
        "end_date",
        "geos",
        "channels",
    },
}

ADSTOCK = ("get_adstock_decay", "adstock_decay")
ALPHA = ("get_adstock_decay", "alpha_summary")
BY_TIME = ("get_contribution", "contribution_metrics_by_time")
MODEL_FIT = ("get_model_fit", None)
TRAINING = ("get_training_data", None)
SPEND = ("get_spend_scenario", None)

DEFAULTS = {
    "start_date": None,
    "end_date": None,
    "geos": [],
    "channels": [],
    "aggregate_times": True,
    "use_kpi": None,
    "include_non_paid": None,
}

PROBE = {
    "start_date": "2024-07-01",
    "end_date": "2024-09-30",
    "geos": ["US-CA"],
    "channels": ["tv"],
    "aggregate_times": False,
    "use_kpi": True,
    "include_non_paid": False,
}
PROBE_PARSED = {
    "start_date": date(2024, 7, 1),
    "end_date": date(2024, 9, 30),
    "geos": ["US-CA"],
    "channels": ["tv"],
    "aggregate_times": False,
    "use_kpi": True,
    "include_non_paid": False,
}


def test_table_completeness_complement_and_reason_quality():
    """All 21 entries, ALL_FILTER_FIELDS, IGNORED_REASONS complement, and SCOPE_NOTE."""
    assert set(ap.FILTER_APPLICABILITY) == set(EXPECTED_APPLICABILITY)
    assert len(ap.FILTER_APPLICABILITY) == 21
    assert set(ap.ALL_FILTER_FIELDS) == set(AnalysisFilters.model_fields)

    for key, expected in EXPECTED_APPLICABILITY.items():
        assert set(ap.FILTER_APPLICABILITY[key]) == expected, key
        complement = set(ap.ALL_FILTER_FIELDS) - set(expected)
        assert set(ap.IGNORED_REASONS[key]) == complement, key
        for field, text in ap.IGNORED_REASONS[key].items():
            assert len(text) > 30, (key, field, text)
            assert text.strip().lower() != "ignored", (key, field)

    assert ap.SCOPE_NOTE == {
        ADSTOCK: "national, full training window",
        ALPHA: "national, time-invariant",
    }


def test_every_entry_preserves_applicable_and_resets_inapplicable_filters():
    """Every (tool, output_type) honors applicable filters and resets + explains inapplicable ones."""
    for key, applicable in sorted(
        EXPECTED_APPLICABILITY.items(), key=lambda kv: (kv[0][0], kv[0][1] or "")
    ):
        # 1. Applicable filters survive narrowing untouched with no ignored notes
        filters_ok = AnalysisFilters.model_validate({f: PROBE[f] for f in applicable})
        effective_ok, ignored_ok = ap.narrow(filters_ok, key)
        assert ignored_ok == {}, f"{key} reported an applicable filter"
        for field in applicable:
            assert getattr(effective_ok, field) == PROBE_PARSED[field], (key, field)

        # 2. Inapplicable filters are reset to schema defaults with exact reasons
        inapplicable = set(ap.ALL_FILTER_FIELDS) - set(applicable)
        if not inapplicable:
            continue
        filters_bad = AnalysisFilters.model_validate(
            {f: PROBE[f] for f in inapplicable}
        )
        effective_bad, ignored_bad = ap.narrow(filters_bad, key)
        assert set(ignored_bad) == inapplicable, key
        for field in inapplicable:
            assert getattr(effective_bad, field) == DEFAULTS[field], (key, field)
            assert ignored_bad[field] == ap.IGNORED_REASONS[key][field], (key, field)


def test_detection_rule_by_field_kind_and_aggregate_times_on_by_time():
    cases = [
        ({"geos": ["US-CA"]}, {"geos"}),
        ({"geos": []}, set()),
        ({"start_date": "2024-07-01"}, {"start_date"}),
        ({"start_date": None}, set()),
        ({"end_date": "2024-09-30"}, {"end_date"}),
        ({"use_kpi": True}, {"use_kpi"}),
        ({"use_kpi": False}, {"use_kpi"}),
        ({"use_kpi": None}, set()),
        ({"include_non_paid": False}, {"include_non_paid"}),
        ({"include_non_paid": None}, set()),
        ({"aggregate_times": False}, {"aggregate_times"}),
        ({"aggregate_times": True}, {"aggregate_times"}),
        ({}, set()),
    ]
    for payload, expected in cases:
        _, ignored = ap.narrow(AnalysisFilters.model_validate(payload), ADSTOCK)
        assert set(ignored) == expected, payload

    # aggregate_times=True on by_time is still reported (no silent default suppression)
    _, ignored_bt = ap.narrow(
        AnalysisFilters.model_validate({"aggregate_times": True}), BY_TIME
    )
    assert set(ignored_bt) == {"aggregate_times"}
    assert "always per-period" in ignored_bt["aggregate_times"]


def test_narrow_does_not_mutate_caller_or_pollute_narrowed_detection():
    filters = AnalysisFilters.model_validate({"geos": ["US-CA"], "channels": ["tv"]})
    effective, ignored = ap.narrow(filters, ADSTOCK)
    assert filters.geos == ["US-CA"]
    assert effective.geos == []
    assert effective.channels == ["tv"]
    assert set(ignored) == {"geos"}

    # Passing only applicable fields must report nothing (model_copy must not pollute fields_set)
    _, ignored_clean = ap.narrow(
        AnalysisFilters.model_validate({"channels": ["tv"]}), ADSTOCK
    )
    assert ignored_clean == {}

    with pytest.raises(ap.UnregisteredAnalysisKey):
        ap.narrow(AnalysisFilters(), ("get_new_tool", None))


def test_insert_note_key_placement_scope_and_immutability():
    # 1. Dispatch shape (after output_type), with scope + ignored_filters
    dispatch = {
        "model_id": "m1",
        "output_type": "adstock_decay",
        "columns": ["channel"],
        "rows": [["tv"]],
        "row_count": 1,
    }
    snapshot = dict(dispatch)
    out = ap.insert_note(dispatch, ADSTOCK, {"geos": "reason text here"})
    assert dispatch == snapshot  # never mutates cached input
    assert list(out) == [
        "model_id",
        "output_type",
        "scope",
        "ignored_filters",
        "columns",
        "rows",
        "row_count",
    ]
    assert out["scope"] == "national, full training window"
    assert out["ignored_filters"] == {"geos": "reason text here"}

    # 2. No output_type -> after model_id, no scope
    fit = {"model_id": "m1", "columns": ["time"], "rows": [], "row_count": 0}
    out_fit = ap.insert_note(fit, MODEL_FIT, {"channels": "reason text here"})
    assert list(out_fit) == [
        "model_id",
        "ignored_filters",
        "columns",
        "rows",
        "row_count",
    ]
    assert "scope" not in out_fit

    # 3. Training data shape -> after datasets
    td = {
        "model_id": "m1",
        "dataset": "kpi",
        "datasets": ["kpi"],
        "columns": ["time"],
        "rows": [],
        "row_count": 0,
    }
    out_td = ap.insert_note(td, TRAINING, {"use_kpi": "reason text here"})
    assert list(out_td) == [
        "model_id",
        "dataset",
        "datasets",
        "ignored_filters",
        "columns",
        "rows",
        "row_count",
    ]

    # 4. Spend scenario shape -> after channel_type
    ss = {
        "model_id": "m1",
        "channel": "search",
        "channel_type": "paid_media",
        "outcome_mode": "revenue",
        "base_spend": 1000.0,
    }
    out_ss = ap.insert_note(ss, SPEND, {"channels": "reason text here"})
    assert list(out_ss) == [
        "model_id",
        "channel",
        "channel_type",
        "ignored_filters",
        "outcome_mode",
        "base_spend",
    ]

    # 5. Scope emitted even when nothing ignored; identity-only appends; no-op returns unchanged
    alpha_out = ap.insert_note(
        {
            "model_id": "m1",
            "output_type": "alpha_summary",
            "columns": [],
            "rows": [],
            "row_count": 0,
        },
        ALPHA,
        {},
    )
    assert alpha_out["scope"] == "national, time-invariant"
    assert "ignored_filters" not in alpha_out

    assert list(ap.insert_note({"model_id": "m1"}, ADSTOCK, {})) == [
        "model_id",
        "scope",
    ]

    roi = {
        "model_id": "m1",
        "output_type": "roi",
        "columns": [],
        "rows": [],
        "row_count": 0,
    }
    roi_out = ap.insert_note(roi, ("get_channel_summary", "roi"), {})
    assert (
        roi_out == roi and "scope" not in roi_out and "ignored_filters" not in roi_out
    )


def test_roi_over_time_and_cpik_over_time_applicability():
    filters = AnalysisFilters(
        start_date=date(2024, 1, 1),
        end_date=date(2024, 6, 1),
        geos=["G1"],
        channels=["TV"],
        aggregate_times=False,
        include_non_paid=True,
        use_kpi=True,
    )

    eff_roi, ignored_roi = ap.narrow(filters, ("get_channel_summary", "roi_over_time"))
    assert eff_roi.geos == ["G1"]
    assert eff_roi.channels == ["TV"]
    assert eff_roi.use_kpi is True
    assert eff_roi.start_date is None
    assert eff_roi.end_date is None
    assert eff_roi.aggregate_times is True
    assert eff_roi.include_non_paid is None
    assert set(ignored_roi) == {
        "start_date",
        "end_date",
        "aggregate_times",
        "include_non_paid",
    }

    eff_cpik, ignored_cpik = ap.narrow(
        filters, ("get_channel_summary", "cpik_over_time")
    )
    assert eff_cpik.geos == ["G1"]
    assert eff_cpik.channels == ["TV"]
    assert eff_cpik.use_kpi is None
    assert eff_cpik.start_date is None
    assert eff_cpik.end_date is None
    assert eff_cpik.aggregate_times is True
    assert eff_cpik.include_non_paid is None
    assert set(ignored_cpik) == {
        "start_date",
        "end_date",
        "aggregate_times",
        "include_non_paid",
        "use_kpi",
    }
