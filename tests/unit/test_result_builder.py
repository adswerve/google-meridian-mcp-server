"""Unit tests for TableResultBuilder and SpendScenarioFormatter."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from google_meridian_mcp_server.domain.result_builder import (
    SpendScenarioFormatter,
    TableResultBuilder,
)

BOUNDARY_FLOATS = [
    0.0,
    -0.0,
    1.0,
    -1.2345678,
    9.999999e-1,
    1234567.89,
    1e-308,
    1e308,
    1e-12,
    0.0001234567,
]


def test_from_dataframe_columnar_shape_dtypes_and_missing_values():
    df = pd.DataFrame(
        {
            "channel": ["search", "tv", "video"],
            "spend": [1234.5678, np.nan, np.inf],
            "roi": [-np.inf, 0.000123456789, 2.5],
            "clicks": [10, 20, 30],
            "is_paid": [True, False, True],
            "time": [
                pd.Timestamp("2025-01-01"),
                pd.Timestamp("2025-01-08T12:30:00"),
                pd.NaT,
            ],
            "nullable_int": pd.array([1, pd.NA, 3], dtype="Int64"),
        }
    )

    out = TableResultBuilder.from_dataframe(df, model_id="m1", output_type="roi")

    assert out["model_id"] == "m1"
    assert out["output_type"] == "roi"
    assert "dataset" not in out and "datasets" not in out
    assert out["columns"] == [
        "channel",
        "spend",
        "roi",
        "clicks",
        "is_paid",
        "time",
        "nullable_int",
    ]
    assert out["row_count"] == 3 and len(out["rows"]) == 3

    r0, r1, r2 = out["rows"]
    assert r0[:6] == ["search", 1234.57, None, 10, True, "2025-01-01T00:00:00"]
    assert type(r0[3]) is int and type(r0[4]) is bool and r0[6] == 1
    assert r1[:6] == ["tv", None, 0.000123457, 20, False, "2025-01-08T12:30:00"]
    assert type(r1[3]) is int and type(r1[4]) is bool and r1[6] is None
    assert r2[:6] == ["video", None, 2.5, 30, True, None]
    assert type(r2[3]) is int and type(r2[4]) is bool and r2[6] == 3

    # All-non-null Timestamp series fast path
    ts_df = pd.DataFrame(
        {"t": [pd.Timestamp("2025-01-01"), pd.Timestamp("2025-01-08")]}
    )
    ts_out = TableResultBuilder.from_dataframe(ts_df, model_id="m1")
    assert ts_out["rows"] == [["2025-01-01T00:00:00"], ["2025-01-08T00:00:00"]]


def test_round_measure_boundary_parity_non_finite_and_passthrough_types():
    for value in BOUNDARY_FLOATS:
        expected = float(f"{value:.6g}")
        rounded = TableResultBuilder.round_measure(value)
        assert isinstance(rounded, float) and rounded == expected

        df = pd.DataFrame({"val": [value, np.nan, np.inf, -np.inf]})
        out = TableResultBuilder.from_dataframe(df, model_id="m1")
        assert out["rows"][0][0] == expected and math.isfinite(out["rows"][0][0])
        assert out["rows"][1:] == [[None], [None], [None]]

    for non_finite in (
        float("nan"),
        float("inf"),
        float("-inf"),
        np.nan,
        np.inf,
        -np.inf,
        None,
        pd.NaT,
        pd.NA,
    ):
        assert TableResultBuilder.round_measure(non_finite) is None

    # bool, int, str pass through with exact type preserved
    for val in (True, False, 42, "text"):
        res = TableResultBuilder.round_measure(val)
        assert res == val and type(res) is type(val)


def test_from_dataframe_empty_and_from_records_parity():
    for df in (pd.DataFrame(), pd.DataFrame(columns=["channel", "mean"])):
        out = TableResultBuilder.from_dataframe(df, model_id="m1")
        assert out == {"model_id": "m1", "columns": [], "rows": [], "row_count": 0}
        assert out == TableResultBuilder.from_records([], model_id="m1")

    records = [
        {"channel": "search", "spend": 1234.5678, "clicks": 10, "active": True},
        {"channel": "tv", "spend": float("nan"), "clicks": 20, "active": False},
        {"channel": "video", "spend": float("inf"), "clicks": 30, "active": True},
    ]
    from_rec = TableResultBuilder.from_records(
        records,
        model_id="m1",
        output_type="paid_summary_metrics",
        dataset="media_spend",
        datasets=["media_spend"],
    )
    from_df = TableResultBuilder.from_dataframe(
        pd.DataFrame(records),
        model_id="m1",
        output_type="paid_summary_metrics",
        dataset="media_spend",
        datasets=["media_spend"],
    )
    assert from_rec == from_df
    assert from_df["rows"] == [
        ["search", 1234.57, 10, True],
        ["tv", None, 20, False],
        ["video", None, 30, True],
    ]


def test_spend_scenario_formatter_revenue_kpi_negative_marginal_and_zero_denom():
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

    # Revenue mode with 6-sig-fig rounding on nested outcome dicts + exact 15 keys
    rev = SpendScenarioFormatter.build(
        model_id="m1",
        channel="search",
        channel_type="paid_media",
        outcome_mode="revenue",
        base_spend=100.123456,
        spend_increase=20.123456,
        new_spend=120.246912,
        base_outcome={"mean": 400.123456, "ci_lo": 350.987654, "ci_hi": 450.555555},
        new_outcome={"mean": 460.654321, "ci_lo": 400.111111, "ci_hi": 520.999999},
    )
    assert set(rev.keys()) == expected_keys and len(rev) == 15
    assert rev["base_spend"] == 100.123
    assert rev["spend_increase"] == 20.1235
    assert rev["new_spend"] == 120.247
    assert rev["base_outcome"] == {"mean": 400.123, "ci_lo": 350.988, "ci_hi": 450.556}
    assert rev["new_outcome"] == {"mean": 460.654, "ci_lo": 400.111, "ci_hi": 521.0}
    assert rev["efficiency"] == 3.9963
    assert rev["marginal_efficiency"] == 3.00798
    assert rev["efficiency_at_new"] == 3.8309

    # KPI mode (inverted efficiency: spend / outcome)
    kpi = SpendScenarioFormatter.build(
        model_id="m1",
        channel="search",
        channel_type="rf",
        outcome_mode="kpi",
        base_spend=100.0,
        spend_increase=20.0,
        new_spend=120.0,
        base_outcome={"mean": 400.0, "ci_lo": 350.0, "ci_hi": 450.0},
        new_outcome={"mean": 460.0, "ci_lo": 400.0, "ci_hi": 520.0},
    )
    assert kpi["outcome_mode"] == "kpi" and kpi["channel_type"] == "rf"
    assert kpi["efficiency"] == 0.25
    assert kpi["marginal_efficiency"] == 0.333333
    assert kpi["efficiency_at_new"] == 0.26087

    # Negative marginal lift in KPI mode returns signed negative float
    neg_kpi = SpendScenarioFormatter.build(
        model_id="m1",
        channel="search",
        channel_type="paid_media",
        outcome_mode="kpi",
        base_spend=100.0,
        spend_increase=20.0,
        new_spend=120.0,
        base_outcome={"mean": 400.0, "ci_lo": 350.0, "ci_hi": 450.0},
        new_outcome={"mean": 360.0, "ci_lo": 310.0, "ci_hi": 410.0},
    )
    assert isinstance(neg_kpi["marginal_efficiency"], float)
    assert neg_kpi["marginal_efficiency"] == pytest.approx(-0.5)

    # Zero denominators in both revenue and KPI modes -> None ratios
    for mode in ("revenue", "kpi"):
        zero = SpendScenarioFormatter.build(
            model_id="m1",
            channel="search",
            channel_type="paid_media",
            outcome_mode=mode,
            base_spend=0.0,
            spend_increase=0.0,
            new_spend=0.0,
            base_outcome={"mean": 0.0, "ci_lo": 0.0, "ci_hi": 0.0},
            new_outcome={"mean": 0.0, "ci_lo": 0.0, "ci_hi": 0.0},
        )
        assert zero["efficiency"] is None and zero["marginal_efficiency"] is None
        assert zero["efficiency_at_new"] is None
        assert zero["spend_increase_pct"] is None
        assert zero["expected_outcome_increase_pct"] is None
