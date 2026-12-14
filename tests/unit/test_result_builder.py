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


def test_from_dataframe_columnar_shape_and_dtypes():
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
        }
    )

    out = TableResultBuilder.from_dataframe(
        df,
        model_id="m1",
        output_type="roi",
    )

    assert out["model_id"] == "m1"
    assert out["output_type"] == "roi"
    assert "dataset" not in out
    assert "datasets" not in out
    assert out["columns"] == ["channel", "spend", "roi", "clicks", "is_paid", "time"]
    assert out["row_count"] == 3
    assert len(out["rows"]) == 3

    # Row 0: finite float rounded to 6 sig figs, -inf -> None, native int/bool, ISO timestamp
    r0 = out["rows"][0]
    assert r0[0] == "search"
    assert r0[1] == 1234.57
    assert r0[2] is None
    assert r0[3] == 10 and type(r0[3]) is int
    assert r0[4] is True and type(r0[4]) is bool
    assert r0[5] == "2025-01-01T00:00:00"

    # Row 1: nan -> None, small float rounded, False bool, ISO datetime
    r1 = out["rows"][1]
    assert r1[0] == "tv"
    assert r1[1] is None
    assert r1[2] == 0.000123457
    assert r1[3] == 20 and type(r1[3]) is int
    assert r1[4] is False and type(r1[4]) is bool
    assert r1[5] == "2025-01-08T12:30:00"

    # Row 2: +inf -> None, NaT -> None
    r2 = out["rows"][2]
    assert r2[0] == "video"
    assert r2[1] is None
    assert r2[2] == 2.5
    assert r2[3] == 30 and type(r2[3]) is int
    assert r2[4] is True and type(r2[4]) is bool
    assert r2[5] is None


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


@pytest.mark.parametrize("value", BOUNDARY_FLOATS)
def test_round_measure_boundary_parity_with_6g(value):
    expected = float(f"{value:.6g}")

    # Single-value helper parity
    rounded = TableResultBuilder.round_measure(value)
    assert isinstance(rounded, float)
    assert rounded == expected

    # DataFrame float column parity
    df = pd.DataFrame({"val": [value, np.nan, np.inf, -np.inf]})
    out = TableResultBuilder.from_dataframe(df, model_id="m1")
    assert out["rows"][0][0] == expected
    assert isinstance(out["rows"][0][0], float)
    assert math.isfinite(out["rows"][0][0])
    assert out["rows"][1][0] is None
    assert out["rows"][2][0] is None
    assert out["rows"][3][0] is None


def test_round_measure_non_finite_returns_none():
    for non_finite in (
        float("nan"),
        float("inf"),
        float("-inf"),
        np.nan,
        np.inf,
        -np.inf,
    ):
        assert TableResultBuilder.round_measure(non_finite) is None


def test_from_dataframe_empty_returns_empty_columns_and_rows():
    empty_no_cols = pd.DataFrame()
    empty_with_cols = pd.DataFrame(columns=["channel", "mean"])

    for df in (empty_no_cols, empty_with_cols):
        out = TableResultBuilder.from_dataframe(df, model_id="m1")
        assert out == {
            "model_id": "m1",
            "columns": [],
            "rows": [],
            "row_count": 0,
        }
        assert out == TableResultBuilder.from_records([], model_id="m1")


def test_from_records_matches_from_dataframe():
    records = [
        {"channel": "search", "spend": 1234.5678, "clicks": 10, "active": True},
        {"channel": "tv", "spend": float("nan"), "clicks": 20, "active": False},
        {"channel": "video", "spend": float("inf"), "clicks": 30, "active": True},
    ]
    df = pd.DataFrame(records)

    from_rec = TableResultBuilder.from_records(
        records,
        model_id="m1",
        output_type="paid_summary_metrics",
        dataset="media_spend",
        datasets=["media_spend"],
    )
    from_df = TableResultBuilder.from_dataframe(
        df,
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


def test_spend_scenario_formatter_revenue_and_kpi_and_zero_denom():
    # Revenue mode with 6-sig-fig rounding on nested outcome dicts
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
    assert rev["model_id"] == "m1"
    assert rev["outcome_mode"] == "revenue"
    assert rev["base_spend"] == 100.123
    assert rev["spend_increase"] == 20.1235
    assert rev["new_spend"] == 120.247
    assert rev["base_outcome"] == {
        "mean": 400.123,
        "ci_lo": 350.988,
        "ci_hi": 450.556,
    }
    assert rev["new_outcome"] == {
        "mean": 460.654,
        "ci_lo": 400.111,
        "ci_hi": 521.0,
    }
    assert rev["efficiency"] == float(f"{400.123456 / 100.123456:.6g}")
    assert rev["marginal_efficiency"] == float(
        f"{(460.654321 - 400.123456) / 20.123456:.6g}"
    )
    assert rev["efficiency_at_new"] == float(f"{460.654321 / 120.246912:.6g}")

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
    assert kpi["outcome_mode"] == "kpi"
    assert kpi["channel_type"] == "rf"
    assert kpi["efficiency"] == 0.25
    assert kpi["marginal_efficiency"] == 0.333333
    assert kpi["efficiency_at_new"] == 0.26087

    # Zero base_spend and zero spend_increase in revenue mode -> None ratios
    zero_rev = SpendScenarioFormatter.build(
        model_id="m1",
        channel="search",
        channel_type="paid_media",
        outcome_mode="revenue",
        base_spend=0.0,
        spend_increase=0.0,
        new_spend=0.0,
        base_outcome={"mean": 0.0, "ci_lo": 0.0, "ci_hi": 0.0},
        new_outcome={"mean": 0.0, "ci_lo": 0.0, "ci_hi": 0.0},
    )
    assert zero_rev["spend_increase_pct"] is None
    assert zero_rev["expected_outcome_increase_pct"] is None
    assert zero_rev["efficiency"] is None
    assert zero_rev["marginal_efficiency"] is None
    assert zero_rev["efficiency_at_new"] is None
