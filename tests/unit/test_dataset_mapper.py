"""Unit tests for dataset_mapper filter_records helper."""

from __future__ import annotations

from datetime import date

from google_meridian_mcp_server.meridian.dataset_mapper import filter_records


def _rows():
    return [
        {
            "geo": "us",
            "time": "2023-01-01T00:00:00",
            "media_channel": "tv",
            "media_spend": 5.0,
        },
        {
            "geo": "us",
            "time": "2023-02-01T00:00:00",
            "media_channel": "search",
            "media_spend": 3.0,
        },
        {
            "geo": "ca",
            "time": "2023-02-01T00:00:00",
            "media_channel": "tv",
            "media_spend": 4.0,
        },
    ]


def test_filter_records_by_geo_channel_and_date_boundaries():
    by_geo = filter_records(_rows(), geos=["us"])
    assert len(by_geo) == 2 and {r["geo"] for r in by_geo} == {"us"}

    by_channel = filter_records(_rows(), channels=["tv"])
    assert len(by_channel) == 2 and {r["media_channel"] for r in by_channel} == {"tv"}

    # Inclusive start_date-only, end_date-only, and single-day exact-match bounds
    start_only = filter_records(_rows(), start_date=date(2023, 2, 1))
    assert len(start_only) == 2 and all(
        r["time"].startswith("2023-02-01") for r in start_only
    )

    end_only = filter_records(_rows(), end_date=date(2023, 1, 1))
    assert len(end_only) == 1 and end_only[0]["time"].startswith("2023-01-01")

    both = filter_records(
        _rows(), start_date=date(2023, 2, 1), end_date=date(2023, 2, 1)
    )
    assert len(both) == 2 and all(r["time"].startswith("2023-02-01") for r in both)


def test_filter_records_ignores_dimension_when_absent():
    rows = [{"kpi": 10.0}, {"kpi": 12.0}]  # no geo/time/channel columns
    assert filter_records(rows, geos=["us"], channels=["tv"]) == rows
