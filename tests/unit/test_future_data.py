from datetime import date, timedelta

import numpy as np
import pytest

from google_meridian_mcp_server.meridian import future_data as fd

WEEKLY = [
    f"2025-{m:02d}-{d:02d}"
    for (m, d) in [(1, 6), (1, 13), (1, 20), (1, 27), (2, 3), (2, 10)]
]
ORDER = ["ch_0", "ch_1", "ch_2", "rf_ch_0", "rf_ch_1"]


def _weekly_104() -> list[str]:
    # 2024-01-01 .. 2025-12-22 weekly; data covers through 2025-12-28.
    return [
        str(np.datetime64("2024-01-01") + np.timedelta64(7 * i, "D"))
        for i in range(104)
    ]


def test_cadence_and_future_time_labels():
    assert fd.infer_cadence_days(WEEKLY) == 7
    assert fd.future_time_labels(date(2026, 10, 1), 3, 7) == [
        "2026-10-01",
        "2026-10-08",
        "2026-10-15",
    ]


def test_reference_indices_trailing_full_history_and_same_period_last_year():
    daily = [f"2025-01-{d:02d}" for d in range(1, 11)]
    assert fd.reference_indices("trailing", 3, date(2025, 2, 1), daily, 1) == [7, 8, 9]
    # Exact boundary horizon == n must succeed (not raise)
    assert fd.reference_indices("trailing", 10, date(2025, 2, 1), daily, 1) == list(
        range(10)
    )
    assert fd.reference_indices(
        "full_history_average", 2, date(2025, 2, 1), daily[:5], 1
    ) == [0, 1, 2, 3, 4]

    # Cadence-aware 52-week lookback
    weekly_52 = [
        np.datetime_as_string(
            np.datetime64("2025-10-06") + np.timedelta64(7 * i, "D"), unit="D"
        )
        for i in range(52)
    ]
    start = date.fromisoformat(weekly_52[-1]) + timedelta(days=7)
    assert fd.reference_indices("same_period_last_year", 3, start, weekly_52, 7) == [
        0,
        1,
        2,
    ]

    # Target inside last period (2025-12-25 inside 2025-12-22..28) snaps to [103]
    assert fd.reference_indices(
        "same_period_last_year", 1, date(2026, 12, 24), _weekly_104(), 7
    ) == [103]


@pytest.mark.parametrize(
    ("horizon", "start", "times", "cadence", "expected_fragments"),
    [
        (
            3,
            date(2026, 10, 1),
            [f"2026-09-{d:02d}" for d in range(1, 8)],
            1,
            [
                "needs data for 2025-10-01 to 2025-10-03",
                "the planned 2026-10-01 to 2026-10-03",
                "data covers 2026-09-01 to 2026-09-07",
            ],
        ),
        (
            1,
            date(2027, 3, 1),
            _weekly_104(),
            7,
            [
                "needs data for 2026-03-02 to 2026-03-08",
                "data covers 2024-01-01 to 2025-12-28",
            ],
        ),
        (
            4,
            date(2027, 3, 1),
            _weekly_104(),
            7,
            [
                "needs data for 2026-03-02 to 2026-03-29",
                "the planned 2027-03-01 to 2027-03-28",
                "data covers 2024-01-01 to 2025-12-28",
            ],
        ),
        (
            1,
            date(2026, 12, 28),
            _weekly_104(),
            7,
            ["needs data for 2025-12-29 to 2026-01-04"],
        ),
        (
            2,
            date(2026, 12, 24),
            _weekly_104(),
            7,
            [
                "needs data for 2025-12-25 to 2026-01-07",
                "data covers 2024-01-01 to 2025-12-28",
            ],
        ),
    ],
)
def test_reference_indices_same_period_last_year_errors(
    horizon, start, times, cadence, expected_fragments
):
    with pytest.raises(ValueError) as exc:
        fd.reference_indices("same_period_last_year", horizon, start, times, cadence)
    msg = str(exc.value)
    for fragment in expected_fragments:
        assert fragment in msg


def test_normalize_planned_allocation_shares_passthrough_and_errors():
    assert fd.normalize_planned_allocation(None, {"tv": 1.0}, ["tv"]) is None

    carried = {"tv": 500_000.0, "search": 300_000.0, "social": 100_000.0}
    out = fd.normalize_planned_allocation(
        {"tv": 0.4}, carried, ["tv", "search", "social"]
    )
    assert out == pytest.approx([0.4, 0.6 * 3 / 4, 0.6 * 1 / 4])

    with pytest.raises(ValueError, match="unknown"):
        fd.normalize_planned_allocation({"nope": 1.0}, {"tv": 1.0}, ["tv"])

    # Boundary: all-named zero total must raise; exact sum=1.0 with unnamed active must raise
    with pytest.raises(ValueError, match="sum to zero"):
        fd.normalize_planned_allocation({"tv": 0.0}, {"tv": 1.0}, ["tv"])
    with pytest.raises(ValueError, match="left"):
        fd.normalize_planned_allocation(
            {"tv": 1.0}, {"tv": 100.0, "search": 50.0}, ["tv", "search"]
        )


def test_cost_multipliers_channel_keys_and_resolve_budget():
    cpmu = np.array([2.0, 4.0])
    out = fd.apply_cost_multipliers(
        cpmu, {"search": 1.5, "yt_rf": 2.0}, ["tv", "search"]
    )
    assert out.tolist() == [2.0, 6.0]

    fd.validate_channel_keys({"tv": 1.2, "yt_rf": 0.9}, ["tv", "search", "yt_rf"])
    with pytest.raises(ValueError, match="unknown"):
        fd.validate_channel_keys({"nope": 2.0}, ["tv", "search"])

    assert fd.resolve_budget(1000.0, True, 800.0) == 1000.0
    assert fd.resolve_budget(None, True, 800.0) == 800.0
    assert fd.resolve_budget(None, False, 800.0) is None


def test_validate_excluded_channels_valid_and_errors():
    fd.validate_excluded_channels(["ch_0"], None, None, ORDER)
    fd.validate_excluded_channels(None, {"ch_0": 0.5}, {"ch_0": 1.2}, ORDER)

    error_cases = [
        (["nope"], None, None, "unknown"),
        (["ch_0"], {"ch_0": 0.4}, None, "planned_allocation"),
        (["ch_1"], None, {"ch_1": 1.5}, "cost_multipliers"),
        (list(ORDER), None, None, "every channel"),
    ]
    for excluded, planned, costs, match in error_cases:
        with pytest.raises(ValueError, match=match):
            fd.validate_excluded_channels(excluded, planned, costs, ORDER)


def test_apply_exclusions_passthrough_renormalization_bounds_and_all_zero():
    pct = [0.2, 0.2, 0.2, 0.2, 0.2]

    # None passthrough
    new_pct, lo, hi = fd.apply_exclusions(pct, 0.3, 0.3, None, ORDER)
    assert new_pct == pct and lo == [0.3] * 5 and hi == [0.3] * 5

    # Global bounds: zeroes excluded channel and renormalizes remaining
    new_pct, lo, hi = fd.apply_exclusions(pct, 0.3, 0.3, ["ch_0"], ORDER)
    assert new_pct[0] == 0.0 and lo[0] == 0.0 and hi[0] == 0.0
    assert new_pct[1:] == pytest.approx([0.25] * 4)
    assert lo[1:] == [0.3] * 4 and hi[1:] == [0.3] * 4

    # Per-channel bounds list: zeroes only excluded index, preserves others
    lower = [0.1, 0.2, 0.3, 0.4, 0.5]
    upper = [0.5, 0.4, 0.3, 0.2, 0.1]
    new_pct, lo, hi = fd.apply_exclusions(pct, lower, upper, ["ch_2"], ORDER)
    assert new_pct[2] == 0.0 and lo[2] == 0.0 and hi[2] == 0.0
    assert lo == [0.1, 0.2, 0.0, 0.4, 0.5]
    assert hi == [0.5, 0.4, 0.0, 0.2, 0.1]

    # Remaining channels all zero baseline -> raises
    with pytest.raises(ValueError, match="zero baseline"):
        fd.apply_exclusions([1.0, 0.0], 0.3, 0.3, ["a"], ["a", "b"])
