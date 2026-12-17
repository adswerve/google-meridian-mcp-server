"""Real-model Meridian 2.3.0 changepoint parity and optimization integration tests."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd
import pytest

from google_meridian_mcp_server.domain.filters import AnalysisFilters
from google_meridian_mcp_server.domain.optimization import (
    FixedBudgetScenario,
    FutureBlock,
    FutureOptimizationConfig,
    HistoryChangepointEffect,
    IntervalChangepointEffect,
    LatestChangepointEffect,
    OptimizationConfig,
)
from google_meridian_mcp_server.meridian.loaded_model import LoadedModel

pytestmark = pytest.mark.integration

RTOL = 1e-5
ATOL = 1e-6


@pytest.fixture(scope="module")
def changepoint_model() -> tuple[LoadedModel, Any, list[str]]:
    """Fit one tiny Meridian 2.3.0 model with a single changepoint on Channel0."""
    from meridian.data import load
    from meridian.model import model, spec

    rng = np.random.default_rng(42)
    n_geos = 2
    n_times = 10
    times = (
        pd.date_range("2023-01-02", periods=n_times, freq="7D")
        .strftime("%Y-%m-%d")
        .tolist()
    )

    frames = []
    for g in range(n_geos):
        scale = float(g + 1)
        ch0_imp = rng.gamma(4.0, 2000.0 * scale, n_times)
        ch1_imp = rng.gamma(4.0, 1500.0 * scale, n_times)
        control = rng.normal(0.0, 1.0, n_times)
        kpi = (
            1000.0 * scale
            + 0.005 * ch0_imp
            + 0.004 * ch1_imp
            + 15.0 * control
            + rng.normal(0.0, 30.0, n_times)
        )
        frames.append(
            pd.DataFrame(
                {
                    "geo": f"geo_{g}",
                    "time": times,
                    "population": 100_000.0 * scale,
                    "kpi": np.clip(kpi, 1.0, None),
                    "revenue_per_kpi": 2.0,
                    "control": control,
                    "Channel0_impression": ch0_imp,
                    "Channel0_spend": ch0_imp * 0.02,
                    "Channel1_impression": ch1_imp,
                    "Channel1_spend": ch1_imp * 0.02,
                }
            )
        )

    df = pd.concat(frames, ignore_index=True)
    input_data = load.DataFrameDataLoader(
        df,
        kpi_type="non_revenue",
        coord_to_columns=load.CoordToColumns(
            time="time",
            geo="geo",
            population="population",
            kpi="kpi",
            revenue_per_kpi="revenue_per_kpi",
            controls=["control"],
            media=["Channel0_impression", "Channel1_impression"],
            media_spend=["Channel0_spend", "Channel1_spend"],
        ),
        media_to_channel={
            "Channel0_impression": "Channel0",
            "Channel1_impression": "Channel1",
        },
        media_spend_to_channel={
            "Channel0_spend": "Channel0",
            "Channel1_spend": "Channel1",
        },
    ).load()

    model_spec = spec.ModelSpec(changepoints={"Channel0": [times[5]]})
    mmm = model.Meridian(input_data=input_data, model_spec=model_spec)
    mmm.sample_prior(n_draws=10, seed=0)
    mmm.sample_posterior(
        n_chains=2,
        n_adapt=5,
        n_burnin=5,
        n_keep=5,
        seed=1,
    )
    loaded = LoadedModel("changepoint-parity", mmm)
    return loaded, mmm, times


def test_roi_and_cpik_over_time_match_meridian_native(changepoint_model) -> None:
    from meridian.analysis import analyzer as analyzer_mod

    loaded, mmm, times = changepoint_model
    native_analyzer = analyzer_mod.Analyzer(mmm)

    # 1. ROI over time parity vs native Meridian _roi_by_changepoint_interval(use_kpi=False)
    native_roi = native_analyzer._roi_by_changepoint_interval(use_kpi=False)
    roi_df = loaded.summaries.roi_over_time_df(AnalysisFilters())

    assert set(roi_df["channel"].unique()) == {"Channel0"}
    n_intervals = int(native_roi.sizes["changepoint_interval"])
    assert n_intervals == 2

    native_dates: list[tuple[str, str]] = []
    for idx in range(n_intervals):
        expected_start = str(
            native_roi["start_date"]
            .sel(channel="Channel0", changepoint_interval=idx)
            .item()
        )
        expected_end = str(
            native_roi["end_date"]
            .sel(channel="Channel0", changepoint_interval=idx)
            .item()
        )
        native_dates.append((expected_start, expected_end))

        sub = roi_df[(roi_df["channel"] == "Channel0") & (roi_df["interval"] == idx)]
        assert set(sub["start_date"].unique()) == {expected_start}
        assert set(sub["end_date"].unique()) == {expected_end}

        actual_by_metric = dict(zip(sub["metric"], sub["roi"], strict=True))
        for metric in ("mean", "ci_lo", "ci_hi"):
            expected_val = float(
                native_roi["roi"]
                .sel(channel="Channel0", changepoint_interval=idx, metric=metric)
                .item()
            )
            assert np.allclose(
                actual_by_metric[metric], expected_val, rtol=RTOL, atol=ATOL
            ), (
                f"ROI mismatch at interval {idx} metric {metric}: {actual_by_metric[metric]} vs {expected_val}"
            )

    # 2. CPIK over time parity vs native Meridian _cpik_by_changepoint_interval()
    native_cpik = native_analyzer._cpik_by_changepoint_interval()
    cpik_df = loaded.summaries.cpik_over_time_df(AnalysisFilters())

    assert set(cpik_df["channel"].unique()) == {"Channel0"}
    for idx in range(n_intervals):
        expected_start = str(
            native_cpik["start_date"]
            .sel(channel="Channel0", changepoint_interval=idx)
            .item()
        )
        expected_end = str(
            native_cpik["end_date"]
            .sel(channel="Channel0", changepoint_interval=idx)
            .item()
        )

        sub = cpik_df[(cpik_df["channel"] == "Channel0") & (cpik_df["interval"] == idx)]
        assert set(sub["start_date"].unique()) == {expected_start}
        assert set(sub["end_date"].unique()) == {expected_end}

        actual_by_metric = dict(zip(sub["metric"], sub["cpik"], strict=True))
        for metric in ("median", "ci_lo", "ci_hi"):
            expected_val = float(
                native_cpik["cpik"]
                .sel(channel="Channel0", changepoint_interval=idx, metric=metric)
                .item()
            )
            assert np.allclose(
                actual_by_metric[metric], expected_val, rtol=RTOL, atol=ATOL
            ), (
                f"CPIK mismatch at interval {idx} metric {metric}: {actual_by_metric[metric]} vs {expected_val}"
            )

    # 3. Model overview changepoint metadata matches Meridian's dates
    overview = loaded.metadata.get_model_overview()
    assert overview["has_changepoints"] is True
    assert "Channel0" in overview["changepoints"]
    ch0_intervals = overview["changepoints"]["Channel0"]["intervals"]
    assert len(ch0_intervals) == n_intervals
    assert [(iv["start_date"], iv["end_date"]) for iv in ch0_intervals] == native_dates
    assert overview["changepoints"]["Channel0"]["dates"] == [times[5]]


def _assert_valid_allocation(result: dict[str, Any]) -> dict[str, float]:
    assert {"summary", "channel_tables", "allocation", "spend_delta"} <= result.keys()
    optimized_rows = result["channel_tables"]["optimized"]
    assert {row["channel"] for row in optimized_rows} == {"Channel0", "Channel1"}
    spends = {row["channel"]: float(row["spend"]) for row in optimized_rows}
    assert all(np.isfinite(v) and v >= 0.0 for v in spends.values())
    assert sum(spends.values()) > 0.0
    return spends


def test_changepoint_optimization_historical_and_future(changepoint_model) -> None:
    loaded, _, times = changepoint_model
    time_0 = date.fromisoformat(times[0])

    # Historical optimization across all changepoint_effect modes
    res_none = loaded.optimizer.run(
        OptimizationConfig(
            scenario=FixedBudgetScenario(),
            changepoint_effect=None,
        )
    )
    res_latest = loaded.optimizer.run(
        OptimizationConfig(
            scenario=FixedBudgetScenario(),
            changepoint_effect=LatestChangepointEffect(),
        )
    )
    res_history = loaded.optimizer.run(
        OptimizationConfig(
            scenario=FixedBudgetScenario(),
            changepoint_effect=HistoryChangepointEffect(),
        )
    )
    res_interval = loaded.optimizer.run(
        OptimizationConfig(
            scenario=FixedBudgetScenario(),
            changepoint_effect=IntervalChangepointEffect(mode="interval", date=time_0),
        )
    )

    spends_none = _assert_valid_allocation(res_none)
    spends_latest = _assert_valid_allocation(res_latest)
    _assert_valid_allocation(res_history)
    _assert_valid_allocation(res_interval)

    for ch in ("Channel0", "Channel1"):
        assert np.allclose(spends_none[ch], spends_latest[ch], rtol=RTOL, atol=ATOL)
    assert res_none["summary"] == res_latest["summary"]

    # Future optimization with changepoint_effect=None and IntervalChangepointEffect(date=time_0)
    future_start = date.fromisoformat(times[-1]) + timedelta(days=7)
    future_none = loaded.optimizer.run_future(
        FutureOptimizationConfig(
            scenario=FixedBudgetScenario(),
            future=FutureBlock(start_date=future_start, horizon=4),
            changepoint_effect=None,
        )
    )
    future_interval = loaded.optimizer.run_future(
        FutureOptimizationConfig(
            scenario=FixedBudgetScenario(),
            future=FutureBlock(start_date=future_start, horizon=4),
            changepoint_effect=IntervalChangepointEffect(mode="interval", date=time_0),
        )
    )

    _assert_valid_allocation(future_none)
    _assert_valid_allocation(future_interval)
    assert future_none["assumptions"]["changepoint_effect"] is None
    assert future_interval["assumptions"]["changepoint_effect"] == {
        "mode": "interval",
        "date": times[0],
    }
