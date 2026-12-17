import pytest
from pydantic import ValidationError

from google_meridian_mcp_server.domain.optimization import (
    GlobalConstraint,
    OptimizationConfig,
    PerChannelConstraint,
    config_fingerprint,
)


def test_fixed_budget_scenario_parses_from_dict():
    cfg = OptimizationConfig.model_validate(
        {"scenario": {"type": "fixed_budget", "budget": 1_200_000}}
    )
    assert cfg.scenario.type == "fixed_budget"
    assert cfg.scenario.budget == 1_200_000
    assert isinstance(cfg.constraint, GlobalConstraint)
    assert cfg.constraint.pct == 0.3


def test_target_roas_scenario_parses():
    cfg = OptimizationConfig.model_validate(
        {"scenario": {"type": "target_roas", "target_value": 2.0}}
    )
    assert cfg.scenario.type == "target_roas"
    assert cfg.scenario.target_value == 2.0


def test_per_channel_constraint_parses():
    cfg = OptimizationConfig.model_validate(
        {
            "scenario": {"type": "fixed_budget"},
            "constraint": {
                "mode": "per_channel",
                "bounds": {"tv": {"lower_pct": 0.1, "upper_pct": 0.3}},
            },
        }
    )
    assert isinstance(cfg.constraint, PerChannelConstraint)
    assert cfg.constraint.bounds["tv"].upper_pct == 0.3


def test_target_value_must_be_positive():
    with pytest.raises(ValidationError):
        OptimizationConfig.model_validate(
            {"scenario": {"type": "target_roas", "target_value": 0}}
        )


def test_fingerprint_is_stable_and_order_insensitive():
    a = OptimizationConfig.model_validate(
        {
            "scenario": {"type": "fixed_budget", "budget": 100.0},
            "selected_geos": ["b", "a"],
        }
    )
    b = OptimizationConfig.model_validate(
        {
            "scenario": {"type": "fixed_budget", "budget": 100.0},
            "selected_geos": ["a", "b"],
        }
    )
    assert config_fingerprint("m", a, meridian_version="2.0.0") == config_fingerprint(
        "m", b, meridian_version="2.0.0"
    )
    assert config_fingerprint("m", a, meridian_version="2.0.0") != config_fingerprint(
        "other", a, meridian_version="2.0.0"
    )


def test_fingerprint_changes_with_the_meridian_version():
    """D10: a Meridian upgrade must not silently reuse a run computed by the
    previous engine."""
    config = OptimizationConfig.model_validate({"scenario": {"type": "fixed_budget"}})
    assert config_fingerprint(
        "m", config, meridian_version="1.7.0"
    ) != config_fingerprint("m", config, meridian_version="2.0.0")


def test_changepoint_effect_schema_and_future_rejects_history():
    from datetime import date

    from google_meridian_mcp_server.domain.optimization import (
        FutureOptimizationConfig,
        HistoryChangepointEffect,
        IntervalChangepointEffect,
        LatestChangepointEffect,
        PerChannelChangepointEffect,
    )

    cfg_none = OptimizationConfig.model_validate(
        {"scenario": {"type": "fixed_budget"}}
    )
    assert cfg_none.changepoint_effect is None

    cfg_latest = OptimizationConfig.model_validate(
        {
            "scenario": {"type": "fixed_budget"},
            "changepoint_effect": {"mode": "latest"},
        }
    )
    assert isinstance(cfg_latest.changepoint_effect, LatestChangepointEffect)

    cfg_history = OptimizationConfig.model_validate(
        {
            "scenario": {"type": "fixed_budget"},
            "changepoint_effect": {"mode": "history"},
        }
    )
    assert isinstance(cfg_history.changepoint_effect, HistoryChangepointEffect)

    cfg_interval = OptimizationConfig.model_validate(
        {
            "scenario": {"type": "fixed_budget"},
            "changepoint_effect": {"mode": "interval", "date": "2024-06-01"},
        }
    )
    assert isinstance(cfg_interval.changepoint_effect, IntervalChangepointEffect)
    assert cfg_interval.changepoint_effect.date == date(2024, 6, 1)

    cfg_intervals = OptimizationConfig.model_validate(
        {
            "scenario": {"type": "fixed_budget"},
            "changepoint_effect": {
                "mode": "intervals",
                "dates": {"TV": "2024-01-01", "Search": "2024-06-01"},
            },
        }
    )
    assert isinstance(cfg_intervals.changepoint_effect, PerChannelChangepointEffect)
    assert cfg_intervals.changepoint_effect.dates == {
        "TV": date(2024, 1, 1),
        "Search": date(2024, 6, 1),
    }

    with pytest.raises(ValidationError):
        OptimizationConfig.model_validate(
            {
                "scenario": {"type": "fixed_budget"},
                "changepoint_effect": {"mode": "intervals", "dates": {}},
            }
        )

    # FutureOptimizationConfig accepts latest, interval, intervals, but rejects history.
    for effect in (
        {"mode": "latest"},
        {"mode": "interval", "date": "2024-06-01"},
        {"mode": "intervals", "dates": {"TV": "2024-01-01"}},
    ):
        fut = FutureOptimizationConfig.model_validate(
            {
                "scenario": {"type": "fixed_budget"},
                "future": {"start_date": "2026-10-01", "horizon": 4},
                "changepoint_effect": effect,
            }
        )
        assert fut.changepoint_effect is not None

    with pytest.raises(ValidationError):
        FutureOptimizationConfig.model_validate(
            {
                "scenario": {"type": "fixed_budget"},
                "future": {"start_date": "2026-10-01", "horizon": 4},
                "changepoint_effect": {"mode": "history"},
            }
        )


def test_config_fingerprint_canonicalizes_latest_and_intervals():
    cfg_omitted = OptimizationConfig.model_validate(
        {"scenario": {"type": "fixed_budget", "budget": 100.0}}
    )
    cfg_latest = OptimizationConfig.model_validate(
        {
            "scenario": {"type": "fixed_budget", "budget": 100.0},
            "changepoint_effect": {"mode": "latest"},
        }
    )
    cfg_history = OptimizationConfig.model_validate(
        {
            "scenario": {"type": "fixed_budget", "budget": 100.0},
            "changepoint_effect": {"mode": "history"},
        }
    )
    cfg_intervals_a = OptimizationConfig.model_validate(
        {
            "scenario": {"type": "fixed_budget", "budget": 100.0},
            "changepoint_effect": {
                "mode": "intervals",
                "dates": {"TV": "2024-01-01", "Search": "2024-06-01"},
            },
        }
    )
    cfg_intervals_b = OptimizationConfig.model_validate(
        {
            "scenario": {"type": "fixed_budget", "budget": 100.0},
            "changepoint_effect": {
                "mode": "intervals",
                "dates": {"Search": "2024-06-01", "TV": "2024-01-01"},
            },
        }
    )

    fp_omitted = config_fingerprint("m", cfg_omitted, meridian_version="2.3.0")
    fp_latest = config_fingerprint("m", cfg_latest, meridian_version="2.3.0")
    fp_history = config_fingerprint("m", cfg_history, meridian_version="2.3.0")
    fp_intervals_a = config_fingerprint("m", cfg_intervals_a, meridian_version="2.3.0")
    fp_intervals_b = config_fingerprint("m", cfg_intervals_b, meridian_version="2.3.0")

    assert fp_omitted == fp_latest
    assert fp_history != fp_latest
    assert fp_intervals_a == fp_intervals_b
    assert fp_intervals_a != fp_latest
