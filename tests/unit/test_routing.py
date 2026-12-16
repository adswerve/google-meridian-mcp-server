from types import SimpleNamespace

import pytest

from google_meridian_mcp_server.execution.routing import (
    _GPU_SIZE_THRESHOLD,
    model_size_features,
    resolve_tier,
    size_score,
)


def test_size_score_multiplies_all_dims_and_optional_n_models():
    base = {
        "n_geos": 5,
        "n_time_units": 100,
        "n_channels": 3,
        "n_posterior_samples": 400,
    }
    assert size_score(base) == 5 * 100 * 3 * 400
    assert size_score({**base, "n_models": 3}) == 5 * 100 * 3 * 400 * 3


def test_model_size_features_delegates_or_computes_from_interrogator():
    expected = {
        "n_geos": 4,
        "n_time_units": 52,
        "n_channels": 3,
        "n_posterior_samples": 100,
    }
    assert (
        model_size_features(SimpleNamespace(size_features=lambda: expected)) == expected
    )

    # Fallback path when interrogator has no size_features() method (single-stage + full-funnel)
    mmm = SimpleNamespace(
        inference_data=SimpleNamespace(
            posterior=SimpleNamespace(sizes={"chain": 4, "draw": 250})
        )
    )
    single = SimpleNamespace(
        _mmm=mmm,
        get_data_inputs=lambda: {"media": ["tv", "search"], "rf_media": ["video"]},
        geo_names=lambda: ["g1", "g2"],
        get_time_values=lambda: ["t1", "t2", "t3"],
        is_full_funnel=False,
    )
    assert model_size_features(single) == {
        "n_geos": 2,
        "n_time_units": 3,
        "n_channels": 3,
        "n_posterior_samples": 1000,
    }
    ff = SimpleNamespace(
        _mmm=mmm,
        get_data_inputs=lambda: {"media": ["tv"], "rf_media": ["video", "audio"]},
        geo_names=lambda: ["g1"],
        get_time_values=lambda: ["t1", "t2"],
        is_full_funnel=True,
        mediator_names=["m1", "m2"],
    )
    assert model_size_features(ff) == {
        "n_geos": 1,
        "n_time_units": 2,
        "n_channels": 3,
        "n_posterior_samples": 1000,
        "n_models": 3,
    }


def test_resolve_tier_auto_and_explicit_permitted_tiers():
    # Single-tier modes ignore size completely under requested="auto"
    for mode in ("local", "cloud_cpu", "cloud_gpu"):
        assert resolve_tier(1, mode=mode, requested="auto") == mode
        assert resolve_tier(10**12, mode=mode, requested="auto") == mode
        assert resolve_tier(1, mode=mode, requested=mode) == mode

    # cloud_auto splits strictly at _GPU_SIZE_THRESHOLD (< vs >=) and honours explicit cloud tiers
    assert (
        resolve_tier(_GPU_SIZE_THRESHOLD - 1, mode="cloud_auto", requested="auto")
        == "cloud_cpu"
    )
    assert (
        resolve_tier(_GPU_SIZE_THRESHOLD, mode="cloud_auto", requested="auto")
        == "cloud_gpu"
    )
    assert resolve_tier(1, mode="cloud_auto", requested="cloud_gpu") == "cloud_gpu"
    assert resolve_tier(10**12, mode="cloud_auto", requested="cloud_cpu") == "cloud_cpu"


def test_incompatible_explicit_tier_raises_with_actionable_message():
    incompatible = [
        ("local", "cloud_gpu"),
        ("local", "cloud_cpu"),
        ("cloud_cpu", "local"),
        ("cloud_cpu", "cloud_gpu"),
        ("cloud_gpu", "local"),
        ("cloud_gpu", "cloud_cpu"),
        ("cloud_auto", "local"),
    ]
    for mode, requested in incompatible:
        with pytest.raises(ValueError) as exc:
            resolve_tier(1, mode=mode, requested=requested)
        assert requested in str(exc.value)
        assert f"OPTIMIZATION_TIER={mode}" in str(exc.value)
