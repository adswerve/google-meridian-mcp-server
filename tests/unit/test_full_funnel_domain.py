"""Domain additions for full-funnel models (pure, no Meridian)."""

from __future__ import annotations

import dataclasses

import pytest

from google_meridian_mcp_server.domain.errors import InvalidFullFunnelModelError
from google_meridian_mcp_server.domain.models import MediatorFile, ModelCatalogEntry
from google_meridian_mcp_server.domain.optimization import (
    OptimizationConfig,
    OptimizationRun,
    config_fingerprint,
)

_CFG = OptimizationConfig.model_validate({"scenario": {"type": "fixed_budget"}})


def test_full_funnel_domain_models_error_and_legacy_run_json():
    entry = ModelCatalogEntry(
        model_id="m",
        display_name="M",
        source_backend="local",
        source_path="/x/m/model.binpb",
        model_format="binpb",
    )
    assert entry.mediators == () and entry.model_version is None

    m = MediatorFile(
        name="M1", source_path="/x/mediators/M1.binpb", etag_or_fingerprint="e"
    )
    assert dataclasses.is_dataclass(m)
    with pytest.raises(dataclasses.FrozenInstanceError):
        m.name = "other"  # type: ignore[misc]

    err = InvalidFullFunnelModelError("mediators/m1.binpb does not match ...")
    assert err.error_code == "invalid_full_funnel_model"
    assert err.to_payload()["message"] == "mediators/m1.binpb does not match ..."

    run = OptimizationRun.model_validate(
        {
            "run_id": "r",
            "label": "l",
            "model_id": "m",
            "config": {"scenario": {"type": "fixed_budget"}},
            "config_fingerprint": "f",
            "compute_tier_requested": "auto",
            "compute_tier_resolved": "local",
            "size_score": 1,
            "created_at": "2026-01-01T00:00:00+00:00",
            "meridian_version": "2.1.0",
            "server_version": "0.3.2",
        }
    )
    assert run.model_version is None and run.funnel == "single"


def test_config_fingerprint_includes_model_version_and_pins_hex():
    a = config_fingerprint("m", _CFG, meridian_version="2.1.0", model_version="aaa")
    b = config_fingerprint("m", _CFG, meridian_version="2.1.0", model_version="bbb")
    assert a != b
    # Pins the exact hashed payload shape so stored run reuse isn't silently orphaned.
    assert (
        config_fingerprint("m", _CFG, meridian_version="2.1.0", model_version="abc")
        == "b721a415f5afa960c7604d03ba223cf52058e50d2ac15e397abd0d5e5101cf2d"
    )
