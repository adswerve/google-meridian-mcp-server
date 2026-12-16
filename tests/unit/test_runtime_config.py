"""Unit tests for RuntimeConfig cloud-tier fields, pool settings, and guardrails."""

import pytest
from pydantic import ValidationError

from google_meridian_mcp_server.config import load_config
from google_meridian_mcp_server.domain.models import RuntimeConfig


def _local_kwargs(**over):
    base = dict(persistence_backend="local", local_models_root="/models")
    base.update(over)
    return base


def test_removed_backend_and_legacy_knobs_do_not_exist():
    cfg = RuntimeConfig(**_local_kwargs())
    for name in (
        "backend_for_tier",
        "optimization_backend_local",
        "optimization_backend_cloud_cpu",
        "optimization_backend_cloud_gpu",
        "analysis_max_parallel",
        "analysis_max_response_bytes",
        "analysis_queue_wait_timeout",
        "registry_backend",
        "resolved_registry_backend",
        "optimization_allowed_tiers",
        "optimization_default_tier",
        "optimization_size_thresholds",
        "discovery_ttl_seconds",
        "optimization_heartbeat_stale_seconds",
        "analysis_workdir_root",
        "analysis_workdir_ttl_seconds",
    ):
        assert not hasattr(cfg, name), f"{name} came back"


def test_cloud_tier_validation_and_legal_combinations():
    # Cloud tier requires GCS persistence and Cloud Run project/region/jobs
    with pytest.raises(ValidationError, match="PERSISTENCE_BACKEND=gcs"):
        RuntimeConfig(**_local_kwargs(optimization_tier="cloud_cpu"))
    with pytest.raises(ValidationError, match="CLOUD_RUN_PROJECT"):
        RuntimeConfig(
            persistence_backend="gcs",
            gcs_bucket="b",
            gcs_models_prefix="models/",
            optimization_tier="cloud_cpu",
        )

    base_auto = dict(
        persistence_backend="gcs",
        gcs_bucket="b",
        gcs_models_prefix="m/",
        optimization_tier="cloud_auto",
        cloud_run_project="p",
        cloud_run_region="r",
    )
    with pytest.raises(ValidationError, match="CLOUD_RUN_JOB_CPU"):
        RuntimeConfig(**base_auto, cloud_run_job_gpu="g")
    with pytest.raises(ValidationError, match="CLOUD_RUN_JOB_GPU"):
        RuntimeConfig(**base_auto, cloud_run_job_cpu="c")

    # Unknown optimization_tier lists all four legal values
    with pytest.raises(ValidationError) as exc:
        RuntimeConfig(**_local_kwargs(optimization_tier="cloud"))
    for value in ("local", "cloud_cpu", "cloud_gpu", "cloud_auto"):
        assert value in str(exc.value)

    # Fully configured cloud_auto and local-tier-with-gcs-persistence are valid
    cfg_auto = RuntimeConfig(
        **base_auto,
        cloud_run_job_cpu="meridian-opt-cpu",
        cloud_run_job_gpu="meridian-opt-gpu",
    )
    assert (
        cfg_auto.cloud_run_project == "p" and cfg_auto.optimization_tier == "cloud_auto"
    )

    cfg_local_gcs = RuntimeConfig(
        persistence_backend="gcs",
        gcs_bucket="b",
        gcs_models_prefix="m/",
        optimization_tier="local",
    )
    assert cfg_local_gcs.optimization_tier == "local"


def test_pool_and_worker_timeout_defaults_and_env_parsing(
    sample_runtime_config, monkeypatch, tmp_path
):
    cfg = sample_runtime_config
    assert cfg.analysis_worker_timeout == 300.0
    assert cfg.analysis_pool_size == 2
    assert cfg.worker_max_loaded_models == 3
    assert cfg.worker_max_calls == 100
    assert cfg.worker_max_rss_mib == 2048
    assert cfg.analysis_pool_prewarm is True

    monkeypatch.setenv("PERSISTENCE_BACKEND", "local")
    monkeypatch.setenv("LOCAL_MODELS_ROOT", str(tmp_path))
    monkeypatch.setenv("ANALYSIS_WORKER_TIMEOUT", "600")
    monkeypatch.setenv("ANALYSIS_POOL_SIZE", "4")
    monkeypatch.setenv("WORKER_MAX_LOADED_MODELS", "5")
    monkeypatch.setenv("WORKER_MAX_CALLS", "50")
    monkeypatch.setenv("WORKER_MAX_RSS_MIB", "1024")
    monkeypatch.setenv("ANALYSIS_POOL_PREWARM", "false")

    parsed = load_config()
    assert parsed.analysis_worker_timeout == 600.0
    assert parsed.analysis_pool_size == 4
    assert parsed.worker_max_loaded_models == 5
    assert parsed.worker_max_calls == 50
    assert parsed.worker_max_rss_mib == 1024
    assert parsed.analysis_pool_prewarm is False


def test_runtime_config_rejects_non_positive_pool_settings():
    for field in (
        "analysis_pool_size",
        "worker_max_loaded_models",
        "worker_max_calls",
        "worker_max_rss_mib",
    ):
        for bad_value in (0, -1):
            with pytest.raises(ValidationError):
                RuntimeConfig(**_local_kwargs(**{field: bad_value}))
