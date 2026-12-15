"""Dotenv-backed runtime configuration."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

from google_meridian_mcp_server.domain.models import RuntimeConfig

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = PROJECT_ROOT / ".env"

load_dotenv(ENV_FILE)


def _read_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def load_config() -> RuntimeConfig:
    """Build a RuntimeConfig from environment variables."""
    result_cache_ttl = os.getenv("RESULT_CACHE_TTL_SECONDS")

    return RuntimeConfig(
        transport=os.getenv("MCP_TRANSPORT", "streamable-http"),
        persistence_backend=os.getenv("PERSISTENCE_BACKEND", "local"),
        local_models_root=os.getenv("LOCAL_MODELS_ROOT"),
        gcs_bucket=os.getenv("GCS_BUCKET"),
        gcs_models_prefix=os.getenv("GCS_MODELS_PREFIX"),
        model_cache_root=os.getenv("MODEL_CACHE_ROOT", "/tmp/mmm-models"),
        result_cache_enabled=_read_bool("RESULT_CACHE_ENABLED", True),
        result_cache_ttl_seconds=int(result_cache_ttl) if result_cache_ttl else None,
        optimization_runs_root=os.getenv("OPTIMIZATION_RUNS_ROOT", "./optimizations"),
        optimization_gcs_prefix=os.getenv("OPTIMIZATION_GCS_PREFIX", "optimizations/"),
        optimization_tier=os.getenv("OPTIMIZATION_TIER", "local"),
        optimization_max_parallel=int(os.getenv("OPTIMIZATION_MAX_PARALLEL", "2")),
        optimization_poll_interval_seconds=float(
            os.getenv("OPTIMIZATION_POLL_INTERVAL_SECONDS", "30")
        ),
        optimization_worker_idle_ttl_seconds=float(
            os.getenv("OPTIMIZATION_WORKER_IDLE_TTL_SECONDS", "600")
        ),
        cloud_run_project=os.getenv("CLOUD_RUN_PROJECT"),
        cloud_run_region=os.getenv("CLOUD_RUN_REGION"),
        cloud_run_job_cpu=os.getenv("CLOUD_RUN_JOB_CPU"),
        cloud_run_job_gpu=os.getenv("CLOUD_RUN_JOB_GPU"),
        analysis_worker_timeout=float(os.getenv("ANALYSIS_WORKER_TIMEOUT", "300")),
        analysis_pool_size=int(os.getenv("ANALYSIS_POOL_SIZE", "2")),
        worker_max_loaded_models=int(os.getenv("WORKER_MAX_LOADED_MODELS", "3")),
        worker_max_calls=int(os.getenv("WORKER_MAX_CALLS", "100")),
        worker_max_rss_mib=int(os.getenv("WORKER_MAX_RSS_MIB", "2048")),
        analysis_pool_prewarm=_read_bool("ANALYSIS_POOL_PREWARM", True),
    )
