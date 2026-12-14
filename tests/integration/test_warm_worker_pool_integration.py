"""Real-model integration test for WarmWorkerPool.

Exercises a real fitted Meridian model from ``models/_validation`` through
``WarmWorkerPool`` to verify:
1. Cold-vs-warm latency speedup on uncached follow-up calls.
2. Exact numerical parity between warm and cold results.
3. Clean model reload when ``catalog_entry.etag_or_fingerprint`` mutates.
4. Zero live workers remaining after ``shutdown()``.
"""

from __future__ import annotations

import dataclasses
import os
import tempfile
import time
from pathlib import Path

import pytest

from google_meridian_mcp_server.execution.warm_worker_pool import WarmWorkerPool
from google_meridian_mcp_server.persistence.local_provider import LocalModelProvider

pytestmark = pytest.mark.integration

_VALIDATION_ROOT = Path("models/_validation")


def _select_validation_model() -> tuple[str, Path]:
    """Return ``(model_id, models_root)`` preferring ``geo-revenue``."""
    preferred = _VALIDATION_ROOT / "geo-revenue" / "model.binpb"
    if preferred.is_file():
        return "geo-revenue", _VALIDATION_ROOT

    if _VALIDATION_ROOT.is_dir():
        for candidate in sorted(_VALIDATION_ROOT.iterdir()):
            if (
                candidate.is_dir()
                and not candidate.name.startswith("_")
                and (candidate / "model.binpb").is_file()
            ):
                return candidate.name, _VALIDATION_ROOT

    pytest.skip(f"No validation model found under {_VALIDATION_ROOT}")


def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


async def test_warm_worker_pool_speedup_parity_etag_and_shutdown() -> None:
    model_id, models_root = _select_validation_model()
    entries = {e.model_id: e for e in LocalModelProvider(str(models_root)).discover()}
    assert model_id in entries, f"Model {model_id!r} not discovered in {models_root}"
    base_entry = entries[model_id]

    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = Path(tmp)
        pool = WarmWorkerPool(
            run_timeout=300,
            pool_size=1,
            max_calls=100,
            max_rss_mib=4096,
            prewarm=False,
            workdir_root=tmp_root / "workdirs",
            env_base={
                "PERSISTENCE_BACKEND": "local",
                "LOCAL_MODELS_ROOT": str(models_root.resolve()),
                "MODEL_CACHE_ROOT": str(tmp_root / "model_cache"),
                "WORKER_MAX_LOADED_MODELS": "3",
            },
        )
        worker_pid = 0
        try:
            # 1. Cold call: spawns worker, imports JAX/Meridian, loads model.
            t0 = time.perf_counter()
            cold_roi = await pool.run(
                "get_channel_summary",
                model_id,
                {"output_type": "roi", "filters": {}},
                catalog_entry=base_entry,
            )
            cold_s = time.perf_counter() - t0
            assert pool.total_spawns == 1
            assert cold_roi["rows"]
            assert len(pool._slots) == 1
            worker_pid = pool._slots[0].pid
            assert worker_pid > 0

            # 2. Warm call with identical params: exact numerical parity & same worker.
            t1 = time.perf_counter()
            warm_roi = await pool.run(
                "get_channel_summary",
                model_id,
                {"output_type": "roi", "filters": {}},
                catalog_entry=base_entry,
            )
            warm_same_s = time.perf_counter() - t1
            assert pool.total_spawns == 1
            assert warm_roi == cold_roi

            # Fetch overview (warm) to obtain a valid sub-window of dates.
            overview = await pool.run(
                "get_model_overview",
                model_id,
                {},
                catalog_entry=base_entry,
            )
            time_values = overview["time"]["values"]
            assert len(time_values) >= 4
            sub_filters = {
                "start_date": time_values[1],
                "end_date": time_values[-2],
            }

            # 3. Warm call with a different date range.
            t2 = time.perf_counter()
            warm_sliced_roi = await pool.run(
                "get_channel_summary",
                model_id,
                {"output_type": "roi", "filters": sub_filters},
                catalog_entry=base_entry,
            )
            warm_sliced_s = time.perf_counter() - t2
            assert pool.total_spawns == 1
            assert warm_sliced_roi["rows"]
            assert warm_sliced_s < 0.5 * cold_s or warm_sliced_s < 2.0, (
                f"Expected warm sliced call ({warm_sliced_s:.3f}s) to be "
                f"< 0.5 * cold ({cold_s:.3f}s) or < 2.0s"
            )

            # 4. Warm get_contribution call.
            t3 = time.perf_counter()
            warm_contrib = await pool.run(
                "get_contribution",
                model_id,
                {"output_type": "contribution_metrics", "filters": {}},
                catalog_entry=base_entry,
            )
            warm_contrib_s = time.perf_counter() - t3
            assert pool.total_spawns == 1
            assert warm_contrib["rows"]
            assert warm_contrib_s < 0.5 * cold_s or warm_contrib_s < 2.0, (
                f"Expected warm contribution call ({warm_contrib_s:.3f}s) to be "
                f"< 0.5 * cold ({cold_s:.3f}s) or < 2.0s"
            )

            # 5. ETag mutation triggers a clean reload on the same warm worker.
            mutated_entry = dataclasses.replace(
                base_entry,
                etag_or_fingerprint=f"{base_entry.etag_or_fingerprint}-reloaded",
            )
            reloaded_roi = await pool.run(
                "get_channel_summary",
                model_id,
                {"output_type": "roi", "filters": {}},
                catalog_entry=mutated_entry,
            )
            assert pool.total_spawns == 1
            assert reloaded_roi == cold_roi

            print(
                f"\n[WarmWorkerPool timings] model={model_id} "
                f"cold={cold_s:.3f}s warm_same={warm_same_s:.3f}s "
                f"warm_sliced={warm_sliced_s:.3f}s warm_contrib={warm_contrib_s:.3f}s"
            )
        finally:
            await pool.shutdown()

        # 6. Zero live workers after shutdown.
        assert len(pool._slots) == 0
        assert len(pool._idle_slots) == 0
        assert not _pid_is_alive(worker_pid)
