import json

import pytest

from google_meridian_mcp_server.domain.optimization import (
    OptimizationConfig,
    OptimizationRun,
    OptimizationRunDispatch,
    OptimizationRunState,
    RunStatus,
)
from google_meridian_mcp_server.persistence.optimization_run_registry import (
    GcsOptimizationRunRegistry,
    ResultNotReadyError,
    RunNotFoundError,
)
from tests.fakes.fake_gcs import FakeGcsClient


def _run(run_id="m-1"):
    return OptimizationRun(
        run_id=run_id,
        label="l",
        model_id="m",
        config=OptimizationConfig.model_validate(
            {"scenario": {"type": "fixed_budget"}}
        ),
        config_fingerprint="fp1",
        compute_tier_requested="auto",
        compute_tier_resolved="cloud_cpu",
        size_score=1,
        created_at="2026-06-30T00:00:00+00:00",
        meridian_version="1.7.0",
        server_version="0.1.0",
    )


@pytest.fixture
def registry():
    client = FakeGcsClient()
    return GcsOptimizationRunRegistry(
        "bucket", "optimizations/", client_factory=lambda: client
    )


def test_create_state_result_roundtrip(registry):
    run = _run()
    registry.create(run)
    registry.write_state(OptimizationRunState(run_id="m-1", status=RunStatus.RUNNING))
    with pytest.raises(ResultNotReadyError):
        registry.get_result("m-1")
    registry.write_result("m-1", {"outcome_mode": "revenue"})
    assert registry.get_result("m-1")["outcome_mode"] == "revenue"
    assert registry.get_record("m-1").model_id == "m"
    assert registry.get_state("m-1").status == RunStatus.RUNNING


def test_list_reads_only_small_blobs_and_filters(registry):
    registry.create(_run("m-1"))
    registry.write_state(OptimizationRunState(run_id="m-1", status=RunStatus.COMPLETED))
    registry.create(_run("m-2"))
    registry.write_state(OptimizationRunState(run_id="m-2", status=RunStatus.RUNNING))
    completed = registry.list(status=RunStatus.COMPLETED)
    assert [s.run_id for s in completed] == ["m-1"]
    assert registry.client.reads_of("result.json") == 0  # never reads result on list


def test_fingerprint_index_and_delete(registry):
    run = _run()
    registry.create(run)
    registry.put_fingerprint("fp1", "m-1")
    assert registry.find_by_fingerprint("fp1") == "m-1"
    registry.delete("m-1")
    assert registry.find_by_fingerprint("fp1") is None


def test_write_state_generation_precondition(registry):
    registry.create(_run())
    registry.write_state(OptimizationRunState(run_id="m-1", status=RunStatus.RUNNING))
    gen = registry.get_state_generation("m-1")
    # a competing write bumps the generation
    registry.write_state(OptimizationRunState(run_id="m-1", status=RunStatus.RUNNING))
    with pytest.raises(Exception):
        registry.write_state(
            OptimizationRunState(run_id="m-1", status=RunStatus.FAILED),
            expected_generation=gen,
        )


def test_gcs_claim_dispatch_is_create_if_absent(registry):
    """GCS uses a different primitive (if_generation_match=0) from the local
    provider's O_CREAT|O_EXCL, so it needs its own proof."""
    registry.create(_run())
    d = OptimizationRunDispatch(run_id="m-1", claimed_at="2026-09-10T00:00:00+00:00")

    assert registry.claim_dispatch(d) is True
    assert registry.claim_dispatch(d) is False
    assert registry.get_dispatch("m-1").execution_name is None


def test_gcs_delete_removes_the_dispatch_document():
    """The GCS provider deletes a hardcoded blob list, so a new artifact leaks
    unless it is added. The local provider deletes by directory, which is the
    trap: live_validate's delete-verify-gone step would pass while the only
    backend cloud tiers can use leaked the document forever."""
    client = FakeGcsClient()
    registry = GcsOptimizationRunRegistry(
        "bucket", "optimizations/", client_factory=lambda: client
    )
    registry.create(_run())
    registry.write_state(OptimizationRunState(run_id="m-1", status=RunStatus.QUEUED))
    registry.claim_dispatch(
        OptimizationRunDispatch(run_id="m-1", claimed_at="2026-09-10T00:00:00+00:00")
    )

    registry.delete("m-1")

    leftover = [n for n in client._store if "runs/m-1" in n]
    assert leftover == []


def test_gcs_happy_path_reads_use_zero_exists_rpcs():
    client = FakeGcsClient()
    registry = GcsOptimizationRunRegistry(
        "bucket", "optimizations/", client_factory=lambda: client
    )
    registry.create(_run("m-1"))
    registry.write_state(OptimizationRunState(run_id="m-1", status=RunStatus.COMPLETED))
    registry.claim_dispatch(
        OptimizationRunDispatch(run_id="m-1", claimed_at="2026-09-10T00:00:00+00:00")
    )
    registry.put_fingerprint("fp1", "m-1")
    registry.write_result("m-1", {"outcome_mode": "revenue", "lift": 1.25})

    exists_before = client.exists_calls()

    assert registry.get_record("m-1").run_id == "m-1"
    assert registry.get_state("m-1").status == RunStatus.COMPLETED
    state_reads_before_result = client.reads_of("state.json")
    assert registry.get_result("m-1") == {"outcome_mode": "revenue", "lift": 1.25}
    assert client.reads_of("state.json") == state_reads_before_result
    assert registry.get_dispatch("m-1").run_id == "m-1"
    assert registry.find_by_fingerprint("fp1") == "m-1"
    assert registry.get_state_generation("m-1") == 1

    assert client.exists_calls() - exists_before == 0
    assert client.exists_calls() == 0

    # Delete also uses zero exists() RPCs.
    registry.delete("m-1")
    assert client.exists_calls() == 0


def test_gcs_missing_blob_error_mapping(registry):
    with pytest.raises(RunNotFoundError):
        registry.get_record("missing")

    with pytest.raises(RunNotFoundError):
        registry.get_state("missing")

    registry.create(_run("m-queued"))
    assert registry.get_state("m-queued").status == RunStatus.QUEUED

    with pytest.raises(ResultNotReadyError) as exc_info:
        registry.get_result("m-queued")
    assert exc_info.value.details["status"] == "queued"

    with pytest.raises(RunNotFoundError):
        registry.get_result("missing")

    assert registry.get_dispatch("missing") is None
    assert registry.find_by_fingerprint("missing") is None
    assert registry.get_state_generation("missing") is None

    with pytest.raises(RunNotFoundError):
        registry.delete("missing")

    # Deleting a run with only record.json (no state/result/dispatch/fingerprint) succeeds.
    registry.delete("m-queued")
    with pytest.raises(RunNotFoundError):
        registry.get_record("m-queued")


def test_result_json_written_compact_orjson_and_reads_legacy_pretty_json():
    client = FakeGcsClient()
    registry = GcsOptimizationRunRegistry(
        "bucket", "optimizations/", client_factory=lambda: client
    )
    registry.create(_run("m-compact"))
    registry.write_state(
        OptimizationRunState(run_id="m-compact", status=RunStatus.COMPLETED)
    )

    payload = {
        "outcome_mode": "revenue",
        "label": "München café — €100",
        "nested": {"channels": ["Search", "TV"], "spend": [10.5, 20.25]},
    }
    registry.write_result("m-compact", payload)

    raw_bytes, _ = client._store["optimizations/runs/m-compact/result.json"]
    assert isinstance(raw_bytes, bytes)
    assert b"\n  " not in raw_bytes
    assert b"\n" not in raw_bytes

    reads_before = client.reads_of("result.json")
    assert registry.get_result("m-compact") == payload
    assert client.reads_of("result.json") == reads_before + 1

    # Backward compatibility: pre-upgrade pretty-printed UTF-8 result.json parses cleanly.
    legacy_payload = {
        "outcome_mode": "kpi",
        "label": "Zürich résumé 日本語",
        "summary": {"total_spend": 42000.0},
    }
    legacy_pretty = json.dumps(legacy_payload, indent=2, ensure_ascii=False)
    client.bucket("bucket").blob(
        "optimizations/runs/m-compact/result.json"
    ).upload_from_string(legacy_pretty)
    assert registry.get_result("m-compact") == legacy_payload
