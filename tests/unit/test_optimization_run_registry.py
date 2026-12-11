from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from google_meridian_mcp_server.domain.optimization import (
    FutureOptimizationConfig,
    OptimizationConfig,
    OptimizationRun,
    OptimizationRunDispatch,
    OptimizationRunState,
    RunStatus,
)
from google_meridian_mcp_server.persistence.optimization_run_registry import (
    LocalOptimizationRunRegistry,
    ResultNotReadyError,
    RunNotFoundError,
    build_config_summary,
)


def _run(run_id="m-1-abc", model_id="m", fp="fp1"):
    cfg = OptimizationConfig.model_validate({"scenario": {"type": "fixed_budget"}})
    return OptimizationRun(
        run_id=run_id,
        label="label",
        model_id=model_id,
        config=cfg,
        config_fingerprint=fp,
        compute_tier_requested="auto",
        compute_tier_resolved="local",
        size_score=10,
        created_at="2026-06-29T00:00:00+00:00",
        meridian_version="1.7.0",
        server_version="0.1.0",
    )


def _make_run(config: dict | None = None) -> OptimizationRun:
    """Build an OptimizationRun from a config dict, filling other fields with fixed dummy values."""
    if config is None:
        config = {"scenario": {"type": "fixed_budget"}}

    # Determine the config type and instantiate accordingly
    kind = config.get("kind", "historical")
    if kind == "future":
        cfg = FutureOptimizationConfig.model_validate(config)
    else:
        cfg = OptimizationConfig.model_validate(config)

    return OptimizationRun(
        run_id="m-1-test",
        label="test-label",
        model_id="test-model",
        config=cfg,
        config_fingerprint="test-fp",
        compute_tier_requested="auto",
        compute_tier_resolved="local",
        size_score=10,
        created_at="2026-06-29T00:00:00+00:00",
        meridian_version="1.7.0",
        server_version="0.1.0",
    )


def test_create_and_get_record(tmp_path):
    reg = LocalOptimizationRunRegistry(str(tmp_path))
    reg.create(_run())
    got = reg.get_record("m-1-abc")
    assert got.model_id == "m" and got.label == "label"


def test_state_roundtrip_and_result_gate(tmp_path):
    reg = LocalOptimizationRunRegistry(str(tmp_path))
    reg.create(_run())
    reg.write_state(OptimizationRunState(run_id="m-1-abc", status=RunStatus.RUNNING))
    assert reg.get_state("m-1-abc").status == RunStatus.RUNNING
    with pytest.raises(ResultNotReadyError):
        reg.get_result("m-1-abc")
    reg.write_result("m-1-abc", {"summary": {"x": 1}})
    assert reg.get_result("m-1-abc") == {"summary": {"x": 1}}


def test_list_filters_and_never_reads_result(tmp_path):
    reg = LocalOptimizationRunRegistry(str(tmp_path))
    reg.create(_run(run_id="m-1", model_id="m"))
    reg.create(_run(run_id="n-1", model_id="n"))
    reg.write_state(OptimizationRunState(run_id="m-1", status=RunStatus.COMPLETED))
    reg.write_state(OptimizationRunState(run_id="n-1", status=RunStatus.RUNNING))
    completed = reg.list(status=RunStatus.COMPLETED)
    assert [s.run_id for s in completed] == ["m-1"]
    assert reg.list(model_id="n")[0].run_id == "n-1"


def test_fingerprint_index(tmp_path):
    reg = LocalOptimizationRunRegistry(str(tmp_path))
    reg.create(_run(run_id="m-1", fp="fpX"))
    reg.put_fingerprint("fpX", "m-1")
    assert reg.find_by_fingerprint("fpX") == "m-1"
    assert reg.find_by_fingerprint("nope") is None


def test_delete_removes_run_and_missing_raises(tmp_path):
    reg = LocalOptimizationRunRegistry(str(tmp_path))
    reg.create(_run(run_id="m-1"))
    reg.delete("m-1")
    with pytest.raises(RunNotFoundError):
        reg.get_record("m-1")


def test_write_state_leaves_parseable_file(tmp_path):
    """FIX 4: atomic write — re-writing state.json leaves a valid, parseable file."""
    reg = LocalOptimizationRunRegistry(str(tmp_path))
    reg.create(_run())
    reg.write_state(OptimizationRunState(run_id="m-1-abc", status=RunStatus.RUNNING))
    reg.write_state(OptimizationRunState(run_id="m-1-abc", status=RunStatus.COMPLETED))
    # Both reads must succeed without json parse errors
    state = reg.get_state("m-1-abc")
    assert state.status == RunStatus.COMPLETED


def test_build_config_summary_future():
    run = _make_run(
        config={
            "kind": "future",
            "scenario": {"type": "fixed_budget"},
            "future": {
                "start_date": "2026-10-01",
                "horizon": 13,
                "reference": {"mode": "trailing"},
            },
        }
    )
    summary = build_config_summary(run)
    assert "future" in summary and "fixed_budget" in summary
    assert "2026-10-01" in summary and "13" in summary


_HOSTILE_LOCALE_SCRIPT = """
import codecs
import locale
import sys

from google_meridian_mcp_server.domain.optimization import (
    OptimizationConfig,
    OptimizationRun,
)
from google_meridian_mcp_server.persistence.optimization_run_registry import (
    LocalOptimizationRunRegistry,
)

# codecs.lookup canonicalises codec aliases, so macOS's "US-ASCII" and
# Linux's "ANSI_X3.4-1968" both normalise to "ascii" -- while a coerced
# UTF-8 locale still reports "utf-8" and fails the assertion below.
print("ENC=" + codecs.lookup(locale.getencoding()).name)

label = "M\\u00fcnchen caf\\u00e9"
reg = LocalOptimizationRunRegistry(sys.argv[1])
reg.create(
    OptimizationRun(
        run_id="r1",
        label=label,
        model_id="m",
        config=OptimizationConfig.model_validate({"scenario": {"type": "fixed_budget"}}),
        config_fingerprint="fp",
        compute_tier_requested="auto",
        compute_tier_resolved="local",
        size_score=10,
        created_at="2026-09-10T00:00:00+00:00",
        meridian_version="2.0.0",
        server_version="0.3.2",
    )
)
got = reg.get_record("r1").label
assert got == label, "mojibake: %r != %r" % (got, label)
print("ROUNDTRIP_OK")
"""


def test_registry_reads_are_utf8_under_a_non_utf8_locale(tmp_path):
    """A non-ASCII label must survive a write/read cycle even when the child
    interpreter's locale encoding is ASCII.

    Reverting _read_text to a bare path.read_text() makes the child die with
    UnicodeDecodeError. This has to be a subprocess: the default encoding is
    decided at interpreter startup, so on a UTF-8 CI runner an in-process
    round-trip passes with or without the fix.
    """
    script = tmp_path / "probe.py"
    script.write_text(_HOSTILE_LOCALE_SCRIPT, encoding="ascii")
    env = {
        **os.environ,
        "LC_ALL": "C",
        "LANG": "C",
        "PYTHONUTF8": "0",
        # Without this, PEP 538 coerces C -> C.UTF-8 and the child gets a UTF-8
        # locale, making this test pass under the reverted code too.
        "PYTHONCOERCECLOCALE": "0",
        "PYTHONIOENCODING": "utf-8",  # so the child's own print/traceback survive
    }
    proc = subprocess.run(
        [sys.executable, str(script), str(tmp_path / "runs-root")],
        capture_output=True,
        text=True,
        env=env,
    )
    assert "ENC=ascii" in proc.stdout, (
        "the hostile locale did not take effect, so this test cannot prove its "
        f"rule: stdout={proc.stdout!r}"
    )
    assert proc.returncode == 0, f"stdout={proc.stdout!r} stderr={proc.stderr!r}"
    assert "ROUNDTRIP_OK" in proc.stdout


def test_claim_dispatch_is_create_if_absent(tmp_path):
    """The claim is how two server instances avoid double-launching one run."""
    reg = LocalOptimizationRunRegistry(str(tmp_path))
    reg.create(_run())
    d = OptimizationRunDispatch(
        run_id="m-1-abc", claimed_at="2026-09-10T00:00:00+00:00"
    )

    assert reg.claim_dispatch(d) is True
    assert reg.claim_dispatch(d) is False  # second caller loses

    got = reg.get_dispatch("m-1-abc")
    assert got.claimed_at == "2026-09-10T00:00:00+00:00"
    assert got.execution_name is None


def test_write_dispatch_records_the_execution_name(tmp_path):
    reg = LocalOptimizationRunRegistry(str(tmp_path))
    reg.create(_run())
    d = OptimizationRunDispatch(
        run_id="m-1-abc", claimed_at="2026-09-10T00:00:00+00:00"
    )
    reg.claim_dispatch(d)

    reg.write_dispatch(
        d.model_copy(
            update={"execution_name": "projects/p/locations/r/jobs/j/executions/e1"}
        )
    )

    got = reg.get_dispatch("m-1-abc")
    assert got.execution_name == "projects/p/locations/r/jobs/j/executions/e1"
    assert got.claimed_at == "2026-09-10T00:00:00+00:00"  # preserved, not reset


def test_get_dispatch_is_none_when_never_claimed(tmp_path):
    reg = LocalOptimizationRunRegistry(str(tmp_path))
    reg.create(_run())
    assert reg.get_dispatch("m-1-abc") is None


def test_config_summary_marks_full_funnel_runs_only():
    single = _make_run()
    ff = single.model_copy(update={"funnel": "full_funnel"})
    assert "full funnel" not in build_config_summary(single)
    assert build_config_summary(ff) == build_config_summary(single) + " . full funnel"


def test_config_summary_marks_full_funnel_future_runs():
    single = _make_run(
        {
            "kind": "future",
            "scenario": {"type": "fixed_budget"},
            "future": {"start_date": "2026-10-01", "horizon": 4},
        }
    )
    ff = single.model_copy(update={"funnel": "full_funnel"})
    assert "full funnel" not in build_config_summary(single)
    assert build_config_summary(ff) == build_config_summary(single) + " . full funnel"


@pytest.mark.parametrize(
    "bad_id",
    [
        "../victim",
        "../../victim",
        "/etc/passwd",
        "a/b",
        "a\\b",
        "..",
        ".",
        ".hidden",
        "run..escape",
    ],
)
def test_local_registry_rejects_path_traversal_run_ids(tmp_path, bad_id):
    reg_root = tmp_path / "registry"
    victim = tmp_path / "victim"
    victim.mkdir()
    victim_file = victim / "important.txt"
    victim_file.write_text("keep me")

    reg = LocalOptimizationRunRegistry(str(reg_root))
    with pytest.raises(RunNotFoundError):
        reg.delete(bad_id)
    with pytest.raises(RunNotFoundError):
        reg.get_record(bad_id)
    with pytest.raises(RunNotFoundError):
        reg.get_state(bad_id)
    with pytest.raises(RunNotFoundError):
        reg.get_result(bad_id)

    assert victim.is_dir()
    assert victim_file.read_text() == "keep me"


def test_gcs_registry_rejects_path_traversal_run_ids():
    from google_meridian_mcp_server.persistence.optimization_run_registry import (
        GcsOptimizationRunRegistry,
    )

    class _BoomClient:
        def bucket(self, name):
            raise AssertionError("GCS must not be touched for invalid run_id")

    reg = GcsOptimizationRunRegistry(
        "bucket", "optimizations", client_factory=lambda: _BoomClient()
    )
    for bad_id in ("../models", "a/b", "..", ".hidden"):
        with pytest.raises(RunNotFoundError):
            reg.get_record(bad_id)
        with pytest.raises(RunNotFoundError):
            reg.delete(bad_id)


def test_local_registry_rejects_traversal_fingerprints(tmp_path):
    reg = LocalOptimizationRunRegistry(str(tmp_path))
    assert reg.find_by_fingerprint("../outside") is None
    with pytest.raises(ValueError, match="invalid fingerprint"):
        reg.put_fingerprint("../outside", "m-1")


def test_build_cache_path_rejects_traversal(tmp_path):
    from google_meridian_mcp_server.persistence.base import build_cache_path

    for bad in ("../escape.binpb", "/etc/passwd", "a/../../escape.binpb", "."):
        with pytest.raises(ValueError):
            build_cache_path(tmp_path, bad)
    good = build_cache_path(tmp_path, "exp/model.binpb")
    assert good == tmp_path / "exp" / "model.binpb"


@pytest.mark.parametrize(
    ("use_kpi_resolved", "objective"), [(True, "KPI"), (False, "ROAS")]
)
def test_config_summary_labels_the_objective_preflight_resolved(
    use_kpi_resolved, objective
):
    """use_kpi omitted is the model's native objective -- KPI on a model with no
    revenue per KPI -- so the label follows what preflight resolved, not the
    unset request field."""
    run = _make_run().model_copy(update={"use_kpi_resolved": use_kpi_resolved})
    assert run.config.use_kpi is None
    assert f" . {objective} . " in build_config_summary(run)


@pytest.mark.parametrize(("use_kpi", "objective"), [(True, "KPI"), (False, "ROAS")])
def test_config_summary_of_an_explicit_objective_is_unchanged(use_kpi, objective):
    run = _make_run({"scenario": {"type": "fixed_budget"}, "use_kpi": use_kpi})
    run = run.model_copy(update={"use_kpi_resolved": use_kpi})
    assert f" . {objective} . " in build_config_summary(run)


def test_a_record_written_before_the_resolved_objective_still_reads(tmp_path):
    """Records already on disk carry no use_kpi_resolved: they load, and their
    summary keeps the label it had before."""
    reg = LocalOptimizationRunRegistry(str(tmp_path))
    reg.create(_run(run_id="m-1"))
    record_path = next(tmp_path.rglob("record.json"))
    legacy = json.loads(record_path.read_text(encoding="utf-8"))
    del legacy["use_kpi_resolved"]
    record_path.write_text(json.dumps(legacy), encoding="utf-8")

    got = reg.get_record("m-1")
    assert got.use_kpi_resolved is None
    assert reg.list()[0].config_summary == (
        "fixed_budget . start..end . all geos . ROAS . +/-30%"
    )
