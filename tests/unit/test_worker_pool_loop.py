"""Unit tests for persistent analysis-pool worker loop and catalog entry serde."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

import google_meridian_mcp_server.execution.analysis_ops as analysis_ops_mod
from google_meridian_mcp_server.domain.models import (
    MediatorFile,
    ModelCatalogEntry,
    ModelFormat,
    ModelStatus,
    RuntimeConfig,
    deserialize_catalog_entry,
    serialize_catalog_entry,
)
from google_meridian_mcp_server.execution.worker import (
    _current_rss_mib,
    build_worker_catalog,
    run_analysis_loop,
)


class _FakePoolCatalog:
    def __init__(self) -> None:
        self.scoped_entries_seen: list[ModelCatalogEntry] = []
        self.current_scoped: dict[str, ModelCatalogEntry] = {}
        self.loaded: list[str] = []

    @contextmanager
    def scoped_entry(self, entry: ModelCatalogEntry | None):
        if entry is None:
            yield
            return
        self.scoped_entries_seen.append(entry)
        prev = self.current_scoped.get(entry.model_id)
        self.current_scoped[entry.model_id] = entry
        try:
            yield
        finally:
            if prev is None:
                self.current_scoped.pop(entry.model_id, None)
            else:
                self.current_scoped[entry.model_id] = prev

    def loaded_model_ids(self) -> list[str]:
        return list(self.loaded)


def test_catalog_entry_round_trip_with_mediators() -> None:
    ts = datetime(2026, 6, 15, 12, 30, 45, tzinfo=timezone.utc)
    entry = ModelCatalogEntry(
        model_id="full-funnel-1",
        display_name="Full Funnel Model",
        source_backend="gcs",
        source_path="gs://bucket/models/ff1.binpb",
        model_format=ModelFormat.BINPB.value,
        last_modified=ts,
        etag_or_fingerprint="etag-stage2",
        status=ModelStatus.READY.value,
        metadata={"channels": 5, "nested": {"region": "us"}},
        mediators=(
            MediatorFile(
                name="awareness",
                source_path="gs://bucket/models/awareness.binpb",
                etag_or_fingerprint="etag-med-1",
            ),
            MediatorFile(
                name="consideration",
                source_path="gs://bucket/models/consideration.binpb",
                etag_or_fingerprint=None,
            ),
        ),
        model_version="1.7.0",
    )

    raw = serialize_catalog_entry(entry)
    # Must be pure JSON-serializable stdlib types
    round_tripped_json = json.loads(json.dumps(raw))
    restored = deserialize_catalog_entry(round_tripped_json)

    assert restored == entry
    assert isinstance(restored.mediators, tuple)
    assert restored.last_modified == ts


def test_catalog_entry_round_trip_minimal_defaults() -> None:
    entry = ModelCatalogEntry(
        model_id="m1",
        display_name="Model 1",
        source_backend="local",
        source_path="/tmp/m1.binpb",
        model_format="binpb",
    )
    restored = deserialize_catalog_entry(
        json.loads(json.dumps(serialize_catalog_entry(entry)))
    )
    assert restored == entry
    assert restored.last_modified is None
    assert restored.mediators == ()


def test_run_analysis_loop_serves_multiple_requests_and_exits_on_eof(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    catalog = _FakePoolCatalog()

    def fake_run_op(
        cat: Any, operation: str, model_id: str, params: dict[str, Any]
    ) -> dict[str, Any]:
        if model_id not in cat.loaded:
            cat.loaded.append(model_id)
        return {"operation": operation, "model_id": model_id, "echo": params.get("x")}

    monkeypatch.setattr(analysis_ops_mod, "run_operation", fake_run_op)

    req1 = tmp_path / "req1.json"
    resp1 = tmp_path / "resp1.json"
    req1.write_text(
        json.dumps({"operation": "summary", "model_id": "m1", "params": {"x": 1}}),
        encoding="utf-8",
    )

    req2 = tmp_path / "req2.json"
    resp2 = tmp_path / "resp2.json"
    req2.write_text(
        json.dumps({"operation": "roas", "model_id": "m2", "params": {"x": 2}}),
        encoding="utf-8",
    )

    stdin = io.StringIO(
        json.dumps({"req": str(req1), "resp": str(resp1)})
        + "\n"
        + json.dumps({"req": str(req2), "resp": str(resp2)})
        + "\n"
    )
    proto_out = io.StringIO()

    exit_code = run_analysis_loop(
        stdin, proto_out, catalog=catalog, preimport_meridian=False
    )
    assert exit_code == 0

    lines = [
        json.loads(line) for line in proto_out.getvalue().splitlines() if line.strip()
    ]
    assert len(lines) == 3

    boot = lines[0]
    assert boot["ready"] is True
    assert boot["pid"] == os.getpid()
    assert isinstance(boot["rss_mib"], int)
    assert boot["rss_mib"] >= 0

    reply1, reply2 = lines[1], lines[2]
    assert reply1["ok"] is True
    assert reply1["rc"] == 0
    assert isinstance(reply1["rss_mib"], int) and reply1["rss_mib"] >= 0
    assert reply1["models"] == ["m1"]

    assert reply2["ok"] is True
    assert reply2["rc"] == 0
    assert isinstance(reply2["rss_mib"], int) and reply2["rss_mib"] >= 0
    assert reply2["models"] == ["m1", "m2"]

    assert json.loads(resp1.read_text(encoding="utf-8")) == {
        "ok": True,
        "result": {"operation": "summary", "model_id": "m1", "echo": 1},
    }
    assert json.loads(resp2.read_text(encoding="utf-8")) == {
        "ok": True,
        "result": {"operation": "roas", "model_id": "m2", "echo": 2},
    }


def test_run_analysis_loop_passes_catalog_entry_and_falls_back_when_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    catalog = _FakePoolCatalog()
    observed_scoped: list[ModelCatalogEntry | None] = []

    def fake_run_op(
        cat: Any, operation: str, model_id: str, params: dict[str, Any]
    ) -> dict[str, Any]:
        observed_scoped.append(cat.current_scoped.get(model_id))
        return {"resolved_via_entry": model_id in cat.current_scoped}

    monkeypatch.setattr(analysis_ops_mod, "run_operation", fake_run_op)

    entry = ModelCatalogEntry(
        model_id="m-entry",
        display_name="Entry Model",
        source_backend="local",
        source_path="/models/m-entry.binpb",
        model_format="binpb",
        etag_or_fingerprint="fp-123",
    )

    req_with_entry = tmp_path / "req_with.json"
    resp_with_entry = tmp_path / "resp_with.json"
    req_with_entry.write_text(
        json.dumps(
            {
                "operation": "summary",
                "model_id": "m-entry",
                "params": {},
                "catalog_entry": serialize_catalog_entry(entry),
            }
        ),
        encoding="utf-8",
    )

    req_without_entry = tmp_path / "req_without.json"
    resp_without_entry = tmp_path / "resp_without.json"
    req_without_entry.write_text(
        json.dumps({"operation": "summary", "model_id": "m-entry", "params": {}}),
        encoding="utf-8",
    )

    stdin = io.StringIO(
        json.dumps({"req": str(req_with_entry), "resp": str(resp_with_entry)})
        + "\n"
        + json.dumps({"req": str(req_without_entry), "resp": str(resp_without_entry)})
        + "\n"
    )
    proto_out = io.StringIO()

    rc = run_analysis_loop(stdin, proto_out, catalog=catalog, preimport_meridian=False)
    assert rc == 0

    assert catalog.scoped_entries_seen == [entry]
    assert observed_scoped == [entry, None]
    assert catalog.current_scoped == {}

    assert json.loads(resp_with_entry.read_text(encoding="utf-8")) == {
        "ok": True,
        "result": {"resolved_via_entry": True},
    }
    assert json.loads(resp_without_entry.read_text(encoding="utf-8")) == {
        "ok": True,
        "result": {"resolved_via_entry": False},
    }


def test_fd_redirection_keeps_stray_stdout_out_of_protocol_channel(
    tmp_path: Path,
) -> None:
    log_path = tmp_path / "worker.log"
    script = (
        "import json, os; "
        "from google_meridian_mcp_server.execution.worker import _redirect_stdio_to_log; "
        f"proto = _redirect_stdio_to_log({str(log_path)!r}); "
        "print('noisy XLA warning py'); "
        "os.write(1, b'noisy XLA warning fd1\\n'); "
        "os.write(2, b'noisy XLA warning fd2\\n'); "
        "proto.write(json.dumps({'ready': True}) + '\\n'); "
        "proto.flush()"
    )

    repo_root = Path(__file__).resolve().parents[2]
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )

    stdout_lines = [line for line in proc.stdout.splitlines() if line.strip()]
    assert len(stdout_lines) == 1
    assert json.loads(stdout_lines[0]) == {"ready": True}
    assert "noisy XLA warning" not in proc.stdout

    log_text = log_path.read_text(encoding="utf-8")
    assert "noisy XLA warning py" in log_text
    assert "noisy XLA warning fd1" in log_text
    assert "noisy XLA warning fd2" in log_text


def test_current_rss_mib_returns_non_negative_int() -> None:
    rss = _current_rss_mib()
    assert isinstance(rss, int)
    assert rss >= 0


def test_build_worker_catalog_passes_max_loaded_models(tmp_path: Path) -> None:
    cfg = RuntimeConfig(
        persistence_backend="local",
        local_models_root=str(tmp_path),
        model_cache_root=str(tmp_path / "cache"),
        worker_max_loaded_models=5,
    )
    catalog = build_worker_catalog(cfg)
    assert catalog._max_loaded_models == 5
