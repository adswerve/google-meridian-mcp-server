"""Volatile values must lose their value but keep their type and nullability."""

from scripts.validation.normalize import VOLATILE_FIELDS, normalize


def test_all_eleven_volatile_fields_normalize_value_type_and_nullability():
    assert set(VOLATILE_FIELDS) == {
        "run_id",
        "created_at",
        "heartbeat_at",
        "started_at",
        "finished_at",
        "elapsed_seconds",
        "last_modified",
        "model_version",
        "source_path",
        "source_backend",
        "etag_or_fingerprint",
    }

    payload = {
        "run_id": "national-revenue-20260904T101500-a1b2c3",
        "created_at": "2026-09-04T10:15:00+00:00",
        "heartbeat_at": None,
        "started_at": "2026-09-04T10:15:01+00:00",
        "finished_at": "2026-09-04T10:16:00+00:00",
        "elapsed_seconds": 3,
        "last_modified": "2026-01-01T00:00:00",
        "model_version": "abc123",
        "source_path": "models/_validation/geo-revenue/model.binpb",
        "source_backend": "local",
        "etag_or_fingerprint": None,
    }
    snapshot = dict(payload)
    out = normalize(payload)
    assert payload == snapshot  # input never mutated
    assert out == {
        "run_id": "<run_id>",
        "created_at": "<iso8601>",
        "heartbeat_at": "<iso8601>|null",
        "started_at": "<iso8601>",
        "finished_at": "<iso8601>",
        "elapsed_seconds": "<float>",
        "last_modified": "<iso8601>",
        "model_version": "<model_version>",
        "source_path": "<path>",
        "source_backend": "<backend>",
        "etag_or_fingerprint": "<fingerprint>|null",
    }

    # int and float elapsed_seconds match; cloud vs local catalog fields match; null vs non-null differ
    assert normalize({"elapsed_seconds": 3}) == normalize({"elapsed_seconds": 3.5})
    assert normalize({"etag_or_fingerprint": "CJmZ2vTx"}) == {
        "etag_or_fingerprint": "<fingerprint>"
    }
    assert normalize(
        {"source_backend": "gcs", "source_path": "models/x/model.binpb"}
    ) == {
        "source_backend": "<backend>",
        "source_path": "<path>",
    }


def test_type_changes_and_booleans_remain_visible():
    assert normalize({"elapsed_seconds": "3.5"}) == {
        "elapsed_seconds": "<float>|unexpected-type:str"
    }
    assert normalize({"elapsed_seconds": True}) == {
        "elapsed_seconds": "<float>|unexpected-type:bool"
    }


def test_non_volatile_fields_pass_through_untouched():
    payload = {
        "model_format": "binpb",
        "status": "ready",
        "display_name": "geo-revenue",
        "columns": ["a", "b"],
        "rows": [[1.0, None]],
        "row_count": 1,
    }
    assert normalize(payload) == payload


def test_nested_dicts_lists_and_lists_of_lists_are_normalized():
    payload = {
        "runs": [
            {"run_id": "a", "label": "keep me"},
            {"run_id": "b", "created_at": "2026-01-01T00:00:00+00:00"},
        ],
        "status": {
            "run_id": "national-revenue-20260904T101500-a1b2c3",
            "heartbeat_at": None,
            "meta": {
                "finished_at": "2026-09-04T10:15:00+00:00",
                "elapsed_seconds": 12.5,
            },
        },
        "scenarios": [[{"run_id": "c", "created_at": "2026-01-01T00:00:00+00:00"}]],
    }
    assert normalize(payload) == {
        "runs": [
            {"run_id": "<run_id>", "label": "keep me"},
            {"run_id": "<run_id>", "created_at": "<iso8601>"},
        ],
        "status": {
            "run_id": "<run_id>",
            "heartbeat_at": "<iso8601>|null",
            "meta": {"finished_at": "<iso8601>", "elapsed_seconds": "<float>"},
        },
        "scenarios": [[{"run_id": "<run_id>", "created_at": "<iso8601>"}]],
    }


def test_embedded_run_id_scrubbing_and_iso8601_preservation():
    # Embedded run_id neutralized in both error templates at any depth
    not_found = normalize(
        {
            "status_after_delete": {
                "error_code": "optimization_run_not_found",
                "message": "Optimization run 'geo-revenue-20260905T044640-80b9c7' was not found.",
                "details": {"run_id": "geo-revenue-20260905T044640-80b9c7"},
            }
        }
    )
    assert not_found["status_after_delete"]["message"] == (
        "Optimization run 'geo-revenue-<run_id>' was not found."
    )
    assert not_found["status_after_delete"]["details"] == {"run_id": "<run_id>"}

    not_ready = normalize(
        {
            "message": "Optimization run 'm-20260905T230101-ffeedd' has no result yet (status=queued)."
        }
    )
    assert not_ready == {
        "message": "Optimization run 'm-<run_id>' has no result yet (status=queued)."
    }

    # Shape-anchored scrubbing replaces matching tokens, preserves surrounding wording and ISO8601 dates
    assert normalize({"note": "ref 20260904T101500-a1b2c3 unrelated"}) == {
        "note": "ref <run_id> unrelated"
    }
    assert normalize({"note": "seen at 2026-09-04T10:15:00+00:00"}) == {
        "note": "seen at 2026-09-04T10:15:00+00:00"
    }
