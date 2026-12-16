"""Every classification rule in the drift differ."""

import json
import math

import pytest

from scripts.validation import acknowledged
from scripts.validation import diff_baseline as db


def verdicts(a, b):
    return sorted(finding.verdict for finding in db.compare(a, b))


def test_structural_and_type_diff_rules():
    payload = {"columns": ["a"], "rows": [[1.0]], "row_count": 1}
    assert db.compare(payload, payload) == []

    # Added / removed keys
    added = db.compare({"a": 1}, {"a": 1, "b": 2})
    assert [f.verdict for f in added] == ["FAIL"] and added[0].pointer == "/b"
    removed = db.compare({"a": 1, "b": 2}, {"a": 1})
    assert [f.verdict for f in removed] == ["FAIL"] and removed[0].pointer == "/b"

    # Reordered columns & row list length change
    assert verdicts(
        {"columns": ["channel", "mean"]}, {"columns": ["mean", "channel"]}
    ) == [
        "FAIL",
        "FAIL",
    ]
    len_change = db.compare({"rows": [[1.0]]}, {"rows": [[1.0], [2.0]]})
    assert len_change[0].verdict == "FAIL" and "length" in len_change[0].detail

    # Identity count fields compare exactly (even nested /time/count)
    for field in ("row_count", "size_score", "count", "geo_count", "total_channels"):
        assert db.compare({field: 100}, {field: 100}) == []
        f = db.compare({field: 2185}, {field: 2186})
        assert [x.verdict for x in f] == ["FAIL"] and "identity" in f[0].detail
    nested = db.compare({"time": {"count": 52}}, {"time": {"count": 53}})
    assert [f.verdict for f in nested] == ["FAIL"] and nested[
        0
    ].pointer == "/time/count"

    # Type changes & error envelopes
    int_flt = db.compare({"mean": 4}, {"mean": 4.0})
    assert [f.verdict for f in int_flt] == ["FAIL"] and "type changed" in int_flt[
        0
    ].detail
    assert verdicts({"mean": 1.0}, {"mean": None}) == ["FAIL"]
    assert verdicts({"mean": 1.0}, {"mean": "1.0"}) == ["FAIL"]
    err_chg = db.compare(
        {"error_code": "metric_not_supported"}, {"error_code": "missing_model_data"}
    )
    assert [f.verdict for f in err_chg] == ["FAIL"] and err_chg[
        0
    ].pointer == "/error_code"
    assert verdicts({"rows": []}, {"error_code": "boom"}) == ["FAIL", "FAIL"]


def test_numeric_tolerance_floor_sign_flip_and_ci_ordering():
    assert db.compare({"mean": 1.0}, {"mean": 1.0 + 5e-4}) == []
    assert [f.verdict for f in db.compare({"mean": 1.0}, {"mean": 1.01})] == ["REVIEW"]
    # Absolute floor suppresses tiny magnitude noise and sub-floor sign flips
    assert db.compare({"mean": 1e-12}, {"mean": 2e-12}) == []
    assert db.compare({"residual": 1e-15}, {"residual": -1e-15}) == []
    flip = db.compare({"mean": 1e-6}, {"mean": -1e-6})
    assert [f.verdict for f in flip] == ["REVIEW"] and "sign" in flip[0].detail

    # CI ordering in columnar and object rows
    assert (
        db.ci_findings(
            {
                "columns": ["channel", "ci_lo", "mean", "ci_hi"],
                "rows": [["tv", 1.0, 2.0, 3.0]],
            }
        )
        == []
    )
    col_bad = db.ci_findings(
        {
            "columns": ["channel", "ci_lo", "mean", "ci_hi"],
            "rows": [["tv", 3.0, 2.0, 1.0]],
        }
    )
    assert col_bad and col_bad[0].verdict == "REVIEW"
    obj_bad = db.ci_findings(
        {"allocation": [{"ci_lo": 5.0, "mean": 1.0, "ci_hi": 2.0}]}
    )
    assert obj_bad and obj_bad[0].verdict == "REVIEW"


# The four case-dict keys where backend/meridian_version are structurally
# reachable (see acknowledged.py's "Fix wave 3" docstring section for the
# call-site derivation of each): `submit`/`status` from the first
# submit/status calls, `reused` from a SECOND submit call, and
# `status_after_delete` from a SECOND status call. `None` stands for the
# case root itself, which match() also accepts (per its own documented
# design) even though no real case is ever diffed as a bare root object.
_REAL_ENVELOPE_KEYS = (None, "submit", "status", "reused", "status_after_delete")

# Every OTHER top-level key a capture_baseline.py case dict actually uses,
# where backend/meridian_version never structurally occur: `result` is
# get_result's {run_id, **result} (analysis payload, no backend);
# `listing` is list_optimizations' OptimizationRunSummary entries (no
# backend); `deleted` is delete_optimization's {run_id, deleted} (no
# backend); `canceled` is cancel_optimization's {run_id, status} (no
# backend). A field appearing under any of these is a real, unrelated
# drift and must FAIL -- Fix wave 2 wrongly included all of these by
# enumerating every case-dict key rather than deriving where the field
# actually occurs.
_ENVELOPE_KEYS_WITHOUT_BACKEND = ("result", "listing", "deleted", "canceled")


def test_backend_and_meridian_version_acknowledged_only_at_real_envelope_shapes():
    for envelope_key in _REAL_ENVELOPE_KEYS:
        if envelope_key is None:
            a_b, b_b, p_b = (
                {"backend": "jax", "run_id": "x"},
                {"run_id": "x"},
                "/backend",
            )
            a_v, b_v, p_v = (
                {"run_id": "x"},
                {"run_id": "x", "meridian_version": "2.0.0"},
                "/meridian_version",
            )
        else:
            a_b, b_b, p_b = (
                {envelope_key: {"backend": "jax", "run_id": "x"}},
                {envelope_key: {"run_id": "x"}},
                f"/{envelope_key}/backend",
            )
            a_v, b_v, p_v = (
                {envelope_key: {"run_id": "x"}},
                {envelope_key: {"run_id": "x", "meridian_version": "2.0.0"}},
                f"/{envelope_key}/meridian_version",
            )
        fb = db.compare(a_b, b_b)
        assert (
            [f.verdict for f in fb] == ["ACKNOWLEDGED"]
            and fb[0].pointer == p_b
            and "backend" in fb[0].detail
        )
        fv = db.compare(a_v, b_v)
        assert [f.verdict for f in fv] == ["ACKNOWLEDGED"] and fv[0].pointer == p_v

    for envelope_key in _ENVELOPE_KEYS_WITHOUT_BACKEND:
        fb = db.compare(
            {envelope_key: {"backend": "jax", "run_id": "x"}},
            {envelope_key: {"run_id": "x"}},
        )
        assert [f.verdict for f in fb] == ["FAIL"] and fb[
            0
        ].pointer == f"/{envelope_key}/backend"
        fv = db.compare(
            {envelope_key: {"run_id": "x"}},
            {envelope_key: {"run_id": "x", "meridian_version": "2.0.0"}},
        )
        assert [f.verdict for f in fv] == ["FAIL"] and fv[
            0
        ].pointer == f"/{envelope_key}/meridian_version"

    # Unrelated keys, error-envelope /details/backend, and deeper nesting must FAIL
    assert [
        f.verdict for f in db.compare({"submit": {}}, {"submit": {"surprise": 1}})
    ] == ["FAIL"]
    err_b = db.compare({"details": {"backend": "jax"}}, {"details": {}})
    assert [f.verdict for f in err_b] == ["FAIL"] and err_b[
        0
    ].pointer == "/details/backend"
    assert [
        f.verdict
        for f in db.compare(
            {"submit": {"nested": {"backend": "jax"}}}, {"submit": {"nested": {}}}
        )
    ] == ["FAIL"]


def test_exit_code_and_manifest_gate():
    assert db.exit_code([db.Finding("PASS", "/a", "")]) == 0
    assert db.exit_code([db.Finding("ACKNOWLEDGED", "/a", "")]) == 0
    assert db.exit_code([db.Finding("REVIEW", "/a", "")]) == 1
    assert db.exit_code([db.Finding("FAIL", "/a", "")]) == 1

    a = {"fixtures": {"m": {"files": {"model.binpb": "aaa"}}}}
    b = {"fixtures": {"m": {"files": {"model.binpb": "bbb"}}}}
    with pytest.raises(SystemExit, match="--allow-fixture-change"):
        db.check_manifests(a, b, allow_fixture_change=False)
    db.check_manifests(a, b, allow_fixture_change=True)


# --- Context items 4 and 5: known_racy_fields and headline structural
# comparison. These are contracts settled AFTER the plan/brief were written
# and are not covered by the brief's own test list above. ---


def test_known_racy_field_is_review_not_fail():
    findings = db.diff_case(
        {"status": {"status": "canceled"}},
        {"status": {"status": "completed"}},
        "",
        racy_fields=frozenset({"status.status"}),
    )
    assert [f.verdict for f in findings] == ["REVIEW"]
    assert "racy" in findings[0].detail.lower()


def test_known_racy_field_detail_is_not_duplicated_with_the_report_reason_column():
    """The report's REVIEW table has a Reason column that already spells out
    'known racy field' in full (see _review_reason) -- the Finding's own
    detail should carry only a short marker, not repeat the whole
    explanation a second time in the adjacent column."""
    findings = db.diff_case(
        {"status": {"status": "canceled"}},
        {"status": {"status": "completed"}},
        "",
        racy_fields=frozenset({"status.status"}),
    )
    assert findings[0].detail == (
        "value changed: 'canceled' -> 'completed' (known racy field)"
    )


def test_racy_field_declaration_does_not_shield_unrelated_paths():
    findings = db.diff_case(
        {"status": {"status": "canceled"}, "other": "a"},
        {"status": {"status": "canceled"}, "other": "b"},
        "",
        racy_fields=frozenset({"status.status"}),
    )
    assert [f.verdict for f in findings] == ["FAIL"]
    assert findings[0].pointer == "/other"


def test_diff_case_without_racy_fields_behaves_like_compare_plus_ci():
    findings = db.diff_case(
        {"status": {"status": "canceled"}}, {"status": {"status": "completed"}}, ""
    )
    assert [f.verdict for f in findings] == ["FAIL"]


def test_headline_numeric_drift_within_tolerance_passes():
    a = {"headline": "ROAS 1.0 -> 2.0 at budget 100000.0"}
    b = {"headline": "ROAS 1.0000005 -> 2.0 at budget 100000.0"}
    assert db.compare(a, b) == []


def test_headline_numeric_drift_over_tolerance_is_review():
    a = {"headline": "ROAS 1.0 -> 2.0 at budget 100000.0"}
    b = {"headline": "ROAS 1.5 -> 2.0 at budget 100000.0"}
    findings = db.compare(a, b)
    assert [f.verdict for f in findings] == ["REVIEW"]
    assert findings[0].pointer == "/headline"


def test_headline_label_change_is_structural_fail():
    a = {"headline": "ROAS 1.0 -> 2.0 at budget 100000.0"}
    b = {"headline": "CPIK 1.0 -> 2.0 at budget 100000.0"}
    findings = db.compare(a, b)
    assert [f.verdict for f in findings] == ["FAIL"]


def test_headline_is_not_waived_wholesale():
    """headline must never be skipped outright -- it bakes real computed
    floats into a string, and a huge drift there must still surface."""
    a = {"headline": "ROAS 1.0 -> 2.0 at budget 100000.0"}
    b = {"headline": "ROAS 999.0 -> 2.0 at budget 100000.0"}
    findings = db.compare(a, b)
    assert findings and findings[0].verdict == "REVIEW"


def test_headline_unparseable_change_is_structural_fail():
    """Must go through the headline-specific fallback, not generic string
    comparison -- both would report FAIL here, so the discriminating
    assertion pins the EXACT detail text _compare_headline's fallback
    produces (verified by actually deleting the headline dispatch and
    confirming this test then fails, which the generic 'value changed: ...'
    message alone would not catch on the verdict check above)."""
    findings = db.compare({"headline": "weird"}, {"headline": "also weird"})
    assert [f.verdict for f in findings] == ["FAIL"]
    assert findings[0].detail == "headline value changed: 'weird' -> 'also weird'"


def test_headline_differently_formatted_but_numerically_equal_produces_no_findings():
    """Proves headline is actually PARSED and compared numerically, not just
    string-equality-checked: two byte-different reprs of the same float
    (as could arise from a formatting change between library versions) must
    produce no finding. A generic string-equality compare (i.e. headline
    logic removed) would see two different strings and FAIL here, so this
    discriminates -- unlike comparing two literally identical strings, which
    passes trivially with or without any headline-specific code at all."""
    a = {"headline": "ROAS 1.5 -> 2.0 at budget 100000.0"}
    b = {"headline": "ROAS 1.5000000 -> 2.0 at budget 100000.0"}
    assert db.compare(a, b) == []


def test_headline_none_component_becoming_numeric_is_structural_fail():
    a = {"headline": "ROAS None -> None at budget None"}
    b = {"headline": "ROAS 1.0 -> None at budget None"}
    findings = db.compare(a, b)
    assert [f.verdict for f in findings] == ["FAIL"]


def test_headline_sign_flip_at_noise_floor_is_suppressed():
    a = {"headline": "ROAS 1e-15 -> 2.0 at budget 100000.0"}
    b = {"headline": "ROAS -1e-15 -> 2.0 at budget 100000.0"}
    assert db.compare(a, b) == []


# Fix wave 3, Minor 1: headline dispatches on `_leaf(pointer) == "headline"`,
# so it fires at ANY depth, including inside list elements -- the real shape
# is /listing/runs/<N>/headline (see the acknowledged.py-adjacent discovery
# that `headline` is never at get_status's own root, only inside a scoped
# `list_optimizations` listing). Nothing previously asserted this: a future
# refactor that anchored headline handling to a fixed depth (e.g. only
# `/headline` or only index 0) would pass all other tests. N > 0 is
# included specifically so a hard-coded index cannot pass either.


def _listing_with_headline(value: str, *, index: int) -> dict:
    runs = [{"run_id": f"r{i}"} for i in range(index)]
    runs.append({"run_id": f"r{index}", "headline": value})
    return {"listing": {"runs": runs, "count": index + 1}}


@pytest.mark.parametrize("index", [0, 1, 3])
def test_headline_over_tolerance_at_any_list_index_in_a_real_listing(index):
    a = _listing_with_headline("ROAS 1.5 -> 2.0 at budget 100000.0", index=index)
    b = _listing_with_headline("ROAS 1.9 -> 2.0 at budget 100000.0", index=index)
    findings = db.compare(a, b)
    assert [f.verdict for f in findings] == ["REVIEW"], (index, findings)
    assert findings[0].pointer == f"/listing/runs/{index}/headline"


@pytest.mark.parametrize("index", [0, 2])
def test_headline_label_change_at_any_list_index_in_a_real_listing(index):
    a = _listing_with_headline("ROAS 1.5 -> 2.0 at budget 100000.0", index=index)
    b = _listing_with_headline("CPIK 1.5 -> 2.0 at budget 100000.0", index=index)
    findings = db.compare(a, b)
    assert [f.verdict for f in findings] == ["FAIL"], (index, findings)
    assert findings[0].pointer == f"/listing/runs/{index}/headline"
    assert "label changed" in findings[0].detail


# --- Fix wave: adversarial review findings. ---
#
# CRITICAL 1: _load_snapshot silently returned None for a non-envelope file,
# so compare(None, None) == [] and two bare-payload (pre-Task-6) snapshots
# with a real difference diffed clean at exit 0.
#
# CRITICAL 2: NaN broke _compare_numbers in both directions (an unchanged
# NaN read as "relative delta nan" REVIEW; a value becoming NaN read as
# ordinary float noise), and infinity was unhandled entirely.


def test_nan_vs_nan_is_unchanged():
    assert db.compare({"residual": math.nan}, {"residual": math.nan}) == []


def test_identity_field_holding_nan_on_both_sides_is_unchanged():
    """Fix wave 2 Minor: the identity-field exact-compare branch ran BEFORE
    NaN handling, so `nan != nan` (True, by IEEE unordered comparison)
    reported a nonsensical 'identity value changed: nan -> nan' for a value
    that, by this module's own NaN-equality convention, did not change.
    An identity should never legitimately be NaN, but the report must not
    lie about it either way."""
    assert db.compare({"row_count": math.nan}, {"row_count": math.nan}) == []


def test_identity_field_becoming_nan_is_still_a_fail():
    # Both sides float so the numeric-type-change branch doesn't fire first
    # and this actually exercises the identity-field NaN check itself.
    findings = db.compare({"row_count": 5.0}, {"row_count": math.nan})
    assert [f.verdict for f in findings] == ["FAIL"]
    assert "identity" in findings[0].detail


def test_number_becoming_nan_is_structural_fail():
    findings = db.compare({"residual": 1.0}, {"residual": math.nan})
    assert [f.verdict for f in findings] == ["FAIL"]
    assert "nan" in findings[0].detail.lower()


def test_nan_becoming_a_number_is_structural_fail():
    findings = db.compare({"residual": math.nan}, {"residual": 1.0})
    assert [f.verdict for f in findings] == ["FAIL"]
    assert "nan" in findings[0].detail.lower()


def test_same_infinity_is_unchanged():
    assert db.compare({"mean": math.inf}, {"mean": math.inf}) == []
    assert db.compare({"mean": -math.inf}, {"mean": -math.inf}) == []


def test_infinity_vs_finite_is_structural_fail():
    findings = db.compare({"mean": math.inf}, {"mean": 1.0})
    assert [f.verdict for f in findings] == ["FAIL"]


def test_infinity_flips_sign_is_structural_fail():
    findings = db.compare({"mean": math.inf}, {"mean": -math.inf})
    assert [f.verdict for f in findings] == ["FAIL"]


def test_no_finding_ever_reports_a_nan_relative_delta():
    """Regression for the 'hundreds of false findings nobody reads' failure
    mode: an unchanged NaN must never surface as 'relative delta nan'."""
    findings = db.compare({"residual": math.nan}, {"residual": math.nan})
    findings += db.compare({"a": math.nan}, {"a": 1.0})
    findings += db.compare({"a": 1.0}, {"a": math.nan})
    assert all("relative delta nan" not in f.detail for f in findings)


# --- IMPORTANT 4: malformed known_racy_fields must fail loudly, never be
# silently ignored (a string degrading to per-character pointers) or crash
# with a bare traceback (None/int). CRITICAL 1: a non-envelope snapshot file
# must fail loudly too, never silently diff as an empty payload. ---


def _write_envelope(path, payload, *, known_racy_fields=None, capture_env=None):
    envelope = {
        "capture_env": capture_env if capture_env is not None else {},
        "payload": payload,
    }
    if known_racy_fields is not None:
        envelope["known_racy_fields"] = known_racy_fields
    path.write_text(json.dumps(envelope))


def test_load_snapshot_round_trips_a_valid_envelope(tmp_path):
    path = tmp_path / "case.json"
    _write_envelope(
        path, {"mean": 1.0}, known_racy_fields=["a.b"], capture_env={"python": "3.12.8"}
    )
    payload, capture_env, racy = db._load_snapshot(path)
    assert payload == {"mean": 1.0}
    assert racy == ["a.b"]
    assert capture_env == {"python": "3.12.8"}


def test_load_snapshot_defaults_racy_fields_and_capture_env_when_absent(tmp_path):
    path = tmp_path / "case.json"
    path.write_text(json.dumps({"payload": {"mean": 1.0}}))
    payload, capture_env, racy = db._load_snapshot(path)
    assert payload == {"mean": 1.0}
    assert racy == []
    assert capture_env == {}


def test_load_snapshot_rejects_a_bare_payload_file(tmp_path):
    """CRITICAL 1 regression: a pre-Task-6 bare-payload file (no envelope)
    must fail loudly, not silently diff as an empty payload."""
    path = tmp_path / "case.json"
    path.write_text(json.dumps({"row_count": 2185}))
    with pytest.raises(SystemExit, match="payload"):
        db._load_snapshot(path)


def test_load_snapshot_rejects_a_non_dict_json_file(tmp_path):
    path = tmp_path / "case.json"
    path.write_text(json.dumps([1, 2, 3]))
    with pytest.raises(SystemExit, match="payload"):
        db._load_snapshot(path)


@pytest.mark.parametrize(
    "bad_racy", ["status.status", {"status.status": True}, 5, None]
)
def test_load_snapshot_rejects_malformed_known_racy_fields(tmp_path, bad_racy):
    path = tmp_path / "case.json"
    path.write_text(json.dumps({"payload": {"a": 1}, "known_racy_fields": bad_racy}))
    with pytest.raises(SystemExit, match="known_racy_fields"):
        db._load_snapshot(path)


def test_load_snapshot_rejects_a_list_containing_a_non_string(tmp_path):
    path = tmp_path / "case.json"
    path.write_text(json.dumps({"payload": {"a": 1}, "known_racy_fields": ["ok", 5]}))
    with pytest.raises(SystemExit, match="known_racy_fields"):
        db._load_snapshot(path)


def test_load_case_files_reads_the_envelope_and_skips_the_manifest(tmp_path):
    variant_dir = tmp_path / "label" / "variant"
    variant_dir.mkdir(parents=True)
    _write_envelope(variant_dir / "case_a.json", {"mean": 1.0})
    (tmp_path / "label" / "manifest.json").write_text(json.dumps({"label": "label"}))
    cases = db._load_case_files(tmp_path, "label")
    assert set(cases) == {"variant/case_a.json"}
    payload, _capture_env, racy = cases["variant/case_a.json"]
    assert payload == {"mean": 1.0}
    assert racy == []


# --- IMPORTANT 5: no test touched the loader or the CLI -- exactly the code
# rewritten against the Task 7 context items, and exactly why both Criticals
# shipped. These are end-to-end, through main(), against real files on disk.


def _write_manifest(label_dir, label, *, fixture_hash="same-hash"):
    manifest = {
        "label": label,
        "transport": "stdio",
        "python": "3.12.8",
        "packages": {},
        "worker_env": {},
        "fixtures": {"m": {"files": {"model.binpb": fixture_hash}}},
    }
    label_dir.mkdir(parents=True, exist_ok=True)
    (label_dir / "manifest.json").write_text(json.dumps(manifest))


def test_main_end_to_end_rejects_bare_payload_snapshots_loudly(tmp_path):
    """THE Critical 1 probe: two bare-payload (non-envelope) files with a
    real difference (row_count 2185 -> 9999) must not exit 0 -- they must
    fail loudly instead of silently diffing clean."""
    root = tmp_path
    for label in ("v-a", "v-b"):
        (root / label / "v").mkdir(parents=True)
        _write_manifest(root / label, label)
    (root / "v-a" / "v" / "case.json").write_text(json.dumps({"row_count": 2185}))
    (root / "v-b" / "v" / "case.json").write_text(json.dumps({"row_count": 9999}))
    with pytest.raises(SystemExit, match="payload"):
        db.main(["v-a", "v-b", "--root", str(root)])


def test_main_end_to_end_real_difference_exits_nonzero(tmp_path, capsys):
    root = tmp_path
    for label in ("v-a", "v-b"):
        (root / label / "v").mkdir(parents=True)
        _write_manifest(root / label, label)
    _write_envelope(root / "v-a" / "v" / "case.json", {"row_count": 2185})
    _write_envelope(root / "v-b" / "v" / "case.json", {"row_count": 9999})
    code = db.main(["v-a", "v-b", "--root", str(root)])
    assert code == 1
    out = capsys.readouterr().out
    assert "identity value changed" in out


def test_main_end_to_end_clean_diff_exits_zero(tmp_path):
    root = tmp_path
    for label in ("v-a", "v-b"):
        (root / label / "v").mkdir(parents=True)
        _write_manifest(root / label, label)
    _write_envelope(root / "v-a" / "v" / "case.json", {"row_count": 2185})
    _write_envelope(root / "v-b" / "v" / "case.json", {"row_count": 2185})
    assert db.main(["v-a", "v-b", "--root", str(root)]) == 0


# --- MINORS ---


def test_key_containing_a_slash_fails_loudly_instead_of_corrupting_pointers():
    """A channel named e.g. 'Search/Brand' is plausible input, not a
    programming error -- SystemExit with a clean message, not a bare
    ValueError/traceback, matching every other user-facing abort here."""
    with pytest.raises(SystemExit, match="/"):
        db.compare({"a/count": 1}, {"a/count": 2})


def test_racy_fields_is_keyword_only_matching_its_documentation():
    with pytest.raises(TypeError):
        db.diff_case({}, {}, "", frozenset())  # type: ignore[misc]


# --- Report legibility ---


def _base_manifest():
    return {
        "transport": "stdio",
        "python": "3.12.8",
        "packages": {},
        "worker_env": {},
        "fixtures": {},
    }


def test_report_top_line_shows_verdict_and_exit_code():
    findings_by_case = {"case_fail": [db.Finding("FAIL", "/mean", "value changed")]}
    manifest = _base_manifest()
    missing = {"only_in_a": [], "only_in_b": []}
    report = db.render_report("a", "b", findings_by_case, manifest, manifest, missing)
    content_lines = [line for line in report.splitlines() if line.strip()]
    assert "Verdict" in content_lines[1]
    assert "exit code 1" in content_lines[1]


def test_report_summary_counts_include_case_set_differences():
    """A case present in only one label must be counted in the Summary's
    FAIL total, so the numbers can never contradict a nonzero exit code."""
    findings_by_case = {"clean": []}
    manifest = _base_manifest()
    missing = {"only_in_a": ["only_a_case"], "only_in_b": []}
    report = db.render_report("a", "b", findings_by_case, manifest, manifest, missing)
    assert "Verdict: FAIL -- exit code 1" in report
    summary = report.split("## Summary")[1].split("##")[0]
    assert "FAIL (including case-set differences above): 1" in summary


def test_report_summary_shows_how_many_compared_cases_were_clean():
    """A reader must be able to tell which compared cases were clean versus
    merely absent from every FAIL/REVIEW/ACKNOWLEDGED section -- '9
    compared, 2 clean' must be visible, not just inferable by counting."""
    findings_by_case = {
        "clean_one": [],
        "clean_two": [],
        "has_a_finding": [db.Finding("FAIL", "/x", "value changed")],
    }
    manifest = _base_manifest()
    missing = {"only_in_a": [], "only_in_b": []}
    report = db.render_report("a", "b", findings_by_case, manifest, manifest, missing)
    summary = report.split("## Summary")[1].split("##")[0]
    assert "3" in summary and "2 clean" in summary


def test_report_review_section_has_a_reason_column_and_is_not_called_numeric():
    findings_by_case = {
        "lifecycle__cancel": [
            db.Finding(
                "REVIEW",
                "/status/status",
                "value changed: 'canceled' -> 'completed' -- known racy field "
                "(declared in known_racy_fields; inherent race, not a defect)",
            )
        ]
    }
    manifest = _base_manifest()
    missing = {"only_in_a": [], "only_in_b": []}
    report = db.render_report("a", "b", findings_by_case, manifest, manifest, missing)
    assert "REVIEW -- needs a human" in report
    assert "REVIEW - numeric" not in report
    assert "known racy field" in report


def test_report_prints_the_tolerance_constants():
    manifest = _base_manifest()
    missing = {"only_in_a": [], "only_in_b": []}
    report = db.render_report("a", "b", {}, manifest, manifest, missing)
    assert f"{db.REL_TOLERANCE:.0e}" in report
    assert f"{db.ABS_FLOOR:.0e}" in report


def test_report_has_a_legend_explaining_what_blocks():
    manifest = _base_manifest()
    missing = {"only_in_a": [], "only_in_b": []}
    report = db.render_report("a", "b", {}, manifest, manifest, missing)
    assert "## Legend" in report
    assert "block" in report.lower()


def test_report_environment_table_prints_the_corrected_probe_backend():
    """Final-branch-review Important #4: manifest.py writes `probe_backend`
    (the CORRECTED backend the fixture probe actually ran under) but nothing
    ever read it back out, so `02-backend-precision.md` printed the frozen,
    possibly-wrong `worker MERIDIAN_BACKEND` row (`None`) right next to a
    Fixture-provenance section reporting `TENSORFLOW` for the same label --
    two contradictory, unlabelled answers in one report.

    Reproduces that exact shape: label `a` never exported MERIDIAN_BACKEND
    (worker_env value None) but its probe was still forced onto tensorflow;
    label `b`'s worker_env genuinely says jax. The report must print BOTH
    manifests' `probe_backend` values distinguishably, not silently drop the
    corrected one.
    """
    manifest_a = _base_manifest()
    manifest_a["worker_env"] = {"MERIDIAN_BACKEND": None}
    manifest_a["probe_backend"] = "tensorflow"
    manifest_b = _base_manifest()
    manifest_b["worker_env"] = {"MERIDIAN_BACKEND": "jax"}
    manifest_b["probe_backend"] = "jax"
    missing = {"only_in_a": [], "only_in_b": []}
    report = db.render_report("a", "b", {}, manifest_a, manifest_b, missing)
    env_section = report.split("## Environment")[1].split("## Fixture provenance")[0]
    assert "| probe backend" in env_section
    assert "| tensorflow | jax |" in env_section
    assert "frozen" in env_section.lower()
    assert "corrected" in env_section.lower()


def test_report_collapses_identical_per_case_provenance_lines_to_one():
    findings_by_case = {
        "case1": [db.Finding("FAIL", "/x", "value changed")],
        "case2": [db.Finding("FAIL", "/y", "value changed")],
    }
    manifest = _base_manifest()
    missing = {"only_in_a": [], "only_in_b": []}
    case_envs = {
        "case1": ({"src_hash": "aaa"}, {"src_hash": "bbb"}),
        "case2": ({"src_hash": "aaa"}, {"src_hash": "bbb"}),
    }
    report = db.render_report(
        "a", "b", findings_by_case, manifest, manifest, missing, case_envs
    )
    assert report.count("src_hash") == 1


def test_report_shows_per_case_provenance_when_it_actually_varies():
    findings_by_case = {
        "case1": [db.Finding("FAIL", "/x", "value changed")],
        "case2": [db.Finding("FAIL", "/y", "value changed")],
    }
    manifest = _base_manifest()
    missing = {"only_in_a": [], "only_in_b": []}
    case_envs = {
        "case1": ({"src_hash": "aaa"}, {"src_hash": "bbb"}),
        "case2": ({"src_hash": "aaa"}, {"src_hash": "ccc"}),
    }
    report = db.render_report(
        "a", "b", findings_by_case, manifest, manifest, missing, case_envs
    )
    assert report.count("src_hash") >= 2


def test_list_index_wildcard_matches_digits_only():
    assert acknowledged.match("/0/funnel", "added") is not None
    assert acknowledged.match("/12/model_version", "added") is not None
    assert acknowledged.match("/3/mediators", "added") is not None
    assert acknowledged.match("/x/funnel", "added") is None
    assert acknowledged.match("/0/1/funnel", "added") is None
    assert acknowledged.match("/funnel", "added") is not None  # overview root
    assert acknowledged.match("/details/backend", "removed") is None  # unchanged guard


@pytest.mark.parametrize(
    "envelope_key", ["submit", "status", "reused", "status_after_delete"]
)
def test_overview_funnel_added_is_not_acknowledged_under_an_envelope_key(envelope_key):
    findings = db.compare(
        {envelope_key: {"run_id": "x"}},
        {envelope_key: {"run_id": "x", "funnel": "single"}},
    )
    assert [f.verdict for f in findings] != ["ACKNOWLEDGED"], findings
    assert acknowledged.match(f"/{envelope_key}/funnel", "added") is None


def test_overview_funnel_added_at_the_case_root_is_still_acknowledged():
    findings = db.compare({"run_id": "x"}, {"run_id": "x", "funnel": "single"})
    assert [f.verdict for f in findings] == ["ACKNOWLEDGED"], findings
    assert findings[0].pointer == "/funnel"
