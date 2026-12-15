"""Unit tests for ModelCatalog bounded LRU, composite fingerprint reload, and explicit entries."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from google_meridian_mcp_server.domain.models import MediatorFile, ModelCatalogEntry
from google_meridian_mcp_server.meridian import catalog as catalog_mod
from google_meridian_mcp_server.meridian.catalog import ModelCatalog
from google_meridian_mcp_server.meridian.full_funnel import analyzer as ff_mod


def _make_entry(
    model_id: str,
    *,
    etag: str | None = "v1",
    mediators: tuple[MediatorFile, ...] = (),
) -> ModelCatalogEntry:
    return ModelCatalogEntry(
        model_id=model_id,
        display_name=model_id,
        source_backend="local",
        source_path=f"/models/{model_id}/model.binpb",
        model_format="binpb",
        last_modified=datetime(2026, 1, 1, tzinfo=timezone.utc),
        etag_or_fingerprint=etag,
        mediators=mediators,
    )


def _make_materialization() -> mock.MagicMock:
    mat = mock.MagicMock()
    mat.get_local_path.side_effect = lambda entry: Path(entry.source_path)
    mat.get_local_paths.side_effect = lambda entry: (
        Path(entry.source_path),
        {m.name: Path(m.source_path) for m in entry.mediators},
    )
    return mat


def _patch_loaders(monkeypatch: pytest.MonkeyPatch):
    load_single = mock.Mock(side_effect=lambda path: SimpleNamespace(path=path))
    load_ff = mock.Mock(
        side_effect=lambda s2, meds: (
            SimpleNamespace(path=s2),
            {name: SimpleNamespace(path=p) for name, p in meds.items()},
        )
    )

    class _FakeFacade:
        def __init__(self, loaded_or_mmm, mediators=None):
            if hasattr(loaded_or_mmm, "mmm") and hasattr(loaded_or_mmm, "analyzers"):
                self.loaded = loaded_or_mmm
                self.mmm = loaded_or_mmm.mmm
                self.mediators = loaded_or_mmm.mediators
            else:
                self.loaded = None
                self.mmm = loaded_or_mmm
                self.mediators = mediators

        def _get_analyzer(self):
            return "fake-analyzer"

    class _FakeOptimizerFacade:
        def __init__(self, loaded_or_mmm, mediators=None):
            if hasattr(loaded_or_mmm, "mmm") and hasattr(loaded_or_mmm, "analyzers"):
                self.loaded = loaded_or_mmm
                self.mmm = loaded_or_mmm.mmm
                self.mediators = loaded_or_mmm.mediators
            else:
                self.loaded = None
                self.mmm = loaded_or_mmm
                self.mediators = mediators

        def _get_analyzer(self):
            return "fake-optimizer-analyzer"

    monkeypatch.setattr(catalog_mod, "load_meridian_model", load_single)
    monkeypatch.setattr(catalog_mod, "load_full_funnel", load_ff)
    monkeypatch.setattr(catalog_mod, "AnalyzerFacade", _FakeFacade)
    monkeypatch.setattr(catalog_mod, "OptimizerFacade", _FakeOptimizerFacade)
    monkeypatch.setattr(
        ff_mod, "AnalyzerFullFunnel", mock.Mock(return_value="fake-ff-analyzer")
    )
    return load_single, load_ff


def test_invalid_max_loaded_models_raises():
    with pytest.raises(ValueError, match="max_loaded_models"):
        ModelCatalog(mock.MagicMock(), mock.MagicMock(), max_loaded_models=0)


def test_lru_evicts_least_recently_used_model(monkeypatch):
    _patch_loaders(monkeypatch)
    gc_collect = mock.Mock()
    monkeypatch.setattr(catalog_mod.gc, "collect", gc_collect)

    entries = {
        "m1": _make_entry("m1"),
        "m2": _make_entry("m2"),
        "m3": _make_entry("m3"),
    }
    discovery = mock.MagicMock()
    discovery.get_model.side_effect = lambda mid: entries.get(mid)

    catalog = ModelCatalog(discovery, _make_materialization(), max_loaded_models=2)

    catalog.get_facade("m1")
    catalog.get_facade("m2")
    assert catalog.loaded_model_ids() == ["m1", "m2"]

    # Touch m1 so m2 becomes the least recently used.
    catalog.get_facade("m1")
    assert catalog.loaded_model_ids() == ["m2", "m1"]

    # Loading m3 evicts m2 and triggers gc.collect().
    catalog.get_facade("m3")
    assert catalog.loaded_model_ids() == ["m1", "m3"]
    gc_collect.assert_called_once()


def test_direct_entry_bypasses_discovery_cache(monkeypatch):
    load_single, _ = _patch_loaders(monkeypatch)
    discovery = mock.MagicMock()
    catalog = ModelCatalog(discovery, _make_materialization())
    entry = _make_entry("m1", etag="etag-1")

    facade = catalog.get_facade("m1", entry=entry)

    assert facade.mmm.path == Path("/models/m1/model.binpb")
    discovery.get_model.assert_not_called()
    discovery.list_models.assert_not_called()
    load_single.assert_called_once()


def test_reloads_when_stage2_etag_changes(monkeypatch):
    load_single, _ = _patch_loaders(monkeypatch)
    gc_collect = mock.Mock()
    monkeypatch.setattr(catalog_mod.gc, "collect", gc_collect)

    catalog = ModelCatalog(mock.MagicMock(), _make_materialization())
    entry_v1 = _make_entry("m1", etag="v1")
    entry_v2 = _make_entry("m1", etag="v2")

    facade_v1 = catalog.get_facade("m1", entry=entry_v1)
    facade_v2 = catalog.get_facade("m1", entry=entry_v2)

    assert facade_v1 is not facade_v2
    assert load_single.call_count == 2
    gc_collect.assert_called_once()


def test_reloads_when_mediator_etag_changes_only(monkeypatch):
    _, load_ff = _patch_loaders(monkeypatch)
    gc_collect = mock.Mock()
    monkeypatch.setattr(catalog_mod.gc, "collect", gc_collect)

    catalog = ModelCatalog(mock.MagicMock(), _make_materialization())
    entry_v1 = _make_entry(
        "ff1",
        etag="v1",
        mediators=(MediatorFile("M1", "/models/ff1/med/M1.binpb", "med-1"),),
    )
    entry_v2 = _make_entry(
        "ff1",
        etag="v1",
        mediators=(MediatorFile("M1", "/models/ff1/med/M1.binpb", "med-2"),),
    )

    facade_v1 = catalog.get_facade("ff1", entry=entry_v1)
    facade_v2 = catalog.get_facade("ff1", entry=entry_v2)

    assert facade_v1 is not facade_v2
    assert load_ff.call_count == 2
    gc_collect.assert_called_once()


def test_same_fingerprint_hits_cache_without_reloading(monkeypatch):
    load_single, _ = _patch_loaders(monkeypatch)
    catalog = ModelCatalog(mock.MagicMock(), _make_materialization())
    entry = _make_entry("m1", etag="v1")

    facade_1 = catalog.get_facade("m1", entry=entry)
    facade_2 = catalog.get_facade("m1", entry=entry)
    opt_1 = catalog.get_optimizer_facade("m1", entry=entry)

    assert facade_1 is facade_2
    assert opt_1.mmm is facade_1.mmm
    load_single.assert_called_once()


def test_explicit_entry_bypasses_discovery_and_subsequent_call_falls_back(monkeypatch):
    load_single, _ = _patch_loaders(monkeypatch)
    entry = _make_entry("m1", etag="v1")
    discovery = mock.MagicMock()
    discovery.get_model.return_value = entry

    catalog = ModelCatalog(discovery, _make_materialization())
    assert not hasattr(catalog, "scoped_entry")

    interrogator = catalog.get_interrogator("m1", entry=entry)
    facade = catalog.get_facade("m1", entry=entry)

    assert interrogator is facade
    discovery.get_model.assert_not_called()
    load_single.assert_called_once()

    # A call without explicit entry falls back to DiscoveryCache.
    facade_after = catalog.get_facade("m1")
    assert facade_after is facade
    discovery.get_model.assert_called_once_with("m1")


def test_mocked_resolve_compatibility(monkeypatch):
    _patch_loaders(monkeypatch)
    discovery = mock.MagicMock()
    catalog = ModelCatalog(discovery, _make_materialization())
    sentinel = object()
    monkeypatch.setattr(catalog, "resolve", lambda model_id: sentinel)

    f1 = catalog.get_facade("m1")
    f2 = catalog.get_facade("m1")
    o1 = catalog.get_optimizer_facade("m1")
    o2 = catalog.get_optimizer_facade("m1")

    assert f1 is f2
    assert f1.mmm is sentinel
    assert o1 is o2
    assert o1.mmm is sentinel
    discovery.get_model.assert_not_called()
