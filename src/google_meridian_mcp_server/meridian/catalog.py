"""Catalog metadata extraction and model availability checks."""

from __future__ import annotations

import gc
import logging
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from google_meridian_mcp_server.domain.errors import ModelNotFoundError
from google_meridian_mcp_server.domain.models import ModelCatalogEntry
from google_meridian_mcp_server.meridian.analyzer_facade import AnalyzerFacade
from google_meridian_mcp_server.meridian.full_funnel.loading import load_full_funnel
from google_meridian_mcp_server.meridian.interrogator import MeridianInterrogator
from google_meridian_mcp_server.meridian.loader import load_meridian_model
from google_meridian_mcp_server.meridian.optimizer_facade import OptimizerFacade
from google_meridian_mcp_server.persistence.cache import (
    DiscoveryCache,
    MaterializationCache,
)

log = logging.getLogger(__name__)

ModelFingerprint = tuple[str | None, tuple[tuple[str, str | None], ...]]


@dataclass
class _CachedModel:
    mmm: Any
    mediators: dict[str, Any]
    fingerprint: ModelFingerprint | None
    facade: AnalyzerFacade | None = None
    optimizer_facade: OptimizerFacade | None = None


class ModelCatalog:
    """Resolves model_id to loaded Meridian objects with bounded LRU caching."""

    def __init__(
        self,
        discovery_cache: DiscoveryCache,
        materialization_cache: MaterializationCache,
        *,
        max_loaded_models: int = 3,
    ) -> None:
        if max_loaded_models < 1:
            raise ValueError("max_loaded_models must be >= 1")
        self._discovery = discovery_cache
        self._materialization = materialization_cache
        self._max_loaded_models = max_loaded_models
        self._cache: OrderedDict[str, _CachedModel] = OrderedDict()
        self._scoped_entries: dict[str, ModelCatalogEntry] = {}

    @staticmethod
    def entry_fingerprint(entry: ModelCatalogEntry) -> ModelFingerprint:
        """Composite fingerprint covering stage-2 and all mediator ETags."""
        return (
            entry.etag_or_fingerprint,
            tuple(
                (m.name, m.etag_or_fingerprint)
                for m in sorted(entry.mediators, key=lambda m: m.name)
            ),
        )

    def loaded_model_ids(self) -> list[str]:
        """Return currently cached model IDs ordered from LRU to MRU."""
        return list(self._cache.keys())

    @contextmanager
    def scoped_entry(self, entry: ModelCatalogEntry | None) -> Iterator[None]:
        """Bind a pre-resolved entry for the duration of a single operation."""
        if entry is None:
            yield
            return
        prev = self._scoped_entries.get(entry.model_id)
        self._scoped_entries[entry.model_id] = entry
        try:
            yield
        finally:
            if prev is None:
                self._scoped_entries.pop(entry.model_id, None)
            else:
                self._scoped_entries[entry.model_id] = prev

    def list_entries(self) -> list[ModelCatalogEntry]:
        return self._discovery.list_models()

    def _resolve_entry(
        self, model_id: str, entry: ModelCatalogEntry | None
    ) -> ModelCatalogEntry:
        resolved = entry if entry is not None else self._scoped_entries.get(model_id)
        if resolved is None:
            resolved = self._discovery.get_model(model_id)
            if resolved is None:
                raise ModelNotFoundError(model_id)
        return resolved

    def _evict_if_full(self) -> None:
        if len(self._cache) < self._max_loaded_models:
            return
        while len(self._cache) >= self._max_loaded_models:
            evicted_id = self._cache.popitem(last=False)[0]
            log.info("Evicted model '%s' from in-memory LRU cache", evicted_id)
        gc.collect()

    def _ensure_fresh(
        self, model_id: str, entry: ModelCatalogEntry | None
    ) -> _CachedModel | None:
        cached = self._cache.get(model_id)
        if cached is None:
            return None
        # Entries populated by a monkeypatched resolve() in unit tests have
        # fingerprint=None; skip DiscoveryCache unless an explicit/scoped entry
        # was supplied.
        if (
            cached.fingerprint is None
            and entry is None
            and model_id not in self._scoped_entries
        ):
            self._cache.move_to_end(model_id)
            return cached

        resolved_entry = self._resolve_entry(model_id, entry)
        fp = self.entry_fingerprint(resolved_entry)
        if cached.fingerprint == fp:
            self._cache.move_to_end(model_id)
            return cached

        log.info(
            "Model '%s' fingerprint changed; dropping cached model for reload",
            model_id,
        )
        self._cache.pop(model_id, None)
        del cached
        gc.collect()
        return None

    def resolve(self, model_id: str, *, entry: ModelCatalogEntry | None = None) -> Any:
        """Resolve a model_id to its (stage-2) Meridian model, cached in LRU."""
        cached = self._ensure_fresh(model_id, entry)
        if cached is not None:
            return cached.mmm

        resolved_entry = self._resolve_entry(model_id, entry)
        fp = self.entry_fingerprint(resolved_entry)
        self._evict_if_full()

        if resolved_entry.mediators:
            stage2_path, mediator_paths = self._materialization.get_local_paths(
                resolved_entry
            )
            mmm, mediators = load_full_funnel(stage2_path, mediator_paths)
        else:
            mmm = load_meridian_model(
                self._materialization.get_local_path(resolved_entry)
            )
            mediators = {}
        self._cache[model_id] = _CachedModel(
            mmm=mmm,
            mediators=mediators,
            fingerprint=fp,
        )
        log.info(
            "Model '%s' loaded and cached in memory (%d mediator model(s))",
            model_id,
            len(mediators),
        )
        return mmm

    def resolve_mediators(
        self, model_id: str, *, entry: ModelCatalogEntry | None = None
    ) -> dict[str, Any]:
        """{mediator: stage-1 Meridian} for a full-funnel model; {} otherwise."""
        if entry is None:
            self.resolve(model_id)
        else:
            self.resolve(model_id, entry=entry)
        cached = self._cache.get(model_id)
        return cached.mediators if cached is not None else {}

    def _get_or_build_facade(
        self,
        model_id: str,
        *,
        entry: ModelCatalogEntry | None,
        attr: str,
        factory: type,
    ) -> Any:
        cached = self._ensure_fresh(model_id, entry)
        if cached is not None:
            existing = getattr(cached, attr)
            if existing is not None:
                return existing

        if cached is None:
            mmm = (
                self.resolve(model_id)
                if entry is None
                else self.resolve(model_id, entry=entry)
            )
            cached = self._cache.get(model_id)
            mediators = cached.mediators if cached is not None else None
        else:
            mmm = cached.mmm
            mediators = cached.mediators

        # Single models keep the one-argument construction (existing tests pin it).
        facade = factory(mmm, mediators) if mediators else factory(mmm)
        if mediators:
            facade._get_analyzer()

        if cached is None:
            self._evict_if_full()
            cached = _CachedModel(mmm=mmm, mediators={}, fingerprint=None)
            self._cache[model_id] = cached
        setattr(cached, attr, facade)
        return facade

    def get_facade(
        self, model_id: str, *, entry: ModelCatalogEntry | None = None
    ) -> AnalyzerFacade:
        """Resolve a model_id to a cached AnalyzerFacade instance.

        Full funnel: the analyzer is built HERE, outside every analysis op's try block,
        so Google's constructor validation surfaces as invalid_full_funnel_model.
        """
        return self._get_or_build_facade(
            model_id, entry=entry, attr="facade", factory=AnalyzerFacade
        )

    def get_optimizer_facade(
        self, model_id: str, *, entry: ModelCatalogEntry | None = None
    ) -> OptimizerFacade:
        """Resolve a model_id to a cached OptimizerFacade (runs BudgetOptimizer)."""
        return self._get_or_build_facade(
            model_id, entry=entry, attr="optimizer_facade", factory=OptimizerFacade
        )

    def get_interrogator(
        self, model_id: str, *, entry: ModelCatalogEntry | None = None
    ) -> MeridianInterrogator:
        """Resolve a model_id to a metadata-focused interrogator instance."""
        if entry is None:
            return self.get_facade(model_id)
        return self.get_facade(model_id, entry=entry)
