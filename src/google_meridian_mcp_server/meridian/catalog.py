"""Catalog metadata extraction and model availability checks."""

from __future__ import annotations

import gc
import logging
from collections import OrderedDict
from typing import Any

from google_meridian_mcp_server.domain.errors import ModelNotFoundError
from google_meridian_mcp_server.domain.models import ModelCatalogEntry
from google_meridian_mcp_server.meridian.analyzer_facade import AnalyzerFacade
from google_meridian_mcp_server.meridian.full_funnel.loading import load_full_funnel
from google_meridian_mcp_server.meridian.interrogator import MeridianInterrogator
from google_meridian_mcp_server.meridian.loaded_model import (
    LoadedModel,
    ModelFingerprint,
)
from google_meridian_mcp_server.meridian.loader import load_meridian_model
from google_meridian_mcp_server.meridian.optimizer_facade import OptimizerFacade
from google_meridian_mcp_server.persistence.cache import (
    DiscoveryCache,
    MaterializationCache,
)

log = logging.getLogger(__name__)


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
        self._cache: OrderedDict[str, LoadedModel] = OrderedDict()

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

    def list_entries(self) -> list[ModelCatalogEntry]:
        return self._discovery.list_models()

    def invalidate_discovery(self) -> None:
        """Clear cached discovery entries so the next lookup re-discovers models."""
        self._discovery.invalidate()

    def _resolve_entry(
        self, model_id: str, entry: ModelCatalogEntry | None
    ) -> ModelCatalogEntry:
        if entry is not None:
            return entry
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
    ) -> LoadedModel | None:
        cached = self._cache.get(model_id)
        if cached is None:
            return None
        # Entries populated by a monkeypatched resolve() in unit tests have
        # fingerprint=None; skip DiscoveryCache unless an explicit entry was
        # supplied.
        if cached.fingerprint is None and entry is None:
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

    def _load_model(
        self, model_id: str, entry: ModelCatalogEntry | None
    ) -> LoadedModel:
        if getattr(self.resolve, "__func__", None) is not ModelCatalog.resolve:
            mmm = (
                self.resolve(model_id)
                if entry is None
                else self.resolve(model_id, entry=entry)
            )
            cached = self._cache.get(model_id)
            if cached is not None:
                return cached
            self._evict_if_full()
            loaded = LoadedModel(
                model_id=model_id,
                mmm=mmm,
                mediators={},
                fingerprint=None,
            )
            self._cache[model_id] = loaded
            return loaded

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
        loaded = LoadedModel(
            model_id=model_id,
            mmm=mmm,
            mediators=mediators,
            fingerprint=fp,
        )
        self._cache[model_id] = loaded
        log.info(
            "Model '%s' loaded and cached in memory (%d mediator model(s))",
            model_id,
            len(mediators),
        )
        return loaded

    def get_model(
        self,
        model_id: str,
        *,
        entry: ModelCatalogEntry | None = None,
        validate_full_funnel: bool = True,
    ) -> LoadedModel:
        """Resolve a model_id to its cached LoadedModel composition root.

        When ``validate_full_funnel=True`` (the default), full-funnel models
        eagerly construct ``loaded.analyzers.primary`` so Google's constructor
        validation surfaces as ``invalid_full_funnel_model`` outside op try
        blocks.
        """
        loaded = self._ensure_fresh(model_id, entry)
        if loaded is None:
            loaded = self._load_model(model_id, entry)
        if validate_full_funnel and loaded.mediators:
            _ = loaded.analyzers.primary
        return loaded

    def resolve(self, model_id: str, *, entry: ModelCatalogEntry | None = None) -> Any:
        """Resolve a model_id to its (stage-2) Meridian model, cached in LRU."""
        return self.get_model(model_id, entry=entry, validate_full_funnel=False).mmm

    def resolve_mediators(
        self, model_id: str, *, entry: ModelCatalogEntry | None = None
    ) -> dict[str, Any]:
        """{mediator: stage-1 Meridian} for a full-funnel model; {} otherwise."""
        return self.get_model(
            model_id, entry=entry, validate_full_funnel=False
        ).mediators

    def get_facade(
        self, model_id: str, *, entry: ModelCatalogEntry | None = None
    ) -> AnalyzerFacade:
        """Resolve a model_id to a cached AnalyzerFacade instance.

        Full funnel: the analyzer is built HERE, outside every analysis op's try block,
        so Google's constructor validation surfaces as invalid_full_funnel_model.
        """
        loaded = self.get_model(model_id, entry=entry, validate_full_funnel=True)
        if loaded._facade is None:
            loaded._facade = AnalyzerFacade(loaded)
        return loaded._facade

    def get_optimizer_facade(
        self, model_id: str, *, entry: ModelCatalogEntry | None = None
    ) -> OptimizerFacade:
        """Resolve a model_id to a cached OptimizerFacade (runs BudgetOptimizer)."""
        loaded = self.get_model(model_id, entry=entry, validate_full_funnel=True)
        if loaded._optimizer is None:
            loaded._optimizer = OptimizerFacade(loaded)
        return loaded._optimizer

    def get_interrogator(
        self, model_id: str, *, entry: ModelCatalogEntry | None = None
    ) -> MeridianInterrogator:
        """Resolve a model_id to a metadata-focused interrogator instance."""
        return self.get_facade(model_id, entry=entry)
