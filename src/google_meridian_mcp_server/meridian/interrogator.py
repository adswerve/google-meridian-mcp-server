"""Model metadata extraction and shared Meridian helpers."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date
from typing import Any, Literal, Protocol

import pandas as pd

from google_meridian_mcp_server.domain.optimization import resolve_use_kpi
from google_meridian_mcp_server.meridian.loaded_model import AnalyzerSet, LoadedModel
from google_meridian_mcp_server.meridian.metadata import ModelMetadataInspector


class _AsksForAnObjective(Protocol):
    """Anything that carries a ``use_kpi``: analysis filters and optimization configs."""

    use_kpi: bool | None


class MeridianInterrogator:
    """Shared accessors over a loaded Meridian model."""

    def __init__(
        self,
        mmm: LoadedModel | Any,
        mediators: Mapping[str, Any] | None = None,
    ) -> None:
        if isinstance(mmm, LoadedModel):
            self._loaded: LoadedModel | None = mmm
            self._mmm = mmm.mmm
            self._mediators: dict[str, Any] = dict(mmm.mediators)
            self._analyzers = mmm.analyzers
            self._metadata = mmm.metadata
        else:
            self._loaded = None
            self._mmm = mmm
            # Full funnel: stage-1 mediator models keyed by the stage-2 organic channel
            # they model. Sorted so every derived list is deterministic.
            self._mediators = dict(sorted((mediators or {}).items()))
            self._analyzers = AnalyzerSet(mmm, self._mediators)
            self._metadata = ModelMetadataInspector(mmm, self._mediators)

    def _ensure_analyzers(self) -> AnalyzerSet:
        analyzers = getattr(self, "_analyzers", None)
        if analyzers is None:
            analyzers = AnalyzerSet(self._mmm, getattr(self, "_mediators", None))
            self._analyzers = analyzers
        return analyzers

    def _ensure_metadata(self) -> ModelMetadataInspector:
        metadata = getattr(self, "_metadata", None)
        if metadata is None:
            metadata = ModelMetadataInspector(
                self._mmm, getattr(self, "_mediators", None)
            )
            self._metadata = metadata
        return metadata

    @property
    def is_full_funnel(self) -> bool:
        metadata = getattr(self, "_metadata", None)
        if metadata is not None:
            return metadata.is_full_funnel
        return bool(getattr(self, "_mediators", {}))

    @property
    def mediator_names(self) -> list[str]:
        metadata = getattr(self, "_metadata", None)
        if metadata is not None:
            return metadata.mediator_names
        return list(sorted(getattr(self, "_mediators", {})))

    def mediator_channels(self, name: str) -> list[str]:
        """Paid channels driving this mediator, in the stage-2 model's paid order."""
        return self._ensure_metadata().mediator_channels(name)

    def paid_channels(self) -> list[str]:
        """Paid channels in Meridian order (media, then RF)."""
        return self._ensure_metadata().paid_channels()

    def all_channels(self) -> list[str]:
        """All channels in include_non_paid_channels=True column order."""
        return self._ensure_metadata().all_channels()

    @property
    def rest_labels(self) -> dict[str, str]:
        return self._ensure_metadata().rest_labels

    def _get_analyzer(self):
        return self._ensure_analyzers().primary

    def _get_direct_analyzer(self):
        """Plain stage-2 analyzer (direct effects only); the analyzer itself if single."""
        return self._ensure_analyzers().direct

    def _get_single_mediator_analyzer(self, name: str):
        return self._ensure_analyzers().single_mediator(name)

    def _get_stage1_analyzer(self, name: str):
        """Plain analyzer over one mediator model (native mediator units)."""
        return self._ensure_analyzers().stage1(name)

    def is_national(self) -> bool:
        return self._ensure_metadata().is_national()

    def has_revenue_per_kpi(self) -> bool:
        return self._ensure_metadata().has_revenue_per_kpi()

    def has_rf_channels(self) -> bool:
        return self._ensure_metadata().has_rf_channels()

    def has_changepoints(self) -> bool:
        return self._ensure_metadata().has_changepoints()

    def get_changepoints(self) -> dict[str, list[str]]:
        return self._ensure_metadata().get_changepoints()

    def get_changepoint_intervals(
        self,
    ) -> dict[str, list[tuple[int, str, str, list[int]]]]:
        return self._ensure_metadata().get_changepoint_intervals()

    # What this interrogator is asked for, which only words a refused objective.
    objective_purpose: Literal["analysis", "optimization"] = "analysis"

    def resolve_use_kpi(self, request: _AsksForAnObjective) -> bool:
        """The objective every analysis and optimization of this model runs under.

        The one resolution (``domain.optimization.resolve_use_kpi``): an omitted
        ``use_kpi`` takes the model's native objective, and an explicit ``false`` on a
        model without revenue per KPI is refused with ``objective_not_available``.
        """
        return resolve_use_kpi(
            request.use_kpi,
            has_revenue_per_kpi=self.has_revenue_per_kpi(),
            purpose=self.objective_purpose,
        )

    def get_geos_info(self) -> pd.DataFrame:
        return self._ensure_metadata().get_geos_info()

    def geo_names(self) -> list[str]:
        return self._ensure_metadata().geo_names()

    def get_time_values(self) -> list[str]:
        return self._ensure_metadata().get_time_values()

    def get_time_dates(self) -> tuple[date, ...]:
        return self._ensure_metadata().get_time_dates()

    def get_media_time_dates(self) -> tuple[date, ...]:
        return self._ensure_metadata().get_media_time_dates()

    def get_data_inputs(self) -> dict[str, list[str]]:
        return self._ensure_metadata().get_data_inputs()

    def get_data_schema(self, include_kpi: bool = False) -> dict[str, dict | list[str]]:
        return self._ensure_metadata().get_data_schema(include_kpi=include_kpi)

    def get_available_training_datasets(self) -> list[str]:
        return self._ensure_metadata().get_available_training_datasets()

    def get_input_column_names(self, include_kpi: bool = True) -> list[str]:
        return self._ensure_metadata().get_input_column_names(include_kpi=include_kpi)

    def get_model_overview(self) -> dict[str, Any]:
        return self._ensure_metadata().get_model_overview()

    def size_features(self) -> dict[str, int]:
        return self._ensure_metadata().size_features()

    def _coord_values(self, attr: str) -> list[str]:
        return self._ensure_metadata()._coord_values(attr)

    _to_python = staticmethod(ModelMetadataInspector._to_python)
