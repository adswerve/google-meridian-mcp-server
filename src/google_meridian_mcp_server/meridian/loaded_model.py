"""Worker-side LoadedModel composition root and shared AnalyzerSet."""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from google_meridian_mcp_server.domain.errors import InvalidFullFunnelModelError
from google_meridian_mcp_server.meridian.counterfactual_engine import (
    CounterfactualEngine,
)
from google_meridian_mcp_server.meridian.input_reader import InputDatasetReader
from google_meridian_mcp_server.meridian.metadata import ModelMetadataInspector
from google_meridian_mcp_server.meridian.optimization_engine import OptimizationEngine
from google_meridian_mcp_server.meridian.response_curve_engine import (
    ResponseCurveEngine,
    StaticDynamicsCache,
)
from google_meridian_mcp_server.meridian.summary_engine import PosteriorSummaryEngine

if TYPE_CHECKING:
    from google_meridian_mcp_server.meridian.analyzer_facade import AnalyzerFacade
    from google_meridian_mcp_server.meridian.optimizer_facade import OptimizerFacade

ModelFingerprint = tuple[str | None, tuple[tuple[str, str | None], ...]]


class AnalyzerSet:
    """Owns the single shared Meridian Analyzer instances for a loaded model."""

    def __init__(self, mmm: Any, mediators: Mapping[str, Any] | None = None) -> None:
        self._mmm = mmm
        self._mediators: dict[str, Any] = dict(sorted((mediators or {}).items()))
        self._primary: Any = None
        self._direct: Any = None
        self._single_mediator: dict[str, Any] = {}
        self._stage1: dict[str, Any] = {}

    def _build_full_funnel_analyzer(self, mediators: Mapping[str, Any]) -> Any:
        from google_meridian_mcp_server.meridian.full_funnel import analyzer as ff_mod

        try:
            with warnings.catch_warnings():
                # Google's constructor passes the deprecated `meridian` kwarg on to
                # its own tensors builder; the warning is theirs and not actionable.
                warnings.filterwarnings(
                    "ignore",
                    message="The `meridian` argument is deprecated",
                    category=DeprecationWarning,
                )
                return ff_mod.AnalyzerFullFunnel(
                    meridian=self._mmm, mediator_models=dict(mediators)
                )
        except (
            ValueError,
            NotImplementedError,
        ) as exc:  # Google's constructor validation
            raise InvalidFullFunnelModelError(str(exc)) from exc

    @property
    def primary(self) -> Any:
        """Shared primary Analyzer (single-stage) or AnalyzerFullFunnel (full-funnel)."""
        if self._primary is None:
            if self._mediators:
                self._primary = self._build_full_funnel_analyzer(self._mediators)
            else:
                from meridian.analysis import analyzer as analyzer_mod

                self._primary = analyzer_mod.Analyzer(self._mmm)
        return self._primary

    @property
    def direct(self) -> Any:
        """Plain stage-2 Analyzer (direct effects only); equals primary if single-stage."""
        if not self._mediators:
            return self.primary
        if self._direct is None:
            from meridian.analysis import analyzer as analyzer_mod

            self._direct = analyzer_mod.Analyzer(
                model_context=self._mmm.model_context,
                inference_data=self._mmm.inference_data,
            )
        return self._direct

    def single_mediator(self, name: str) -> Any:
        """AnalyzerFullFunnel over a single mediator (reuses primary when only 1 exists)."""
        if len(self._mediators) == 1:
            return self.primary
        if name not in self._single_mediator:
            self._single_mediator[name] = self._build_full_funnel_analyzer(
                {name: self._mediators[name]}
            )
        return self._single_mediator[name]

    def stage1(self, name: str) -> Any:
        """Plain Analyzer over one mediator model (native mediator units).

        Reuses ``self._primary._analyzer_mediators[name]`` when ``self._primary``
        has already been constructed; otherwise lazily caches a plain ``Analyzer``
        without forcing eager ``AnalyzerFullFunnel`` construction.
        """
        if self._primary is not None:
            med_analyzers = getattr(self._primary, "_analyzer_mediators", None)
            if isinstance(med_analyzers, Mapping) and name in med_analyzers:
                return med_analyzers[name]
        if name not in self._stage1:
            from meridian.analysis import analyzer as analyzer_mod

            mediator = self._mediators[name]
            self._stage1[name] = analyzer_mod.Analyzer(
                model_context=mediator.model_context,
                inference_data=mediator.inference_data,
            )
        return self._stage1[name]


class LoadedModel:
    """Worker-side composition root owning all shared state and caches for one model."""

    def __init__(
        self,
        model_id: str,
        mmm: Any,
        mediators: Mapping[str, Any] | None = None,
        fingerprint: ModelFingerprint | None = None,
    ) -> None:
        self.model_id = model_id
        self.mmm = mmm
        self.mediators: dict[str, Any] = dict(sorted((mediators or {}).items()))
        self.fingerprint = fingerprint
        self.analyzers = AnalyzerSet(mmm, self.mediators)
        self.metadata = ModelMetadataInspector(mmm, self.mediators)
        self.counterfactuals = CounterfactualEngine(mmm, self.analyzers, self.metadata)
        self.optimization_engine = OptimizationEngine(
            mmm,
            self.analyzers,
            self.metadata,
            self.counterfactuals,
            max_cached_grids=8,
        )
        self.summaries = PosteriorSummaryEngine(mmm, self.analyzers, self.metadata)
        self.curves = ResponseCurveEngine(
            mmm, self.analyzers, self.metadata, counterfactuals=self.counterfactuals
        )
        self.dynamics = StaticDynamicsCache(
            self.analyzers, self.metadata, counterfactuals=self.counterfactuals
        )
        self.datasets = InputDatasetReader(mmm, self.metadata)
        self._facade: AnalyzerFacade | None = None
        self._optimizer: OptimizerFacade | None = None

    @property
    def facade(self) -> AnalyzerFacade:
        if self._facade is None:
            from google_meridian_mcp_server.meridian.analyzer_facade import (
                AnalyzerFacade,
            )

            self._facade = AnalyzerFacade(self)
        return self._facade

    @property
    def optimizer(self) -> OptimizerFacade:
        if self._optimizer is None:
            from google_meridian_mcp_server.meridian.optimizer_facade import (
                OptimizerFacade,
            )

            self._optimizer = OptimizerFacade(self)
        return self._optimizer
