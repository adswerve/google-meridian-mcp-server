"""Unit tests for AnalyzerSet, ModelMetadataInspector, LoadedModel, and ModelCatalog composition."""

from __future__ import annotations

from datetime import date, datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import xarray as xr

from google_meridian_mcp_server.domain.models import MediatorFile, ModelCatalogEntry
from google_meridian_mcp_server.execution import routing
from google_meridian_mcp_server.meridian import catalog as catalog_mod
from google_meridian_mcp_server.meridian.catalog import ModelCatalog
from google_meridian_mcp_server.meridian.full_funnel import analyzer as ff_mod
from google_meridian_mcp_server.meridian.loaded_model import AnalyzerSet, LoadedModel
from google_meridian_mcp_server.meridian.metadata import ModelMetadataInspector
from google_meridian_mcp_server.meridian.optimizer_facade import OptimizerFacade


def _fake_mmm(
    *,
    paid_channels: list[str] | None = None,
    rf_channels: list[str] | None = None,
    chains: int = 2,
    draws: int = 25,
) -> SimpleNamespace:
    media_channels = paid_channels if paid_channels is not None else ["search", "tv"]
    rf = rf_channels if rf_channels is not None else ["youtube"]
    all_ch = media_channels + rf
    time_values = ["2024-01-01", "2024-01-08", "2024-01-15"]
    media_time_values = ["2023-12-25", "2024-01-01", "2024-01-08", "2024-01-15"]
    geos = ["us", "ca"]

    input_data = SimpleNamespace(
        time=xr.DataArray(time_values, coords={"time": time_values}, dims=("time",)),
        media_time=xr.DataArray(
            media_time_values,
            coords={"media_time": media_time_values},
            dims=("media_time",),
        ),
        geo=xr.DataArray(geos, coords={"geo": geos}, dims=("geo",)),
        population=xr.DataArray([100, 200], coords={"geo": geos}, dims=("geo",)),
        kpi=object(),
        revenue_per_kpi=object(),
        media_channel=xr.DataArray(
            media_channels,
            coords={"media_channel": media_channels},
            dims=("media_channel",),
        )
        if media_channels
        else None,
        rf_channel=xr.DataArray(rf, coords={"rf_channel": rf}, dims=("rf_channel",))
        if rf
        else None,
        non_media_channel=None,
        organic_media_channel=None,
        organic_rf_channel=None,
        control_variable=None,
        media=object() if media_channels else None,
        media_spend=object() if media_channels else None,
        reach=object() if rf else None,
        frequency=object() if rf else None,
        rf_spend=object() if rf else None,
        organic_media=None,
        organic_reach=None,
        organic_frequency=None,
        non_media_treatments=None,
        controls=None,
        get_all_paid_channels=lambda: np.asarray(all_ch),
        get_all_channels=lambda: np.asarray(all_ch),
    )
    posterior = SimpleNamespace(sizes={"chain": chains, "draw": draws})
    return SimpleNamespace(
        is_national=False,
        input_data=input_data,
        model_context=object(),
        inference_data=SimpleNamespace(posterior=posterior),
    )


def test_analyzer_set_shares_single_instance_across_primary_and_direct_for_single_stage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import meridian.analysis.analyzer as analyzer_mod

    created: list[object] = []

    def fake_analyzer(mmm: object) -> object:
        inst = SimpleNamespace(source=mmm, id=len(created))
        created.append(inst)
        return inst

    monkeypatch.setattr(analyzer_mod, "Analyzer", fake_analyzer)

    mmm = _fake_mmm()
    analyzers = AnalyzerSet(mmm)

    primary = analyzers.primary
    direct = analyzers.direct
    primary_again = analyzers.primary

    assert primary is direct
    assert primary is primary_again
    assert len(created) == 1


def test_analyzer_set_reuses_stage1_analyzer_when_primary_built_and_falls_back_lazily(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import meridian.analysis.analyzer as analyzer_mod

    plain_calls: list[tuple[object, object]] = []
    ff_calls: list[dict[str, object]] = []

    def fake_plain_analyzer(*, model_context: object, inference_data: object) -> object:
        plain_calls.append((model_context, inference_data))
        return SimpleNamespace(kind="plain", ctx=model_context)

    def fake_ff_analyzer(
        *, meridian: object, mediator_models: dict[str, object]
    ) -> object:
        ff_calls.append(
            {"meridian": meridian, "mediator_models": dict(mediator_models)}
        )
        return SimpleNamespace(
            kind="ff",
            _analyzer_mediators={
                name: SimpleNamespace(kind="ff-stage1", name=name)
                for name in mediator_models
            },
        )

    monkeypatch.setattr(analyzer_mod, "Analyzer", fake_plain_analyzer)
    monkeypatch.setattr(ff_mod, "AnalyzerFullFunnel", fake_ff_analyzer)

    stage2 = _fake_mmm(paid_channels=["search", "tv"], rf_channels=[])
    med1 = _fake_mmm(paid_channels=["search"], rf_channels=[])

    # Case 1: primary built first -> stage1 reuses primary._analyzer_mediators["M1"].
    set_primary_first = AnalyzerSet(stage2, {"M1": med1})
    primary = set_primary_first.primary
    stage1_reused = set_primary_first.stage1("M1")

    assert stage1_reused is primary._analyzer_mediators["M1"]
    assert len(ff_calls) == 1
    assert plain_calls == []

    # Case 2: stage1 called before primary -> builds plain Analyzer without forcing AnalyzerFullFunnel.
    set_lazy = AnalyzerSet(stage2, {"M1": med1})
    stage1_lazy = set_lazy.stage1("M1")
    stage1_lazy_again = set_lazy.stage1("M1")

    assert stage1_lazy is stage1_lazy_again
    assert stage1_lazy.kind == "plain"
    assert len(ff_calls) == 1  # still 1; AnalyzerFullFunnel was NOT constructed
    assert plain_calls == [(med1.model_context, med1.inference_data)]


def test_metadata_inspector_caches_overview_and_computes_size_features() -> None:
    raw_mmm = _fake_mmm(
        paid_channels=["search", "tv"], rf_channels=["youtube"], chains=2, draws=25
    )
    access_counts: dict[str, int] = {}
    inner_input_data = raw_mmm.input_data

    class _CountingInputData:
        def __getattr__(self, name: str):
            access_counts[name] = access_counts.get(name, 0) + 1
            return getattr(inner_input_data, name)

    counting_mmm = SimpleNamespace(
        is_national=raw_mmm.is_national,
        input_data=_CountingInputData(),
        model_context=raw_mmm.model_context,
        inference_data=raw_mmm.inference_data,
    )

    inspector = ModelMetadataInspector(counting_mmm)
    overview_1 = inspector.get_model_overview()
    counts_after_first = dict(access_counts)

    overview_2 = inspector.get_model_overview()
    assert overview_1 == overview_2
    assert access_counts == counts_after_first

    assert inspector.get_time_dates() == (
        date(2024, 1, 1),
        date(2024, 1, 8),
        date(2024, 1, 15),
    )
    assert inspector.get_media_time_dates() == (
        date(2023, 12, 25),
        date(2024, 1, 1),
        date(2024, 1, 8),
        date(2024, 1, 15),
    )

    single_features = inspector.size_features()
    assert single_features == {
        "n_geos": 2,
        "n_time_units": 3,
        "n_channels": 3,
        "n_posterior_samples": 50,
    }

    # routing.model_size_features delegates to size_features() without touching _mmm.
    proxy_without_mmm = SimpleNamespace(size_features=inspector.size_features)
    assert not hasattr(proxy_without_mmm, "_mmm")
    assert routing.model_size_features(proxy_without_mmm) == single_features

    # Full-funnel includes n_models = 1 + len(mediators).
    med1 = _fake_mmm(paid_channels=["search"], rf_channels=[])
    med2 = _fake_mmm(paid_channels=["tv"], rf_channels=[])
    ff_inspector = ModelMetadataInspector(raw_mmm, {"M1": med1, "M2": med2})
    assert ff_inspector.size_features() == {
        "n_geos": 2,
        "n_time_units": 3,
        "n_channels": 3,
        "n_posterior_samples": 50,
        "n_models": 3,
    }


def test_optimizer_facade_injects_shared_analyzer_into_budget_optimizer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import meridian.analysis.optimizer as optimizer_mod
    import meridian.analysis.tensors as tensors_mod

    # 1. Single-stage _run passes analyzer=self._get_analyzer() to BudgetOptimizer.
    recorded_single: list[tuple[tuple, dict]] = []

    def _const_ds():
        channels = ["tv"]
        arr = xr.DataArray(
            np.ones((1, 4)),
            coords={
                "channel": channels,
                "metric": ["mean", "median", "ci_lo", "ci_hi"],
            },
            dims=("channel", "metric"),
        )
        spend = xr.DataArray([100.0], coords={"channel": channels}, dims=("channel",))
        pct = xr.DataArray([1.0], coords={"channel": channels}, dims=("channel",))
        return xr.Dataset(
            {
                "spend": spend,
                "pct_of_spend": pct,
                "incremental_outcome": arr,
                "roi": arr,
                "mroi": arr,
                "cpik": arr,
                "effectiveness": arr,
            },
            attrs={
                "budget": 100.0,
                "total_roi": 2.0,
                "total_incremental_outcome": 200.0,
            },
        )

    ds = _const_ds()
    fake_results = SimpleNamespace(
        nonoptimized_data=ds,
        optimized_data=ds,
        optimization_grid=SimpleNamespace(
            optimal_frequency=None,
            historical_spend=np.asarray([100.0]),
        ),
        new_data=None,
        get_response_curves=lambda: None,
    )

    class _RecordingBudgetOptimizer:
        def __init__(self, *args, **kwargs):
            recorded_single.append((args, kwargs))

        def optimize(self, **kwargs):
            return fake_results

        def _get_incremental_outcome_tensors(self, *args, **kwargs):
            return ("media_t", "reach_t", "freq_t")

    monkeypatch.setattr(optimizer_mod, "BudgetOptimizer", _RecordingBudgetOptimizer)

    single_mmm = _fake_mmm(paid_channels=["tv"], rf_channels=[])
    loaded_single = LoadedModel("single", single_mmm, {}, None)
    shared_primary = object()
    loaded_single.analyzers._primary = shared_primary

    opt_single = OptimizerFacade(loaded_single)
    opt_single._run(
        SimpleNamespace(use_kpi=False),
        lambda config, opt, use_kpi: {},
        enrich_curves=False,
    )
    assert recorded_single == [((single_mmm,), {"analyzer": shared_primary})]

    # 2. Full-funnel _direct_incremental passes analyzer=self._get_direct_analyzer() to BudgetOptimizer.
    recorded_single.clear()
    direct_calls: list[dict] = []

    class _FakeDirectAnalyzer:
        model_context = object()

        def incremental_outcome(self, **kwargs):
            direct_calls.append(kwargs)
            return np.full((2, 3, 1), 42.0)

    class _FakeFilled:
        revenue_per_kpi = "rpk"
        time = "time"

        def filter_fields(self, _fields):
            return self

    class _FakeDataTensors:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def validate_and_fill_missing_data(self, **kwargs):
            return _FakeFilled()

    monkeypatch.setattr(tensors_mod, "DataTensors", _FakeDataTensors)
    monkeypatch.setattr(
        optimizer_mod, "_expand_selected_times", lambda **kwargs: ["2024-01-01"]
    )

    ff_mmm = _fake_mmm(paid_channels=["tv"], rf_channels=[])
    med1 = _fake_mmm(paid_channels=["tv"], rf_channels=[])
    loaded_ff = LoadedModel("ff", ff_mmm, {"M1": med1}, None)
    shared_direct = _FakeDirectAnalyzer()
    loaded_ff.analyzers._direct = shared_direct

    opt_ff = OptimizerFacade(loaded_ff)
    direct_out = opt_ff._direct_incremental(fake_results, ds, {}, use_kpi=False)

    assert recorded_single == [((ff_mmm,), {"analyzer": shared_direct})]
    assert direct_out == {"tv": 42.0}
    assert len(direct_calls) == 1


def test_catalog_get_model_uses_explicit_entry_and_resolve_skips_eager_full_funnel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    s2 = _fake_mmm(paid_channels=["search"], rf_channels=[])
    m1 = _fake_mmm(paid_channels=["search"], rf_channels=[])

    load_single = mock.Mock(return_value=s2)
    load_ff = mock.Mock(return_value=(s2, {"M1": m1}))
    ff_ctor = mock.Mock(return_value=SimpleNamespace(kind="ff"))

    monkeypatch.setattr(catalog_mod, "load_meridian_model", load_single)
    monkeypatch.setattr(catalog_mod, "load_full_funnel", load_ff)
    monkeypatch.setattr(ff_mod, "AnalyzerFullFunnel", ff_ctor)

    discovery = mock.MagicMock()
    mat = mock.MagicMock()
    mat.get_local_path.side_effect = lambda e: Path(e.source_path)
    mat.get_local_paths.side_effect = lambda e: (
        Path(e.source_path),
        {m.name: Path(m.source_path) for m in e.mediators},
    )

    catalog = ModelCatalog(discovery, mat)
    assert not hasattr(catalog, "scoped_entry")
    assert not hasattr(catalog, "_scoped_entries")

    single_entry = ModelCatalogEntry(
        model_id="m1",
        display_name="m1",
        source_backend="local",
        source_path="/models/m1/model.binpb",
        model_format="binpb",
        last_modified=datetime(2026, 1, 1, tzinfo=timezone.utc),
        etag_or_fingerprint="etag-1",
    )
    loaded = catalog.get_model("m1", entry=single_entry)
    assert isinstance(loaded, LoadedModel)
    assert loaded.model_id == "m1"
    assert loaded.mmm is s2
    discovery.get_model.assert_not_called()
    discovery.list_models.assert_not_called()

    ff_entry = ModelCatalogEntry(
        model_id="ff1",
        display_name="ff1",
        source_backend="local",
        source_path="/models/ff1/model.binpb",
        model_format="binpb",
        last_modified=datetime(2026, 1, 1, tzinfo=timezone.utc),
        etag_or_fingerprint="etag-ff",
        mediators=(MediatorFile("M1", "/models/ff1/mediators/M1.binpb", "med-1"),),
    )

    resolved_mmm = catalog.resolve("ff1", entry=ff_entry)
    assert resolved_mmm is s2
    ff_ctor.assert_not_called()
    discovery.get_model.assert_not_called()

    # Now get_facade triggers eager full-funnel validation on the already-loaded model.
    facade = catalog.get_facade("ff1", entry=ff_entry)
    assert ff_ctor.call_count == 1
    assert facade._analyzers is catalog.get_model("ff1", entry=ff_entry).analyzers
    assert (
        catalog.get_optimizer_facade("ff1", entry=ff_entry)._analyzers
        is facade._analyzers
    )
