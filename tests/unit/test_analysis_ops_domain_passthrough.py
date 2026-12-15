"""Every AnalysisDispatcher worker-boundary catch-all lets MeridianMcpError through as-is.

The error is raised from the engine call INSIDE each handler's try block (the
LoadedModel summary/curve/dynamics/dataset/metadata call), so the test fails if
the passthrough guard is reverted (the catch-all would rewrap it as
missing_model_data).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from google_meridian_mcp_server.domain.errors import (
    InvalidFullFunnelModelError,
    ModelNotFoundError,
)
from google_meridian_mcp_server.execution.analysis_ops import (
    AnalysisDispatcher,
    run_operation,
)


class _Raising:
    def __init__(self, err):
        self._err = err

    def __getattr__(self, name):
        def _boom(*args, **kwargs):
            raise self._err

        return _boom


class _Metadata(_Raising):
    is_full_funnel = True
    mediator_names = ["M1"]
    rest_labels = {"M1": "M1 (brand equity, rest)"}

    def paid_channels(self):
        return ["A"]

    def has_rf_channels(self):
        return True

    def has_revenue_per_kpi(self):
        return True

    def get_data_inputs(self):
        return {"media": ["A"], "rf_media": []}

    def resolve_use_kpi(self, filters):
        return False

    def geo_names(self):
        return []


class _Catalog:
    def __init__(self, err, *, raise_on_get_model: bool = False):
        self._err = err
        self._raise_on_get_model = raise_on_get_model
        raising = _Raising(err)
        self._loaded = SimpleNamespace(
            summaries=raising,
            curves=raising,
            dynamics=raising,
            datasets=raising,
            metadata=_Metadata(err),
        )

    def get_model(self, model_id, *, entry=None):
        if self._raise_on_get_model:
            raise self._err
        return self._loaded


CASES = [
    ("get_channel_summary", {"output_type": "paid_summary_metrics", "filters": {}}),
    ("get_contribution", {"output_type": "contribution_metrics", "filters": {}}),
    ("get_adstock_decay", {"output_type": "adstock_decay", "filters": {}}),
    ("get_adstock_decay", {"output_type": "alpha_summary", "filters": {}}),
    ("get_response_curves", {"output_type": "response_curves", "filters": {}}),
    ("get_funnel_breakdown", {"output_type": "channel_breakdown", "filters": {}}),
    ("get_funnel_breakdown", {"output_type": "mediator_lift", "filters": {}}),
    ("get_reach_frequency", {"filters": {}}),
    ("get_model_fit", {"filters": {}}),
    ("get_model_overview", {}),
    ("get_channel_data", {"filters": {}}),
    ("get_training_data", {"filters": {}, "datasets": ["kpi"]}),
    (
        "get_spend_scenario",
        {"filters": {}, "channel": "A", "spend_increase": 1.0, "base_spend": None},
    ),
]


@pytest.mark.parametrize(
    ("operation", "params"),
    CASES,
    ids=[
        f"{op}:{params['output_type']}" if "output_type" in params else op
        for op, params in CASES
    ],
)
def test_domain_error_passes_through_every_wrapper(operation, params):
    err = InvalidFullFunnelModelError("mediators/m1.binpb does not match (found: M1)")
    with pytest.raises(InvalidFullFunnelModelError):
        AnalysisDispatcher(_Catalog(err)).dispatch(operation, "exp", params)


@pytest.mark.parametrize("operation", ["get_channel_data", "get_training_data"])
def test_unknown_model_on_get_model_is_model_not_found(operation):
    params = {"filters": {}, "datasets": ["kpi"]}
    catalog = _Catalog(ModelNotFoundError("nope"), raise_on_get_model=True)
    with pytest.raises(ModelNotFoundError):
        run_operation(catalog, operation, "nope", params)
