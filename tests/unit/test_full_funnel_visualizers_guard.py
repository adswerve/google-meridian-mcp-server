"""FullFunnelModelFit mirrors ModelFit.__init__ from Meridian 2.3.x; fail on upgrade."""

import inspect
from types import SimpleNamespace

import meridian
import numpy as np
import xarray as xr
from meridian import constants as c
from meridian.analysis import visualizer

from google_meridian_mcp_server.meridian.full_funnel.visualizers import (
    FullFunnelModelFit,
)


def test_model_fit_init_matches_the_mirrored_version():
    assert meridian.__version__.startswith("2.3."), (
        "Re-check FullFunnelModelFit.__init__ against visualizer.ModelFit.__init__, "
        "then update this guard."
    )
    params = list(inspect.signature(visualizer.ModelFit.__init__).parameters)
    assert params == ["self", "meridian", "use_kpi", "confidence_level"]
    source = inspect.getsource(visualizer.ModelFit.__init__)
    for needle in (
        "expected_vs_actual_data",
        "_select_all_data",
        "_use_kpi(",
        "currency_module",
    ):
        assert needle in source, needle


def test_full_funnel_model_fit_uses_the_injected_analyzer():
    class _Analyzer:
        def _use_kpi(self, use_kpi):
            return use_kpi

        def expected_vs_actual_data(self, use_kpi, confidence_level):
            return ("ff-data", use_kpi, confidence_level)

    meridian_stub = SimpleNamespace(input_data=SimpleNamespace(currency_code=None))
    fit = FullFunnelModelFit(
        meridian_stub, _Analyzer(), use_kpi=True, confidence_level=0.8
    )
    assert fit._model_fit_data == ("ff-data", True, 0.8)


def test_full_funnel_model_fit_selects_all_data_from_multi_evaluation_set_dataset():
    raw_fit = xr.Dataset(
        data_vars={
            "expected": (
                (c.EVALUATION_SET_VAR, "time"),
                np.array([[10.0, 20.0], [1.0, 2.0], [3.0, 4.0]]),
            ),
            "actual": (
                (c.EVALUATION_SET_VAR, "time"),
                np.array([[11.0, 21.0], [1.5, 2.5], [3.5, 4.5]]),
            ),
        },
        coords={
            c.EVALUATION_SET_VAR: [c.ALL_DATA, c.TRAIN, c.TEST],
            "time": ["2024-01-01", "2024-01-08"],
        },
    )

    class _Analyzer:
        def _use_kpi(self, use_kpi):
            return use_kpi

        def expected_vs_actual_data(self, use_kpi, confidence_level):
            return raw_fit

    meridian_stub = SimpleNamespace(input_data=SimpleNamespace(currency_code=None))
    fit = FullFunnelModelFit(
        meridian_stub, _Analyzer(), use_kpi=False, confidence_level=0.9
    )

    assert c.EVALUATION_SET_VAR not in fit._model_fit_data.coords
    assert c.EVALUATION_SET_VAR not in fit._model_fit_data.dims
    xr.testing.assert_identical(
        fit._model_fit_data,
        raw_fit.sel({c.EVALUATION_SET_VAR: c.ALL_DATA}, drop=True),
    )
