"""Guards for the vendored AnalyzerFullFunnel and the Meridian pin."""

from __future__ import annotations

import hashlib
import importlib.metadata
import inspect
import json
import tomllib
from pathlib import Path

VENDORED = Path("src/google_meridian_mcp_server/meridian/full_funnel/analyzer.py")
MARKER = "# --- BEGIN VERBATIM GOOGLE CODE ---\n"
EXPECTED_BODY_SHA256 = (
    "0d8275abd03bb7dd0890a1f85dd3a4d254fb3d626a889eecb3fb0c34261d82d6"
)


def test_vendored_body_is_byte_identical_to_upstream():
    body = VENDORED.read_text().split(MARKER, 1)[1]
    assert hashlib.sha256(body.encode()).hexdigest() == EXPECTED_BODY_SHA256, (
        "The vendored AnalyzerFullFunnel body changed. Never edit it: re-run "
        "scripts/vendor_full_funnel_analyzer.py and update this hash deliberately."
    )


def test_meridian_dependency_is_pinned_below_2_4():
    deps = tomllib.loads(Path("pyproject.toml").read_text())["project"]["dependencies"]
    assert "google-meridian[schema,geox]>=2.3.0,<2.4" in deps


def test_fastmcp_json_pins_the_same_meridian_range_as_pyproject():
    deps = json.loads(Path("fastmcp.json").read_text())["environment"]["dependencies"]
    assert "google-meridian[schema,geox]>=2.3.0,<2.4" in deps


def test_installed_meridian_is_a_validated_2_3_release():
    version = importlib.metadata.version("google-meridian")
    assert version.startswith("2.3."), (
        f"Meridian {version} is not validated for the vendored full-funnel analyzer; "
        "re-vendor and re-run the full-funnel gates before widening the pin."
    )


def test_vendored_class_subclasses_analyzer_with_expected_constructor():
    from meridian.analysis import analyzer

    from google_meridian_mcp_server.meridian.full_funnel.analyzer import (
        AnalyzerFullFunnel,
    )

    assert issubclass(AnalyzerFullFunnel, analyzer.Analyzer)
    params = list(inspect.signature(AnalyzerFullFunnel.__init__).parameters)
    assert params == [
        "self",
        "meridian",
        "mediator_models",
        "inference_data",
        "inference_data_mediators",
    ]


def test_every_dockerfile_ships_license_and_notice():
    for path in (
        "Dockerfile",
        "deploy/Dockerfile.worker",
        "deploy/Dockerfile.worker.gpu",
    ):
        text = Path(path).read_text()
        assert "COPY LICENSE NOTICE" in text, path


def test_vendored_full_funnel_rejects_changepoints():
    from types import SimpleNamespace

    import pytest

    from google_meridian_mcp_server.meridian.full_funnel.analyzer import (
        AnalyzerFullFunnel,
    )

    static = SimpleNamespace(
        model_context=SimpleNamespace(model_spec=SimpleNamespace(changepoints=None))
    )
    with_cp = SimpleNamespace(
        model_context=SimpleNamespace(
            model_spec=SimpleNamespace(changepoints={"TV": ("2024-06-01",)})
        )
    )
    with pytest.raises(NotImplementedError, match="changepoints"):
        AnalyzerFullFunnel(meridian=with_cp, mediator_models={})
    with pytest.raises(NotImplementedError, match="changepoints"):
        AnalyzerFullFunnel(meridian=static, mediator_models={"brand": with_cp})
