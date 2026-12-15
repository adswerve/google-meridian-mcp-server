"""Unit tests for server setup and transport selection."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest import mock

import pytest

from google_meridian_mcp_server import bootstrap, server
from google_meridian_mcp_server.persistence.optimization_run_registry import (
    GcsOptimizationRunRegistry,
)
from tests.fakes.fake_executor import CountingExecutor, wait_for_calls


class _FakeFastMCP:
    def __init__(self, name, instructions=None, lifespan=None):
        self.name = name
        self.instructions = instructions
        self.lifespan = lifespan
        self.providers = []

    def add_provider(self, provider, *, namespace=""):
        self.providers.append(provider)


def _runtime_config(
    backend: str,
    poll_interval: float = 30.0,
    *,
    analysis_pool_prewarm: bool = False,
) -> SimpleNamespace:
    return SimpleNamespace(
        transport="streamable-http",
        persistence_backend=backend,
        local_models_root="/models",
        gcs_bucket="bucket",
        gcs_models_prefix="models",
        model_cache_root="/tmp/cache",
        result_cache_enabled=True,
        result_cache_ttl_seconds=30,
        optimization_runs_root="/tmp/optimizations",
        optimization_gcs_prefix="optimizations/",
        optimization_max_parallel=2,
        optimization_poll_interval_seconds=poll_interval,
        optimization_worker_idle_ttl_seconds=600.0,
        optimization_tier="local",
        analysis_worker_timeout=300.0,
        analysis_pool_size=2,
        worker_max_loaded_models=3,
        worker_max_calls=100,
        worker_max_rss_mib=2048,
        analysis_pool_prewarm=analysis_pool_prewarm,
    )


def test_create_server_registers_tools(monkeypatch: pytest.MonkeyPatch):
    register_tools = mock.Mock()
    monkeypatch.setattr(server, "FastMCP", _FakeFastMCP)
    monkeypatch.setattr(server, "register_tools", register_tools)

    mcp = server.create_server()

    assert isinstance(mcp, _FakeFastMCP)
    assert mcp.name == "Google Meridian MCP Server"
    assert mcp.instructions == server._SERVER_INSTRUCTIONS
    assert len(mcp.providers) == 1
    register_tools.assert_called_once_with(mcp)


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["local", "gcs"])
async def test_lifespan_selects_expected_provider(
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
):
    discovery_cache = object()
    result_cache = object()

    monkeypatch.setattr(server, "load_config", lambda: _runtime_config(backend))
    monkeypatch.setattr(
        server, "build_discovery_cache", mock.Mock(return_value=discovery_cache)
    )
    monkeypatch.setattr(server, "ResultCache", mock.Mock(return_value=result_cache))
    monkeypatch.setattr(
        GcsOptimizationRunRegistry,
        "_default_client",
        staticmethod(lambda: object()),
    )

    async with server._lifespan(SimpleNamespace()) as state:
        assert state["discovery_cache"] is discovery_cache
        assert state["result_cache"] is result_cache
        # Task 11: the server drops the full model_catalog entirely -- the
        # subprocess runner is the only thing that ever touches Meridian.
        analysis_runner = state["analysis_runner"]
        assert isinstance(analysis_runner, server.WarmWorkerPool)
        expected = (
            "GcsOptimizationRunRegistry"
            if backend == "gcs"
            else "LocalOptimizationRunRegistry"
        )
        assert type(state["optimization_registry"]).__name__ == expected

    server.build_discovery_cache.assert_called_once()
    server.ResultCache.assert_called_once_with(enabled=True, ttl_seconds=30)


@pytest.mark.asyncio
async def test_lifespan_shuts_down_analysis_runner_on_exit(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(server, "load_config", lambda: _runtime_config("local"))
    monkeypatch.setattr(
        server, "build_discovery_cache", mock.Mock(return_value=object())
    )
    monkeypatch.setattr(server, "ResultCache", mock.Mock(return_value=object()))

    shutdown = mock.AsyncMock()
    monkeypatch.setattr(server.WarmWorkerPool, "shutdown", shutdown, raising=True)

    async with server._lifespan(SimpleNamespace()):
        shutdown.assert_not_called()

    shutdown.assert_awaited_once()


@pytest.mark.asyncio
async def test_lifespan_shuts_down_optimization_executor_on_exit(
    monkeypatch: pytest.MonkeyPatch,
):
    from google_meridian_mcp_server.execution.subprocess_executor import (
        AsyncSubprocessExecutor,
    )

    monkeypatch.setattr(server, "load_config", lambda: _runtime_config("local"))
    monkeypatch.setattr(
        server, "build_discovery_cache", mock.Mock(return_value=object())
    )
    monkeypatch.setattr(server, "ResultCache", mock.Mock(return_value=object()))

    opt_shutdown = mock.Mock()
    monkeypatch.setattr(AsyncSubprocessExecutor, "shutdown", opt_shutdown, raising=True)

    async with server._lifespan(SimpleNamespace()):
        opt_shutdown.assert_not_called()

    opt_shutdown.assert_called_once()


@pytest.mark.asyncio
async def test_lifespan_wires_warm_worker_pool_and_starts_prewarm(
    monkeypatch: pytest.MonkeyPatch,
):
    cfg = _runtime_config("local", analysis_pool_prewarm=True)
    cfg.analysis_pool_size = 4
    cfg.worker_max_loaded_models = 5
    cfg.worker_max_calls = 50
    cfg.worker_max_rss_mib = 1024
    monkeypatch.setattr(server, "load_config", lambda: cfg)
    monkeypatch.setattr(
        server, "build_discovery_cache", mock.Mock(return_value=object())
    )
    monkeypatch.setattr(server, "ResultCache", mock.Mock(return_value=object()))

    start_prewarm = mock.Mock()
    monkeypatch.setattr(
        server.WarmWorkerPool, "start_prewarm", start_prewarm, raising=True
    )

    async with server._lifespan(SimpleNamespace()) as state:
        pool = state["analysis_runner"]
        assert isinstance(pool, server.WarmWorkerPool)
        assert pool._pool_size == 4
        assert pool._max_calls == 50
        assert pool._max_rss_mib == 1024
        assert pool._prewarm is True
        assert pool._run_timeout == 300.0
        assert pool._env_base["WORKER_MAX_LOADED_MODELS"] == "5"
        start_prewarm.assert_called_once_with()


@pytest.mark.asyncio
async def test_lifespan_polls_the_optimization_queue_and_stops_on_exit(
    monkeypatch: pytest.MonkeyPatch,
):
    """The poller is only worth anything if process start reaches it: this
    drives the real lifespan, not pump_queue_forever directly."""
    monkeypatch.setattr(
        server, "load_config", lambda: _runtime_config("local", poll_interval=0.01)
    )
    monkeypatch.setattr(
        server, "build_discovery_cache", mock.Mock(return_value=object())
    )
    monkeypatch.setattr(server, "ResultCache", mock.Mock(return_value=object()))
    executor = CountingExecutor()
    monkeypatch.setattr(bootstrap, "build_executor", lambda cfg, registry: executor)

    async with server._lifespan(SimpleNamespace()):
        await wait_for_calls(executor, 2)

    await asyncio.sleep(0.05)  # let any in-flight pump thread finish
    settled = executor.calls
    await asyncio.sleep(0.2)
    assert executor.calls == settled


def test_run_server_uses_stdio_transport(monkeypatch: pytest.MonkeyPatch):
    run = mock.Mock()
    monkeypatch.setattr(
        server, "load_config", lambda: SimpleNamespace(transport="stdio")
    )
    monkeypatch.setattr(server.mcp, "run", run)

    server.run_server()

    run.assert_called_once_with(transport="stdio")


def test_run_server_uses_http_transport_and_env_host_port(
    monkeypatch: pytest.MonkeyPatch,
):
    run = mock.Mock()
    monkeypatch.setattr(
        server, "load_config", lambda: SimpleNamespace(transport="streamable-http")
    )
    monkeypatch.setattr(server.mcp, "run", run)
    monkeypatch.setenv("MCP_HOST", "127.0.0.1")
    monkeypatch.setenv("PORT", "9000")

    server.run_server()

    run.assert_called_once_with(
        transport="http",
        host="127.0.0.1",
        port=9000,
        json_response=True,
        stateless_http=True,
    )


@pytest.fixture
def no_stateless_override(monkeypatch: pytest.MonkeyPatch, tmp_path):
    """No FASTMCP_STATELESS_HTTP anywhere: not in the environment, and no .env
    in the working directory for fastmcp's settings to pick it up from."""
    monkeypatch.delenv("FASTMCP_STATELESS_HTTP", raising=False)
    monkeypatch.chdir(tmp_path)


@pytest.mark.usefixtures("no_stateless_override")
def test_http_transport_is_stateless_by_default():
    """A stateful server strands every client across a restart: the client's
    old session id is unknown to the new process and every call is answered
    404 "Session not found". fastmcp defaults to stateful; this server must not.
    """
    assert server.stateless_http_enabled() is True
    assert server.http_app_options() == {
        "json_response": True,
        "stateless_http": True,
    }


@pytest.mark.usefixtures("no_stateless_override")
@pytest.mark.parametrize(
    ("value", "expected"),
    [("false", False), ("0", False), ("true", True), ("1", True)],
)
def test_stateless_http_honours_explicit_env_override(
    monkeypatch: pytest.MonkeyPatch, value: str, expected: bool
):
    monkeypatch.setenv("FASTMCP_STATELESS_HTTP", value)

    assert server.stateless_http_enabled() is expected
    assert server.http_app_options()["stateless_http"] is expected


def test_stateless_http_override_in_working_directory_env_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path
):
    """fastmcp also reads FASTMCP_* from a .env in the working directory."""
    monkeypatch.delenv("FASTMCP_STATELESS_HTTP", raising=False)
    (tmp_path / ".env").write_text("FASTMCP_STATELESS_HTTP=false\n")
    monkeypatch.chdir(tmp_path)

    assert server.stateless_http_enabled() is False


def test_server_instructions_point_at_full_funnel_guidance():
    assert "full-funnel" in server._SERVER_INSTRUCTIONS
    assert "references/full-funnel.md" in server._SERVER_INSTRUCTIONS
