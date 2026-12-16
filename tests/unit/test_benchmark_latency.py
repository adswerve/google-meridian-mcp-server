"""Unit tests for the standalone deployed MCP latency benchmark."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from typing import Any

import pytest

from scripts.validation.benchmark_latency import (
    build_burst_calls,
    build_date_window,
    build_warm_simple_calls,
    main,
    parse_args,
    run_benchmark,
    summarize_latencies,
)


def _sample_overview(*, has_revenue_per_kpi: bool = True) -> dict[str, Any]:
    dates = [f"2024-{(m // 4) + 1:02d}-{(m % 4) * 7 + 1:02d}" for m in range(32)]
    return {
        "model_id": "geo-revenue",
        "has_revenue_per_kpi": has_revenue_per_kpi,
        "time": {"values": dates, "count": len(dates)},
        "media_channels": ["tv", "search", "social"],
        "rf_channels": ["video"],
    }


class _FakeCallToolResult:
    def __init__(self, payload: Any) -> None:
        self.structured_content = payload


class _MockMcpClient:
    """In-memory mock matching FastMCP Client's async call_tool interface."""

    def __init__(
        self,
        *,
        models: list[dict[str, Any]] | None = None,
        overviews: dict[str, dict[str, Any]] | None = None,
        delay_seconds: float = 0.0,
        fail_tool: str | None = None,
        raise_tool: str | None = None,
    ) -> None:
        self._models = models or [{"model_id": "geo-revenue"}]
        self._overviews = overviews or {"geo-revenue": _sample_overview()}
        self._delay = delay_seconds
        self._fail_tool = fail_tool
        self._raise_tool = raise_tool
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.active = 0
        self.max_concurrent = 0

    async def call_tool(self, name: str, args: dict[str, Any]) -> _FakeCallToolResult:
        self.calls.append((name, dict(args)))
        self.active += 1
        self.max_concurrent = max(self.max_concurrent, self.active)
        try:
            if self._delay > 0 and name != "list_models":
                await asyncio.sleep(self._delay)
            if name == self._raise_tool:
                raise RuntimeError(f"boom on {name}")
            if name == self._fail_tool:
                return _FakeCallToolResult(
                    {"error_code": "worker_failed", "message": "simulated failure"}
                )
            if name == "list_models":
                return _FakeCallToolResult({"result": self._models})
            if name == "get_model_overview":
                model_id = args["model_id"]
                return _FakeCallToolResult(self._overviews[model_id])
            return _FakeCallToolResult(
                {
                    "model_id": args.get("model_id"),
                    "output_type": args.get("output_type"),
                    "rows": [{"channel": "tv", "value": 1.23}],
                }
            )
        finally:
            self.active -= 1


def _client_factory(client: _MockMcpClient):
    @asynccontextmanager
    async def _cm(_url: str):
        yield client

    return _cm


def test_parse_args_defaults_and_overrides() -> None:
    args = parse_args(["--url", "https://mcp.example.run.app"])
    assert args.url == "https://mcp.example.run.app"
    assert args.model_id is None
    assert args.target_seconds == 1.0
    assert args.burst == 7
    assert args.seed == 0
    assert args.sustained == 0

    custom = parse_args(
        [
            "--url",
            "https://mcp.example.run.app",
            "--model-id",
            "geo-kpi-only",
            "--target-seconds",
            "0.75",
            "--burst",
            "4",
            "--seed",
            "3",
            "--sustained",
            "12",
        ]
    )
    assert custom.model_id == "geo-kpi-only"
    assert custom.target_seconds == 0.75
    assert custom.burst == 4
    assert custom.seed == 3
    assert custom.sustained == 12


def test_main_requires_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MERIDIAN_MCP_URL", raising=False)
    assert main([]) == 2


def test_summarize_latencies_percentiles_and_threshold() -> None:
    latencies = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0]
    summary = summarize_latencies(latencies, target_seconds=1.1)
    assert summary.count == 10
    assert summary.min_s == pytest.approx(0.2)
    assert summary.p50_s == pytest.approx(1.1)
    assert summary.p95_s >= 1.8
    assert summary.max_s == pytest.approx(2.0)
    assert summary.passed is True

    strict = summarize_latencies(latencies, target_seconds=1.0)
    assert strict.passed is False


def test_build_date_window_distinct_and_seeded() -> None:
    dates = _sample_overview()["time"]["values"]
    windows_seed_0 = [build_date_window(dates, i, seed=0) for i in range(10)]
    tuples_seed_0 = [(w["start_date"], w["end_date"]) for w in windows_seed_0]
    assert len(set(tuples_seed_0)) == 10
    for start, end in tuples_seed_0:
        assert start in dates
        assert end in dates
        assert dates.index(start) < dates.index(end)

    windows_seed_1 = [
        (w["start_date"], w["end_date"])
        for w in (build_date_window(dates, i, seed=1) for i in range(10))
    ]
    assert tuples_seed_0 != windows_seed_1


def test_build_warm_simple_calls_uses_roi_or_cpik_and_unique_keys() -> None:
    rev_calls = build_warm_simple_calls(
        "geo-revenue", _sample_overview(has_revenue_per_kpi=True), seed=0
    )
    tools = [tool for tool, _ in rev_calls]
    assert "get_channel_summary" in tools
    assert "get_contribution" in tools
    assert "get_response_curves" in tools
    assert tools.count("get_adstock_decay") == 2

    cs_args = next(args for tool, args in rev_calls if tool == "get_channel_summary")
    assert cs_args["output_type"] == "roi"

    adstock_calls = [args for tool, args in rev_calls if tool == "get_adstock_decay"]
    assert {c["output_type"] for c in adstock_calls} == {
        "adstock_decay",
        "alpha_summary",
    }
    for c in adstock_calls:
        # applicability.py strips start_date/end_date from get_adstock_decay
        assert "start_date" not in c["filters"]
        assert "end_date" not in c["filters"]
        assert c["filters"].get("channels")

    # Every call in Phase 2 must have a unique cache key.
    keys = [json.dumps([tool, args], sort_keys=True) for tool, args in rev_calls]
    assert len(set(keys)) == len(keys)

    # Non-revenue model must use cpik instead of roi.
    kpi_calls = build_warm_simple_calls(
        "geo-kpi-only", _sample_overview(has_revenue_per_kpi=False), seed=0
    )
    kpi_cs_args = next(
        args for tool, args in kpi_calls if tool == "get_channel_summary"
    )
    assert kpi_cs_args["output_type"] == "cpik"

    # Seed changes the generated filters.
    seeded_calls = build_warm_simple_calls(
        "geo-revenue", _sample_overview(has_revenue_per_kpi=True), seed=5
    )
    assert rev_calls != seeded_calls


def test_build_burst_calls_distinct_from_warm_calls() -> None:
    overview = _sample_overview()
    warm = build_warm_simple_calls("geo-revenue", overview, seed=0)
    burst = build_burst_calls("geo-revenue", overview, burst=7, seed=0)
    assert len(burst) == 7

    warm_keys = {json.dumps([t, a], sort_keys=True) for t, a in warm}
    burst_keys = [json.dumps([t, a], sort_keys=True) for t, a in burst]
    assert len(set(burst_keys)) == 7
    assert warm_keys.isdisjoint(burst_keys)


async def test_run_benchmark_passes_under_target() -> None:
    client = _MockMcpClient(delay_seconds=0.001)
    rc = await run_benchmark(
        url="https://mcp.example.run.app",
        model_id=None,
        target_seconds=1.0,
        burst=7,
        seed=0,
        sustained=0,
        client_factory=_client_factory(client),
    )
    assert rc == 0
    assert client.calls[0][0] == "list_models"
    assert client.calls[1] == ("get_model_overview", {"model_id": "geo-revenue"})
    # Parallel burst should have executed concurrently.
    assert client.max_concurrent >= 2


async def test_run_benchmark_fails_when_p50_exceeds_target() -> None:
    client = _MockMcpClient(delay_seconds=0.003)
    rc = await run_benchmark(
        url="https://mcp.example.run.app",
        model_id="geo-revenue",
        target_seconds=0.0005,
        burst=2,
        seed=0,
        sustained=0,
        client_factory=_client_factory(client),
    )
    assert rc == 1


async def test_run_benchmark_fails_on_error_payload_or_exception() -> None:
    err_client = _MockMcpClient(fail_tool="get_contribution")
    rc_err = await run_benchmark(
        url="https://mcp.example.run.app",
        model_id="geo-revenue",
        target_seconds=1.0,
        burst=2,
        seed=0,
        sustained=0,
        client_factory=_client_factory(err_client),
    )
    assert rc_err == 1

    exc_client = _MockMcpClient(raise_tool="get_response_curves")
    rc_exc = await run_benchmark(
        url="https://mcp.example.run.app",
        model_id="geo-revenue",
        target_seconds=1.0,
        burst=2,
        seed=0,
        sustained=0,
        client_factory=_client_factory(exc_client),
    )
    assert rc_exc == 1


async def test_run_benchmark_sustained_cycles_all_models() -> None:
    client = _MockMcpClient(
        models=[{"model_id": "geo-revenue"}, {"model_id": "geo-kpi-only"}],
        overviews={
            "geo-revenue": _sample_overview(has_revenue_per_kpi=True),
            "geo-kpi-only": _sample_overview(has_revenue_per_kpi=False),
        },
        delay_seconds=0.001,
    )
    rc = await run_benchmark(
        url="https://mcp.example.run.app",
        model_id="geo-revenue",
        target_seconds=1.0,
        burst=2,
        seed=0,
        sustained=4,
        client_factory=_client_factory(client),
    )
    assert rc == 0
    seen_models = {
        args["model_id"]
        for tool, args in client.calls
        if tool in ("get_channel_summary", "get_contribution", "get_response_curves")
    }
    assert seen_models == {"geo-revenue", "geo-kpi-only"}
