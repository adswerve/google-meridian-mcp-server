"""Standalone deployed MCP latency benchmark (< 1.0 s warm simple p50 target).

Tests a deployed Meridian MCP server over streamable-http with no dashboard
required. Set ``MCP_AUTH_TOKEN`` when the deployed service requires a Cloud Run
identity token (handled automatically by ``capture_baseline.build_client``).

Usage:
  MCP_AUTH_TOKEN="$(gcloud auth print-identity-token --audiences=https://<service>.run.app)" \\
    uv run python -m scripts.validation.benchmark_latency \\
    --url https://<service>.run.app \\
    --target-seconds 1.0 \\
    --burst 7
"""

from __future__ import annotations

import argparse
import asyncio
import math
import os
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from scripts.validation.capture_baseline import build_client
from scripts.validation.payloads import extract
from scripts.validation.remote_smoke import normalize_mcp_url


@dataclass(frozen=True)
class LatencySummary:
    count: int
    min_s: float
    p50_s: float
    p95_s: float
    max_s: float
    target_s: float
    passed: bool


@dataclass(frozen=True)
class CallOutcome:
    tool: str
    args: dict[str, Any]
    elapsed_s: float
    ok: bool
    payload: Any = None
    error: str | None = None


def _percentile(sorted_values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile (q in [0, 100]) on a non-empty sorted sequence."""
    if not sorted_values:
        raise ValueError("cannot compute percentile of empty sequence")
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = (len(sorted_values) - 1) * (q / 100.0)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(sorted_values[lo])
    weight = pos - lo
    return float(sorted_values[lo] * (1.0 - weight) + sorted_values[hi] * weight)


def summarize_latencies(
    latencies: Sequence[float], *, target_seconds: float
) -> LatencySummary:
    """Compute min, p50, p95, max and compare p50 against ``target_seconds``."""
    if not latencies:
        raise ValueError("at least one latency sample is required")
    ordered = sorted(float(x) for x in latencies)
    p50 = _percentile(ordered, 50.0)
    p95 = _percentile(ordered, 95.0)
    return LatencySummary(
        count=len(ordered),
        min_s=ordered[0],
        p50_s=p50,
        p95_s=p95,
        max_s=ordered[-1],
        target_s=target_seconds,
        passed=p50 <= target_seconds,
    )


def build_date_window(
    time_values: Sequence[str], index: int, *, seed: int = 0
) -> dict[str, str]:
    """Return a deterministic, valid ``(start_date, end_date)`` slice of ``time_values``.

    Consecutive ``index`` values (offset by ``seed``) yield distinct date windows
    so each warm benchmark call bypasses ``ResultCache``.
    """
    n = len(time_values)
    if n == 0:
        return {}
    if n == 1:
        return {"start_date": time_values[0], "end_date": time_values[0]}

    pairs: list[tuple[int, int]] = []
    if n >= 4:
        max_start = min(n // 3, 20)
        min_end = max(max_start + 1, n - 1 - min(n // 3, 20))
        for start_idx in range(0, max_start + 1):
            for end_idx in range(n - 1, min_end - 1, -1):
                if end_idx > start_idx:
                    pairs.append((start_idx, end_idx))
    else:
        for start_idx in range(n):
            for end_idx in range(start_idx + 1, n):
                pairs.append((start_idx, end_idx))

    start_idx, end_idx = pairs[(index + seed) % len(pairs)]
    return {
        "start_date": time_values[start_idx],
        "end_date": time_values[end_idx],
    }


def _build_channel_subset(
    channels: Sequence[str], index: int, *, seed: int = 0
) -> list[str]:
    """Return a deterministic non-empty subset of ``channels``."""
    unique = list(dict.fromkeys(channels))
    if not unique:
        return []
    subsets: list[list[str]] = [[ch] for ch in unique]
    for i in range(len(unique)):
        for j in range(i + 1, len(unique)):
            subsets.append([unique[i], unique[j]])
    if len(unique) > 2:
        subsets.append(unique)
    return subsets[(index + seed) % len(subsets)]


def _channel_summary_output_type(overview: dict[str, Any]) -> str:
    return "roi" if overview.get("has_revenue_per_kpi") else "cpik"


def _overview_channels(overview: dict[str, Any]) -> list[str]:
    media = list(overview.get("media_channels") or [])
    rf = list(overview.get("rf_channels") or [])
    return media + rf


def _overview_time_values(overview: dict[str, Any]) -> list[str]:
    time_section = overview.get("time") or {}
    return list(time_section.get("values") or [])


def build_warm_simple_calls(
    model_id: str, overview: dict[str, Any], *, seed: int = 0
) -> list[tuple[str, dict[str, Any]]]:
    """Build Phase 2 warm uncached simple calls.

    ``get_adstock_decay`` varies ``channels`` and ``output_type`` rather than
    dates, because ``domain/applicability.py`` strips date filters from it.
    """
    time_values = _overview_time_values(overview)
    channels = _overview_channels(overview)
    summary_type = _channel_summary_output_type(overview)

    adstock_filters_a = (
        {"channels": _build_channel_subset(channels, 0, seed=seed)} if channels else {}
    )
    adstock_filters_b = (
        {"channels": _build_channel_subset(channels, 1, seed=seed)} if channels else {}
    )

    return [
        (
            "get_channel_summary",
            {
                "model_id": model_id,
                "output_type": summary_type,
                "filters": build_date_window(time_values, 0, seed=seed),
            },
        ),
        (
            "get_contribution",
            {
                "model_id": model_id,
                "output_type": "contribution_metrics",
                "filters": build_date_window(time_values, 1, seed=seed),
            },
        ),
        (
            "get_response_curves",
            {
                "model_id": model_id,
                "output_type": "response_curve_summary",
                "filters": build_date_window(time_values, 2, seed=seed),
            },
        ),
        (
            "get_adstock_decay",
            {
                "model_id": model_id,
                "output_type": "adstock_decay",
                "filters": adstock_filters_a,
            },
        ),
        (
            "get_adstock_decay",
            {
                "model_id": model_id,
                "output_type": "alpha_summary",
                "filters": adstock_filters_b,
            },
        ),
    ]


def build_burst_calls(
    model_id: str,
    overview: dict[str, Any],
    *,
    burst: int,
    seed: int = 0,
    offset: int = 100,
) -> list[tuple[str, dict[str, Any]]]:
    """Build Phase 3 concurrent uncached calls with distinct date windows."""
    time_values = _overview_time_values(overview)
    summary_type = _channel_summary_output_type(overview)
    templates: list[tuple[str, str]] = [
        ("get_channel_summary", summary_type),
        ("get_contribution", "contribution_metrics"),
        ("get_response_curves", "response_curve_summary"),
    ]
    calls: list[tuple[str, dict[str, Any]]] = []
    for i in range(burst):
        tool, output_type = templates[i % len(templates)]
        calls.append(
            (
                tool,
                {
                    "model_id": model_id,
                    "output_type": output_type,
                    "filters": build_date_window(time_values, offset + i, seed=seed),
                },
            )
        )
    return calls


def build_sustained_calls(
    model_ids: Sequence[str],
    overviews: dict[str, dict[str, Any]],
    *,
    count: int,
    seed: int = 0,
    offset: int = 200,
) -> list[tuple[str, dict[str, Any]]]:
    """Build Phase 4 sustained multi-model calls cycling across all models."""
    if not model_ids or count <= 0:
        return []
    calls: list[tuple[str, dict[str, Any]]] = []
    for i in range(count):
        mid = model_ids[i % len(model_ids)]
        ov = overviews[mid]
        time_values = _overview_time_values(ov)
        summary_type = _channel_summary_output_type(ov)
        templates = [
            ("get_channel_summary", summary_type),
            ("get_contribution", "contribution_metrics"),
            ("get_response_curves", "response_curve_summary"),
        ]
        tool, output_type = templates[i % len(templates)]
        calls.append(
            (
                tool,
                {
                    "model_id": mid,
                    "output_type": output_type,
                    "filters": build_date_window(time_values, offset + i, seed=seed),
                },
            )
        )
    return calls


def _is_error_payload(payload: Any) -> bool:
    return isinstance(payload, dict) and ("error_code" in payload or "error" in payload)


def _extract_model_ids(models_payload: Any) -> list[str]:
    if not isinstance(models_payload, list):
        return []
    result: list[str] = []
    for item in models_payload:
        if isinstance(item, dict) and item.get("model_id"):
            result.append(str(item["model_id"]))
        elif isinstance(item, str) and item:
            result.append(item)
    return result


async def _timed_call(client: Any, tool: str, args: dict[str, Any]) -> CallOutcome:
    t0 = time.perf_counter()
    try:
        raw = await client.call_tool(tool, args)
        payload = extract(raw)
    except Exception as exc:  # noqa: BLE001
        elapsed = time.perf_counter() - t0
        return CallOutcome(
            tool=tool,
            args=args,
            elapsed_s=elapsed,
            ok=False,
            error=f"{type(exc).__name__}: {exc}",
        )
    elapsed = time.perf_counter() - t0
    if _is_error_payload(payload):
        return CallOutcome(
            tool=tool,
            args=args,
            elapsed_s=elapsed,
            ok=False,
            payload=payload,
            error=f"error payload: {payload}",
        )
    return CallOutcome(
        tool=tool, args=args, elapsed_s=elapsed, ok=True, payload=payload
    )


async def run_benchmark(
    *,
    url: str,
    model_id: str | None = None,
    target_seconds: float = 1.0,
    burst: int = 7,
    seed: int = 0,
    sustained: int = 0,
    client_factory: Callable[[str], Any] | None = None,
) -> int:
    """Execute all benchmark phases against a standalone MCP server.

    Returns ``0`` iff every call succeeds and Phase 2 warm simple p50
    ``<= target_seconds``; otherwise ``1``.
    """
    factory = client_factory or (lambda u: build_client("http", u))
    endpoint = normalize_mcp_url(url)
    authed = "with" if os.environ.get("MCP_AUTH_TOKEN") else "without"
    print(f"Benchmarking {endpoint} ({authed} MCP_AUTH_TOKEN)")

    failures: list[str] = []

    async with factory(url) as client:
        # Discover models when needed for auto-selection or Phase 4 sustained run.
        discovered_models: list[str] = []
        if model_id is None or sustained > 0:
            list_outcome = await _timed_call(client, "list_models", {})
            if not list_outcome.ok:
                print(f"FAIL: list_models failed: {list_outcome.error}")
                return 1
            discovered_models = _extract_model_ids(list_outcome.payload)
            if not discovered_models:
                print("FAIL: list_models returned no models")
                return 1

        resolved_model = model_id or discovered_models[0]

        # Phase 1: Cold / warmup via get_model_overview.
        print(f"\n[Phase 1] Cold/warmup: get_model_overview({resolved_model})")
        p1 = await _timed_call(
            client, "get_model_overview", {"model_id": resolved_model}
        )
        if not p1.ok or not isinstance(p1.payload, dict) or "time" not in p1.payload:
            print(
                f"FAIL: get_model_overview({resolved_model}) failed "
                f"({p1.elapsed_s:.3f}s): {p1.error or p1.payload}"
            )
            return 1
        overview = p1.payload
        print(
            f"  get_model_overview: {p1.elapsed_s:.3f}s "
            f"(has_revenue_per_kpi={bool(overview.get('has_revenue_per_kpi'))}, "
            f"channels={len(_overview_channels(overview))}, "
            f"periods={len(_overview_time_values(overview))})"
        )

        # Phase 2: Warm uncached simple calls.
        print(f"\n[Phase 2] Warm uncached simple calls (seed={seed})")
        warm_calls = build_warm_simple_calls(resolved_model, overview, seed=seed)
        warm_outcomes: list[CallOutcome] = []
        for tool, args in warm_calls:
            outcome = await _timed_call(client, tool, args)
            warm_outcomes.append(outcome)
            status = "OK" if outcome.ok else f"FAIL ({outcome.error})"
            print(
                f"  {tool}/{args.get('output_type')}: {outcome.elapsed_s:.3f}s [{status}]"
            )
            if not outcome.ok:
                failures.append(f"phase2 {tool}: {outcome.error}")

        warm_summary = summarize_latencies(
            [o.elapsed_s for o in warm_outcomes], target_seconds=target_seconds
        )
        verdict = "PASS" if warm_summary.passed else "FAIL"
        print(
            f"  Summary: n={warm_summary.count} min={warm_summary.min_s:.3f}s "
            f"p50={warm_summary.p50_s:.3f}s p95={warm_summary.p95_s:.3f}s "
            f"max={warm_summary.max_s:.3f}s target<={warm_summary.target_s:.3f}s "
            f"[{verdict}]"
        )

        # Phase 3: Parallel burst.
        if burst > 0:
            print(f"\n[Phase 3] Parallel burst ({burst} concurrent uncached calls)")
            burst_calls = build_burst_calls(
                resolved_model, overview, burst=burst, seed=seed
            )
            t_burst = time.perf_counter()
            burst_outcomes = await asyncio.gather(
                *(_timed_call(client, tool, args) for tool, args in burst_calls)
            )
            burst_wall = time.perf_counter() - t_burst
            burst_max = max(o.elapsed_s for o in burst_outcomes)
            burst_ok = sum(1 for o in burst_outcomes if o.ok)
            for o in burst_outcomes:
                if not o.ok:
                    failures.append(f"phase3 {o.tool}: {o.error}")
            print(
                f"  Burst: {burst_ok}/{len(burst_outcomes)} OK, "
                f"wall={burst_wall:.3f}s, max_call={burst_max:.3f}s"
            )

        # Phase 4: Optional sustained multi-model check.
        if sustained > 0:
            print(
                f"\n[Phase 4] Sustained multi-model check "
                f"({sustained} calls across {len(discovered_models)} model(s))"
            )
            overviews: dict[str, dict[str, Any]] = {resolved_model: overview}
            for mid in discovered_models:
                if mid in overviews:
                    continue
                ov_outcome = await _timed_call(
                    client, "get_model_overview", {"model_id": mid}
                )
                if not ov_outcome.ok or not isinstance(ov_outcome.payload, dict):
                    failures.append(f"phase4 overview {mid}: {ov_outcome.error}")
                    continue
                overviews[mid] = ov_outcome.payload

            usable_models = [m for m in discovered_models if m in overviews]
            sustained_calls = build_sustained_calls(
                usable_models, overviews, count=sustained, seed=seed
            )
            sustained_outcomes: list[CallOutcome] = []
            for tool, args in sustained_calls:
                outcome = await _timed_call(client, tool, args)
                sustained_outcomes.append(outcome)
                if not outcome.ok:
                    failures.append(
                        f"phase4 {args.get('model_id')}/{tool}: {outcome.error}"
                    )
            if sustained_outcomes:
                s_summary = summarize_latencies(
                    [o.elapsed_s for o in sustained_outcomes],
                    target_seconds=target_seconds,
                )
                s_ok = sum(1 for o in sustained_outcomes if o.ok)
                print(
                    f"  Sustained: {s_ok}/{len(sustained_outcomes)} OK, "
                    f"p50={s_summary.p50_s:.3f}s p95={s_summary.p95_s:.3f}s "
                    f"max={s_summary.max_s:.3f}s"
                )

    if failures:
        print(f"\nFAIL: {len(failures)} call(s) failed:")
        for msg in failures:
            print(f"  - {msg}")
        return 1
    if not warm_summary.passed:
        print(
            f"\nFAIL: warm simple p50 {warm_summary.p50_s:.3f}s exceeded "
            f"target {warm_summary.target_s:.3f}s"
        )
        return 1
    print("\nPASS: all calls succeeded and warm simple p50 met target")
    return 0


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark warm analysis latency of a deployed Meridian MCP server."
    )
    parser.add_argument(
        "--url",
        default=os.getenv("MERIDIAN_MCP_URL"),
        help="Base URL of the deployed MCP service (or set MERIDIAN_MCP_URL).",
    )
    parser.add_argument(
        "--model-id",
        default=None,
        help="Model ID to benchmark (defaults to first model from list_models).",
    )
    parser.add_argument(
        "--target-seconds",
        type=float,
        default=1.0,
        help="Pass/fail threshold for warm simple p50 latency in seconds (default 1.0).",
    )
    parser.add_argument(
        "--burst",
        type=int,
        default=7,
        help="Number of concurrent uncached calls in Phase 3 (default 7).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Offset for deterministic date/channel filter selection (default 0).",
    )
    parser.add_argument(
        "--sustained",
        type=int,
        default=0,
        help="Optional Phase 4 sustained call count cycling across all models (default 0).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv if argv is not None else sys.argv[1:])
    if not args.url:
        print("FAIL: provide --url or set MERIDIAN_MCP_URL")
        return 2
    return asyncio.run(
        run_benchmark(
            url=args.url,
            model_id=args.model_id,
            target_seconds=args.target_seconds,
            burst=args.burst,
            seed=args.seed,
            sustained=args.sustained,
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
