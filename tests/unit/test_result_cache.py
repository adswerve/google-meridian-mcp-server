"""Unit tests for ResultCache and DiscoveryCache policies."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import google_meridian_mcp_server.persistence.cache as cache_mod
from google_meridian_mcp_server.persistence.cache import (
    DEFAULT_RESULT_CACHE_MAX_ENTRIES,
    DiscoveryCache,
    ResultCache,
)


def test_result_cache_put_get_key_isolation_order_and_invalidation():
    # Default enabled=True
    cache = ResultCache()
    assert cache.get("tool_a", "m1", {}) is None

    cache.put("tool_a", "m1", {"b": 2, "a": 1}, "v1")
    cache.put("tool_a", "m1", {"a": 2, "b": 2}, "v2")
    cache.put("tool_a", "m2", {"a": 1, "b": 2}, "v3")
    cache.put("tool_b", "m1", {"a": 1, "b": 2}, "v4")

    # Key order is normalized; tool/model/params are isolated
    assert cache.get("tool_a", "m1", {"a": 1, "b": 2}) == "v1"
    assert cache.get("tool_a", "m1", {"a": 2, "b": 2}) == "v2"
    assert cache.get("tool_a", "m2", {"a": 1, "b": 2}) == "v3"
    assert cache.get("tool_b", "m1", {"a": 1, "b": 2}) == "v4"

    cache.invalidate()
    assert cache.get("tool_a", "m1", {"a": 1, "b": 2}) is None

    # Disabled cache never stores or returns values
    disabled = ResultCache(enabled=False)
    disabled.put("t", "m", {}, "stored")
    assert disabled.get("t", "m", {}) is None


def test_result_cache_ttl_boundary_and_expiry(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(cache_mod.time, "monotonic", lambda: now[0])

    cache = ResultCache(enabled=True, ttl_seconds=10)
    cache.put("t", "m", {}, "v")

    now[0] = 109.9
    assert cache.get("t", "m", {}) == "v"

    # Exact TTL boundary (>= ttl) expires
    now[0] = 110.0
    assert cache.get("t", "m", {}) is None


def test_result_cache_lru_eviction_and_default_cap():
    cache = ResultCache(enabled=True, max_entries=2)
    cache.put("t", "m", {"i": 0}, "v0")
    cache.put("t", "m", {"i": 1}, "v1")
    assert cache.get("t", "m", {"i": 0}) == "v0"  # touch i=0 -> MRU

    cache.put("t", "m", {"i": 2}, "v2")  # evicts LRU (i=1, not i=0)
    assert cache.get("t", "m", {"i": 0}) == "v0"
    assert cache.get("t", "m", {"i": 1}) is None
    assert cache.get("t", "m", {"i": 2}) == "v2"

    # Default cap enforces DEFAULT_RESULT_CACHE_MAX_ENTRIES
    default_cache = ResultCache(enabled=True)
    for i in range(DEFAULT_RESULT_CACHE_MAX_ENTRIES + 5):
        default_cache.put("t", "m", {"i": i}, i)
    assert default_cache.get("t", "m", {"i": 0}) is None
    assert default_cache.get("t", "m", {"i": DEFAULT_RESULT_CACHE_MAX_ENTRIES + 4}) == (
        DEFAULT_RESULT_CACHE_MAX_ENTRIES + 4
    )


def test_result_cache_concurrent_get_put_stays_within_cap():
    cache = ResultCache(enabled=True, max_entries=8)

    def _worker(i: int) -> None:
        for j in range(50):
            cache.put("t", "m", {"i": i, "j": j}, f"v{i}-{j}")
            cache.get("t", "m", {"i": i, "j": j})
            cache.get("t", "m", {"i": i, "j": max(j - 1, 0)})

    with ThreadPoolExecutor(max_workers=8) as pool:
        for f in [pool.submit(_worker, i) for i in range(8)]:
            f.result()

    assert len(cache._store) <= 8


def test_discovery_cache_ttl_refresh_boundary(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(cache_mod.time, "monotonic", lambda: now[0])

    calls = 0

    class _Provider:
        def discover(self):
            nonlocal calls
            calls += 1
            return [type("E", (), {"model_id": f"m{calls}"})()]

    dc = DiscoveryCache(_Provider(), ttl_seconds=60)
    assert [e.model_id for e in dc.list_models()] == ["m1"]
    assert calls == 1

    # Before TTL -> cached
    now[0] = 1059.9
    assert [e.model_id for e in dc.list_models()] == ["m1"]
    assert calls == 1

    # At exact TTL boundary (>= ttl) -> refreshes
    now[0] = 1060.0
    assert [e.model_id for e in dc.list_models()] == ["m2"]
    assert calls == 2
