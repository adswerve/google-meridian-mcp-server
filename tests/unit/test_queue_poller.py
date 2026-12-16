"""Unit tests for the background queue poller.

The optimization queue only advances inside ``BaseExecutor.pump()``, and until
this poller existed ``pump()`` ran only from ``submit`` and
``get_optimization_status``. A run queued past ``OPTIMIZATION_MAX_PARALLEL``
therefore sat QUEUED on an idle instance until some unrelated request arrived.
"""

from __future__ import annotations

import asyncio
import logging

import pytest
from google.api_core.exceptions import ServiceUnavailable

from google_meridian_mcp_server import bootstrap
from google_meridian_mcp_server.domain.errors import MeridianMcpError
from google_meridian_mcp_server.persistence.optimization_run_registry import (
    RunNotFoundError,
)
from tests.fakes.fake_executor import CountingExecutor, wait_for_calls

# Short enough to keep the suite fast, long enough to be a real sleep between
# ticks rather than a busy loop.
TICK = 0.005

_LOGGER = "google_meridian_mcp_server.bootstrap"


async def test_the_poller_pumps_on_every_tick():
    """Three pumps from one start proves a loop, not a single startup pump."""
    executor = CountingExecutor()
    task = bootstrap.start_queue_poller(executor, interval_seconds=TICK)
    try:
        await wait_for_calls(executor, 3)
    finally:
        await bootstrap.stop_queue_poller(task)
    assert executor.calls >= 3


async def test_stopping_the_poller_ends_the_pumping():
    executor = CountingExecutor()
    task = bootstrap.start_queue_poller(executor, interval_seconds=TICK)
    await wait_for_calls(executor, 2)

    await bootstrap.stop_queue_poller(task)

    assert task.cancelled()
    await asyncio.sleep(TICK * 3)  # let any in-flight pump thread finish
    settled = executor.calls
    await asyncio.sleep(TICK * 8)
    assert executor.calls == settled


@pytest.mark.parametrize(
    ("exc", "expected_substr"),
    [
        (RunNotFoundError("run-1"), "run-1"),
        (ServiceUnavailable("backend busy"), "backend busy"),
    ],
)
async def test_expected_transient_errors_are_logged_and_loop_keeps_going(
    caplog, exc, expected_substr
):
    """RunNotFoundError and transient Cloud API errors log a warning and keep polling."""
    caplog.set_level(logging.WARNING, logger=_LOGGER)
    executor = CountingExecutor(errors=[exc])

    task = bootstrap.start_queue_poller(executor, interval_seconds=TICK)
    try:
        await wait_for_calls(executor, 3)
    finally:
        await bootstrap.stop_queue_poller(task)

    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert expected_substr in warnings[0].getMessage()
    assert warnings[0].exc_info is not None


class _AnotherDomainError(MeridianMcpError):
    """A domain error pump() does not raise today -- the shape a future bug would take."""


@pytest.mark.parametrize(
    ("exc", "match"),
    [
        (ValueError("not a pump failure"), "not a pump failure"),
        (_AnotherDomainError("other_error", "unexpected"), "unexpected"),
    ],
)
async def test_unexpected_errors_end_the_poller_loudly(caplog, exc, match):
    """Errors outside the named retryable families terminate the poller and log ERROR."""
    caplog.set_level(logging.ERROR, logger=_LOGGER)
    executor = CountingExecutor(errors=[exc])

    task = bootstrap.start_queue_poller(executor, interval_seconds=TICK)
    with pytest.raises(type(exc), match=match):
        await asyncio.wait_for(task, timeout=2)
    await asyncio.sleep(0)  # let the done-callback run

    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1
    assert "poller" in errors[0].getMessage()
