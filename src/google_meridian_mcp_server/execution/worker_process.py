"""Shared subprocess lifecycle and off-loop orjson IPC helper (Meridian-free)."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import shutil
import tempfile
from collections.abc import Callable, Coroutine, Iterable, Sequence
from pathlib import Path
from typing import IO, Any

from google_meridian_mcp_server.execution.base_subprocess import (
    BaseSubprocessExecutor,
    orjson_dumps_bytes,
)

log = logging.getLogger(__name__)


def _prepare_request_dir_sync(
    root: Path, payload: dict[str, Any]
) -> tuple[Path, Path, Path]:
    """Serialize ``payload`` via ``orjson`` and create a request workdir on disk."""
    # Serialize before mkdtemp so pre-send TypeError never leaves an empty temp dir.
    raw = orjson_dumps_bytes(payload)
    root.mkdir(parents=True, exist_ok=True)
    workdir = Path(tempfile.mkdtemp(dir=root))
    req = workdir / "req.json"
    resp = workdir / "resp.json"
    try:
        req.write_bytes(raw)
    except BaseException:
        shutil.rmtree(workdir, ignore_errors=True)
        raise
    return workdir, req, resp


class WorkerProcessHandle:
    """Encapsulates shielded process-group spawn, SIGKILL teardown, and off-loop orjson IPC."""

    def __init__(self) -> None:
        self.pending_spawns: set[asyncio.Task[asyncio.subprocess.Process]] = set()
        self.cleanup_tasks: set[asyncio.Task[Any]] = set()

    def track_cleanup(self, coro: Coroutine[Any, Any, None]) -> asyncio.Task[None]:
        """Schedule and track an async cleanup coroutine until completion."""
        task: asyncio.Task[None] = asyncio.ensure_future(coro)
        self.cleanup_tasks.add(task)
        task.add_done_callback(self.cleanup_tasks.discard)
        return task

    async def spawn(
        self,
        argv: Sequence[str],
        env: dict[str, str],
        *,
        stdin: int | IO[Any] | None = None,
        stdout: int | IO[Any] | None = None,
        stderr: int | IO[Any] | None = None,
        on_cancel_cleanup: Callable[[], None] | None = None,
    ) -> asyncio.subprocess.Process:
        """Spawn a worker in its own process group, shielded against caller cancellation.

        If the caller is cancelled while ``create_subprocess_exec`` is still in flight,
        the underlying spawn task resolves in the background and a deferred teardown
        kills + reaps any late-arriving subprocess before invoking ``on_cancel_cleanup``.
        """
        spawn_task: asyncio.Task[asyncio.subprocess.Process] = asyncio.ensure_future(
            asyncio.create_subprocess_exec(
                *argv,
                env=env,
                stdin=stdin,
                stdout=stdout,
                stderr=stderr,
                start_new_session=True,
            )
        )
        self.pending_spawns.add(spawn_task)
        spawn_task.add_done_callback(self.pending_spawns.discard)
        try:
            return await asyncio.shield(spawn_task)
        except asyncio.CancelledError:
            spawn_task.add_done_callback(
                lambda t: self._on_spawn_after_cancel(t, on_cancel_cleanup)
            )
            raise

    def _on_spawn_after_cancel(
        self,
        spawn_task: asyncio.Task[asyncio.subprocess.Process],
        on_cancel_cleanup: Callable[[], None] | None,
    ) -> None:
        proc: asyncio.subprocess.Process | None = None
        if not spawn_task.cancelled() and spawn_task.exception() is None:
            proc = spawn_task.result()
        self.track_cleanup(self._deferred_teardown(proc, on_cancel_cleanup))

    async def _deferred_teardown(
        self,
        proc: asyncio.subprocess.Process | None,
        on_cancel_cleanup: Callable[[], None] | None,
    ) -> None:
        try:
            if proc is not None:
                await self.terminate(proc, graceful_timeout=0.0)
        finally:
            if on_cancel_cleanup is not None:
                await asyncio.to_thread(on_cancel_cleanup)

    @staticmethod
    async def terminate(
        proc: asyncio.subprocess.Process,
        *,
        graceful_timeout: float = 1.0,
    ) -> None:
        """Terminate ``proc`` (optional graceful stdin EOF, then SIGKILL process group)."""
        if getattr(proc, "returncode", None) is not None:
            return
        stdin = getattr(proc, "stdin", None)
        try:
            if graceful_timeout > 0 and stdin is not None:
                if not stdin.is_closing():
                    with contextlib.suppress(Exception):
                        stdin.close()
                try:
                    await asyncio.wait_for(proc.wait(), timeout=graceful_timeout)
                    return
                except asyncio.TimeoutError:
                    pass
        except asyncio.CancelledError:
            BaseSubprocessExecutor.kill_group(proc.pid)
            raise
        BaseSubprocessExecutor.kill_group(proc.pid)
        with contextlib.suppress(Exception):
            await proc.wait()

    @staticmethod
    async def prepare_request_dir(
        root: Path, payload: dict[str, Any]
    ) -> tuple[Path, Path, Path]:
        """Off-loop ``mkdtemp`` + ``orjson`` request serialization."""
        return await asyncio.to_thread(_prepare_request_dir_sync, root, payload)

    @staticmethod
    async def decode_response_async(
        rc: int, resp: Path, logp: str | Path
    ) -> dict[str, Any]:
        """Off-loop ``orjson`` response decoding + typed error reconstruction."""
        return await asyncio.to_thread(
            BaseSubprocessExecutor.decode_response, rc, resp, logp
        )

    @staticmethod
    async def tail_log_async(logp: str | Path) -> str:
        """Off-loop bounded tail read of a worker log file."""
        return await asyncio.to_thread(BaseSubprocessExecutor.tail_log, logp)

    @staticmethod
    async def cleanup_dir_async(workdir: Path) -> None:
        """Off-loop best-effort removal of a request workdir."""
        await asyncio.to_thread(shutil.rmtree, workdir, ignore_errors=True)

    @staticmethod
    async def cancel_tasks(tasks: set[asyncio.Task[Any]]) -> None:
        """Cancel all unfinished tasks in ``tasks`` and await their settlement."""
        for t in list(tasks):
            if not t.done():
                t.cancel()
        if tasks:
            await asyncio.gather(*list(tasks), return_exceptions=True)

    @staticmethod
    async def drain_tasks(
        tasks: set[asyncio.Task[Any]],
        *,
        max_rounds: int = 100,
        cancel: bool = False,
        logger: logging.Logger | None = None,
    ) -> None:
        """Drain ``tasks`` across up to ``max_rounds`` event-loop turns."""
        for _ in range(max_rounds):
            if cancel:
                for t in list(tasks):
                    if not t.done():
                        t.cancel()
            if tasks:
                await asyncio.gather(*list(tasks), return_exceptions=True)
            await asyncio.sleep(0)
            if not tasks or all(t.done() for t in list(tasks)):
                return
        (logger or log).warning(
            "shutdown: drain loop hit its iteration cap (%d) with %d task(s) "
            "still outstanding",
            max_rounds,
            len(tasks),
        )

    async def drain(
        self,
        *,
        on_round: Callable[[], None] | None = None,
        extra_cancel_sets: Iterable[set[asyncio.Task[Any]]] = (),
        still_busy: Callable[[], bool] | None = None,
        max_rounds: int = 100,
        logger: logging.Logger | None = None,
    ) -> None:
        """Drain pending spawns, extra cancellable task sets, and deferred cleanups."""
        extra_sets = tuple(extra_cancel_sets)
        for _ in range(max_rounds):
            if on_round is not None:
                on_round()

            for task_set in extra_sets:
                await self.cancel_tasks(task_set)

            await self.cancel_tasks(self.pending_spawns)

            # Never cancel cleanup_tasks: they own kill+reap+rmtree teardowns.
            if self.cleanup_tasks:
                await asyncio.gather(*list(self.cleanup_tasks), return_exceptions=True)

            await asyncio.sleep(0)
            extras_empty = all(not s for s in extra_sets)
            busy = still_busy() if still_busy is not None else False
            if (
                not self.pending_spawns
                and not self.cleanup_tasks
                and extras_empty
                and not busy
            ):
                return

        (logger or log).warning(
            "shutdown: drain loop hit its iteration cap with %d pending "
            "spawn(s) and %d cleanup task(s) still outstanding",
            len(self.pending_spawns),
            len(self.cleanup_tasks),
        )
