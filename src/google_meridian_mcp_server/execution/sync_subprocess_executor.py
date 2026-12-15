"""Synchronous (await-inline) analysis runner over a throwaway worker subprocess."""

from __future__ import annotations

import asyncio
import logging
import shutil
import time
from pathlib import Path
from typing import IO, Any

from google_meridian_mcp_server.domain.errors import (
    MeridianMcpError,
    WorkerFailedError,
    WorkerTimeoutError,
)
from google_meridian_mcp_server.execution.base_subprocess import (
    DEFAULT_WORKDIR_ROOT as DEFAULT_WORKDIR_ROOT,
)
from google_meridian_mcp_server.execution.base_subprocess import (
    BaseSubprocessExecutor,
)
from google_meridian_mcp_server.execution.worker_process import WorkerProcessHandle

# F10b: retained analysis workdirs (timeout / spawn failure / non-domain rc!=0)
# and optimization worker log files accumulate unboundedly; the startup sweep
# bounds their age at 7 days. Was ANALYSIS_WORKDIR_TTL_SECONDS.
DEFAULT_WORKDIR_TTL_SECONDS = 604800

log = logging.getLogger(__name__)


def sweep_stale_entries(
    root: str | Path, ttl_seconds: float = DEFAULT_WORKDIR_TTL_SECONDS
) -> None:
    """Remove files/dirs directly under *root* whose mtime is older than *ttl_seconds*.

    F10b: retained analysis workdirs (one per timeout/spawn-failure/
    non-domain-rc!=0 run) and optimization worker log files (one per
    run, forever) otherwise accumulate unboundedly on disk. Called once at
    server startup -- NOT on every spawn -- so this is a bounded, best-effort
    hygiene pass: a missing root is a no-op, and a failure removing any single
    entry (permissions, a concurrent deletion, ...) is swallowed so it can't
    abort the sweep of the rest.
    """
    root_path = Path(root)
    if not root_path.is_dir():
        return
    cutoff = time.time() - ttl_seconds
    for entry in root_path.iterdir():
        try:
            if entry.stat().st_mtime >= cutoff:
                continue
            if entry.is_dir() and not entry.is_symlink():
                shutil.rmtree(entry, ignore_errors=True)
            else:
                entry.unlink(missing_ok=True)
        except OSError:
            log.warning(
                "sweep_stale_entries: failed to remove %s", entry, exc_info=True
            )
            continue


def _close_and_remove(log_file: IO[Any], workdir: Path) -> None:
    log_file.close()
    shutil.rmtree(workdir, ignore_errors=True)


class SyncSubprocessExecutor(BaseSubprocessExecutor):
    def __init__(
        self,
        *,
        run_timeout,
        workdir_root=DEFAULT_WORKDIR_ROOT,
        worker_argv_prefix=None,
        env_base=None,
    ):
        super().__init__(worker_argv_prefix=worker_argv_prefix, env_base=env_base)
        self._run_timeout = run_timeout
        self._root = Path(workdir_root)
        self._live: set[int] = set()
        self._handle = WorkerProcessHandle()

    @property
    def _pending_spawns(self) -> set[asyncio.Task[asyncio.subprocess.Process]]:
        return self._handle.pending_spawns

    @property
    def _cleanup_tasks(self) -> set[asyncio.Task[Any]]:
        return self._handle.cleanup_tasks

    def _kill_live(self) -> None:
        for pid in list(self._live):
            self.kill_group(pid)
        self._live.clear()

    async def run(self, operation, model_id, params) -> dict:
        proc, keep, deferred_cleanup = None, False, False
        log_file: IO[Any] | None = None
        workdir: Path | None = None
        try:
            try:
                # mkdir/mkdtemp/req serialization are inside this wrapped try:
                # ENOSPC/EMFILE/permission errors here must translate to a
                # WorkerFailedError envelope too, same as a spawn failure.
                workdir, req, resp = await self._handle.prepare_request_dir(
                    self._root,
                    {"operation": operation, "model_id": model_id, "params": params},
                )
                logp = workdir / "log"
                log_file = await asyncio.to_thread(open, logp, "w")
                captured_log_file = log_file
                captured_workdir = workdir
                try:
                    proc = await self._handle.spawn(
                        self.worker_argv("analysis", str(req), str(resp)),
                        self.child_env(None),
                        stdout=log_file,
                        stderr=log_file,
                        on_cancel_cleanup=lambda: _close_and_remove(
                            captured_log_file, captured_workdir
                        ),
                    )
                except asyncio.CancelledError:
                    # Ownership of workdir + log_file was handed to deferred teardown.
                    deferred_cleanup = True
                    raise
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - translate spawn/setup failures
                raise WorkerFailedError(f"failed to spawn worker: {exc}") from exc

            self._live.add(proc.pid)
            try:
                rc = await asyncio.wait_for(proc.wait(), timeout=self._run_timeout)
            except asyncio.TimeoutError:
                await self._handle.terminate(proc, graceful_timeout=0.0)
                keep = True
                log.warning(
                    "analysis worker timed out after %ss; log tail:\n%s",
                    self._run_timeout,
                    await self._handle.tail_log_async(logp),
                )
                raise WorkerTimeoutError(f"exceeded {self._run_timeout}s") from None
            except asyncio.CancelledError:
                await self._handle.terminate(proc, graceful_timeout=0.0)
                raise

            try:
                result = await self._handle.decode_response_async(rc, resp, logp)
            except WorkerFailedError:
                keep = True  # infra failure: retain workdir for postmortem
                raise
            except MeridianMcpError:
                # Well-formed error payload (e.g. internal_error) with rc != 0
                # -> retain workdir + log so the child-log traceback survives.
                if rc != 0:
                    keep = True
                raise
            return result
        finally:
            if proc is not None:
                self._live.discard(proc.pid)
            if not deferred_cleanup:
                if log_file is not None:
                    log_file.close()
                if not keep and workdir is not None:
                    await self._handle.cleanup_dir_async(workdir)

    async def shutdown(self) -> None:
        await self._handle.drain(
            on_round=self._kill_live,
            max_rounds=100,
            logger=log,
        )
        # D2: final kill pass over any pid that raced into _live mid-drain.
        self._kill_live()
