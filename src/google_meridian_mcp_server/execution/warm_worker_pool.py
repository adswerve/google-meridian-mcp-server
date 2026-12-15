"""Warm analysis worker pool with bounded concurrency, affinity, and resilience."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any

import orjson

from google_meridian_mcp_server.domain.errors import (
    MeridianMcpError,
    WorkerFailedError,
    WorkerTimeoutError,
)
from google_meridian_mcp_server.domain.models import (
    ModelCatalogEntry,
    serialize_catalog_entry,
)
from google_meridian_mcp_server.execution.base_subprocess import (
    DEFAULT_WORKDIR_ROOT,
    BaseSubprocessExecutor,
    orjson_dumps_bytes,
    orjson_loads_bytes,
)
from google_meridian_mcp_server.execution.worker_process import WorkerProcessHandle

log = logging.getLogger(__name__)

_IDLE_SHUTDOWN_GRACE_SECONDS = 2.0


class _DeadIdleWorkerError(Exception):
    """Internal signal that an idle worker died before accepting a request."""


@dataclass
class WorkerSlot:
    process: asyncio.subprocess.Process
    log_path: Path
    boot_future: asyncio.Future[None]
    boot_task: asyncio.Task[None] | None = None
    pid: int = 0
    calls_served: int = 0
    rss_mib: int = 0
    loaded_models: set[str] = field(default_factory=set)


def _open_worker_log_sync(root: Path) -> tuple[Path, IO[Any]]:
    root.mkdir(parents=True, exist_ok=True)
    logp = root / f"worker-{uuid.uuid4().hex}.log"
    return logp, open(logp, "w")  # noqa: SIM115


def _close_and_unlink_log(log_file: IO[Any], logp: Path) -> None:
    log_file.close()
    logp.unlink(missing_ok=True)


class WarmWorkerPool(BaseSubprocessExecutor):
    def __init__(
        self,
        *,
        run_timeout: float,
        pool_size: int = 2,
        max_calls: int = 100,
        max_rss_mib: int = 2048,
        prewarm: bool = True,
        workdir_root: str | Path = DEFAULT_WORKDIR_ROOT,
        worker_argv_prefix: list[str] | None = None,
        env_base: dict[str, str] | None = None,
    ):
        super().__init__(worker_argv_prefix=worker_argv_prefix, env_base=env_base)
        self._run_timeout = run_timeout
        self._pool_size = pool_size
        self._max_calls = max_calls
        self._max_rss_mib = max_rss_mib
        self._prewarm = prewarm
        self._root = Path(workdir_root)

        self._handle = WorkerProcessHandle()
        self._cond = asyncio.Condition()
        self._slots: list[WorkerSlot] = []
        self._idle_slots: list[WorkerSlot] = []
        self._reserved_slots = 0
        self._closed = False
        self._prewarm_tasks: set[asyncio.Task[None]] = set()
        self._pending_log_opens: set[asyncio.Task[tuple[Path, IO[Any]]]] = set()
        self._boot_tasks: set[asyncio.Task[None]] = set()
        self.total_spawns = 0

    @property
    def _pending_spawns(self) -> set[asyncio.Task[asyncio.subprocess.Process]]:
        return self._handle.pending_spawns

    @property
    def _cleanup_tasks(self) -> set[asyncio.Task[Any]]:
        return self._handle.cleanup_tasks

    def start_prewarm(self) -> None:
        if not self._prewarm or self._closed:
            return
        active = sum(1 for t in self._prewarm_tasks if not t.done())
        needed = self._pool_size - (len(self._slots) + self._reserved_slots + active)
        for _ in range(max(0, needed)):
            task = asyncio.create_task(self._prewarm_slot_task())
            self._prewarm_tasks.add(task)
            task.add_done_callback(self._prewarm_tasks.discard)

    async def _prewarm_slot_task(self) -> None:
        try:
            async with self._cond:
                if (
                    self._closed
                    or len(self._slots) + self._reserved_slots >= self._pool_size
                ):
                    return
                self._reserved_slots += 1
            await self._spawn_reserved_slot(add_to_idle=True)
        except asyncio.CancelledError:
            raise
        except Exception:
            log.warning("analysis worker pre-warm failed", exc_info=True)

    async def _release_reservation(self) -> None:
        async with self._cond:
            self._reserved_slots -= 1
            self._cond.notify_all()

    def _on_log_open_after_cancel(
        self, log_task: asyncio.Task[tuple[Path, IO[Any]]]
    ) -> None:
        if not log_task.cancelled() and log_task.exception() is None:
            logp, log_file = log_task.result()
            self._handle.track_cleanup(
                asyncio.to_thread(_close_and_unlink_log, log_file, logp)
            )

    async def _spawn_slot_unlocked(self) -> WorkerSlot | None:
        if self._closed:
            return None
        log_file: IO[Any] | None = None
        logp: Path | None = None
        handed_off = False
        try:
            log_task: asyncio.Task[tuple[Path, IO[Any]]] = asyncio.ensure_future(
                asyncio.to_thread(_open_worker_log_sync, self._root)
            )
            self._pending_log_opens.add(log_task)
            log_task.add_done_callback(self._pending_log_opens.discard)
            try:
                logp, log_file = await asyncio.shield(log_task)
            except asyncio.CancelledError:
                handed_off = True
                log_task.add_done_callback(self._on_log_open_after_cancel)
                raise

            if self._closed:
                handed_off = True
                cleanup_task = self._handle.track_cleanup(
                    asyncio.to_thread(_close_and_unlink_log, log_file, logp)
                )
                await asyncio.shield(cleanup_task)
                return None

            captured_log_file = log_file
            captured_logp = logp
            try:
                proc = await self._handle.spawn(
                    self.worker_argv("analysis-pool", str(logp)),
                    self.child_env(None),
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=log_file,
                    on_cancel_cleanup=lambda: _close_and_unlink_log(
                        captured_log_file, captured_logp
                    ),
                )
            except asyncio.CancelledError:
                handed_off = True
                raise
        except asyncio.CancelledError:
            if not handed_off and log_file is not None and logp is not None:
                self._handle.track_cleanup(
                    asyncio.to_thread(_close_and_unlink_log, log_file, logp)
                )
            raise
        except Exception as exc:  # noqa: BLE001 - translate spawn/setup failures
            if log_file is not None and logp is not None:
                await asyncio.to_thread(_close_and_unlink_log, log_file, logp)
            elif log_file is not None:
                log_file.close()
            elif logp is not None:
                logp.unlink(missing_ok=True)
            raise WorkerFailedError(f"failed to spawn worker: {exc}") from exc

        # Child inherited stderr fd on fork+exec; close parent handle immediately.
        log_file.close()

        boot_future: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        return WorkerSlot(process=proc, log_path=logp, boot_future=boot_future)

    async def _spawn_reserved_slot(
        self, *, add_to_idle: bool = False
    ) -> WorkerSlot | None:
        """Spawn a worker outside ``self._cond`` for an already-reserved slot.

        Caller MUST have incremented ``self._reserved_slots`` under ``self._cond``.
        Always releases ``_reserved_slots`` and notifies waiters on failure,
        cancellation, or concurrent shutdown.
        """
        slot: WorkerSlot | None = None
        registered = False
        reservation_released = False
        discard_task: asyncio.Task[None] | None = None
        try:
            slot = await self._spawn_slot_unlocked()
            if slot is None:
                return None
            async with self._cond:
                self._reserved_slots -= 1
                reservation_released = True
                if self._closed:
                    # Track discard BEFORE releasing _cond so shutdown()'s drain loop
                    # is guaranteed to observe it after _reserved_slots drops to 0.
                    discard_task = self._handle.track_cleanup(
                        self._discard_slot(slot, clean=True)
                    )
                    self._cond.notify_all()
                else:
                    self.total_spawns += 1
                    self._slots.append(slot)
                    boot_task = asyncio.create_task(self._boot_slot(slot))
                    slot.boot_task = boot_task
                    self._boot_tasks.add(boot_task)
                    boot_task.add_done_callback(self._boot_tasks.discard)
                    registered = True
                    if add_to_idle:
                        self._idle_slots.append(slot)
                        self._cond.notify()
            if discard_task is not None:
                await asyncio.shield(discard_task)
                return None
            return slot
        finally:
            if slot is not None and not registered and discard_task is None:
                self._handle.track_cleanup(self._discard_slot(slot, clean=True))
            if not reservation_released:
                rel_task = self._handle.track_cleanup(self._release_reservation())
                await asyncio.shield(rel_task)

    async def _kill_and_remove_slot(self, slot: WorkerSlot) -> None:
        try:
            await self._handle.terminate(slot.process, graceful_timeout=0.0)
        finally:
            async with self._cond:
                if slot in self._slots:
                    self._slots.remove(slot)
                if slot in self._idle_slots:
                    self._idle_slots.remove(slot)
                self._cond.notify_all()

    async def _boot_slot(self, slot: WorkerSlot) -> None:
        try:
            assert slot.process.stdout is not None
            line = await asyncio.wait_for(
                slot.process.stdout.readline(), timeout=self._run_timeout
            )
            if not line:
                rc = await slot.process.wait()
                raise WorkerFailedError(f"worker exited during boot with code {rc}")

            payload = orjson_loads_bytes(line)
            if not isinstance(payload, dict) or not payload.get("ready"):
                raise WorkerFailedError(f"worker failed to send ready, got: {payload}")

            slot.pid = payload["pid"]
            slot.rss_mib = payload["rss_mib"]
            if not slot.boot_future.done():
                slot.boot_future.set_result(None)
        except asyncio.CancelledError:
            await self._kill_and_remove_slot(slot)
            if not slot.boot_future.done():
                slot.boot_future.cancel()
            raise
        except Exception as e:  # noqa: BLE001
            await self._kill_and_remove_slot(slot)
            err: Exception = (
                WorkerTimeoutError(f"exceeded {self._run_timeout}s during boot")
                if isinstance(e, asyncio.TimeoutError)
                else e
            )
            log.warning(
                "analysis worker failed during boot (%s); log tail:\n%s",
                err,
                await self._handle.tail_log_async(slot.log_path),
            )
            if not slot.boot_future.done():
                slot.boot_future.set_exception(err)
            with contextlib.suppress(asyncio.CancelledError):
                slot.boot_future.exception()

    async def _acquire_slot(self, model_id: str) -> tuple[WorkerSlot, bool]:
        dead_slots: list[WorkerSlot] = []
        should_spawn = False
        try:
            async with self._cond:
                while True:
                    if self._closed:
                        raise WorkerFailedError("worker pool is shut down")

                    alive_idle: list[WorkerSlot] = []
                    for s in self._idle_slots:
                        if s.process.returncode is not None:
                            dead_slots.append(s)
                            if s in self._slots:
                                self._slots.remove(s)
                        else:
                            alive_idle.append(s)
                    self._idle_slots = alive_idle

                    # 1. Affinity hit: idle worker already holding model_id.
                    for s in self._idle_slots:
                        if model_id in s.loaded_models:
                            self._idle_slots.remove(s)
                            return s, True

                    # 2. Spare capacity: reserve and spawn outside self._cond.
                    if len(self._slots) + self._reserved_slots < self._pool_size:
                        self._reserved_slots += 1
                        should_spawn = True
                        break

                    # 3. Least-loaded idle slot (prevents LIFO concentration).
                    if self._idle_slots:
                        slot = min(self._idle_slots, key=lambda s: len(s.loaded_models))
                        self._idle_slots.remove(slot)
                        return slot, True

                    # 4. Wait for a slot to return or capacity to free up.
                    await self._cond.wait()
        finally:
            for s in dead_slots:
                self._handle.track_cleanup(self._discard_slot(s, clean=False))

        assert should_spawn
        slot = await self._spawn_reserved_slot(add_to_idle=False)
        if slot is None:
            raise WorkerFailedError("worker pool is shut down")
        return slot, False

    async def _await_boot(self, slot: WorkerSlot) -> None:
        try:
            await asyncio.shield(slot.boot_future)
        except asyncio.CancelledError:
            if slot.boot_task is not None and not slot.boot_task.done():
                slot.boot_task.cancel()
            raise
        except (WorkerTimeoutError, WorkerFailedError):
            raise
        except asyncio.TimeoutError as e:
            raise WorkerTimeoutError(
                f"exceeded {self._run_timeout}s during boot"
            ) from e
        except Exception as e:
            raise WorkerFailedError(f"failed to boot: {e}") from e

    async def run(
        self,
        operation: str,
        model_id: str,
        params: dict[str, Any],
        *,
        catalog_entry: ModelCatalogEntry | None = None,
    ) -> dict[str, Any]:
        retried_dead_idle = False
        while True:
            slot, from_idle = await self._acquire_slot(model_id)
            try:
                await self._await_boot(slot)
            except asyncio.CancelledError:
                await self._discard_slot(slot, clean=False)
                raise

            if from_idle and slot.process.returncode is not None:
                await self._discard_slot(slot, clean=False)
                if not retried_dead_idle:
                    retried_dead_idle = True
                    continue
                raise WorkerFailedError("idle worker died before request")

            try:
                return await self._execute_on_slot(
                    slot,
                    operation,
                    model_id,
                    params,
                    catalog_entry=catalog_entry,
                    from_idle=from_idle,
                    allow_dead_idle_retry=not retried_dead_idle,
                )
            except _DeadIdleWorkerError:
                retried_dead_idle = True
                continue

    async def _execute_on_slot(
        self,
        slot: WorkerSlot,
        operation: str,
        model_id: str,
        params: dict[str, Any],
        *,
        catalog_entry: ModelCatalogEntry | None,
        from_idle: bool,
        allow_dead_idle_retry: bool,
    ) -> dict[str, Any]:
        workdir: Path | None = None
        keep = False
        slot_settled = False
        sent_to_worker = False

        try:
            req_data: dict[str, Any] = {
                "operation": operation,
                "model_id": model_id,
                "params": params,
            }
            if catalog_entry is not None:
                req_data["catalog_entry"] = serialize_catalog_entry(catalog_entry)
            workdir, req, resp = await self._handle.prepare_request_dir(
                self._root, req_data
            )

            assert slot.process.stdin is not None
            assert slot.process.stdout is not None

            async def fail_slot(
                log_msg: str | None = None,
                *log_args: Any,
                retain_workdir: bool = True,
            ) -> None:
                nonlocal keep, slot_settled
                if retain_workdir:
                    keep = True
                await self._discard_slot(slot, clean=False)
                slot_settled = True
                if log_msg is not None:
                    log.warning(
                        f"{log_msg}; log tail:\n%s",
                        *log_args,
                        await self._handle.tail_log_async(slot.log_path),
                    )

            sent_to_worker = True
            try:
                slot.process.stdin.write(
                    orjson_dumps_bytes({"req": str(req), "resp": str(resp)}) + b"\n"
                )
                await slot.process.stdin.drain()
                line = await asyncio.wait_for(
                    slot.process.stdout.readline(), timeout=self._run_timeout
                )
            except (BrokenPipeError, ConnectionResetError):
                will_retry = from_idle and allow_dead_idle_retry
                await fail_slot(retain_workdir=not will_retry)
                if will_retry:
                    raise _DeadIdleWorkerError() from None
                raise WorkerFailedError("worker stdin closed unexpectedly") from None
            except asyncio.TimeoutError:
                await fail_slot(
                    "analysis worker timed out after %ss", self._run_timeout
                )
                raise WorkerTimeoutError(f"exceeded {self._run_timeout}s") from None
            except asyncio.CancelledError:
                await fail_slot()
                raise

            if not line:
                await fail_slot()
                log.warning(
                    "analysis worker exited without response (exit %s); log tail:\n%s",
                    slot.process.returncode,
                    await self._handle.tail_log_async(slot.log_path),
                )
                raise WorkerFailedError("worker exited without response")

            try:
                payload = orjson_loads_bytes(line)
            except orjson.JSONDecodeError:
                await fail_slot("analysis worker produced malformed stdout")
                raise WorkerFailedError("malformed response overhead") from None

            if not isinstance(payload, dict) or not payload.get("ok"):
                await fail_slot(
                    "analysis worker produced malformed response overhead (exit %s)",
                    payload.get("rc", "unknown")
                    if isinstance(payload, dict)
                    else "unknown",
                )
                raise WorkerFailedError("malformed response overhead")

            rc = payload.get("rc", 0)
            try:
                try:
                    return await self._handle.decode_response_async(
                        rc, resp, slot.log_path
                    )
                except WorkerFailedError:
                    keep = True
                    raise
                except MeridianMcpError:
                    if rc != 0:
                        keep = True
                    raise
            finally:
                await self._settle_slot(slot, payload, rc, keep_log_on_discard=keep)
                slot_settled = True
        finally:
            if not slot_settled:
                if (
                    not sent_to_worker
                    and slot.process.returncode is None
                    and not self._closed
                ):
                    self._handle.track_cleanup(self._return_slot(slot))
                else:
                    self._handle.track_cleanup(self._discard_slot(slot, clean=False))
            if not keep and workdir is not None:
                await self._handle.cleanup_dir_async(workdir)

    async def _settle_slot(
        self,
        slot: WorkerSlot,
        payload: dict[str, Any],
        rc: int,
        *,
        keep_log_on_discard: bool = False,
    ) -> None:
        if rc != 0 or keep_log_on_discard:
            await self._discard_slot(slot, clean=False)
            return
        slot.calls_served += 1
        slot.rss_mib = payload.get("rss_mib", 0)
        slot.loaded_models = set(payload.get("models", []))
        if slot.calls_served >= self._max_calls or slot.rss_mib >= self._max_rss_mib:
            await self._discard_slot(slot, clean=True)
        else:
            await self._return_slot(slot)

    async def _discard_slot(self, slot: WorkerSlot, clean: bool = False) -> None:
        try:
            if slot.boot_task is not None and not slot.boot_task.done():
                slot.boot_task.cancel()
            await self._kill_and_remove_slot(slot)
        finally:
            if clean:
                await asyncio.to_thread(slot.log_path.unlink, missing_ok=True)

    async def _return_slot(self, slot: WorkerSlot) -> None:
        should_discard = False
        async with self._cond:
            if not self._closed and slot in self._slots:
                self._idle_slots.append(slot)
                self._cond.notify()
            else:
                should_discard = True
        if should_discard:
            await self._discard_slot(slot, clean=True)

    async def _kill_and_reap(self, slots: list[WorkerSlot]) -> None:
        for slot in slots:
            if slot.boot_task is not None and not slot.boot_task.done():
                slot.boot_task.cancel()
        if slots:
            await asyncio.gather(
                *(
                    self._handle.terminate(s.process, graceful_timeout=0.0)
                    for s in slots
                ),
                return_exceptions=True,
            )

    async def shutdown(self) -> None:
        self._closed = True

        # 1. Cancel all pre-warm tasks.
        await self._handle.cancel_tasks(self._prewarm_tasks)

        # 2. Settle all in-flight lock-free spawns (log-open thread calls and
        #    pending subprocess spawns) until every reservation is released.
        while True:
            if self._pending_log_opens:
                await asyncio.gather(
                    *list(self._pending_log_opens), return_exceptions=True
                )
            await self._handle.cancel_tasks(self._handle.pending_spawns)
            async with self._cond:
                if self._reserved_slots == 0:
                    break
                if not self._pending_log_opens and not self._handle.pending_spawns:
                    await self._cond.wait_for(
                        lambda: (
                            self._reserved_slots == 0
                            or bool(self._pending_log_opens)
                            or bool(self._handle.pending_spawns)
                        )
                    )

        # 3. Cancel any in-flight boot tasks.
        await self._handle.cancel_tasks(self._boot_tasks)

        # 4. Snapshot and clear active/idle slots and wake condition waiters.
        async with self._cond:
            idle_slots = list(self._idle_slots)
            all_slots = list(self._slots)
            self._idle_slots.clear()
            self._slots.clear()
            self._cond.notify_all()

        # 5. Gracefully close stdin on idle workers and wait up to 2 s in parallel.
        for slot in idle_slots:
            if slot.process.stdin is not None and not slot.process.stdin.is_closing():
                with contextlib.suppress(Exception):
                    slot.process.stdin.close()
        if idle_slots:
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(
                    asyncio.gather(
                        *(s.process.wait() for s in idle_slots),
                        return_exceptions=True,
                    ),
                    timeout=_IDLE_SHUTDOWN_GRACE_SECONDS,
                )

        # 6. Force-kill and reap any remaining workers (busy or slow-to-exit idle).
        await self._kill_and_reap(
            [s for s in all_slots if s.process.returncode is None]
        )

        # 7. Drain prewarm, boot, pending spawns, reservations, and deferred cleanups.
        await self._handle.drain(
            extra_cancel_sets=(self._prewarm_tasks, self._boot_tasks),
            still_busy=lambda: (
                self._reserved_slots > 0 or bool(self._pending_log_opens)
            ),
            max_rounds=100,
            logger=log,
        )

        # 8. Final pass for any slot that raced into _slots mid-drain.
        async with self._cond:
            stragglers = list(self._slots)
            self._slots.clear()
            self._idle_slots.clear()
            self._cond.notify_all()
        await self._kill_and_reap(stragglers)
