"""Warm analysis worker pool with bounded concurrency, affinity, and resilience."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import shutil
import tempfile
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from google_meridian_mcp_server.domain.errors import (
    MeridianMcpError,
    WorkerFailedError,
    WorkerTimeoutError,
)
from google_meridian_mcp_server.domain.models import (
    ModelCatalogEntry,
    serialize_catalog_entry,
)
from google_meridian_mcp_server.execution.base_subprocess import BaseSubprocessExecutor

log = logging.getLogger(__name__)

DEFAULT_WORKDIR_ROOT = "/tmp/mmm-analysis"
_LOG_TAIL = 4096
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

        self._cond = asyncio.Condition()
        self._slots: list[WorkerSlot] = []
        self._idle_slots: list[WorkerSlot] = []
        self._closed = False
        self._prewarm_task_handle: asyncio.Task[None] | None = None
        self._pending_spawns: set[asyncio.Task[asyncio.subprocess.Process]] = set()
        self._boot_tasks: set[asyncio.Task[None]] = set()
        self._cleanup_tasks: set[asyncio.Task[None]] = set()
        self.total_spawns = 0

    def start_prewarm(self) -> None:
        if not self._prewarm or self._closed:
            return
        if (
            self._prewarm_task_handle is not None
            and not self._prewarm_task_handle.done()
        ):
            return
        self._prewarm_task_handle = asyncio.create_task(self._prewarm_task())

    async def _prewarm_task(self) -> None:
        try:
            async with self._cond:
                if self._closed or len(self._slots) >= self._pool_size:
                    return
                slot = await self._spawn_slot_locked()
                if self._closed:
                    self._schedule_discard(slot, clean=True)
                    return
                self._idle_slots.append(slot)
                self._cond.notify()
        except asyncio.CancelledError:
            raise
        except Exception:
            log.warning("analysis worker pre-warm failed", exc_info=True)

    async def _spawn_slot_locked(self) -> WorkerSlot:
        log_file = None
        logp: Path | None = None
        try:
            self._root.mkdir(parents=True, exist_ok=True)
            log_id = uuid.uuid4().hex
            logp = self._root / f"worker-{log_id}.log"
            log_file = open(logp, "w")  # noqa: SIM115

            spawn_task = asyncio.ensure_future(
                asyncio.create_subprocess_exec(
                    *self.worker_argv("analysis-pool", str(logp)),
                    env=self.child_env(None),
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=log_file,
                    start_new_session=True,
                )
            )
            self._pending_spawns.add(spawn_task)
            spawn_task.add_done_callback(self._pending_spawns.discard)
            try:
                proc = await asyncio.shield(spawn_task)
            except asyncio.CancelledError:
                spawn_task.add_done_callback(
                    lambda t: self._on_spawn_after_cancel(t, logp, log_file)
                )
                raise
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - translate spawn/setup failures
            if log_file is not None:
                log_file.close()
            if logp is not None:
                logp.unlink(missing_ok=True)
            raise WorkerFailedError(f"failed to spawn worker: {exc}") from exc

        # Child inherited stderr fd on fork+exec; close parent handle immediately.
        log_file.close()

        self.total_spawns += 1
        boot_future: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        slot = WorkerSlot(process=proc, log_path=logp, boot_future=boot_future)
        self._slots.append(slot)

        boot_task = asyncio.create_task(self._boot_slot(slot))
        slot.boot_task = boot_task
        self._boot_tasks.add(boot_task)
        boot_task.add_done_callback(self._boot_tasks.discard)
        return slot

    def _on_spawn_after_cancel(
        self,
        spawn_task: asyncio.Task[asyncio.subprocess.Process],
        logp: Path | None,
        log_file,
    ) -> None:
        proc = None
        if not spawn_task.cancelled() and spawn_task.exception() is None:
            proc = spawn_task.result()
        task = asyncio.ensure_future(self._deferred_teardown(proc, logp, log_file))
        self._cleanup_tasks.add(task)
        task.add_done_callback(self._cleanup_tasks.discard)

    async def _deferred_teardown(
        self,
        proc: asyncio.subprocess.Process | None,
        logp: Path | None,
        log_file,
    ) -> None:
        try:
            if proc is not None:
                self.kill_group(proc.pid)
                with contextlib.suppress(Exception):
                    await proc.wait()
        finally:
            if log_file is not None:
                log_file.close()
            if logp is not None:
                logp.unlink(missing_ok=True)

    def _schedule_discard(self, slot: WorkerSlot, *, clean: bool = False) -> None:
        task = asyncio.ensure_future(self._discard_slot(slot, clean=clean))
        self._cleanup_tasks.add(task)
        task.add_done_callback(self._cleanup_tasks.discard)

    def _schedule_return(self, slot: WorkerSlot) -> None:
        task = asyncio.ensure_future(self._return_slot(slot))
        self._cleanup_tasks.add(task)
        task.add_done_callback(self._cleanup_tasks.discard)

    async def _boot_slot(self, slot: WorkerSlot) -> None:
        try:
            assert slot.process.stdout is not None
            line = await asyncio.wait_for(
                slot.process.stdout.readline(), timeout=self._run_timeout
            )
            if not line:
                rc = await slot.process.wait()
                raise WorkerFailedError(f"worker exited during boot with code {rc}")

            payload = json.loads(line)
            if not payload.get("ready"):
                raise WorkerFailedError(f"worker failed to send ready, got: {payload}")

            slot.pid = payload["pid"]
            slot.rss_mib = payload["rss_mib"]
            if not slot.boot_future.done():
                slot.boot_future.set_result(None)
        except asyncio.CancelledError:
            self.kill_group(slot.process.pid)
            with contextlib.suppress(Exception):
                await slot.process.wait()
            async with self._cond:
                if slot in self._slots:
                    self._slots.remove(slot)
                if slot in self._idle_slots:
                    self._idle_slots.remove(slot)
                self._cond.notify_all()
            if not slot.boot_future.done():
                slot.boot_future.cancel()
            raise
        except Exception as e:  # noqa: BLE001
            self.kill_group(slot.process.pid)
            with contextlib.suppress(Exception):
                await slot.process.wait()
            err: Exception = (
                WorkerTimeoutError(f"exceeded {self._run_timeout}s during boot")
                if isinstance(e, asyncio.TimeoutError)
                else e
            )
            log.warning(
                "analysis worker failed during boot (%s); log tail:\n%s",
                err,
                self._tail(slot.log_path),
            )
            async with self._cond:
                if slot in self._slots:
                    self._slots.remove(slot)
                if slot in self._idle_slots:
                    self._idle_slots.remove(slot)
                self._cond.notify_all()
            if not slot.boot_future.done():
                slot.boot_future.set_exception(err)
            with contextlib.suppress(asyncio.CancelledError):
                slot.boot_future.exception()

    async def _acquire_slot(self, model_id: str) -> tuple[WorkerSlot, bool]:
        dead_slots: list[WorkerSlot] = []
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

                    for s in self._idle_slots:
                        if model_id in s.loaded_models:
                            self._idle_slots.remove(s)
                            return s, True

                    if self._idle_slots:
                        return self._idle_slots.pop(), True

                    if len(self._slots) < self._pool_size:
                        slot = await self._spawn_slot_locked()
                        return slot, False

                    await self._cond.wait()
        finally:
            for s in dead_slots:
                self._schedule_discard(s, clean=False)

    async def _await_boot(self, slot: WorkerSlot) -> None:
        try:
            await asyncio.shield(slot.boot_future)
        except asyncio.CancelledError:
            if slot.boot_task is not None and not slot.boot_task.done():
                slot.boot_task.cancel()
            raise
        except WorkerTimeoutError:
            raise
        except WorkerFailedError:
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
            workdir = Path(tempfile.mkdtemp(dir=self._root))
            req = workdir / "req.json"
            resp = workdir / "resp.json"

            req_data: dict[str, Any] = {
                "operation": operation,
                "model_id": model_id,
                "params": params,
            }
            if catalog_entry is not None:
                req_data["catalog_entry"] = serialize_catalog_entry(catalog_entry)
            req.write_text(json.dumps(req_data), encoding="utf-8")

            assert slot.process.stdin is not None
            assert slot.process.stdout is not None

            sent_to_worker = True
            try:
                slot.process.stdin.write(
                    json.dumps({"req": str(req), "resp": str(resp)}).encode("utf-8")
                    + b"\n"
                )
                await slot.process.stdin.drain()
            except (BrokenPipeError, ConnectionResetError):
                will_retry = from_idle and allow_dead_idle_retry
                if not will_retry:
                    keep = True
                await self._discard_slot(slot, clean=False)
                slot_settled = True
                if will_retry:
                    raise _DeadIdleWorkerError() from None
                raise WorkerFailedError("worker stdin closed unexpectedly") from None
            except asyncio.CancelledError:
                keep = True
                await self._discard_slot(slot, clean=False)
                slot_settled = True
                raise

            try:
                line = await asyncio.wait_for(
                    slot.process.stdout.readline(), timeout=self._run_timeout
                )
            except asyncio.TimeoutError:
                keep = True
                await self._discard_slot(slot, clean=False)
                slot_settled = True
                log.warning(
                    "analysis worker timed out after %ss; log tail:\n%s",
                    self._run_timeout,
                    self._tail(slot.log_path),
                )
                raise WorkerTimeoutError(f"exceeded {self._run_timeout}s") from None
            except asyncio.CancelledError:
                keep = True
                await self._discard_slot(slot, clean=False)
                slot_settled = True
                raise

            if not line:
                keep = True
                await self._discard_slot(slot, clean=False)
                slot_settled = True
                rc = slot.process.returncode
                log.warning(
                    "analysis worker exited without response (exit %s); log tail:\n%s",
                    rc,
                    self._tail(slot.log_path),
                )
                raise WorkerFailedError("worker exited without response")

            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                keep = True
                await self._discard_slot(slot, clean=False)
                slot_settled = True
                log.warning(
                    "analysis worker produced malformed stdout; log tail:\n%s",
                    self._tail(slot.log_path),
                )
                raise WorkerFailedError("malformed response overhead") from None

            if not payload.get("ok"):
                keep = True
                await self._discard_slot(slot, clean=False)
                slot_settled = True
                rc = payload.get("rc", "unknown")
                log.warning(
                    "analysis worker produced malformed response overhead (exit %s); log tail:\n%s",
                    rc,
                    self._tail(slot.log_path),
                )
                raise WorkerFailedError("malformed response overhead")

            rc = payload.get("rc", 0)

            try:
                try:
                    result, keep = self._decode(rc, resp, slot.log_path)
                except WorkerFailedError:
                    keep = True
                    raise
                except MeridianMcpError:
                    if rc != 0:
                        keep = True
                    raise

                slot.calls_served += 1
                slot.rss_mib = payload.get("rss_mib", 0)
                slot.loaded_models = set(payload.get("models", []))

                if (
                    rc != 0
                    or slot.calls_served >= self._max_calls
                    or slot.rss_mib >= self._max_rss_mib
                ):
                    clean_recycle = rc == 0 and not keep
                    await self._discard_slot(slot, clean=clean_recycle)
                else:
                    await self._return_slot(slot)
                slot_settled = True

                return result
            except Exception:
                if not slot_settled:
                    if rc != 0 or keep:
                        await self._discard_slot(slot, clean=False)
                    else:
                        slot.calls_served += 1
                        slot.rss_mib = payload.get("rss_mib", 0)
                        slot.loaded_models = set(payload.get("models", []))
                        if (
                            slot.calls_served >= self._max_calls
                            or slot.rss_mib >= self._max_rss_mib
                        ):
                            await self._discard_slot(slot, clean=True)
                        else:
                            await self._return_slot(slot)
                    slot_settled = True
                raise
        finally:
            if not slot_settled:
                if (
                    not sent_to_worker
                    and slot.process.returncode is None
                    and not self._closed
                ):
                    self._schedule_return(slot)
                else:
                    self._schedule_discard(slot, clean=False)
            if not keep and workdir is not None:
                shutil.rmtree(workdir, ignore_errors=True)

    def _decode(self, rc, resp, logp):
        if not resp.exists():
            log.warning(
                "analysis worker produced no response (exit %s); log tail:\n%s",
                rc,
                self._tail(logp),
            )
            raise WorkerFailedError(f"no response (exit {rc})")
        try:
            payload = json.loads(resp.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            log.warning(
                "analysis worker produced bad response (exit %s); log tail:\n%s",
                rc,
                self._tail(logp),
            )
            raise WorkerFailedError(f"bad response (exit {rc})") from None
        if payload.get("ok"):
            return payload["result"], False
        if "error" in payload:
            raise MeridianMcpError.from_payload(payload["error"])
        log.warning(
            "analysis worker produced malformed response (exit %s); log tail:\n%s",
            rc,
            self._tail(logp),
        )
        raise WorkerFailedError(f"malformed response (exit {rc})")

    async def _discard_slot(self, slot: WorkerSlot, clean: bool = False) -> None:
        try:
            if slot.boot_task is not None and not slot.boot_task.done():
                slot.boot_task.cancel()
            self.kill_group(slot.process.pid)
            with contextlib.suppress(Exception):
                await slot.process.wait()
        finally:
            async with self._cond:
                if slot in self._slots:
                    self._slots.remove(slot)
                if slot in self._idle_slots:
                    self._idle_slots.remove(slot)
                self._cond.notify_all()
            if clean:
                slot.log_path.unlink(missing_ok=True)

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

    async def shutdown(self) -> None:
        self._closed = True

        # 1. Cancel pre-warm task if running.
        if self._prewarm_task_handle is not None:
            if not self._prewarm_task_handle.done():
                self._prewarm_task_handle.cancel()
            with contextlib.suppress(BaseException):
                await self._prewarm_task_handle
            self._prewarm_task_handle = None

        # 2. Cancel any pending spawns outside _cond to avoid deadlocking with
        #    a caller that holds _cond while awaiting a shielded spawn.
        for t in list(self._pending_spawns):
            if not t.done():
                t.cancel()
        if self._pending_spawns:
            await asyncio.gather(*list(self._pending_spawns), return_exceptions=True)

        # 3. Cancel any in-flight boot tasks.
        for t in list(self._boot_tasks):
            if not t.done():
                t.cancel()
        if self._boot_tasks:
            await asyncio.gather(*list(self._boot_tasks), return_exceptions=True)

        # 4. Snapshot and clear active/idle slots and wake condition waiters.
        async with self._cond:
            idle_slots = list(self._idle_slots)
            all_slots = list(self._slots)
            self._idle_slots.clear()
            self._slots.clear()
            self._cond.notify_all()

        # 5. Gracefully close stdin on idle workers and wait up to 2 s.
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
        remaining = [s for s in all_slots if s.process.returncode is None]
        for slot in remaining:
            self.kill_group(slot.process.pid)
        if remaining:
            await asyncio.gather(
                *(s.process.wait() for s in remaining),
                return_exceptions=True,
            )

        # 7. Drain pending spawns and deferred cleanup tasks until empty.
        for _ in range(100):
            for t in list(self._pending_spawns):
                if not t.done():
                    t.cancel()
            if self._pending_spawns:
                await asyncio.gather(
                    *list(self._pending_spawns), return_exceptions=True
                )
            if self._cleanup_tasks:
                await asyncio.gather(*list(self._cleanup_tasks), return_exceptions=True)
            await asyncio.sleep(0)
            if not self._pending_spawns and not self._cleanup_tasks:
                break
        else:
            log.warning(
                "shutdown: drain loop hit its iteration cap with %d pending "
                "spawn(s) and %d cleanup task(s) still outstanding",
                len(self._pending_spawns),
                len(self._cleanup_tasks),
            )

        # 8. Final pass for any slot that raced into _slots mid-drain.
        async with self._cond:
            stragglers = list(self._slots)
            self._slots.clear()
            self._idle_slots.clear()
            self._cond.notify_all()
        for slot in stragglers:
            self.kill_group(slot.process.pid)
        if stragglers:
            await asyncio.gather(
                *(s.process.wait() for s in stragglers),
                return_exceptions=True,
            )

    @staticmethod
    def _tail(logp) -> str:
        with contextlib.suppress(Exception):
            with open(logp, "rb") as f:
                size = f.seek(0, os.SEEK_END)
                f.seek(-min(_LOG_TAIL, size), os.SEEK_END)
                return f.read().decode("utf-8", "replace")
        return ""
