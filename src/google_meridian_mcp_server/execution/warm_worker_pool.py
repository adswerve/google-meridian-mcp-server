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
from google_meridian_mcp_server.execution.base_subprocess import BaseSubprocessExecutor

log = logging.getLogger(__name__)

DEFAULT_WORKDIR_ROOT = "/tmp/mmm-analysis"
_LOG_TAIL = 4096


@dataclass
class WorkerSlot:
    process: asyncio.subprocess.Process
    log_path: Path
    boot_future: asyncio.Future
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
        self.total_spawns = 0

    def start_prewarm(self) -> None:
        if not self._prewarm:
            return
        asyncio.create_task(self._prewarm_task())

    async def _prewarm_task(self) -> None:
        async with self._cond:
            if len(self._slots) >= self._pool_size:
                return
            slot = await self._spawn_slot_locked()
            self._idle_slots.append(slot)
            self._cond.notify()

    async def _spawn_slot_locked(self) -> WorkerSlot:
        self._root.mkdir(parents=True, exist_ok=True)
        log_id = uuid.uuid4().hex
        logp = self._root / f"worker-{log_id}.log"
        log_file = open(logp, "w")

        proc = await asyncio.create_subprocess_exec(
            *self.worker_argv("analysis-pool", str(logp)),
            env=self.child_env(None),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=log_file,
            start_new_session=True,
        )

        self.total_spawns += 1
        boot_future = asyncio.Future()
        slot = WorkerSlot(process=proc, log_path=logp, boot_future=boot_future)
        self._slots.append(slot)

        asyncio.create_task(self._boot_slot(slot, log_file))
        return slot

    async def _boot_slot(self, slot: WorkerSlot, log_file) -> None:
        try:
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
            slot.boot_future.set_result(None)
            log_file.close()
        except Exception as e:
            if not slot.boot_future.done():
                if isinstance(e, asyncio.TimeoutError):
                    slot.boot_future.set_exception(
                        WorkerTimeoutError(f"exceeded {self._run_timeout}s during boot")
                    )
                else:
                    slot.boot_future.set_exception(e)
            slot.boot_future.exception()
            log_file.close()
            self.kill_group(slot.process.pid)
            async with self._cond:
                if slot in self._slots:
                    self._slots.remove(slot)
                if slot in self._idle_slots:
                    self._idle_slots.remove(slot)
                self._cond.notify_all()

    async def run(
        self,
        operation: str,
        model_id: str,
        params: dict[str, Any],
        *,
        catalog_entry=None,
    ) -> dict[str, Any]:
        slot = None
        async with self._cond:
            while True:
                for s in self._idle_slots:
                    if model_id in s.loaded_models:
                        slot = s
                        break
                if slot:
                    self._idle_slots.remove(slot)
                    break

                if self._idle_slots:
                    slot = self._idle_slots.pop()
                    break

                if len(self._slots) < self._pool_size:
                    slot = await self._spawn_slot_locked()
                    break

                await self._cond.wait()

        try:
            await slot.boot_future
        except Exception as e:
            if isinstance(e, asyncio.TimeoutError):
                raise WorkerTimeoutError(
                    f"exceeded {self._run_timeout}s during boot"
                ) from e
            elif isinstance(e, WorkerFailedError):
                raise
            else:
                raise WorkerFailedError(f"failed to boot: {e}") from e

        workdir = Path(tempfile.mkdtemp(dir=self._root))
        req = workdir / "req.json"
        resp = workdir / "resp.json"
        keep = False

        try:
            req.write_text(
                json.dumps(
                    {"operation": operation, "model_id": model_id, "params": params}
                ),
                encoding="utf-8",
            )

            slot.process.stdin.write(
                json.dumps({"req": str(req), "resp": str(resp)}).encode("utf-8") + b"\n"
            )
            await slot.process.stdin.drain()

            try:
                line = await asyncio.wait_for(
                    slot.process.stdout.readline(), timeout=self._run_timeout
                )
            except asyncio.TimeoutError:
                await self._discard_slot(slot, clean=False)
                keep = True
                log.warning(
                    "analysis worker timed out after %ss; log tail:\n%s",
                    self._run_timeout,
                    self._tail(slot.log_path),
                )
                raise WorkerTimeoutError(f"exceeded {self._run_timeout}s") from None

            if not line:
                await self._discard_slot(slot, clean=False)
                keep = True
                rc = slot.process.returncode
                log.warning(
                    "analysis worker exited without response (exit %s); log tail:\n%s",
                    rc,
                    self._tail(slot.log_path),
                )
                raise WorkerFailedError("worker exited without response")

            payload = json.loads(line)
            if not payload.get("ok"):
                await self._discard_slot(slot, clean=False)
                keep = True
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

                return result
            except Exception:
                if rc != 0 or keep:
                    await self._discard_slot(slot, clean=False)
                else:
                    await self._return_slot(slot)
                raise
        finally:
            if not keep:
                shutil.rmtree(workdir, ignore_errors=True)
            else:
                # If discarding cleanly, unlink the log. If keeping, retain log.
                # Oh wait, the task brief says:
                # "On failure or timeout (when discarding a worker), retain `worker-<uuid>.log` on disk ... on clean recycle, unlink `worker-<uuid>.log`"
                pass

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
        self.kill_group(slot.process.pid)
        async with self._cond:
            if slot in self._slots:
                self._slots.remove(slot)
            if slot in self._idle_slots:
                self._idle_slots.remove(slot)
            self._cond.notify_all()
        if clean:
            slot.log_path.unlink(missing_ok=True)

    async def _return_slot(self, slot: WorkerSlot) -> None:
        async with self._cond:
            if slot in self._slots:
                self._idle_slots.append(slot)
                self._cond.notify()

    async def shutdown(self) -> None:
        async with self._cond:
            for slot in self._slots:
                self.kill_group(slot.process.pid)
            self._slots.clear()
            self._idle_slots.clear()
            self._cond.notify_all()

    @staticmethod
    def _tail(logp) -> str:
        with contextlib.suppress(Exception):
            with open(logp, "rb") as f:
                size = f.seek(0, os.SEEK_END)
                f.seek(-min(_LOG_TAIL, size), os.SEEK_END)
                return f.read().decode("utf-8", "replace")
        return ""
