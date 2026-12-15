"""Local-tier optimization executor: async job lifecycle + lazy warm worker pool."""

from __future__ import annotations

import contextlib
import logging
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from google_meridian_mcp_server.domain.optimization import (
    OptimizationRun,
    OptimizationRunDispatch,
    RunStatus,
)
from google_meridian_mcp_server.execution.base_executor import (
    DEFAULT_HEARTBEAT_STALE_SECONDS,
    BaseExecutor,
)
from google_meridian_mcp_server.execution.base_subprocess import (
    BaseSubprocessExecutor,
    orjson_dumps_bytes,
    orjson_loads_bytes,
)
from google_meridian_mcp_server.persistence.optimization_run_registry import (
    OptimizationRunRegistry,
    RunNotFoundError,
)

log = logging.getLogger(__name__)

# F10b: exported so bootstrap/server code can sweep the same directory a
# default-constructed executor writes worker logs to, without hardcoding the
# path twice.
DEFAULT_LOG_ROOT = "/tmp/mmm-worker-logs"

_IDLE_SHUTDOWN_GRACE_SECONDS = 2.0


@dataclass
class _WarmOptSlot:
    proc: subprocess.Popen
    log_path: Path
    loaded_models: set[str] = field(default_factory=set)
    calls_served: int = 0
    rss_mib: int = 0
    booted: bool = False
    idle_since: float = 0.0


class _WarmRunHandle:
    """Handle for an optimization run dispatched onto a warm worker slot."""

    def __init__(self, run_id: str, slot: _WarmOptSlot) -> None:
        self.run_id = run_id
        self.slot = slot
        self.done = False
        self.terminated = False

    @property
    def pid(self) -> int:
        return self.slot.proc.pid

    def wait(self, timeout: float | None = None) -> int:
        return self.slot.proc.wait(timeout=timeout)


def _close_slot_pipes(slot: _WarmOptSlot) -> None:
    for stream in (slot.proc.stdin, slot.proc.stdout):
        if stream is not None:
            with contextlib.suppress(Exception):
                stream.close()


class AsyncSubprocessExecutor(BaseExecutor, BaseSubprocessExecutor):
    def __init__(
        self,
        registry: OptimizationRunRegistry,
        *,
        max_parallel: int,
        heartbeat_stale_seconds: int = DEFAULT_HEARTBEAT_STALE_SECONDS,
        log_root: str | Path = DEFAULT_LOG_ROOT,
        python_executable: str | None = None,
        idle_ttl_seconds: float = 600.0,
        max_calls: int = 100,
        max_rss_mib: int = 2048,
        worker_argv_prefix: list[str] | None = None,
        env_base: dict[str, str] | None = None,
    ) -> None:
        BaseExecutor.__init__(
            self,
            registry,
            max_parallel=max_parallel,
            heartbeat_stale_seconds=heartbeat_stale_seconds,
        )
        if worker_argv_prefix is not None:
            prefix: list[str] | None = worker_argv_prefix
        elif python_executable:
            prefix = [python_executable, "-m", BaseSubprocessExecutor.WORKER_MODULE]
        else:
            prefix = None
        # child_env() supplies MERIDIAN_BACKEND and MERIDIAN_ENABLE_JAX_X64.
        BaseSubprocessExecutor.__init__(
            self,
            worker_argv_prefix=prefix,
            env_base=env_base,
        )
        self._log_root = Path(log_root)
        self._idle_ttl_seconds = idle_ttl_seconds
        self._max_calls = max_calls
        self._max_rss_mib = max_rss_mib
        # Launched runs found at startup that may be a live peer's; re-checked
        # by every pump() until they end or go silent. See reconcile_orphans.
        self._watched: set[str] = set()
        self._idle_slots: list[_WarmOptSlot] = []
        self._active_handles: dict[int, _WarmRunHandle] = {}
        self._waiters: set[threading.Thread] = set()
        self._closed = False
        self.total_spawns = 0

    def _spawn_slot(self) -> _WarmOptSlot:
        self._log_root.mkdir(parents=True, exist_ok=True)
        log_path = self._log_root / f"opt-worker-{uuid.uuid4().hex}.log"
        log_file = open(log_path, "w")  # noqa: SIM115
        try:
            proc = subprocess.Popen(
                self.worker_argv("optimization-pool", str(log_path)),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=log_file,
                start_new_session=True,
                env=self.child_env(None),
            )
        except Exception:
            log_file.close()
            with contextlib.suppress(OSError):
                log_path.unlink(missing_ok=True)
            raise
        else:
            log_file.close()  # child holds its own dup'd fd
        self.total_spawns += 1
        return _WarmOptSlot(proc=proc, log_path=log_path)

    def _pick_or_spawn_slot_locked(self, model_id: str) -> tuple[_WarmOptSlot, bool]:
        # 1. Model affinity: idle slot already holding model_id.
        for slot in self._idle_slots:
            if model_id in slot.loaded_models:
                self._idle_slots.remove(slot)
                return slot, True
        # 2. Least-loaded alive idle slot.
        if self._idle_slots:
            slot = min(self._idle_slots, key=lambda s: len(s.loaded_models))
            self._idle_slots.remove(slot)
            return slot, True
        # 3. Lazy spawn fresh slot.
        return self._spawn_slot(), False

    def _discard_slot_unlocked(self, slot: _WarmOptSlot, *, clean: bool) -> None:
        _close_slot_pipes(slot)
        if slot.proc.poll() is None:
            self.kill_group(slot.proc.pid)
        with contextlib.suppress(Exception):
            slot.proc.wait(timeout=5)
        if clean:
            with contextlib.suppress(OSError):
                slot.log_path.unlink(missing_ok=True)

    def _close_idle_slots_gracefully(self, slots: list[_WarmOptSlot]) -> None:
        """Close stdin on all idle slots first so they exit in parallel, then reap."""
        for slot in slots:
            if slot.proc.stdin is not None:
                with contextlib.suppress(Exception):
                    slot.proc.stdin.close()
        deadline = time.monotonic() + _IDLE_SHUTDOWN_GRACE_SECONDS
        for slot in slots:
            if slot.proc.poll() is None:
                remaining = max(0.0, deadline - time.monotonic())
                try:
                    slot.proc.wait(timeout=remaining)
                except subprocess.TimeoutExpired:
                    self.kill_group(slot.proc.pid)
                    with contextlib.suppress(Exception):
                        slot.proc.wait(timeout=5)
                except Exception:
                    pass
            _close_slot_pipes(slot)
            with contextlib.suppress(OSError):
                slot.log_path.unlink(missing_ok=True)

    def _cleanup_dead_slots(self, slots: list[_WarmOptSlot]) -> None:
        for slot in slots:
            self._discard_slot_unlocked(slot, clean=False)

    def _launch(self, run: OptimizationRun) -> _WarmRunHandle:
        dead_slots: list[_WarmOptSlot] = []
        try:
            with self._lock:
                if self._closed:
                    raise RuntimeError("executor is shut down")

                # Prune any dead idle slots before picking.
                alive_idle: list[_WarmOptSlot] = []
                for slot in self._idle_slots:
                    if slot.proc.poll() is not None:
                        dead_slots.append(slot)
                    else:
                        alive_idle.append(slot)
                self._idle_slots = alive_idle

                slot, from_idle = self._pick_or_spawn_slot_locked(run.model_id)
                payload = orjson_dumps_bytes({"run_id": run.run_id}) + b"\n"

                try:
                    assert slot.proc.stdin is not None
                    slot.proc.stdin.write(payload)
                    slot.proc.stdin.flush()
                except (BrokenPipeError, OSError):
                    dead_slots.append(slot)
                    if not from_idle:
                        raise
                    # Single retry on a fresh worker if the picked idle slot died.
                    slot = self._spawn_slot()
                    try:
                        assert slot.proc.stdin is not None
                        slot.proc.stdin.write(payload)
                        slot.proc.stdin.flush()
                    except Exception:
                        dead_slots.append(slot)
                        raise

                handle = _WarmRunHandle(run_id=run.run_id, slot=slot)
                self._active_handles[id(handle)] = handle
                waiter = threading.Thread(
                    target=self._wait_for_completion,
                    args=(handle,),
                    name=f"opt-wait-{run.run_id}",
                    daemon=True,
                )
                self._waiters.add(waiter)
                waiter.start()
                return handle
        finally:
            if dead_slots:
                self._cleanup_dead_slots(dead_slots)

    def _wait_for_completion(self, handle: _WarmRunHandle) -> None:
        slot = handle.slot
        boot_ok = slot.booted
        completion_ok = False
        rc: int | None = None
        rss_mib = 0
        models: list[str] = []
        try:
            try:
                stdout = slot.proc.stdout
                if stdout is not None:
                    if not slot.booted:
                        ready_line = stdout.readline()
                        if ready_line:
                            ready = orjson_loads_bytes(ready_line)
                            if isinstance(ready, dict) and ready.get("ready") is True:
                                slot.booted = True
                                boot_ok = True
                    if boot_ok:
                        reply_line = stdout.readline()
                        if reply_line:
                            reply = orjson_loads_bytes(reply_line)
                            if (
                                isinstance(reply, dict)
                                and reply.get("ok") is True
                                and "rc" in reply
                            ):
                                completion_ok = True
                                rc = int(reply["rc"])
                                rss_mib = int(reply.get("rss_mib", 0))
                                models = list(reply.get("models") or [])
            except Exception:  # noqa: BLE001 - waiter must never leak handle.done
                log.warning(
                    "optimization worker waiter failed for run %s",
                    handle.run_id,
                    exc_info=True,
                )
            finally:
                should_reuse = False
                clean_discard = False
                with self._lock:
                    handle.done = True
                    self._active_handles.pop(id(handle), None)
                    healthy = (
                        not handle.terminated and boot_ok and completion_ok and rc == 0
                    )
                    if (
                        healthy
                        and not self._closed
                        and (slot.calls_served + 1) < self._max_calls
                        and rss_mib < self._max_rss_mib
                    ):
                        slot.calls_served += 1
                        slot.rss_mib = rss_mib
                        slot.loaded_models = set(models)
                        slot.idle_since = time.monotonic()
                        self._idle_slots.append(slot)
                        should_reuse = True
                    else:
                        clean_discard = healthy

                if not should_reuse:
                    if clean_discard:
                        self._close_idle_slots_gracefully([slot])
                    else:
                        self._discard_slot_unlocked(slot, clean=False)
        finally:
            with self._lock:
                self._waiters.discard(threading.current_thread())

    def _is_alive(self, handle: Any) -> bool:
        if hasattr(handle, "done"):
            return not handle.done
        return handle.poll() is None

    def _terminate(self, handle: Any) -> None:
        with self._lock:
            # Reused-slot guard: if the run already finished, its slot may have
            # returned to _idle_slots or already be serving a subsequent run.
            if getattr(handle, "done", False):
                return
            if hasattr(handle, "terminated"):
                handle.terminated = True
        self.kill_group(handle.pid)
        # Reap the child after SIGKILL so it doesn't linger as a zombie: a
        # bounded wait (the process is already dead or dying from the
        # SIGKILL above, so this should return almost immediately).
        with contextlib.suppress(Exception):
            handle.wait(timeout=5)

    def shutdown(self) -> None:
        """Stop all idle and active optimization workers cleanly without deadlocking."""
        with self._lock:
            self._closed = True
            idle_slots = list(self._idle_slots)
            self._idle_slots.clear()

            seen_pids: set[int] = {slot.proc.pid for slot in idle_slots}
            active_handles: list[Any] = []
            for handle in (
                *self._handles.values(),
                *self._active_handles.values(),
            ):
                if not self._is_alive(handle):
                    continue
                pid = handle.pid
                if pid in seen_pids:
                    continue
                seen_pids.add(pid)
                if hasattr(handle, "terminated"):
                    handle.terminated = True
                active_handles.append(handle)

            waiters = list(self._waiters)

        # Outside self._lock so _wait_for_completion threads can acquire it without deadlock.
        for handle in active_handles:
            self.kill_group(handle.pid)

        if idle_slots:
            self._close_idle_slots_gracefully(idle_slots)

        for handle in active_handles:
            with contextlib.suppress(Exception):
                handle.wait(timeout=5)

        for thread in waiters:
            thread.join(timeout=5.0)

        for handle in active_handles:
            slot = getattr(handle, "slot", None)
            if slot is not None:
                _close_slot_pipes(slot)

    def _claim(self, run_id: str) -> Any | None:
        # The same create-if-absent claim as the cloud tier. Reconcile adopts
        # QUEUED runs, so a run queued on a live peer can sit in two instances'
        # queues at once; only the claim winner launches it.
        dispatch = OptimizationRunDispatch(
            run_id=run_id, claimed_at=datetime.now(timezone.utc).isoformat()
        )
        return dispatch if self._registry.claim_dispatch(dispatch) else None

    def reconcile_orphans(self) -> None:
        """Local tier: recover queued runs, fail runs whose worker went silent.

        A fresh server process starts with empty `_handles`/`_queue`. The
        registry may be shared with other live instances (a GCS registry
        behind an autoscaled service), so a run that is QUEUED or RUNNING in
        it may belong to a live peer, not to a dead predecessor:

        - QUEUED and never claimed: nobody launched it. Adopt it into this
          queue, as the cloud tier does. If a live peer also holds it, the
          dispatch claim (`_claim`) lets exactly one instance launch it.
        - RUNNING, or QUEUED and claimed (launched, worker not yet RUNNING):
          judged by the worker's last sign of life -- its heartbeat (written
          every 8 s by worker.py) or the claim time. Silent for longer than
          the heartbeat window: failed now, as before (the PID-1 parent-death
          guard in worker.py means a local worker cannot outlive its server).
          Otherwise it may be a live peer's, so it is watched and failed by a
          later pump() only if it goes silent (`_reap`).

        What this does not make safe across instances: cancel only stops a
        worker on the instance that launched it, and a peer whose CPU is
        throttled long enough to miss the heartbeat window is treated as dead.
        """
        with self._lock:
            for summary in self._registry.list(status=RunStatus.RUNNING):
                if not self._fail_if_silent(summary.run_id):
                    self._watched.add(summary.run_id)
            # list() sorts created_at descending; adopt oldest-first.
            for summary in sorted(
                self._registry.list(status=RunStatus.QUEUED),
                key=lambda s: s.created_at,
            ):
                if self._registry.get_dispatch(summary.run_id) is None:
                    self._queue.append(summary.run_id)
                elif not self._fail_if_silent(summary.run_id):
                    self._watched.add(summary.run_id)
            self.pump()

    def _reap(self) -> None:
        dead: list[_WarmOptSlot] = []
        expired: list[_WarmOptSlot] = []
        with self._lock:
            super()._reap()
            self._watched = {
                run_id for run_id in self._watched if not self._fail_if_silent(run_id)
            }
            now = time.monotonic()
            kept: list[_WarmOptSlot] = []
            for slot in self._idle_slots:
                if slot.proc.poll() is not None:
                    dead.append(slot)
                elif (now - slot.idle_since) >= self._idle_ttl_seconds:
                    expired.append(slot)
                else:
                    kept.append(slot)
            self._idle_slots = kept

        if dead:
            self._cleanup_dead_slots(dead)
        if expired:
            self._close_idle_slots_gracefully(expired)

    def _fail_if_silent(self, run_id: str) -> bool:
        """Fail a launched run whose worker has gone silent.

        Returns True when nothing is left to watch: the run has ended, is
        gone, or was failed here. False while its worker still shows life.
        """
        try:
            state = self._registry.get_state(run_id)
        except RunNotFoundError:
            return True
        if state.status is RunStatus.RUNNING:
            # Heartbeat age, result guard and generation-guarded write.
            self._reconcile_stale(run_id)
            return self._registry.get_state(run_id).status is not RunStatus.RUNNING
        if state.status is not RunStatus.QUEUED:
            return True
        dispatch = self._registry.get_dispatch(run_id)
        if dispatch is not None:
            claimed = datetime.fromisoformat(dispatch.claimed_at)
            age = (datetime.now(timezone.utc) - claimed).total_seconds()
            if age <= self._stale_seconds:
                return False
        self._fail_if_unfinished(run_id, "worker never reported running")
        return True
