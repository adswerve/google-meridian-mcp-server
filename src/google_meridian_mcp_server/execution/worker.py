"""Worker subprocess entrypoints for analysis loops and optimization runs."""

from __future__ import annotations

import importlib
import os
import resource
import sys
import threading
import traceback
from datetime import datetime, timezone
from typing import Any, ClassVar, TextIO

import orjson

from google_meridian_mcp_server.bootstrap import build_provider
from google_meridian_mcp_server.domain.models import (
    RuntimeConfig,
    deserialize_catalog_entry,
)
from google_meridian_mcp_server.domain.optimization import (
    OptimizationRunState,
    RunPhase,
    RunStatus,
)
from google_meridian_mcp_server.execution.base_subprocess import (
    MERIDIAN_BACKEND,
    orjson_dumps_bytes,
    orjson_loads_bytes,
)
from google_meridian_mcp_server.meridian.catalog import ModelCatalog
from google_meridian_mcp_server.persistence.cache import (
    DiscoveryCache,
    MaterializationCache,
)
from google_meridian_mcp_server.persistence.optimization_run_registry import (
    OptimizationRunRegistry,
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def build_worker_catalog(cfg: RuntimeConfig) -> ModelCatalog:
    """Worker-side: full catalog with materialization + facades.

    Lives here (not in bootstrap.py) so the server import graph -- which
    imports bootstrap.py for the lifespan -- stays provably free of the
    meridian subpackage; this module is the worker-only import boundary
    (see TID251 per-file-ignores in pyproject.toml).
    """
    provider = build_provider(cfg)
    discovery = DiscoveryCache(provider)
    materialization = MaterializationCache(provider, cfg.model_cache_root)
    return ModelCatalog(
        discovery,
        materialization,
        max_loaded_models=cfg.worker_max_loaded_models,
    )


def _is_orphaned(original_ppid: int, current_ppid: int) -> bool:
    """Pure predicate: has our parent changed since the guard started?

    A changed ppid means our original parent is gone and we were reparented
    (to init/PID 1 on most systems, or to a subreaper on Linux -- either way,
    a pid that is not our original parent). Comparing against a fixed "== 1"
    is wrong when the server itself runs as PID 1 (e.g. the shipped container,
    which uses exec-form CMD with no init): every worker would see
    getppid() == 1 from birth and exit immediately, before doing any work.
    """
    return current_ppid != original_ppid


def _expected_parent_pid() -> int:
    """Resolve the pid the orphan guard should treat as "our real parent".

    Prefers MERIDIAN_PARENT_PID (set by the PARENT at spawn time, in
    BaseSubprocessExecutor.child_env) over self-capturing os.getppid() here:
    capturing our own getppid() only happens after the full module-import
    chain (0.5-2s after exec), so a parent death DURING that window would
    already have reparented us before we ever recorded an "original" ppid --
    silently masking the orphan. The env var is fixed by the parent before
    fork+exec, so even the guard's very first check (before any poll wait)
    can catch a parent that died during our own import window. Falls back to
    self-captured getppid() when the env var is absent (e.g. the worker
    entrypoint invoked standalone, or in tests).
    """
    env_ppid = os.environ.get("MERIDIAN_PARENT_PID")
    return int(env_ppid) if env_ppid is not None else os.getppid()


def _start_parent_death_guard(poll_interval: float = 2.0) -> threading.Thread:
    """Exit immediately if our parent process dies (reparented away).

    Guards against orphaned worker subprocesses lingering after the parent
    server process crashes or is killed without a chance to clean up children.
    Exits as soon as our parent pid CHANGES from the expected one -- correct
    whether the parent is PID 1 (container) or not. See _expected_parent_pid
    for why the expected pid comes from MERIDIAN_PARENT_PID when available.
    """
    original_ppid = _expected_parent_pid()

    def _watch() -> None:
        if _is_orphaned(original_ppid, os.getppid()):
            os._exit(0)
        while True:
            threading.Event().wait(poll_interval)
            if _is_orphaned(original_ppid, os.getppid()):
                os._exit(0)

    thread = threading.Thread(target=_watch, daemon=True)
    thread.start()
    return thread


class AnalysisWorkerLoop:
    """Encapsulates worker-side analysis execution, orjson IPC, and pool loop."""

    PREIMPORT_MODULES: ClassVar[tuple[str, ...]] = (
        "meridian.schema.serde.meridian_serde",
        "meridian.analysis.analyzer",
        "meridian.analysis.visualizer",
        "meridian.analysis.optimizer",
        "google_meridian_mcp_server.meridian.full_funnel.analyzer",
        "google_meridian_mcp_server.execution.analysis_ops",
    )

    def __init__(self, catalog: Any, *, preimport_meridian: bool = True) -> None:
        self._catalog = catalog
        self._preimport_meridian = preimport_meridian

    @staticmethod
    def current_rss_mib() -> int:
        """Return current process resident set size in MiB."""
        try:
            with open("/proc/self/statm", encoding="utf-8") as f:
                pages = int(f.read().split()[1])
            return (pages * os.sysconf("SC_PAGE_SIZE")) // (1024 * 1024)
        except (FileNotFoundError, OSError, ValueError, IndexError):
            maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            divisor = 1024 * 1024 if sys.platform == "darwin" else 1024
            return int(maxrss // divisor)

    @staticmethod
    def redirect_stdio_to_log(log_path: str) -> TextIO:
        """Detach FD 1 as the JSON protocol channel and redirect stdio to log_path."""
        sys.stdout.flush()
        sys.stderr.flush()
        proto_fd = os.dup(1)
        proto_out = os.fdopen(proto_fd, "w", encoding="utf-8", buffering=1)

        parent_dir = os.path.dirname(log_path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        log_file = open(log_path, "a", encoding="utf-8", buffering=1)
        os.dup2(log_file.fileno(), 1)
        os.dup2(log_file.fileno(), 2)
        sys.stdout = log_file
        sys.stderr = log_file
        return proto_out

    def _preimport_modules(self) -> None:
        for module_name in self.PREIMPORT_MODULES:
            importlib.import_module(module_name)

    def run_one(self, request_path: str, response_path: str) -> int:
        from google_meridian_mcp_server.domain.errors import MeridianMcpError
        from google_meridian_mcp_server.execution import analysis_ops

        with open(request_path, "rb") as f:
            req = orjson_loads_bytes(f.read())

        raw_entry = req.get("catalog_entry")
        entry = deserialize_catalog_entry(raw_entry) if raw_entry is not None else None

        rc = 0
        try:
            result = analysis_ops.run_operation(
                self._catalog,
                req["operation"],
                req["model_id"],
                req["params"],
                entry=entry,
            )
            payload: dict[str, Any] = {"ok": True, "result": result}
        except MeridianMcpError as err:
            payload = {"ok": False, "error": err.to_payload()}  # normal outcome -> rc 0
        except Exception as exc:  # noqa: BLE001 - worker boundary
            traceback.print_exc()  # child log only
            payload = {
                "ok": False,
                "error": {
                    "error_code": "internal_error",
                    "message": type(exc).__name__,
                    "details": {},
                },
            }
            rc = 1

        tmp = response_path + ".tmp"
        try:
            body = orjson_dumps_bytes(payload)
            with open(tmp, "wb") as f:
                f.write(body)
        except Exception as exc:  # noqa: BLE001 - serialization must never leave "no response"
            # orjson_dumps_bytes raised (e.g. an unserializable object type):
            # fall back to a minimal, ALWAYS-serializable payload so the caller
            # sees a clean internal_error, not a misleading "worker_failed: no
            # response". Normalize orjson.JSONEncodeError -> "TypeError" to
            # preserve F7 wire parity.
            traceback.print_exc()  # child log only
            err_name = (
                "TypeError"
                if isinstance(exc, orjson.JSONEncodeError)
                else type(exc).__name__
            )
            fallback = {
                "ok": False,
                "error": {
                    "error_code": "internal_error",
                    "message": err_name,
                    "details": {},
                },
            }
            with open(tmp, "wb") as f:
                f.write(orjson_dumps_bytes(fallback))
            rc = 1
        os.replace(tmp, response_path)
        return rc

    def run_forever(self, stdin: TextIO, proto_out: TextIO) -> int:
        """Serve analysis requests over a 1-line JSON control pipe until EOF."""
        if self._preimport_meridian:
            self._preimport_modules()

        boot = {
            "ready": True,
            "pid": os.getpid(),
            "rss_mib": self.current_rss_mib(),
        }
        proto_out.write(orjson_dumps_bytes(boot).decode("utf-8") + "\n")
        proto_out.flush()

        for raw_line in stdin:
            line = raw_line.strip()
            if not line:
                continue
            msg = orjson_loads_bytes(line.encode("utf-8"))
            rc = self.run_one(msg["req"], msg["resp"])
            reply = {
                "ok": True,
                "rc": rc,
                "rss_mib": self.current_rss_mib(),
                "models": self._catalog.loaded_model_ids(),
            }
            proto_out.write(orjson_dumps_bytes(reply).decode("utf-8") + "\n")
            proto_out.flush()
        return 0


def _current_rss_mib() -> int:
    """Return current process resident set size in MiB."""
    return AnalysisWorkerLoop.current_rss_mib()


def _redirect_stdio_to_log(log_path: str) -> TextIO:
    """Detach FD 1 as the JSON protocol channel and redirect stdio to log_path."""
    return AnalysisWorkerLoop.redirect_stdio_to_log(log_path)


def run_analysis(request_path: str, response_path: str, *, catalog: Any) -> int:
    return AnalysisWorkerLoop(catalog, preimport_meridian=False).run_one(
        request_path, response_path
    )


def run_analysis_loop(
    stdin: TextIO,
    proto_out: TextIO,
    *,
    catalog: Any,
    preimport_meridian: bool = True,
) -> int:
    """Serve analysis requests over a 1-line JSON control pipe until EOF."""
    return AnalysisWorkerLoop(
        catalog, preimport_meridian=preimport_meridian
    ).run_forever(stdin, proto_out)


def _headline(result: dict[str, Any]) -> str:
    summary = result.get("summary", {})
    mode = result.get("outcome_mode", "revenue")
    label = "ROAS" if mode == "revenue" else "CPIK"
    non_opt = summary.get("non_optimized_efficiency")
    opt = summary.get("optimized_efficiency")
    budget = summary.get("optimized_budget")
    return f"{label} {non_opt} -> {opt} at budget {budget}"


def run_worker(
    run_id: str,
    *,
    registry: OptimizationRunRegistry,
    catalog: Any,
    heartbeat_interval: float = 8.0,
) -> int:
    # The backend is no longer a parameter: main() pins MERIDIAN_BACKEND to the
    # module constant before any meridian import (D2).
    record = registry.get_record(run_id)
    started = _now()
    registry.write_state(
        OptimizationRunState(
            run_id=run_id,
            status=RunStatus.RUNNING,
            phase=RunPhase.LOADING_MODEL,
            progress_fraction=0.05,
            started_at=started,
            heartbeat_at=started,
        )
    )

    stop = threading.Event()
    # phase_box dict assignments are GIL-safe (immutable values), no lock needed.
    phase_box = {"phase": RunPhase.LOADING_MODEL, "progress": 0.05}

    def _beat() -> None:
        while not stop.wait(heartbeat_interval):
            registry.write_state(
                OptimizationRunState(
                    run_id=run_id,
                    status=RunStatus.RUNNING,
                    phase=phase_box["phase"],
                    progress_fraction=phase_box["progress"],
                    started_at=started,
                    heartbeat_at=_now(),
                )
            )

    beat = threading.Thread(target=_beat, daemon=True)
    beat.start()
    try:
        facade = catalog.get_optimizer_facade(record.model_id)
        phase_box["phase"] = RunPhase.OPTIMIZING
        phase_box["progress"] = 0.3
        registry.write_state(
            OptimizationRunState(
                run_id=run_id,
                status=RunStatus.RUNNING,
                phase=RunPhase.OPTIMIZING,
                progress_fraction=0.3,
                started_at=started,
                heartbeat_at=_now(),
            )
        )
        result = facade.execute(record.config)
        phase_box["phase"] = RunPhase.UPLOADING
        phase_box["progress"] = 0.95
        registry.write_result(run_id, result)
        # Stop heartbeat before writing terminal state to prevent a post-terminal
        # heartbeat. F8: join FULLY (no timeout) -- with a GCS registry a
        # write_state(RUNNING) already in flight can take longer than a short
        # timeout; giving up early let the terminal write land first and the
        # stale in-flight RUNNING write land AFTER it, showing RUNNING forever.
        # The beat loop exits promptly once `stop` is set (its only wait is
        # `stop.wait(heartbeat_interval)`, which returns immediately once set),
        # so at most one in-flight write is ever outstanding -- the join is
        # bounded by that single write's duration, not by heartbeat_interval.
        stop.set()
        beat.join()
        registry.write_state(
            OptimizationRunState(
                run_id=run_id,
                status=RunStatus.COMPLETED,
                progress_fraction=1.0,
                started_at=started,
                finished_at=_now(),
                headline=_headline(result),
            )
        )
        return 0
    except Exception as exc:  # noqa: BLE001 - worker boundary: record then exit non-zero
        # Stop heartbeat before writing terminal state to prevent a post-terminal
        # heartbeat. F8: full join (see the success-path comment above).
        stop.set()
        beat.join()
        traceback.print_exc()  # worker log only; do not expose stack traces to callers
        registry.write_state(
            OptimizationRunState(
                run_id=run_id,
                status=RunStatus.FAILED,
                started_at=started,
                finished_at=_now(),
                error={
                    "code": "optimization_failed",
                    "message": str(exc),
                },
            )
        )
        return 1
    finally:
        # Idempotent: a second stop.set()/beat.join() is harmless (join() on an
        # already-finished thread returns immediately); ensures cleanup even on
        # unexpected control flow. F8: full join here too, for the same reason.
        stop.set()
        beat.join()


class OptimizationWorkerLoop:
    """Serve optimization runs over a 1-line JSON control pipe until EOF."""

    def __init__(
        self,
        catalog: Any,
        registry: OptimizationRunRegistry,
        *,
        preimport_meridian: bool = True,
    ) -> None:
        self._catalog = catalog
        self._registry = registry
        self._preimport_meridian = preimport_meridian

    def _preimport_modules(self) -> None:
        for module_name in AnalysisWorkerLoop.PREIMPORT_MODULES:
            importlib.import_module(module_name)

    def run_forever(self, stdin: TextIO, proto_out: TextIO) -> int:
        """Serve optimization runs over a 1-line JSON control pipe until EOF."""
        if self._preimport_meridian:
            self._preimport_modules()

        boot = {
            "ready": True,
            "pid": os.getpid(),
            "rss_mib": AnalysisWorkerLoop.current_rss_mib(),
        }
        proto_out.write(orjson_dumps_bytes(boot).decode("utf-8") + "\n")
        proto_out.flush()

        for raw_line in stdin:
            line = raw_line.strip()
            if not line:
                continue
            msg = orjson_loads_bytes(line.encode("utf-8"))
            run_id = msg["run_id"]
            try:
                invalidate = getattr(self._catalog, "invalidate_discovery", None)
                if callable(invalidate):
                    invalidate()
                rc = run_worker(
                    run_id,
                    registry=self._registry,
                    catalog=self._catalog,
                )
            except Exception:  # noqa: BLE001 - worker boundary
                traceback.print_exc()
                rc = 1
            reply = {
                "ok": True,
                "rc": rc,
                "rss_mib": AnalysisWorkerLoop.current_rss_mib(),
                "models": self._catalog.loaded_model_ids(),
            }
            proto_out.write(orjson_dumps_bytes(reply).decode("utf-8") + "\n")
            proto_out.flush()
        return 0


def main(argv: list[str] | None = None) -> int:
    argv = argv or sys.argv
    _start_parent_death_guard()
    # Set before any meridian import (build_worker_catalog / preimport_meridian).
    os.environ["MERIDIAN_BACKEND"] = MERIDIAN_BACKEND
    os.environ["MERIDIAN_ENABLE_JAX_X64"] = "true"

    from google_meridian_mcp_server.config import load_config

    mode = argv[1:2]
    if mode == ["optimization-pool"]:
        # Redirect stdio BEFORE load_config / build_worker_catalog / build_registry
        # so startup logs never pollute the FD 1 JSON protocol channel.
        proto_out = _redirect_stdio_to_log(argv[2])
        from google_meridian_mcp_server.bootstrap import build_registry

        cfg = load_config()
        return OptimizationWorkerLoop(
            build_worker_catalog(cfg),
            build_registry(cfg),
            preimport_meridian=True,
        ).run_forever(sys.stdin, proto_out)

    if mode == ["analysis-pool"]:
        # Redirect stdio BEFORE load_config / build_worker_catalog so startup
        # logs never pollute the FD 1 JSON protocol channel.
        proto_out = _redirect_stdio_to_log(argv[2])
        cfg = load_config()
        return run_analysis_loop(
            sys.stdin,
            proto_out,
            catalog=build_worker_catalog(cfg),
            preimport_meridian=True,
        )

    if mode == ["analysis"]:
        cfg = load_config()
        return run_analysis(
            argv[2],
            argv[3],
            catalog=build_worker_catalog(cfg),
        )

    run_id = os.environ["OPTIMIZATION_RUN_ID"]
    from google_meridian_mcp_server.bootstrap import build_registry

    cfg = load_config()
    return run_worker(
        run_id,
        registry=build_registry(cfg),
        catalog=build_worker_catalog(cfg),
    )


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
