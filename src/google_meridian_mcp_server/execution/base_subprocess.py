"""Shared launch mechanics for Meridian worker subprocesses (no Meridian import)."""

from __future__ import annotations

import contextlib
import logging
import os
import signal
import sys
from pathlib import Path
from typing import IO, Any

import orjson

from google_meridian_mcp_server.domain.errors import (
    MeridianMcpError,
    WorkerFailedError,
)

log = logging.getLogger(__name__)

DEFAULT_WORKDIR_ROOT = "/tmp/mmm-analysis"
DEFAULT_JAX_CACHE_DIR = "/tmp/jax-cache"
_LOG_TAIL = 4096

WORKER_MODULE = "google_meridian_mcp_server.execution.worker"
DEFAULT_WORKER_ARGV_PREFIX = [sys.executable, "-m", WORKER_MODULE]
# D2: JAX is the only supported backend. Set EXPLICITLY as a module constant
# rather than relying on Meridian's own default -- that default has already
# flipped once (TensorFlow -> JAX in 2.0.0) and could flip again.
MERIDIAN_BACKEND = "jax"
# Applied with setdefault: these carry OPERATOR intent, so an operator-set
# value wins.
_HYGIENE_DEFAULTS = {
    "TF_NUM_INTRAOP_THREADS": "2",
    "TF_NUM_INTEROP_THREADS": "2",
    "OMP_NUM_THREADS": "2",
    "OPENBLAS_NUM_THREADS": "2",
    "MKL_NUM_THREADS": "2",
    "XLA_FLAGS": "--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=2",
    "JAX_COMPILATION_CACHE_DIR": DEFAULT_JAX_CACHE_DIR,
    "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS": "0",
}
# Applied unconditionally. os.environ stopped being a proxy for operator
# intent the moment a library began writing to it: jax/__init__.py line 17
# runs os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '1') at import time, and
# jax is a CORE dependency of Meridian 2.0. Both tables are applied BEFORE
# env_base and extra, so explicit executor configuration still wins.
_HYGIENE_OVERRIDES = {
    "TF_CPP_MIN_LOG_LEVEL": "3",
    "MERIDIAN_BACKEND": MERIDIAN_BACKEND,
    # D3: 64-bit precision is pinned, never inherited from a library default.
    "MERIDIAN_ENABLE_JAX_X64": "true",
}


def _orjson_default(obj: Any) -> Any:
    """Pure duck-typed fallback for orjson (server stays pandas/numpy-free)."""
    if isinstance(obj, bytes):
        return obj.decode("utf-8", "replace")
    isoformat = getattr(obj, "isoformat", None)
    if callable(isoformat):
        return isoformat()
    tolist = getattr(obj, "tolist", None)
    if callable(tolist):
        return tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def orjson_dumps_bytes(payload: Any) -> bytes:
    """Serialize ``payload`` to compact UTF-8 JSON bytes via ``orjson``."""
    return orjson.dumps(
        payload,
        option=orjson.OPT_SERIALIZE_NUMPY,
        default=_orjson_default,
    )


def orjson_loads_bytes(raw: bytes) -> Any:
    """Deserialize UTF-8 JSON bytes via ``orjson``."""
    return orjson.loads(raw)


class BaseSubprocessExecutor:
    WORKER_MODULE = WORKER_MODULE
    _HYGIENE_DEFAULTS = _HYGIENE_DEFAULTS
    _orjson_default = staticmethod(_orjson_default)

    def __init__(self, *, worker_argv_prefix=None, env_base=None) -> None:
        self._argv_prefix = list(worker_argv_prefix or DEFAULT_WORKER_ARGV_PREFIX)
        self._env_base = dict(env_base or {})

    def worker_argv(self, *args: str) -> list[str]:
        return [*self._argv_prefix, *args]

    def child_env(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        env = dict(os.environ)
        for k, v in _HYGIENE_DEFAULTS.items():
            env.setdefault(k, v)  # never clobber operator-set values
        env.update(_HYGIENE_OVERRIDES)  # library-set values are not operator intent
        env.update(self._env_base)
        # Captured HERE, in the parent, at spawn time -- before fork+exec and
        # therefore before the child's own import chain (0.5-2s) can run. The
        # child's PID-1 parent-death guard (worker.py) reads this instead of
        # calling os.getppid() itself: if it self-captured "original" ppid only
        # after that import window, a parent death DURING the window would
        # already have reparented the child, and it would wrongly record the
        # reaper as its "original" parent -- masking the orphan forever.
        env["MERIDIAN_PARENT_PID"] = str(os.getpid())
        if extra:
            env.update(extra)
        if env.get("JAX_COMPILATION_CACHE_DIR") == DEFAULT_JAX_CACHE_DIR:
            with contextlib.suppress(OSError):
                os.makedirs(DEFAULT_JAX_CACHE_DIR, exist_ok=True)
        return env

    def popen_redirect_kwargs(self, log_file: IO) -> dict:
        return {"stdout": log_file, "stderr": log_file, "start_new_session": True}

    @staticmethod
    def kill_group(pid: int) -> None:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(os.getpgid(pid), signal.SIGKILL)

    @staticmethod
    def tail_log(logp: str | Path) -> str:
        # Seek from the end instead of reading the whole file: on the failure
        # path this is meant to help diagnose, a multi-GB TF log must never be
        # fully loaded into memory just to report the last few KB of it.
        with contextlib.suppress(Exception):
            with open(logp, "rb") as f:
                size = f.seek(0, os.SEEK_END)
                f.seek(-min(_LOG_TAIL, size), os.SEEK_END)
                return f.read().decode("utf-8", "replace")
        return ""

    @staticmethod
    def decode_response(rc: int, resp: Path, logp: str | Path) -> dict[str, Any]:
        if not resp.exists():
            log.warning(
                "analysis worker produced no response (exit %s); log tail:\n%s",
                rc,
                BaseSubprocessExecutor.tail_log(logp),
            )
            raise WorkerFailedError(f"no response (exit {rc})")
        try:
            payload = orjson_loads_bytes(resp.read_bytes())
        except orjson.JSONDecodeError:
            log.warning(
                "analysis worker produced bad response (exit %s); log tail:\n%s",
                rc,
                BaseSubprocessExecutor.tail_log(logp),
            )
            raise WorkerFailedError(f"bad response (exit {rc})") from None
        if not isinstance(payload, dict):
            log.warning(
                "analysis worker produced malformed response (exit %s); log tail:\n%s",
                rc,
                BaseSubprocessExecutor.tail_log(logp),
            )
            raise WorkerFailedError(f"malformed response (exit {rc})")
        if payload.get("ok"):
            return payload["result"]
        if "error" in payload:
            raise MeridianMcpError.from_payload(payload["error"])
        log.warning(
            "analysis worker produced malformed response (exit %s); log tail:\n%s",
            rc,
            BaseSubprocessExecutor.tail_log(logp),
        )
        raise WorkerFailedError(f"malformed response (exit {rc})")
