import os
import subprocess
import sys

from google_meridian_mcp_server.execution.base_subprocess import BaseSubprocessExecutor


def test_worker_argv_default_prefix():
    argv = BaseSubprocessExecutor().worker_argv("analysis", "req", "resp")
    assert argv == [
        sys.executable,
        "-m",
        BaseSubprocessExecutor.WORKER_MODULE,
        "analysis",
        "req",
        "resp",
    ]


def test_child_env_backend_and_hygiene_respect_operator(monkeypatch):
    monkeypatch.setenv("TF_NUM_INTRAOP_THREADS", "9")  # operator-set → preserved
    env = BaseSubprocessExecutor(env_base={"MERIDIAN_BACKEND": "jax"}).child_env(
        {"FOO": "bar"}
    )
    assert env["MERIDIAN_BACKEND"] == "jax"
    assert env["TF_CPP_MIN_LOG_LEVEL"] == "3"  # hygiene default applied
    assert env["TF_NUM_INTRAOP_THREADS"] == "9"  # operator value NOT clobbered
    assert env["FOO"] == "bar" and env["PATH"] == os.environ["PATH"]


def test_tf_cpp_log_level_overrides_a_library_polluted_value(monkeypatch):
    """jax/__init__.py line 17 runs os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL',
    '1') at import time, and jax is a CORE dependency of Meridian 2.0. pytest
    collects tests/contract and tests/integration before tests/unit, so by the
    time this module runs the parent environment may already carry '1'. That
    value is a library's, not an operator's, so child_env must override it."""
    monkeypatch.setenv("TF_CPP_MIN_LOG_LEVEL", "1")
    env = BaseSubprocessExecutor().child_env()
    assert env["TF_CPP_MIN_LOG_LEVEL"] == "3"


def test_explicit_executor_configuration_still_beats_the_override(monkeypatch):
    """Hygiene applies BEFORE env_base and extra, so a deliberate executor
    setting still wins."""
    monkeypatch.setenv("TF_CPP_MIN_LOG_LEVEL", "1")
    executor = BaseSubprocessExecutor(env_base={"TF_CPP_MIN_LOG_LEVEL": "0"})
    assert executor.child_env()["TF_CPP_MIN_LOG_LEVEL"] == "0"
    assert (
        executor.child_env({"TF_CPP_MIN_LOG_LEVEL": "2"})["TF_CPP_MIN_LOG_LEVEL"] == "2"
    )


def test_child_env_includes_parent_pid_for_orphan_guard():
    """F3: child_env() must inject MERIDIAN_PARENT_PID = str(os.getpid())
    (the PARENT's own pid, captured here at spawn time -- BEFORE the child's
    fork+exec and therefore before its import-chain TOCTOU window) so the
    worker's guard (execution/worker.py) can detect a parent death during
    that window instead of self-capturing getppid() only after it."""
    env = BaseSubprocessExecutor().child_env()
    assert env["MERIDIAN_PARENT_PID"] == str(os.getpid())


def test_popen_redirect_never_inherits_stdout(tmp_path):
    with open(tmp_path / "log", "w") as log:
        kw = BaseSubprocessExecutor().popen_redirect_kwargs(log)
    assert (
        kw["stdout"] is log and kw["stderr"] is log and kw["start_new_session"] is True
    )


def test_kill_group_reaps_session_leader():
    p = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True
    )
    BaseSubprocessExecutor.kill_group(p.pid)
    p.wait(timeout=5)
    assert p.returncode is not None


def test_child_env_forces_jax_and_x64_regardless_of_ambient_environment(monkeypatch):
    """D2/D3: JAX everywhere, x64 explicitly on. Relying on an upstream default
    that has already flipped once (TensorFlow -> JAX in Meridian 2.0) would be
    careless, and MERIDIAN_ENABLE_JAX_X64 must be pinned rather than inherited
    from a library default."""
    from google_meridian_mcp_server.execution.base_subprocess import MERIDIAN_BACKEND

    monkeypatch.setenv("MERIDIAN_BACKEND", "tensorflow")
    monkeypatch.delenv("MERIDIAN_ENABLE_JAX_X64", raising=False)
    env = BaseSubprocessExecutor().child_env()
    assert MERIDIAN_BACKEND == "jax"
    assert env["MERIDIAN_BACKEND"] == "jax"
    assert env["MERIDIAN_ENABLE_JAX_X64"] == "true"


def test_child_env_sets_jax_and_blas_thread_defaults_without_clobbering_operator_env(
    monkeypatch,
):
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "XLA_FLAGS",
    ):
        monkeypatch.delenv(var, raising=False)

    env = BaseSubprocessExecutor().child_env()
    assert env["OMP_NUM_THREADS"] == "2"
    assert env["OPENBLAS_NUM_THREADS"] == "2"
    assert env["MKL_NUM_THREADS"] == "2"
    assert (
        env["XLA_FLAGS"]
        == "--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=2"
    )

    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    monkeypatch.setenv("XLA_FLAGS", "--custom")
    preserved = BaseSubprocessExecutor().child_env()
    assert preserved["OMP_NUM_THREADS"] == "4"
    assert preserved["XLA_FLAGS"] == "--custom"


def test_child_env_sets_jax_cache_defaults_and_respects_operator_override(
    monkeypatch, tmp_path
):
    monkeypatch.delenv("JAX_COMPILATION_CACHE_DIR", raising=False)
    monkeypatch.delenv("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", raising=False)

    env = BaseSubprocessExecutor().child_env()
    assert env["JAX_COMPILATION_CACHE_DIR"] == "/tmp/jax-cache"
    assert env["JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"] == "0"
    assert os.path.isdir("/tmp/jax-cache")

    custom_dir = str(tmp_path / "custom-jax-cache")
    monkeypatch.setenv("JAX_COMPILATION_CACHE_DIR", custom_dir)
    monkeypatch.setenv("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "5")
    overridden = BaseSubprocessExecutor().child_env()
    assert overridden["JAX_COMPILATION_CACHE_DIR"] == custom_dir
    assert overridden["JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"] == "5"


def test_orjson_codec_converts_nan_inf_numpy_bytes_and_rejects_unknown_without_importing_pandas():
    import ast
    import inspect

    import numpy as np
    import orjson
    import pandas as pd
    import pytest

    from google_meridian_mcp_server.execution import base_subprocess
    from google_meridian_mcp_server.execution.base_subprocess import (
        orjson_dumps_bytes,
        orjson_loads_bytes,
    )

    # Server-side base_subprocess must never import pandas or numpy.
    tree = ast.parse(inspect.getsource(base_subprocess))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "pandas" not in imported
    assert "numpy" not in imported

    payload = {
        "nan": float("nan"),
        "pos_inf": float("inf"),
        "neg_inf": float("-inf"),
        "np_bool": np.bool_(True),
        "arr": np.array([1, 2]),
        "strided": np.array([1, 2, 3])[::2],
        "raw": b"abc",
        "ts": pd.Timestamp("2025-01-01"),
    }
    encoded = orjson_dumps_bytes(payload)
    assert isinstance(encoded, bytes)
    assert b"NaN" not in encoded
    assert b"Infinity" not in encoded

    decoded = orjson_loads_bytes(encoded)
    assert decoded["nan"] is None
    assert decoded["pos_inf"] is None
    assert decoded["neg_inf"] is None
    assert decoded["np_bool"] is True and type(decoded["np_bool"]) is bool
    assert decoded["arr"] == [1, 2]
    assert decoded["strided"] == [1, 3]
    assert decoded["raw"] == "abc"
    assert decoded["ts"].startswith("2025-01-01")

    with pytest.raises((TypeError, orjson.JSONEncodeError)):
        orjson_dumps_bytes({"bad": object()})
