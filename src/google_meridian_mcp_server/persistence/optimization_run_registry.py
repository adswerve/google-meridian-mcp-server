"""Durable registry for optimization runs (interface + local provider)."""

from __future__ import annotations

import abc
import os
import re
import tempfile
from pathlib import Path

import orjson
from google.api_core.exceptions import NotFound, PreconditionFailed

from google_meridian_mcp_server.domain.errors import MeridianMcpError
from google_meridian_mcp_server.domain.optimization import (
    OptimizationRun,
    OptimizationRunDispatch,
    OptimizationRunState,
    OptimizationRunSummary,
    RunStatus,
)


class RunNotFoundError(MeridianMcpError):
    def __init__(self, run_id: str):
        super().__init__(
            error_code="optimization_run_not_found",
            message=f"Optimization run '{run_id}' was not found.",
            details={"run_id": run_id},
        )


class ResultNotReadyError(MeridianMcpError):
    def __init__(self, run_id: str, status: str):
        super().__init__(
            error_code="optimization_not_ready",
            message=f"Optimization run '{run_id}' has no result yet (status={status}).",
            details={"run_id": run_id, "status": status},
        )


def _mark_funnel(summary: str, run: OptimizationRun) -> str:
    return summary + " . full funnel" if run.funnel == "full_funnel" else summary


def build_config_summary(run: OptimizationRun) -> str:
    cfg = run.config
    if getattr(cfg, "kind", "historical") == "future":
        f = cfg.future
        summary = (
            f"future {cfg.scenario.type} . {f.horizon} periods from "
            f"{f.start_date.isoformat()} . {f.reference.mode}"
        )
        return _mark_funnel(summary, run)
    scenario = cfg.scenario.type
    dates = f"{cfg.start_date or 'start'}..{cfg.end_date or 'end'}"
    geos = "all geos" if not cfg.selected_geos else f"{len(cfg.selected_geos)} geos"
    objective = "KPI" if cfg.use_kpi else "ROAS"
    constraint = (
        f"+/-{int(cfg.constraint.pct * 100)}%"
        if cfg.constraint.mode == "global"
        else "per-channel"
    )
    summary = f"{scenario} . {dates} . {geos} . {objective} . {constraint}"
    return _mark_funnel(summary, run)


class OptimizationRunRegistry(abc.ABC):
    @abc.abstractmethod
    def create(self, run: OptimizationRun) -> None: ...
    @abc.abstractmethod
    def write_state(
        self, state: OptimizationRunState, *, expected_generation: int | None = None
    ) -> None: ...
    @abc.abstractmethod
    def get_state_generation(self, run_id: str) -> int | None: ...
    @abc.abstractmethod
    def write_result(self, run_id: str, result: dict) -> None: ...
    @abc.abstractmethod
    def get_record(self, run_id: str) -> OptimizationRun: ...
    @abc.abstractmethod
    def get_state(self, run_id: str) -> OptimizationRunState: ...
    @abc.abstractmethod
    def get_result(self, run_id: str) -> dict: ...
    @abc.abstractmethod
    def list(
        self,
        *,
        model_id: str | None = None,
        status: RunStatus | None = None,
        limit: int | None = None,
    ) -> list[OptimizationRunSummary]: ...
    @abc.abstractmethod
    def delete(self, run_id: str) -> None: ...
    @abc.abstractmethod
    def find_by_fingerprint(self, fingerprint: str) -> str | None: ...
    @abc.abstractmethod
    def put_fingerprint(self, fingerprint: str, run_id: str) -> None: ...
    @abc.abstractmethod
    def claim_dispatch(self, dispatch: OptimizationRunDispatch) -> bool: ...
    @abc.abstractmethod
    def write_dispatch(self, dispatch: OptimizationRunDispatch) -> None: ...
    @abc.abstractmethod
    def get_dispatch(self, run_id: str) -> OptimizationRunDispatch | None: ...


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write *data* to *path* atomically via a same-directory temp file + os.replace."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    fd_closed = False
    try:
        view = memoryview(data)
        while view:
            written = os.write(fd, view)
            view = view[written:]
        os.fsync(fd)
        os.close(fd)
        fd_closed = True
        os.replace(tmp, path)
    except Exception:
        if not fd_closed:
            os.close(fd)
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _atomic_write(path: Path, text: str) -> None:
    """Write *text* to *path* atomically via a same-directory temp file + os.replace."""
    _atomic_write_bytes(path, text.encode("utf-8"))


def _read_text(path: Path) -> str:
    """Read *path* as UTF-8 regardless of the interpreter's locale encoding.

    Pydantic's model_dump_json() emits raw non-ASCII, and _atomic_write
    persists it with str.encode(), which is always UTF-8. A bare read_text()
    would decode with the locale's preferred encoding and silently mojibake a
    non-ASCII run label under a non-UTF-8 locale.
    """
    return path.read_text(encoding="utf-8")


_SAFE_KEY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def _validate_run_id(run_id: str) -> str:
    """Reject traversal / multi-segment run_ids before touching filesystem or GCS."""
    if not _SAFE_KEY_RE.fullmatch(run_id) or ".." in run_id:
        raise RunNotFoundError(run_id)
    return run_id


def _validate_fingerprint(fingerprint: str) -> str:
    """Reject traversal / multi-segment fingerprint keys."""
    if not _SAFE_KEY_RE.fullmatch(fingerprint) or ".." in fingerprint:
        raise ValueError("invalid fingerprint")
    return fingerprint


class LocalOptimizationRunRegistry(OptimizationRunRegistry):
    def __init__(self, root: str) -> None:
        self._root = Path(root)
        self._runs = self._root / "runs"
        self._index = self._root / "index" / "by_fingerprint"

    def _run_dir(self, run_id: str) -> Path:
        safe_id = _validate_run_id(run_id)
        runs_root = self._runs.resolve()
        candidate = (self._runs / safe_id).resolve()
        if candidate == runs_root or not candidate.is_relative_to(runs_root):
            raise RunNotFoundError(run_id)
        return self._runs / safe_id

    def create(self, run: OptimizationRun) -> None:
        d = self._run_dir(run.run_id)
        d.mkdir(parents=True, exist_ok=True)
        _atomic_write(d / "record.json", run.model_dump_json(indent=2))

    def write_state(
        self, state: OptimizationRunState, *, expected_generation=None
    ) -> None:
        d = self._run_dir(state.run_id)
        if not d.is_dir():
            raise RunNotFoundError(state.run_id)
        _atomic_write(d / "state.json", state.model_dump_json(indent=2))

    def get_state_generation(self, run_id: str) -> int | None:
        return None  # local fs has no generation/precondition concept

    def write_result(self, run_id: str, result: dict) -> None:
        d = self._run_dir(run_id)
        if not d.is_dir():
            raise RunNotFoundError(run_id)
        _atomic_write_bytes(d / "result.json", orjson.dumps(result))

    def get_record(self, run_id: str) -> OptimizationRun:
        path = self._run_dir(run_id) / "record.json"
        if not path.is_file():
            raise RunNotFoundError(run_id)
        return OptimizationRun.model_validate_json(_read_text(path))

    def get_state(self, run_id: str) -> OptimizationRunState:
        path = self._run_dir(run_id) / "state.json"
        if not path.is_file():
            if not self._run_dir(run_id).is_dir():
                raise RunNotFoundError(run_id)
            return OptimizationRunState(run_id=run_id, status=RunStatus.QUEUED)
        return OptimizationRunState.model_validate_json(_read_text(path))

    def get_result(self, run_id: str) -> dict:
        path = self._run_dir(run_id) / "result.json"
        if not path.is_file():
            state = self.get_state(run_id)
            raise ResultNotReadyError(run_id, state.status.value)
        return orjson.loads(path.read_bytes())

    def list(self, *, model_id=None, status=None, limit=None):
        if not self._runs.is_dir():
            return []
        summaries: list[OptimizationRunSummary] = []
        for d in sorted(self._runs.iterdir()):
            record_path = d / "record.json"
            if not record_path.is_file():
                continue
            run = OptimizationRun.model_validate_json(_read_text(record_path))
            if model_id is not None and run.model_id != model_id:
                continue
            state = self.get_state(run.run_id)
            if status is not None and state.status != status:
                continue
            summaries.append(
                OptimizationRunSummary(
                    run_id=run.run_id,
                    label=run.label,
                    model_id=run.model_id,
                    config_summary=build_config_summary(run),
                    status=state.status,
                    created_at=run.created_at,
                    finished_at=state.finished_at,
                    headline=state.headline,
                )
            )
        summaries.sort(key=lambda s: s.created_at, reverse=True)
        return summaries[:limit] if limit else summaries

    def delete(self, run_id: str) -> None:
        d = self._run_dir(run_id)
        if not d.is_dir():
            raise RunNotFoundError(run_id)
        record_path = d / "record.json"
        if record_path.is_file():
            fp = OptimizationRun.model_validate_json(
                _read_text(record_path)
            ).config_fingerprint
            pointer = self._index / fp
            if pointer.is_file() and _read_text(pointer).strip() == run_id:
                pointer.unlink()
        for child in d.iterdir():
            child.unlink()
        d.rmdir()

    def find_by_fingerprint(self, fingerprint: str) -> str | None:
        try:
            safe_fp = _validate_fingerprint(fingerprint)
        except ValueError:
            return None
        pointer = self._index / safe_fp
        return _read_text(pointer).strip() if pointer.is_file() else None

    def put_fingerprint(self, fingerprint: str, run_id: str) -> None:
        safe_fp = _validate_fingerprint(fingerprint)
        _validate_run_id(run_id)
        self._index.mkdir(parents=True, exist_ok=True)
        _atomic_write(self._index / safe_fp, run_id)

    def claim_dispatch(self, dispatch: OptimizationRunDispatch) -> bool:
        """Create-if-absent claim of dispatch.json, atomically.

        A plain O_CREAT|O_EXCL open followed by a separate write is two
        steps: a process killed between them leaves a zero-byte dispatch.json
        that permanently loses every future claim (claim_dispatch always sees
        the file already exists) and makes get_dispatch raise a
        ValidationError out of reconcile_orphans and cancel forever after.
        Instead: write the full content to a temp file in the same directory
        (a single, complete write, so there is no partial-content window),
        then os.link() it into place -- link() raises FileExistsError if the
        target already exists, giving the same exclusivity atomically as a
        rename of an existing name never would.
        """
        d = self._run_dir(dispatch.run_id)
        if not d.is_dir():
            raise RunNotFoundError(dispatch.run_id)
        fd, tmp = tempfile.mkstemp(dir=d, suffix=".tmp")
        fd_closed = False
        try:
            os.write(fd, dispatch.model_dump_json(indent=2).encode())
            os.fsync(fd)
            os.close(fd)
            fd_closed = True
            try:
                os.link(tmp, d / "dispatch.json")
            except FileExistsError:
                return False
        finally:
            if not fd_closed:
                os.close(fd)
            try:
                os.unlink(tmp)
            except OSError:
                pass
        return True

    def write_dispatch(self, dispatch: OptimizationRunDispatch) -> None:
        d = self._run_dir(dispatch.run_id)
        if not d.is_dir():
            raise RunNotFoundError(dispatch.run_id)
        _atomic_write(d / "dispatch.json", dispatch.model_dump_json(indent=2))

    def get_dispatch(self, run_id: str) -> OptimizationRunDispatch | None:
        path = self._run_dir(run_id) / "dispatch.json"
        if not path.is_file():
            return None
        return OptimizationRunDispatch.model_validate_json(_read_text(path))


class GcsOptimizationRunRegistry(OptimizationRunRegistry):
    def __init__(self, bucket: str, prefix: str, *, client_factory=None) -> None:
        self._bucket_name = bucket
        self._prefix = prefix.rstrip("/")
        self._client_factory = client_factory or self._default_client
        self.client = self._client_factory()

    @staticmethod
    def _default_client():
        from google.cloud import storage  # lazy import

        return storage.Client()

    def _bucket(self):
        return self.client.bucket(self._bucket_name)

    def _run_prefix(self, run_id: str) -> str:
        safe_id = _validate_run_id(run_id)
        return f"{self._prefix}/runs/{safe_id}"

    def _blob(self, path: str):
        return self._bucket().blob(path)

    def create(self, run: OptimizationRun) -> None:
        self._blob(f"{self._run_prefix(run.run_id)}/record.json").upload_from_string(
            run.model_dump_json(indent=2)
        )

    def write_state(
        self, state: OptimizationRunState, *, expected_generation=None
    ) -> None:
        blob = self._blob(f"{self._run_prefix(state.run_id)}/state.json")
        kwargs = {}
        if expected_generation is not None:
            kwargs["if_generation_match"] = expected_generation
        blob.upload_from_string(state.model_dump_json(indent=2), **kwargs)

    def get_state_generation(self, run_id: str) -> int | None:
        blob = self._blob(f"{self._run_prefix(run_id)}/state.json")
        try:
            blob.reload()
        except NotFound:
            return None
        return blob.generation

    def write_result(self, run_id: str, result: dict) -> None:
        self._blob(f"{self._run_prefix(run_id)}/result.json").upload_from_string(
            orjson.dumps(result), content_type="application/json"
        )

    def get_record(self, run_id: str) -> OptimizationRun:
        blob = self._blob(f"{self._run_prefix(run_id)}/record.json")
        try:
            text = blob.download_as_text()
        except NotFound:
            raise RunNotFoundError(run_id) from None
        return OptimizationRun.model_validate_json(text)

    def get_state(self, run_id: str) -> OptimizationRunState:
        prefix = self._run_prefix(run_id)
        blob = self._blob(f"{prefix}/state.json")
        try:
            text = blob.download_as_text()
        except NotFound:
            if not self._blob(f"{prefix}/record.json").exists():
                raise RunNotFoundError(run_id) from None
            return OptimizationRunState(run_id=run_id, status=RunStatus.QUEUED)
        return OptimizationRunState.model_validate_json(text)

    def get_result(self, run_id: str) -> dict:
        blob = self._blob(f"{self._run_prefix(run_id)}/result.json")
        try:
            raw = blob.download_as_bytes()
        except NotFound:
            state = self.get_state(run_id)
            raise ResultNotReadyError(run_id, state.status.value) from None
        return orjson.loads(raw)

    def list(self, *, model_id=None, status=None, limit=None):
        prefix = f"{self._prefix}/runs/"
        record_blobs = [
            b
            for b in self._bucket().list_blobs(prefix=prefix)
            if b.name.endswith("/record.json")
        ]
        summaries: list[OptimizationRunSummary] = []
        for b in record_blobs:
            run = OptimizationRun.model_validate_json(b.download_as_text())
            if model_id is not None and run.model_id != model_id:
                continue
            state = self.get_state(run.run_id)
            if status is not None and state.status != status:
                continue
            summaries.append(
                OptimizationRunSummary(
                    run_id=run.run_id,
                    label=run.label,
                    model_id=run.model_id,
                    config_summary=build_config_summary(run),
                    status=state.status,
                    created_at=run.created_at,
                    finished_at=state.finished_at,
                    headline=state.headline,
                )
            )
        summaries.sort(key=lambda s: s.created_at, reverse=True)
        return summaries[:limit] if limit else summaries

    def delete(self, run_id: str) -> None:
        prefix = self._run_prefix(run_id)
        record = self._blob(f"{prefix}/record.json")
        try:
            record_text = record.download_as_text()
        except NotFound:
            raise RunNotFoundError(run_id) from None
        fp = OptimizationRun.model_validate_json(record_text).config_fingerprint
        pointer = self._blob(f"{self._prefix}/index/by_fingerprint/{fp}")
        try:
            if pointer.download_as_text().strip() == run_id:
                pointer.delete()
        except NotFound:
            pass
        for name in (
            f"{prefix}/record.json",
            f"{prefix}/state.json",
            f"{prefix}/result.json",
            f"{prefix}/dispatch.json",
        ):
            try:
                self._blob(name).delete()
            except NotFound:
                pass

    def find_by_fingerprint(self, fingerprint: str) -> str | None:
        try:
            safe_fp = _validate_fingerprint(fingerprint)
        except ValueError:
            return None
        blob = self._blob(f"{self._prefix}/index/by_fingerprint/{safe_fp}")
        try:
            return blob.download_as_text().strip()
        except NotFound:
            return None

    def put_fingerprint(self, fingerprint: str, run_id: str) -> None:
        safe_fp = _validate_fingerprint(fingerprint)
        _validate_run_id(run_id)
        self._blob(f"{self._prefix}/index/by_fingerprint/{safe_fp}").upload_from_string(
            run_id
        )

    def claim_dispatch(self, dispatch: OptimizationRunDispatch) -> bool:
        blob = self._blob(f"{self._run_prefix(dispatch.run_id)}/dispatch.json")
        try:
            blob.upload_from_string(
                dispatch.model_dump_json(indent=2), if_generation_match=0
            )
        except PreconditionFailed:
            return False  # another instance claimed this run first
        return True

    def write_dispatch(self, dispatch: OptimizationRunDispatch) -> None:
        self._blob(
            f"{self._run_prefix(dispatch.run_id)}/dispatch.json"
        ).upload_from_string(dispatch.model_dump_json(indent=2))

    def get_dispatch(self, run_id: str) -> OptimizationRunDispatch | None:
        blob = self._blob(f"{self._run_prefix(run_id)}/dispatch.json")
        try:
            text = blob.download_as_text()
        except NotFound:
            return None
        return OptimizationRunDispatch.model_validate_json(text)
