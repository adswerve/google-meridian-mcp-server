"""Minimal in-memory stand-in for the google-cloud-storage surface we use."""

from __future__ import annotations

from google.api_core.exceptions import NotFound, PreconditionFailed


class FakeBlob:
    def __init__(self, store: dict, name: str, counters: dict):
        self._store = store
        self.name = name
        self._counters = counters

    @property
    def generation(self):
        entry = self._store.get(self.name)
        return entry[1] if entry else None

    def exists(self):
        self._counters["__exists__"] = self._counters.get("__exists__", 0) + 1
        return self.name in self._store

    def reload(self):
        if self.name not in self._store:
            raise NotFound(self.name)

    def upload_from_string(self, data: str | bytes, *, if_generation_match=None, **_):
        cur = self._store.get(self.name)
        cur_gen = cur[1] if cur else 0
        if if_generation_match is not None and if_generation_match != cur_gen:
            raise PreconditionFailed(self.name)
        raw = data.encode("utf-8") if isinstance(data, str) else bytes(data)
        self._store[self.name] = (raw, cur_gen + 1)

    def download_as_bytes(self) -> bytes:
        basename = self.name.rsplit("/", 1)[-1]
        self._counters[basename] = self._counters.get(basename, 0) + 1
        entry = self._store.get(self.name)
        if entry is None:
            raise NotFound(self.name)
        payload = entry[0]
        return payload.encode("utf-8") if isinstance(payload, str) else payload

    def download_as_text(self) -> str:
        return self.download_as_bytes().decode("utf-8")

    def delete(self):
        if self.name not in self._store:
            raise NotFound(self.name)
        del self._store[self.name]


class FakeBucket:
    def __init__(self, store, counters):
        self._store = store
        self._counters = counters

    def blob(self, name):
        return FakeBlob(self._store, name, self._counters)

    def list_blobs(self, prefix="", delimiter=None):
        # delimiter is accepted but ignored — the registry never passes it.
        names = [n for n in self._store if n.startswith(prefix)]
        return [FakeBlob(self._store, n, self._counters) for n in names]


class FakeGcsClient:
    def __init__(self):
        self._store: dict = {}
        self._counters: dict = {}

    def bucket(self, name):
        return FakeBucket(self._store, self._counters)

    def reads_of(self, basename: str) -> int:
        return self._counters.get(basename, 0)

    def exists_calls(self) -> int:
        return self._counters.get("__exists__", 0)
