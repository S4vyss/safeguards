"""Tests for LocalStore atomicity/security and GCSStore contract behavior."""

from __future__ import annotations

import threading
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from stageguard import (
    ConcurrentWriteError,
    GCSStore,
    InvalidKeyError,
    LocalStore,
    ObjectNotFoundError,
)


class _FakeNotFound(Exception):
    code = 404


class _FakePreconditionFailed(Exception):
    code = 412


class _FakeBlob:
    def __init__(self, bucket: _FakeBucket, name: str) -> None:
        self._bucket = bucket
        self.name = name
        self.generation: int | str | None = None

    def download_as_bytes(self) -> bytes:
        entry = self._bucket.objects.get(self.name)
        if entry is None:
            raise _FakeNotFound(self.name)
        data, gen = entry
        self.generation = gen
        return data

    def upload_from_string(
        self,
        data: bytes | str,
        *,
        content_type: str | None = None,
        if_generation_match: int | None = None,
    ) -> None:
        raw = data.encode("utf-8") if isinstance(data, str) else data
        self._bucket.recorded_uploads.append((self.name, if_generation_match, content_type))
        exists = self.name in self._bucket.objects
        if if_generation_match == 0 and exists:
            raise _FakePreconditionFailed(f"{self.name} already exists")
        next_gen = (self._bucket.objects[self.name][1] + 1) if exists else 1
        self._bucket.objects[self.name] = (raw, next_gen)
        self.generation = next_gen


class _FakeBucket:
    def __init__(self) -> None:
        self.objects: dict[str, tuple[bytes, int]] = {}
        self.recorded_uploads: list[tuple[str, int | None, str | None]] = []

    def blob(self, blob_name: str) -> _FakeBlob:
        return _FakeBlob(self, blob_name)

    def list_blobs(self, *, prefix: str | None = None) -> Iterable[_FakeBlob]:
        for name in sorted(self.objects):
            if prefix is None or name.startswith(prefix):
                yield _FakeBlob(self, name)


def test_local_store_roundtrip_and_list_keys(tmp_path: Path) -> None:
    store = LocalStore(tmp_path / "checkpoints")

    with pytest.raises(ObjectNotFoundError):
        store.get("plans/missing.json")

    obj = store.put_if_absent("plans/run-1.json", b'{"v":1}')
    assert obj.data == b'{"v":1}'
    assert store.get("plans/run-1.json").data == b'{"v":1}'

    # Atomic overwrite updates data and generation
    updated = store.put_atomic("plans/run-1.json", b'{"v":2}')
    assert updated.generation != obj.generation
    assert store.get("plans/run-1.json").data == b'{"v":2}'

    store.put_atomic("runs/run-1/stages/s1.json", b"{}")
    assert store.list_keys() == ["plans/run-1.json", "runs/run-1/stages/s1.json"]
    assert store.list_keys("runs/run-1/") == ["runs/run-1/stages/s1.json"]


@pytest.mark.parametrize(
    "bad_key",
    [
        "",
        "/etc/passwd",
        "../escape.json",
        "plans/../../escape.json",
        "plans//double.json",
        "plans/./dot.json",
        "plans\\windows.json",
        "plans/bad\x00key.json",
        "plans/trailing/",
    ],
)
def test_local_store_prevents_path_traversal(tmp_path: Path, bad_key: str) -> None:
    store = LocalStore(tmp_path / "checkpoints")
    with pytest.raises(InvalidKeyError):
        store.put_atomic(bad_key, b"x")
    with pytest.raises(InvalidKeyError):
        store.get(bad_key)


def test_local_store_put_if_absent_race_under_threads(tmp_path: Path) -> None:
    store = LocalStore(tmp_path / "checkpoints")
    workers = 16
    barrier = threading.Barrier(workers)

    def attempt(idx: int) -> str:
        barrier.wait()
        try:
            store.put_if_absent("plans/contested.json", f"writer-{idx}".encode())
            return "won"
        except ConcurrentWriteError:
            return "lost"

    with ThreadPoolExecutor(max_workers=workers) as pool:
        outcomes = list(pool.map(attempt, range(workers)))

    assert outcomes.count("won") == 1
    assert outcomes.count("lost") == workers - 1
    assert store.list_keys() == ["plans/contested.json"]


def test_gcs_store_uses_if_generation_match_zero_and_maps_errors() -> None:
    bucket = _FakeBucket()
    store = GCSStore(bucket=bucket, prefix="audits/prod")

    with pytest.raises(ObjectNotFoundError):
        store.get("plans/run-1.json")

    created = store.put_if_absent("plans/run-1.json", b'{"ok":true}')
    assert created.generation == "1"
    assert bucket.recorded_uploads[-1] == (
        "audits/prod/plans/run-1.json",
        0,
        "application/octet-stream",
    )

    with pytest.raises(ConcurrentWriteError):
        store.put_if_absent("plans/run-1.json", b'{"ok":false}')

    fetched = store.get("plans/run-1.json")
    assert fetched.data == b'{"ok":true}'
    assert fetched.generation == "1"

    store.put_atomic("runs/run-1/stages/extract.json", b"{}")
    assert store.list_keys("runs/") == ["runs/run-1/stages/extract.json"]
