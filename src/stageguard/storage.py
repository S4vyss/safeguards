"""Checkpoint storage abstraction with atomic local and Google Cloud Storage backends."""

from __future__ import annotations

import hashlib
import os
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from stageguard.exceptions import (
    ConcurrentWriteError,
    InvalidKeyError,
    ObjectNotFoundError,
)


def validate_key(key: str) -> str:
    """Validate and normalize a logical object key, blocking path traversal."""
    if not key or key.startswith("/") or key.endswith("/"):
        raise InvalidKeyError(f"Invalid storage key: {key!r}")
    if "\\" in key or any(ord(ch) < 32 for ch in key):
        raise InvalidKeyError(f"Storage key contains disallowed characters: {key!r}")
    segments = key.split("/")
    for seg in segments:
        if not seg or seg in (".", ".."):
            raise InvalidKeyError(f"Invalid path segment in storage key: {key!r}")
    return key


def _validate_prefix(prefix: str) -> str:
    if not prefix:
        return ""
    trimmed = prefix.rstrip("/")
    if not trimmed:
        raise InvalidKeyError(f"Invalid storage prefix: {prefix!r}")
    validate_key(trimmed)
    return prefix


@dataclass(frozen=True)
class StoredObject:
    """Bytes retrieved from or written to a checkpoint store."""

    key: str
    data: bytes
    generation: str


class CheckpointStore(Protocol):
    """Minimal object-store contract required by ``StageRunner``."""

    def get(self, key: str) -> StoredObject:
        """Fetch an object or raise ``ObjectNotFoundError``."""
        ...

    def put_if_absent(self, key: str, data: bytes) -> StoredObject:
        """Atomically create a new object or raise ``ConcurrentWriteError`` if it exists."""
        ...

    def put_atomic(self, key: str, data: bytes) -> StoredObject:
        """Atomically write or replace an object so readers never see partial bytes."""
        ...

    def list_keys(self, prefix: str = "") -> list[str]:
        """Return sorted logical keys matching ``prefix``."""
        ...


class LocalStore:
    """Filesystem-backed checkpoint store with atomic writes and traversal protection."""

    def __init__(self, root: Path | str) -> None:
        self._root = Path(root).resolve()
        self._root.mkdir(parents=True, exist_ok=True)

    def _resolve(self, key: str) -> Path:
        validated = validate_key(key)
        target = (self._root / validated).resolve()
        if not target.is_relative_to(self._root) or target == self._root:
            raise InvalidKeyError(f"Key escapes store root: {key!r}")
        return target

    @staticmethod
    def _generation(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    @staticmethod
    def _write_temp_file(parent: Path, data: bytes) -> Path:
        parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".tmp-", dir=parent)
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
        return tmp_path

    def get(self, key: str) -> StoredObject:
        target = self._resolve(key)
        try:
            data = target.read_bytes()
        except FileNotFoundError as exc:
            raise ObjectNotFoundError(f"Object not found: {key!r}") from exc
        return StoredObject(key=key, data=data, generation=self._generation(data))

    def put_atomic(self, key: str, data: bytes) -> StoredObject:
        target = self._resolve(key)
        tmp_path = self._write_temp_file(target.parent, data)
        try:
            os.replace(tmp_path, target)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
        return StoredObject(key=key, data=data, generation=self._generation(data))

    def put_if_absent(self, key: str, data: bytes) -> StoredObject:
        target = self._resolve(key)
        tmp_path = self._write_temp_file(target.parent, data)
        try:
            os.link(tmp_path, target)
        except FileExistsError as exc:
            raise ConcurrentWriteError(f"Object already exists: {key!r}") from exc
        finally:
            tmp_path.unlink(missing_ok=True)
        return StoredObject(key=key, data=data, generation=self._generation(data))

    def list_keys(self, prefix: str = "") -> list[str]:
        checked_prefix = _validate_prefix(prefix)
        keys: list[str] = []
        for path in self._root.rglob("*"):
            if not path.is_file() or path.name.startswith(".tmp-"):
                continue
            rel = path.relative_to(self._root).as_posix()
            if rel.startswith(checked_prefix):
                keys.append(rel)
        keys.sort()
        return keys


class _GCSBlobProtocol(Protocol):
    name: str
    generation: int | str | None

    def download_as_bytes(self) -> bytes: ...

    def upload_from_string(
        self,
        data: bytes | str,
        *,
        content_type: str | None = None,
        if_generation_match: int | None = None,
    ) -> None: ...


class _GCSBucketProtocol(Protocol):
    def blob(self, blob_name: str) -> _GCSBlobProtocol: ...

    def list_blobs(self, *, prefix: str | None = None) -> Iterable[_GCSBlobProtocol]: ...


def _is_gcs_status(exc: Exception, status_code: int, class_name: str) -> bool:
    code: Any = getattr(exc, "code", None)
    if code == status_code:
        return True
    return type(exc).__name__ == class_name


class GCSStore:
    """Google Cloud Storage checkpoint store using ``if_generation_match=0`` for exclusivity.

    Pass either ``bucket_name`` (lazily imports ``google.cloud.storage``) or an already
    constructed/fake ``bucket`` implementing the minimal GCS bucket interface.
    """

    def __init__(
        self,
        bucket_name: str | None = None,
        *,
        bucket: _GCSBucketProtocol | None = None,
        prefix: str = "",
    ) -> None:
        if (bucket_name is None) == (bucket is None):
            raise ValueError("Provide exactly one of bucket_name or bucket")

        if prefix:
            normalized = validate_key(prefix.strip("/"))
            self._prefix = f"{normalized}/"
        else:
            self._prefix = ""

        if bucket is not None:
            self._bucket: _GCSBucketProtocol = bucket
        else:
            assert bucket_name is not None
            try:
                from google.cloud import storage  # type: ignore[import-not-found]
            except ImportError as exc:
                raise ImportError(
                    "GCSStore requires optional dependency 'google-cloud-storage'. "
                    "Install with: pip install 'stageguard[gcs]'"
                ) from exc
            self._bucket = storage.Client().bucket(bucket_name)

    def _object_name(self, key: str) -> str:
        return f"{self._prefix}{validate_key(key)}"

    def get(self, key: str) -> StoredObject:
        blob = self._bucket.blob(self._object_name(key))
        try:
            data = blob.download_as_bytes()
        except Exception as exc:
            if _is_gcs_status(exc, 404, "NotFound"):
                raise ObjectNotFoundError(f"Object not found in GCS: {key!r}") from exc
            raise
        gen = str(blob.generation) if blob.generation is not None else ""
        return StoredObject(key=key, data=data, generation=gen)

    def put_if_absent(self, key: str, data: bytes) -> StoredObject:
        blob = self._bucket.blob(self._object_name(key))
        try:
            blob.upload_from_string(
                data,
                content_type="application/octet-stream",
                if_generation_match=0,
            )
        except Exception as exc:
            if _is_gcs_status(exc, 412, "PreconditionFailed"):
                raise ConcurrentWriteError(f"Object already exists in GCS: {key!r}") from exc
            raise
        gen = str(blob.generation) if blob.generation is not None else ""
        return StoredObject(key=key, data=data, generation=gen)

    def put_atomic(self, key: str, data: bytes) -> StoredObject:
        blob = self._bucket.blob(self._object_name(key))
        blob.upload_from_string(data, content_type="application/octet-stream")
        gen = str(blob.generation) if blob.generation is not None else ""
        return StoredObject(key=key, data=data, generation=gen)

    def list_keys(self, prefix: str = "") -> list[str]:
        checked_prefix = _validate_prefix(prefix)
        full_prefix = f"{self._prefix}{checked_prefix}"
        keys: list[str] = []
        for blob in self._bucket.list_blobs(prefix=full_prefix or None):
            name = blob.name
            if self._prefix:
                if not name.startswith(self._prefix):
                    continue
                name = name[len(self._prefix) :]
            keys.append(name)
        keys.sort()
        return keys
