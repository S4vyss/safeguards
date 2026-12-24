"""Resumable multi-stage runner with source manifest verification."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from stageguard.exceptions import (
    CorruptedCheckpointError,
    ObjectNotFoundError,
    SourceChangedError,
    StageVersionMismatchError,
)
from stageguard.storage import CheckpointStore, validate_key

_HASH_CHUNK_BYTES = 64 * 1024


def _canonical_json_bytes(payload: Any) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> tuple[int, str]:
    hasher = hashlib.sha256()
    total = 0
    with path.open("rb") as handle:
        while chunk := handle.read(_HASH_CHUNK_BYTES):
            total += len(chunk)
            hasher.update(chunk)
    return total, hasher.hexdigest()


@dataclass(frozen=True)
class InputFileHash:
    """Content digest metadata for a single input file."""

    relative_path: str
    size_bytes: int
    sha256: str


@dataclass(frozen=True)
class ExecutionPlan:
    """Immutable manifest pinning inputs and stage versions for a run."""

    run_id: str
    input_fingerprint: str
    files: tuple[InputFileHash, ...]
    stage_versions: dict[str, str]


class Stage(Protocol):
    """Contract implemented by each resumable pipeline stage."""

    name: str
    version: str

    def run(self, inputs_dir: Path, prev_outputs: Mapping[str, Any]) -> dict[str, Any]:
        """Execute the stage and return a JSON-serializable output dictionary."""
        ...


@dataclass(frozen=True)
class RunResult:
    """Summary of a completed ``StageRunner.execute`` call."""

    run_id: str
    input_fingerprint: str
    reused_stages: tuple[str, ...]
    executed_stages: tuple[str, ...]
    outputs: dict[str, dict[str, Any]]


def compute_input_manifest(inputs_dir: Path | str) -> tuple[str, tuple[InputFileHash, ...]]:
    """Compute a deterministic SHA-256 manifest across all regular files in ``inputs_dir``."""
    root = Path(inputs_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"inputs_dir is not a directory: {root}")

    file_entries: list[InputFileHash] = []
    candidates = sorted(
        (p for p in root.rglob("*") if p.is_file()),
        key=lambda p: p.relative_to(root).as_posix(),
    )
    for path in candidates:
        resolved = path.resolve()
        if not resolved.is_relative_to(root):
            raise ValueError(f"Input file resolves outside inputs_dir: {path}")
        size_bytes, digest = _sha256_file(resolved)
        file_entries.append(
            InputFileHash(
                relative_path=path.relative_to(root).as_posix(),
                size_bytes=size_bytes,
                sha256=digest,
            )
        )

    serializable = [
        {
            "relative_path": f.relative_path,
            "size_bytes": f.size_bytes,
            "sha256": f.sha256,
        }
        for f in file_entries
    ]
    fingerprint = _sha256_bytes(_canonical_json_bytes(serializable))
    return fingerprint, tuple(file_entries)


def _serialize_plan(plan: ExecutionPlan) -> bytes:
    body = {
        "run_id": plan.run_id,
        "input_fingerprint": plan.input_fingerprint,
        "files": [
            {
                "relative_path": f.relative_path,
                "size_bytes": f.size_bytes,
                "sha256": f.sha256,
            }
            for f in plan.files
        ],
        "stage_versions": plan.stage_versions,
    }
    envelope = {
        "plan": body,
        "plan_sha256": _sha256_bytes(_canonical_json_bytes(body)),
    }
    return _canonical_json_bytes(envelope)


def _deserialize_plan(raw: bytes, key: str) -> ExecutionPlan:
    try:
        envelope = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CorruptedCheckpointError(f"Invalid JSON in plan {key!r}") from exc

    if not isinstance(envelope, dict) or "plan" not in envelope or "plan_sha256" not in envelope:
        raise CorruptedCheckpointError(f"Malformed plan envelope in {key!r}")

    body = envelope["plan"]
    expected_hash = envelope["plan_sha256"]
    if not isinstance(body, dict) or not isinstance(expected_hash, str):
        raise CorruptedCheckpointError(f"Malformed plan payload in {key!r}")
    if _sha256_bytes(_canonical_json_bytes(body)) != expected_hash:
        raise CorruptedCheckpointError(f"Checksum mismatch in plan {key!r}")

    try:
        files = tuple(
            InputFileHash(
                relative_path=str(item["relative_path"]),
                size_bytes=int(item["size_bytes"]),
                sha256=str(item["sha256"]),
            )
            for item in body["files"]
        )
        stage_versions = {str(k): str(v) for k, v in body["stage_versions"].items()}
        return ExecutionPlan(
            run_id=str(body["run_id"]),
            input_fingerprint=str(body["input_fingerprint"]),
            files=files,
            stage_versions=stage_versions,
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise CorruptedCheckpointError(f"Incomplete plan fields in {key!r}") from exc


def _diff_manifests(
    stored: tuple[InputFileHash, ...],
    current: tuple[InputFileHash, ...],
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    stored_map = {f.relative_path: f.sha256 for f in stored}
    current_map = {f.relative_path: f.sha256 for f in current}
    added = tuple(sorted(current_map.keys() - stored_map.keys()))
    removed = tuple(sorted(stored_map.keys() - current_map.keys()))
    modified = tuple(
        sorted(
            path
            for path in stored_map.keys() & current_map.keys()
            if stored_map[path] != current_map[path]
        )
    )
    return added, removed, modified


class StageRunner:
    """Executes ordered stages with atomic checkpoint persistence and strict resume checks.

    On resume:
    - If input files changed relative to the stored plan, raises ``SourceChangedError``
      before executing any stage.
    - Completed stages whose checkpoint checksum, input fingerprint, and stage version
      match are reused without re-running.
    - If a stage's ``version`` differs from its persisted checkpoint, raises
      ``StageVersionMismatchError`` (fail-closed rather than silently mixing outputs).
    """

    def __init__(self, store: CheckpointStore) -> None:
        self._store = store

    def execute(
        self,
        run_id: str,
        inputs_dir: Path | str,
        stages: Sequence[Stage],
    ) -> RunResult:
        validate_key(run_id)
        if not stages:
            raise ValueError("stages must be non-empty")

        seen_names: set[str] = set()
        stage_versions: dict[str, str] = {}
        for stage in stages:
            validate_key(stage.name)
            if stage.name in seen_names:
                raise ValueError(f"Duplicate stage name: {stage.name!r}")
            seen_names.add(stage.name)
            stage_versions[stage.name] = stage.version

        inputs_path = Path(inputs_dir).resolve()
        fingerprint, files = compute_input_manifest(inputs_path)
        current_plan = ExecutionPlan(
            run_id=run_id,
            input_fingerprint=fingerprint,
            files=files,
            stage_versions=stage_versions,
        )

        plan_key = f"plans/{run_id}.json"
        try:
            stored_obj = self._store.get(plan_key)
        except ObjectNotFoundError:
            self._store.put_if_absent(plan_key, _serialize_plan(current_plan))
        else:
            stored_plan = _deserialize_plan(stored_obj.data, plan_key)
            if stored_plan.input_fingerprint != current_plan.input_fingerprint:
                added, removed, modified = _diff_manifests(stored_plan.files, current_plan.files)
                raise SourceChangedError(
                    run_id,
                    added=added,
                    removed=removed,
                    modified=modified,
                )

        outputs: dict[str, dict[str, Any]] = {}
        reused: list[str] = []
        executed: list[str] = []

        for stage in stages:
            ckpt_key = f"runs/{run_id}/stages/{stage.name}.json"
            loaded = self._try_load_checkpoint(
                key=ckpt_key,
                stage=stage,
                expected_fingerprint=fingerprint,
            )
            if loaded is not None:
                outputs[stage.name] = loaded
                reused.append(stage.name)
                continue

            stage_output = stage.run(inputs_path, dict(outputs))
            if not isinstance(stage_output, dict):
                raise TypeError(f"Stage {stage.name!r} must return a dict")

            self._save_checkpoint(
                key=ckpt_key,
                stage=stage,
                input_fingerprint=fingerprint,
                output=stage_output,
            )
            outputs[stage.name] = stage_output
            executed.append(stage.name)

        return RunResult(
            run_id=run_id,
            input_fingerprint=fingerprint,
            reused_stages=tuple(reused),
            executed_stages=tuple(executed),
            outputs=outputs,
        )

    def _try_load_checkpoint(
        self,
        *,
        key: str,
        stage: Stage,
        expected_fingerprint: str,
    ) -> dict[str, Any] | None:
        try:
            stored = self._store.get(key)
        except ObjectNotFoundError:
            return None

        try:
            envelope = json.loads(stored.data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise CorruptedCheckpointError(f"Invalid JSON in checkpoint {key!r}") from exc

        if not isinstance(envelope, dict):
            raise CorruptedCheckpointError(f"Checkpoint {key!r} is not a JSON object")

        required = ("stage_name", "stage_version", "input_fingerprint", "output", "output_sha256")
        if any(field not in envelope for field in required):
            raise CorruptedCheckpointError(f"Checkpoint {key!r} is missing required fields")

        output = envelope["output"]
        if not isinstance(output, dict) or not isinstance(envelope["output_sha256"], str):
            raise CorruptedCheckpointError(f"Malformed output payload in checkpoint {key!r}")

        actual_hash = _sha256_bytes(_canonical_json_bytes(output))
        if actual_hash != envelope["output_sha256"]:
            raise CorruptedCheckpointError(f"Checksum mismatch in checkpoint {key!r}")

        if envelope["stage_name"] != stage.name:
            raise CorruptedCheckpointError(
                f"Stage name mismatch in {key!r}: expected {stage.name!r}, "
                f"found {envelope['stage_name']!r}"
            )

        if envelope["input_fingerprint"] != expected_fingerprint:
            raise CorruptedCheckpointError(f"Input fingerprint mismatch in checkpoint {key!r}")

        if envelope["stage_version"] != stage.version:
            raise StageVersionMismatchError(
                f"Stage {stage.name!r} version changed from {envelope['stage_version']!r} "
                f"to {stage.version!r}"
            )

        return output

    def _save_checkpoint(
        self,
        *,
        key: str,
        stage: Stage,
        input_fingerprint: str,
        output: dict[str, Any],
    ) -> None:
        output_hash = _sha256_bytes(_canonical_json_bytes(output))
        envelope = {
            "stage_name": stage.name,
            "stage_version": stage.version,
            "input_fingerprint": input_fingerprint,
            "output": output,
            "output_sha256": output_hash,
        }
        self._store.put_atomic(key, _canonical_json_bytes(envelope))
