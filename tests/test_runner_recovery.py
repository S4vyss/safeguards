"""Tests for StageRunner checkpoint reuse, source validation, and corruption handling."""

from __future__ import annotations

import json
import threading
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from stageguard import (
    ConcurrentWriteError,
    CorruptedCheckpointError,
    LocalStore,
    SourceChangedError,
    StageRunner,
    StageVersionMismatchError,
)


class _CountingStage:
    def __init__(
        self,
        name: str,
        *,
        version: str = "1",
        fail_times: int = 0,
    ) -> None:
        self.name = name
        self.version = version
        self.calls = 0
        self._fail_times = fail_times

    def run(self, inputs_dir: Path, prev_outputs: Mapping[str, Any]) -> dict[str, Any]:
        self.calls += 1
        if self.calls <= self._fail_times:
            raise RuntimeError(f"simulated crash in {self.name}")
        files = sorted(
            p.relative_to(inputs_dir).as_posix()
            for p in inputs_dir.rglob("*")
            if p.is_file()
        )
        return {
            "stage": self.name,
            "files": files,
            "prev_keys": sorted(prev_outputs.keys()),
        }


def _seed_inputs(inputs_dir: Path) -> None:
    inputs_dir.mkdir(parents=True, exist_ok=True)
    (inputs_dir / "a.txt").write_text("alpha", encoding="utf-8")
    sub = inputs_dir / "nested"
    sub.mkdir()
    (sub / "b.txt").write_text("beta", encoding="utf-8")


def test_runner_reuses_completed_stages_after_crash(tmp_path: Path) -> None:
    inputs = tmp_path / "inputs"
    _seed_inputs(inputs)
    store = LocalStore(tmp_path / "store")
    runner = StageRunner(store)

    s1 = _CountingStage("extract")
    s2 = _CountingStage("score", fail_times=1)
    s3 = _CountingStage("aggregate")

    with pytest.raises(RuntimeError, match="simulated crash in score"):
        runner.execute("run-1", inputs, [s1, s2, s3])

    assert (s1.calls, s2.calls, s3.calls) == (1, 1, 0)

    # Resume same run_id: extract is reused, score and aggregate execute
    result = runner.execute("run-1", inputs, [s1, s2, s3])
    assert (s1.calls, s2.calls, s3.calls) == (1, 2, 1)
    assert result.reused_stages == ("extract",)
    assert result.executed_stages == ("score", "aggregate")
    assert result.outputs["aggregate"]["prev_keys"] == ["extract", "score"]

    # Third run reuses everything
    result2 = runner.execute("run-1", inputs, [s1, s2, s3])
    assert (s1.calls, s2.calls, s3.calls) == (1, 2, 1)
    assert result2.reused_stages == ("extract", "score", "aggregate")
    assert result2.executed_stages == ()


def test_runner_blocks_recovery_when_sources_change(tmp_path: Path) -> None:
    inputs = tmp_path / "inputs"
    _seed_inputs(inputs)
    store = LocalStore(tmp_path / "store")
    runner = StageRunner(store)

    s1 = _CountingStage("extract")
    s2 = _CountingStage("score", fail_times=1)
    with pytest.raises(RuntimeError):
        runner.execute("run-1", inputs, [s1, s2])

    # Modify 1 byte, add a file, and remove a file
    (inputs / "a.txt").write_text("alphA", encoding="utf-8")
    (inputs / "c.txt").write_text("gamma", encoding="utf-8")
    (inputs / "nested" / "b.txt").unlink()

    s1_resume = _CountingStage("extract")
    s2_resume = _CountingStage("score")
    with pytest.raises(SourceChangedError) as exc_info:
        runner.execute("run-1", inputs, [s1_resume, s2_resume])

    assert exc_info.value.added == ("c.txt",)
    assert exc_info.value.removed == ("nested/b.txt",)
    assert exc_info.value.modified == ("a.txt",)
    assert (s1_resume.calls, s2_resume.calls) == (0, 0)


def test_runner_rejects_corrupted_checkpoint_json_and_checksum(tmp_path: Path) -> None:
    inputs = tmp_path / "inputs"
    _seed_inputs(inputs)
    store = LocalStore(tmp_path / "store")
    runner = StageRunner(store)

    s1 = _CountingStage("extract")
    runner.execute("run-1", inputs, [s1])

    ckpt_key = "runs/run-1/stages/extract.json"

    # Case 1: tampered payload (valid JSON, wrong checksum)
    raw = json.loads(store.get(ckpt_key).data.decode("utf-8"))
    raw["output"]["stage"] = "tampered"
    store.put_atomic(ckpt_key, json.dumps(raw).encode("utf-8"))

    with pytest.raises(CorruptedCheckpointError, match="Checksum mismatch"):
        runner.execute("run-1", inputs, [_CountingStage("extract")])

    # Case 2: truncated/invalid JSON
    store.put_atomic(ckpt_key, b"{not valid json")
    with pytest.raises(CorruptedCheckpointError, match="Invalid JSON"):
        runner.execute("run-1", inputs, [_CountingStage("extract")])


def test_runner_rejects_corrupted_plan(tmp_path: Path) -> None:
    inputs = tmp_path / "inputs"
    _seed_inputs(inputs)
    store = LocalStore(tmp_path / "store")
    runner = StageRunner(store)

    runner.execute("run-1", inputs, [_CountingStage("extract")])
    store.put_atomic("plans/run-1.json", b"corrupted")

    with pytest.raises(CorruptedCheckpointError):
        runner.execute("run-1", inputs, [_CountingStage("extract")])


def test_runner_blocks_on_stage_version_mismatch(tmp_path: Path) -> None:
    inputs = tmp_path / "inputs"
    _seed_inputs(inputs)
    store = LocalStore(tmp_path / "store")
    runner = StageRunner(store)

    runner.execute("run-1", inputs, [_CountingStage("extract", version="1")])

    with pytest.raises(StageVersionMismatchError):
        runner.execute("run-1", inputs, [_CountingStage("extract", version="2")])


def test_runner_concurrent_first_run_fails_closed(tmp_path: Path) -> None:
    inputs = tmp_path / "inputs"
    _seed_inputs(inputs)
    store = LocalStore(tmp_path / "store")
    barrier = threading.Barrier(2)

    def start_run(_: int) -> str:
        runner = StageRunner(store)
        barrier.wait()
        try:
            runner.execute("race-run", inputs, [_CountingStage("extract")])
            return "ok"
        except ConcurrentWriteError:
            return "conflict"

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(start_run, range(2)))

    # Either one wins plan creation and the other gets ConcurrentWriteError,
    # or the second arrives right after plan creation and cleanly resumes.
    assert "ok" in outcomes
    assert all(o in ("ok", "conflict") for o in outcomes)
