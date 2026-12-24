"""Runnable CLI demo: crash, resume, and concurrent SQLite budget accounting.

Run twice to observe stage reuse and fail-closed budget accounting:
    python examples/batch_pipeline.py --work-dir /tmp/sg-demo --crash-stage-2
    python examples/batch_pipeline.py --work-dir /tmp/sg-demo
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from stageguard import (
    BudgetLedger,
    CallOutcome,
    LocalStore,
    Stage,
    StageRunner,
    execute_with_budget,
)


class _SimulatedTimeout(RuntimeError):
    pass


class ScoreDocumentsStage:
    """Scores each input file concurrently against a simulated metered API."""

    name = "score_documents"
    version = "1"

    def __init__(self, ledger: BudgetLedger, run_id: str, workers: int = 4) -> None:
        self._ledger = ledger
        self._run_id = run_id
        self._workers = workers

    def run(self, inputs_dir: Path, prev_outputs: Mapping[str, Any]) -> dict[str, Any]:
        del prev_outputs
        files = sorted(p for p in inputs_dir.rglob("*.txt") if p.is_file())

        def score_one(path: Path) -> tuple[str, dict[str, int]]:
            rel = path.relative_to(inputs_dir).as_posix()
            text = path.read_text(encoding="utf-8")
            attempts = 0

            def fake_api_call() -> CallOutcome[dict[str, int]]:
                nonlocal attempts
                attempts += 1
                # Simulate one ambiguous timeout on doc_2 to demonstrate fail-closed retention
                if path.name == "doc_2.txt" and attempts == 1:
                    raise _SimulatedTimeout("simulated provider timeout")
                words = len(text.split())
                actual_micros = words * 100
                return CallOutcome(value={"words": words}, actual_micros=actual_micros)

            result = execute_with_budget(
                self._ledger,
                run_id=self._run_id,
                call_id=f"score:{rel}",
                estimated_micros=2_000,
                fn=fake_api_call,
                max_attempts=3,
                is_retryable=lambda exc: isinstance(exc, _SimulatedTimeout),
                base_delay_s=0.01,
            )
            return rel, result

        with ThreadPoolExecutor(max_workers=self._workers) as pool:
            scored = dict(pool.map(score_one, files))
        return {"scores": scored}


class SummarizeStage:
    """Aggregates scored documents; can optionally simulate a crash before completion."""

    name = "summarize"
    version = "1"

    def __init__(self, *, crash: bool = False) -> None:
        self._crash = crash

    def run(self, inputs_dir: Path, prev_outputs: Mapping[str, Any]) -> dict[str, Any]:
        del inputs_dir
        if self._crash:
            raise RuntimeError("Simulated crash in summarize stage; re-run without --crash-stage-2")
        scores: dict[str, dict[str, int]] = prev_outputs["score_documents"]["scores"]
        total_words = sum(item["words"] for item in scores.values())
        return {"document_count": len(scores), "total_words": total_words}


def _seed_sample_inputs(inputs_dir: Path) -> None:
    if inputs_dir.exists() and any(inputs_dir.iterdir()):
        return
    inputs_dir.mkdir(parents=True, exist_ok=True)
    for i in range(1, 6):
        (inputs_dir / f"doc_{i}.txt").write_text(
            f"Sample document {i} with " + " ".join(["token"] * (i * 3)),
            encoding="utf-8",
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="stageguard crash/resume + budget demo")
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/stageguard-demo"))
    parser.add_argument("--run-id", type=str, default="demo-run-1")
    parser.add_argument("--budget-micros", type=int, default=20_000)
    parser.add_argument("--crash-stage-2", action="store_true")
    args = parser.parse_args()

    inputs_dir = args.work_dir / "inputs"
    _seed_sample_inputs(inputs_dir)

    ledger = BudgetLedger(args.work_dir / "budget.db")
    ledger.init_budget(args.run_id, args.budget_micros, exist_ok=True)

    runner = StageRunner(LocalStore(args.work_dir / "checkpoints"))
    stages: list[Stage] = [
        ScoreDocumentsStage(ledger, args.run_id),
        SummarizeStage(crash=args.crash_stage_2),
    ]

    try:
        result = runner.execute(args.run_id, inputs_dir, stages)
    except RuntimeError as exc:
        snap = ledger.snapshot(args.run_id)
        print(f"Run interrupted: {exc}")
        print(f"Budget so far: {snap}")
        return

    snap = ledger.snapshot(args.run_id)
    print(f"Completed run {result.run_id!r}")
    print(f"  reused stages:   {list(result.reused_stages)}")
    print(f"  executed stages: {list(result.executed_stages)}")
    print(f"  summary output:  {result.outputs['summarize']}")
    print(f"  budget snapshot: {snap}")


if __name__ == "__main__":
    main()
