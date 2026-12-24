"""Tests for budget-aware retry accounting."""

from __future__ import annotations

import random
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from stageguard import (
    BudgetExceededError,
    BudgetLedger,
    CallOutcome,
    LocalStore,
    PreSendError,
    StageRunner,
    execute_with_budget,
)


class _TransientError(RuntimeError):
    pass


class _FatalError(RuntimeError):
    pass


def test_retry_retains_on_timeout_and_settles_on_success(tmp_path: Path) -> None:
    ledger = BudgetLedger(tmp_path / "retry.db")
    ledger.init_budget("run-1", 100)

    attempts = 0
    sleeps: list[float] = []

    def flaky_call() -> CallOutcome[str]:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise _TransientError("provider timeout")
        return CallOutcome(value="ok", actual_micros=12)

    result = execute_with_budget(
        ledger,
        run_id="run-1",
        call_id="doc-1",
        estimated_micros=20,
        fn=flaky_call,
        max_attempts=3,
        is_retryable=lambda exc: isinstance(exc, _TransientError),
        base_delay_s=0.1,
        sleep_fn=sleeps.append,
        rng=random.Random(42),
    )

    assert result == "ok"
    assert attempts == 3
    assert len(sleeps) == 2

    # 2 failed ambiguous attempts retained (2 * 20 = 40) + 1 settled (12) = 52 used
    snap = ledger.snapshot("run-1")
    assert snap.retained_micros == 40
    assert snap.settled_micros == 12
    assert snap.remaining_micros == 48


def test_retry_stops_when_budget_exhausted(tmp_path: Path) -> None:
    ledger = BudgetLedger(tmp_path / "retry_cap.db")
    ledger.init_budget("run-1", 35)

    attempts = 0

    def always_times_out() -> CallOutcome[str]:
        nonlocal attempts
        attempts += 1
        raise _TransientError("timeout")

    # Attempt 1 reserves 20 (retained on failure); attempt 2 needs 20 > 15 remaining
    with pytest.raises(BudgetExceededError):
        execute_with_budget(
            ledger,
            run_id="run-1",
            call_id="doc-1",
            estimated_micros=20,
            fn=always_times_out,
            max_attempts=3,
            is_retryable=lambda exc: isinstance(exc, _TransientError),
            sleep_fn=lambda _: None,
        )

    assert attempts == 1
    snap = ledger.snapshot("run-1")
    assert snap.retained_micros == 20
    assert snap.remaining_micros == 15


def test_retry_releases_on_presend_error_without_burning_budget(tmp_path: Path) -> None:
    ledger = BudgetLedger(tmp_path / "presend.db")
    ledger.init_budget("run-1", 50)

    def invalid_local_request() -> CallOutcome[str]:
        raise PreSendError("payload exceeds token limit before send")

    with pytest.raises(PreSendError):
        execute_with_budget(
            ledger,
            run_id="run-1",
            call_id="doc-1",
            estimated_micros=30,
            fn=invalid_local_request,
            max_attempts=2,
            is_retryable=lambda _: False,
        )

    snap = ledger.snapshot("run-1")
    assert snap.retained_micros == 0
    assert snap.settled_micros == 0
    assert snap.remaining_micros == 50


def test_retry_retains_when_success_omits_usage(tmp_path: Path) -> None:
    ledger = BudgetLedger(tmp_path / "missing_usage.db")
    ledger.init_budget("run-1", 50)

    result = execute_with_budget(
        ledger,
        run_id="run-1",
        call_id="doc-1",
        estimated_micros=15,
        fn=lambda: CallOutcome(value="done", actual_micros=None),
    )

    assert result == "done"
    snap = ledger.snapshot("run-1")
    assert snap.retained_micros == 15
    assert snap.settled_micros == 0
    assert snap.remaining_micros == 35


def test_retry_does_not_retry_non_retryable_exception(tmp_path: Path) -> None:
    ledger = BudgetLedger(tmp_path / "fatal.db")
    ledger.init_budget("run-1", 100)

    attempts = 0

    def fatal_call() -> CallOutcome[str]:
        nonlocal attempts
        attempts += 1
        raise _FatalError("400 bad request")

    with pytest.raises(_FatalError):
        execute_with_budget(
            ledger,
            run_id="run-1",
            call_id="doc-1",
            estimated_micros=25,
            fn=fatal_call,
            max_attempts=3,
            is_retryable=lambda exc: isinstance(exc, _TransientError),
            sleep_fn=lambda _: None,
        )

    assert attempts == 1
    assert ledger.snapshot("run-1").retained_micros == 25


def test_repeated_call_id_cannot_bypass_cap(tmp_path: Path) -> None:
    ledger = BudgetLedger(tmp_path / "repeat.db")
    ledger.init_budget("run-1", 30)
    calls = 0

    def paid_call() -> CallOutcome[str]:
        nonlocal calls
        calls += 1
        return CallOutcome(value="ok", actual_micros=15)

    def execute() -> str:
        return execute_with_budget(
            ledger, run_id="run-1", call_id="doc-1", estimated_micros=15, fn=paid_call
        )

    # Every provider call is accounted for, even under a reused call_id
    assert execute() == "ok"
    assert execute() == "ok"
    assert ledger.snapshot("run-1").settled_micros == 30

    # The cap rejects the third call before it reaches the provider
    with pytest.raises(BudgetExceededError):
        execute()
    assert calls == 2


def test_repeated_call_id_after_release_reserves_again(tmp_path: Path) -> None:
    ledger = BudgetLedger(tmp_path / "released.db")
    ledger.init_budget("run-1", 50)

    def presend_failure() -> CallOutcome[str]:
        raise PreSendError("invalid payload")

    with pytest.raises(PreSendError):
        execute_with_budget(
            ledger, run_id="run-1", call_id="doc-1", estimated_micros=20, fn=presend_failure
        )

    result = execute_with_budget(
        ledger,
        run_id="run-1",
        call_id="doc-1",
        estimated_micros=20,
        fn=lambda: CallOutcome(value="ok", actual_micros=12),
    )

    assert result == "ok"
    assert ledger.snapshot("run-1").settled_micros == 12


def test_hard_kill_keeps_reservation_and_resume_reserves_again(tmp_path: Path) -> None:
    ledger = BudgetLedger(tmp_path / "killed.db")
    ledger.init_budget("run-1", 50)

    def killed() -> CallOutcome[str]:
        raise KeyboardInterrupt  # bypasses ``except Exception``, like a killed process

    with pytest.raises(KeyboardInterrupt):
        execute_with_budget(
            ledger, run_id="run-1", call_id="doc-1", estimated_micros=20, fn=killed
        )

    execute_with_budget(
        ledger,
        run_id="run-1",
        call_id="doc-1",
        estimated_micros=20,
        fn=lambda: CallOutcome(value="ok", actual_micros=12),
    )

    # The interrupted call may have been billed, so its 20 micros stay held
    snap = ledger.snapshot("run-1")
    assert (snap.reserved_micros, snap.settled_micros, snap.remaining_micros) == (20, 12, 18)


class _MeteredStage:
    """Makes one paid call per input file and can crash before the last one."""

    name = "score"
    version = "1"

    def __init__(self, ledger: BudgetLedger, billed: list[str], *, crash: bool) -> None:
        self._ledger = ledger
        self._billed = billed
        self._crash = crash

    def run(self, inputs_dir: Path, prev_outputs: Mapping[str, Any]) -> dict[str, Any]:
        del prev_outputs
        scores: dict[str, Any] = {}
        for path in sorted(inputs_dir.iterdir()):
            name = path.name
            if self._crash and name == "c.txt":
                raise RuntimeError("crash mid-stage")

            def paid_call(name: str = name) -> CallOutcome[str]:
                self._billed.append(name)
                return CallOutcome(value="scored", actual_micros=10)

            scores[name] = execute_with_budget(
                self._ledger, run_id="run-1", call_id=name, estimated_micros=15, fn=paid_call
            )
        return scores


def test_resume_after_mid_stage_crash_completes_and_counts_all_spend(tmp_path: Path) -> None:
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    for name in ("a.txt", "b.txt", "c.txt"):
        (inputs / name).write_text(name, encoding="utf-8")

    ledger = BudgetLedger(tmp_path / "budget.db")
    ledger.init_budget("run-1", 1_000)
    runner = StageRunner(LocalStore(tmp_path / "store"))
    billed: list[str] = []

    with pytest.raises(RuntimeError, match="crash mid-stage"):
        runner.execute("run-1", inputs, [_MeteredStage(ledger, billed, crash=True)])

    result = runner.execute("run-1", inputs, [_MeteredStage(ledger, billed, crash=False)])

    assert result.executed_stages == ("score",)
    assert sorted(result.outputs["score"]) == ["a.txt", "b.txt", "c.txt"]

    # The unfinished stage starts over: a and b are paid for twice, and both charges count
    assert billed == ["a.txt", "b.txt", "a.txt", "b.txt", "c.txt"]
    assert ledger.snapshot("run-1").settled_micros == 10 * len(billed)
