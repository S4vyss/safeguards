"""Tests for budget-aware retry accounting."""

from __future__ import annotations

import random
from pathlib import Path

import pytest

from stageguard import (
    BudgetExceededError,
    BudgetLedger,
    CallOutcome,
    PreSendError,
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
