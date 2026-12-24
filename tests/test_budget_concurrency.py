"""Unit and concurrency tests for SQLite BudgetLedger."""

from __future__ import annotations

import threading
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import pytest

from stageguard import (
    BudgetAlreadyExistsError,
    BudgetExceededError,
    BudgetLedger,
    BudgetNotFoundError,
    IdempotencyConflictError,
    InvalidStateTransitionError,
    ReservationNotFoundError,
)


def _mp_reserve_worker(args: tuple[str, str, str, int]) -> str:
    """Top-level worker function for ProcessPoolExecutor (macOS spawn-safe)."""
    db_path, run_id, key, amount = args
    ledger = BudgetLedger(db_path, busy_timeout_ms=10_000)
    try:
        ledger.reserve(run_id, key, amount)
        return "ok"
    except BudgetExceededError:
        return "exceeded"


def test_budget_init_and_exist_ok(tmp_path: Path) -> None:
    ledger = BudgetLedger(tmp_path / "budget.db")
    ledger.init_budget("run-1", 1_000)

    # Identical limit with exist_ok=True is a no-op
    ledger.init_budget("run-1", 1_000, exist_ok=True)

    # Re-initializing without exist_ok or with a different cap fails closed
    with pytest.raises(BudgetAlreadyExistsError):
        ledger.init_budget("run-1", 1_000)
    with pytest.raises(BudgetAlreadyExistsError):
        ledger.init_budget("run-1", 2_000, exist_ok=True)

    with pytest.raises(BudgetNotFoundError):
        ledger.snapshot("missing-run")


def test_budget_reserve_settle_release_lifecycle(tmp_path: Path) -> None:
    ledger = BudgetLedger(tmp_path / "budget.db")
    ledger.init_budget("run-1", 100)

    r1 = ledger.reserve("run-1", "call-1", 40)
    assert r1.status == "RESERVED"
    snap = ledger.snapshot("run-1")
    assert (snap.reserved_micros, snap.settled_micros, snap.remaining_micros) == (40, 0, 60)

    # Settle below estimate -> unused 15 micros return to remaining pool
    settled = ledger.settle(r1.reservation_id, 25)
    assert settled.status == "SETTLED"
    assert settled.settled_micros == 25
    snap = ledger.snapshot("run-1")
    assert (snap.reserved_micros, snap.settled_micros, snap.remaining_micros) == (0, 25, 75)

    # Release restores full reservation
    r2 = ledger.reserve("run-1", "call-2", 50)
    released = ledger.release(r2.reservation_id)
    assert released.status == "RELEASED"
    assert ledger.snapshot("run-1").remaining_micros == 75


def test_budget_idempotency_and_conflict(tmp_path: Path) -> None:
    ledger = BudgetLedger(tmp_path / "budget.db")
    ledger.init_budget("run-1", 100)

    first = ledger.reserve("run-1", "op-1", 30)
    duplicate = ledger.reserve("run-1", "op-1", 30)
    assert duplicate == first
    assert ledger.snapshot("run-1").remaining_micros == 70

    with pytest.raises(IdempotencyConflictError):
        ledger.reserve("run-1", "op-1", 35)


def test_budget_retains_unknown_usage(tmp_path: Path) -> None:
    ledger = BudgetLedger(tmp_path / "budget.db")
    ledger.init_budget("run-1", 50)

    r1 = ledger.reserve("run-1", "call-1", 30)
    retained = ledger.settle(r1.reservation_id, None)
    assert retained.status == "RETAINED"
    assert retained.settled_micros is None

    snap = ledger.snapshot("run-1")
    assert snap.retained_micros == 30
    assert snap.remaining_micros == 20

    # A 25-micro reservation must now be rejected because 30 is retained
    with pytest.raises(BudgetExceededError) as exc_info:
        ledger.reserve("run-1", "call-2", 25)
    assert exc_info.value.remaining_micros == 20


def test_budget_actual_cost_above_estimate_is_tracked_and_blocks_next(tmp_path: Path) -> None:
    ledger = BudgetLedger(tmp_path / "budget.db")
    ledger.init_budget("run-1", 50)

    r1 = ledger.reserve("run-1", "call-1", 20)
    ledger.settle(r1.reservation_id, 60)

    snap = ledger.snapshot("run-1")
    assert snap.settled_micros == 60
    assert snap.remaining_micros == 0

    with pytest.raises(BudgetExceededError):
        ledger.reserve("run-1", "call-2", 1)


def test_budget_invalid_state_transitions(tmp_path: Path) -> None:
    ledger = BudgetLedger(tmp_path / "budget.db")
    ledger.init_budget("run-1", 100)

    r1 = ledger.reserve("run-1", "call-1", 10)
    ledger.settle(r1.reservation_id, 8)

    with pytest.raises(InvalidStateTransitionError):
        ledger.settle(r1.reservation_id, 8)
    with pytest.raises(InvalidStateTransitionError):
        ledger.release(r1.reservation_id)
    with pytest.raises(ReservationNotFoundError):
        ledger.settle("nonexistent", 1)


def test_budget_threads_never_exceed_limit(tmp_path: Path) -> None:
    ledger = BudgetLedger(tmp_path / "threads.db", busy_timeout_ms=10_000)
    ledger.init_budget("run-concurrent", 100)

    workers = 24
    cost_per_call = 7
    barrier = threading.Barrier(workers)

    def attempt(idx: int) -> str:
        barrier.wait()
        try:
            ledger.reserve("run-concurrent", f"call-{idx}", cost_per_call)
            return "ok"
        except BudgetExceededError:
            return "exceeded"

    with ThreadPoolExecutor(max_workers=workers) as pool:
        outcomes = list(pool.map(attempt, range(workers)))

    assert outcomes.count("ok") == 14
    assert outcomes.count("exceeded") == 10

    snap = ledger.snapshot("run-concurrent")
    assert snap.reserved_micros == 98
    assert snap.remaining_micros == 2


def test_budget_multiprocess_never_exceed_limit(tmp_path: Path) -> None:
    db_path = tmp_path / "multiprocess.db"
    ledger = BudgetLedger(db_path, busy_timeout_ms=10_000)
    ledger.init_budget("run-mp", 100)

    tasks = [(str(db_path), "run-mp", f"mp-call-{i}", 7) for i in range(24)]
    with ProcessPoolExecutor(max_workers=8) as pool:
        outcomes = list(pool.map(_mp_reserve_worker, tasks))

    assert outcomes.count("ok") == 14
    assert outcomes.count("exceeded") == 10

    snap = ledger.snapshot("run-mp")
    assert snap.reserved_micros == 98
    assert snap.remaining_micros == 2
