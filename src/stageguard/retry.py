"""Budget-aware retry execution with fail-closed accounting on ambiguous failures."""

from __future__ import annotations

import random
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Generic, TypeVar

from stageguard.budget import BudgetLedger
from stageguard.exceptions import PreSendError

T = TypeVar("T")


@dataclass(frozen=True)
class CallOutcome(Generic[T]):
    """Result returned by a budgeted call along with optional provider-reported spend."""

    value: T
    actual_micros: int | None


def execute_with_budget(
    ledger: BudgetLedger,
    *,
    run_id: str,
    call_id: str,
    estimated_micros: int,
    fn: Callable[[], CallOutcome[T]],
    max_attempts: int = 3,
    is_retryable: Callable[[Exception], bool] = lambda _: False,
    base_delay_s: float = 0.25,
    max_delay_s: float = 10.0,
    sleep_fn: Callable[[float], None] = time.sleep,
    rng: random.Random | None = None,
) -> T:
    """Execute ``fn`` with upfront SQLite budget reservation on every attempt.

    Accounting rules per attempt:
    - Success with ``actual_micros`` -> ``SETTLED`` at actual spend.
    - Success with ``actual_micros=None`` -> ``RETAINED`` at full reserved estimate.
    - ``PreSendError`` -> ``RELEASED`` (call never reached provider).
    - Any other exception -> ``RETAINED`` (provider may have billed the attempt); if
      retryable and attempts remain, backs off with full jitter and reserves fresh
      budget for the next attempt.

    ``call_id`` labels the call in the ledger; it does not deduplicate calls. Every
    execution reserves fresh budget, so repeating a ``call_id`` (for example when a stage
    restarts after a crash) calls the provider again and counts the spend again.
    """
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")
    if base_delay_s < 0 or max_delay_s < base_delay_s:
        raise ValueError("Require 0 <= base_delay_s <= max_delay_s")

    rand = rng if rng is not None else random.Random()

    # Unique per execution: reusing a key would return an earlier, possibly settled
    # reservation and let ``fn`` spend money without a budget check.
    execution_id = uuid.uuid4().hex

    for attempt in range(1, max_attempts + 1):
        idempotency_key = f"{call_id}:{execution_id}:attempt:{attempt}"
        reservation = ledger.reserve(
            run_id=run_id,
            idempotency_key=idempotency_key,
            estimated_micros=estimated_micros,
        )
        try:
            outcome = fn()
        except PreSendError as exc:
            ledger.release(reservation.reservation_id)
            if attempt < max_attempts and is_retryable(exc):
                cap = min(max_delay_s, base_delay_s * (2 ** (attempt - 1)))
                sleep_fn(rand.uniform(0.0, cap))
                continue
            raise
        except Exception as exc:
            ledger.settle(reservation.reservation_id, None)
            if attempt < max_attempts and is_retryable(exc):
                cap = min(max_delay_s, base_delay_s * (2 ** (attempt - 1)))
                sleep_fn(rand.uniform(0.0, cap))
                continue
            raise

        ledger.settle(reservation.reservation_id, outcome.actual_micros)
        return outcome.value

    raise AssertionError("Unreachable: loop always returns or raises")
