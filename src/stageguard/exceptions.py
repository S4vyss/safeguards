"""Domain exceptions for stageguard."""

from __future__ import annotations


class StageGuardError(Exception):
    """Base exception for all stageguard errors."""


class BudgetError(StageGuardError):
    """Base exception for budget ledger errors."""


class BudgetNotFoundError(BudgetError):
    """Raised when an operation references an uninitialized run budget."""


class BudgetAlreadyExistsError(BudgetError):
    """Raised when initializing a budget for a run_id that already exists."""


class BudgetExceededError(BudgetError):
    """Raised when a reservation would exceed the run's configured budget cap."""

    def __init__(
        self,
        run_id: str,
        requested_micros: int,
        remaining_micros: int,
        limit_micros: int,
    ) -> None:
        self.run_id = run_id
        self.requested_micros = requested_micros
        self.remaining_micros = remaining_micros
        self.limit_micros = limit_micros
        super().__init__(
            f"Budget exceeded for run {run_id!r}: requested {requested_micros} micros, "
            f"remaining {remaining_micros} of {limit_micros} micros"
        )


class IdempotencyConflictError(BudgetError):
    """Raised when an idempotency key is reused with different reservation parameters."""


class ReservationNotFoundError(BudgetError):
    """Raised when settling or releasing an unknown reservation_id."""


class InvalidStateTransitionError(BudgetError):
    """Raised when transitioning a reservation out of a terminal state."""


class StorageError(StageGuardError):
    """Base exception for checkpoint storage errors."""


class InvalidKeyError(StorageError):
    """Raised when a storage key is malformed or attempts path traversal."""


class ObjectNotFoundError(StorageError):
    """Raised when a requested key does not exist in storage."""


class ConcurrentWriteError(StorageError):
    """Raised when a conditional write fails because the target already exists."""


class RunnerError(StageGuardError):
    """Base exception for resumable stage execution errors."""


class SourceChangedError(RunnerError):
    """Raised when input files changed between the original run and a resume attempt."""

    def __init__(
        self,
        run_id: str,
        *,
        added: tuple[str, ...] = (),
        removed: tuple[str, ...] = (),
        modified: tuple[str, ...] = (),
    ) -> None:
        self.run_id = run_id
        self.added = added
        self.removed = removed
        self.modified = modified
        parts: list[str] = []
        if added:
            parts.append(f"added={list(added)}")
        if removed:
            parts.append(f"removed={list(removed)}")
        if modified:
            parts.append(f"modified={list(modified)}")
        detail = ", ".join(parts) if parts else "manifest fingerprint mismatch"
        super().__init__(f"Cannot resume run {run_id!r}: input sources changed ({detail})")


class CorruptedCheckpointError(RunnerError):
    """Raised when a persisted plan or stage checkpoint fails parsing or checksum validation."""


class StageVersionMismatchError(RunnerError):
    """Raised when a persisted stage checkpoint was written by a different stage version."""


class PreSendError(StageGuardError):
    """Marker exception for failures that happened strictly before a billable call was sent."""
