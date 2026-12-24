"""Transactional SQLite budget ledger for concurrent API/LLM workloads."""

from __future__ import annotations

import sqlite3
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from stageguard.exceptions import (
    BudgetAlreadyExistsError,
    BudgetExceededError,
    BudgetNotFoundError,
    IdempotencyConflictError,
    InvalidStateTransitionError,
    ReservationNotFoundError,
)

ReservationStatus = Literal["RESERVED", "SETTLED", "RETAINED", "RELEASED"]

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS budgets (
    run_id       TEXT PRIMARY KEY,
    limit_micros INTEGER NOT NULL CHECK (limit_micros >= 0),
    created_at   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS reservations (
    reservation_id  TEXT PRIMARY KEY,
    run_id          TEXT NOT NULL REFERENCES budgets(run_id),
    idempotency_key TEXT NOT NULL,
    reserved_micros INTEGER NOT NULL CHECK (reserved_micros > 0),
    settled_micros  INTEGER CHECK (settled_micros IS NULL OR settled_micros >= 0),
    status          TEXT NOT NULL CHECK (
                        status IN ('RESERVED', 'SETTLED', 'RETAINED', 'RELEASED')
                    ),
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL,
    UNIQUE (run_id, idempotency_key)
);

CREATE INDEX IF NOT EXISTS idx_reservations_run_status
    ON reservations (run_id, status);
"""

_SPENT_OR_HELD_SQL = """
SELECT COALESCE(SUM(
    CASE status
        WHEN 'RESERVED' THEN reserved_micros
        WHEN 'RETAINED' THEN reserved_micros
        WHEN 'SETTLED'  THEN settled_micros
        WHEN 'RELEASED' THEN 0
    END
), 0) AS committed
FROM reservations
WHERE run_id = ?
"""


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _is_busy_error(exc: sqlite3.OperationalError) -> bool:
    msg = str(exc).lower()
    return "locked" in msg or "busy" in msg


@dataclass(frozen=True)
class Reservation:
    """Point-in-time record of a budget reservation."""

    reservation_id: str
    run_id: str
    idempotency_key: str
    reserved_micros: int
    settled_micros: int | None
    status: ReservationStatus


@dataclass(frozen=True)
class BudgetSnapshot:
    """Aggregated budget accounting for a run."""

    run_id: str
    limit_micros: int
    reserved_micros: int
    retained_micros: int
    settled_micros: int
    remaining_micros: int


class BudgetLedger:
    """SQLite-backed pessimistic budget ledger safe across threads and processes.

    All monetary amounts are stored as integer micro-units (e.g. 1 USD = 1_000_000 micros)
    to avoid floating-point drift. Every write uses ``isolation_level=None`` with an
    explicit ``BEGIN IMMEDIATE`` transaction so concurrent readers never deadlock while
    upgrading to write locks.
    """

    def __init__(self, db_path: Path | str, *, busy_timeout_ms: int = 5000) -> None:
        if busy_timeout_ms <= 0:
            raise ValueError("busy_timeout_ms must be positive")
        self._db_path = Path(db_path)
        self._busy_timeout_ms = busy_timeout_ms
        if str(self._db_path) != ":memory:":
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            self._db_path,
            timeout=self._busy_timeout_ms / 1000,
            isolation_level=None,
        )
        conn.row_factory = sqlite3.Row
        conn.execute(f"PRAGMA busy_timeout = {self._busy_timeout_ms}")
        conn.execute("PRAGMA synchronous = NORMAL")
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _init_schema(self) -> None:
        conn = self._connect()
        try:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.executescript(SCHEMA_SQL)
        finally:
            conn.close()

    @contextmanager
    def _write_tx(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        deadline = time.monotonic() + (self._busy_timeout_ms / 1000)
        try:
            while True:
                try:
                    conn.execute("BEGIN IMMEDIATE")
                    break
                except sqlite3.OperationalError as exc:
                    if not _is_busy_error(exc) or time.monotonic() >= deadline:
                        raise
                    time.sleep(0.005)
            try:
                yield conn
            except BaseException:
                conn.execute("ROLLBACK")
                raise
            else:
                conn.execute("COMMIT")
        finally:
            conn.close()

    @contextmanager
    def _read_tx(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            conn.execute("BEGIN DEFERRED")
            try:
                yield conn
            finally:
                conn.execute("ROLLBACK")
        finally:
            conn.close()

    @staticmethod
    def _row_to_reservation(row: sqlite3.Row) -> Reservation:
        status: ReservationStatus = row["status"]
        return Reservation(
            reservation_id=str(row["reservation_id"]),
            run_id=str(row["run_id"]),
            idempotency_key=str(row["idempotency_key"]),
            reserved_micros=int(row["reserved_micros"]),
            settled_micros=(
                int(row["settled_micros"]) if row["settled_micros"] is not None else None
            ),
            status=status,
        )

    def init_budget(self, run_id: str, limit_micros: int, *, exist_ok: bool = False) -> None:
        """Create a budget cap for ``run_id``.

        When ``exist_ok=True``, re-initializing with the exact same ``limit_micros`` is a
        no-op; attempting to silently change an existing cap still raises
        ``BudgetAlreadyExistsError``.
        """
        if not run_id or not run_id.strip():
            raise ValueError("run_id must be non-empty")
        if limit_micros < 0:
            raise ValueError("limit_micros must be non-negative")

        with self._write_tx() as conn:
            existing = conn.execute(
                "SELECT limit_micros FROM budgets WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            if existing is not None:
                if exist_ok and int(existing["limit_micros"]) == limit_micros:
                    return
                raise BudgetAlreadyExistsError(f"Budget already exists for run {run_id!r}")

            conn.execute(
                "INSERT INTO budgets (run_id, limit_micros, created_at) VALUES (?, ?, ?)",
                (run_id, limit_micros, _utc_now_iso()),
            )

    def reserve(
        self,
        run_id: str,
        idempotency_key: str,
        estimated_micros: int,
    ) -> Reservation:
        """Atomically reserve ``estimated_micros`` before issuing a billable call.

        Reusing ``(run_id, idempotency_key)`` with the same ``estimated_micros`` returns
        the original reservation idempotently; reusing it with a different amount raises
        ``IdempotencyConflictError``.
        """
        if not run_id or not idempotency_key:
            raise ValueError("run_id and idempotency_key must be non-empty")
        if estimated_micros <= 0:
            raise ValueError("estimated_micros must be positive")

        with self._write_tx() as conn:
            budget_row = conn.execute(
                "SELECT limit_micros FROM budgets WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            if budget_row is None:
                raise BudgetNotFoundError(f"No budget initialized for run {run_id!r}")
            limit_micros = int(budget_row["limit_micros"])

            existing = conn.execute(
                """
                SELECT reservation_id, run_id, idempotency_key,
                       reserved_micros, settled_micros, status
                FROM reservations
                WHERE run_id = ? AND idempotency_key = ?
                """,
                (run_id, idempotency_key),
            ).fetchone()
            if existing is not None:
                if int(existing["reserved_micros"]) != estimated_micros:
                    raise IdempotencyConflictError(
                        f"Idempotency key {idempotency_key!r} for run {run_id!r} already "
                        f"reserved {existing['reserved_micros']} micros, cannot reserve "
                        f"{estimated_micros} micros"
                    )
                return self._row_to_reservation(existing)

            committed_row = conn.execute(_SPENT_OR_HELD_SQL, (run_id,)).fetchone()
            committed = int(committed_row["committed"]) if committed_row is not None else 0
            remaining = max(0, limit_micros - committed)

            if committed + estimated_micros > limit_micros:
                raise BudgetExceededError(
                    run_id=run_id,
                    requested_micros=estimated_micros,
                    remaining_micros=remaining,
                    limit_micros=limit_micros,
                )

            reservation_id = uuid.uuid4().hex
            now = _utc_now_iso()
            conn.execute(
                """
                INSERT INTO reservations (
                    reservation_id, run_id, idempotency_key,
                    reserved_micros, settled_micros, status, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, NULL, 'RESERVED', ?, ?)
                """,
                (reservation_id, run_id, idempotency_key, estimated_micros, now, now),
            )
            return Reservation(
                reservation_id=reservation_id,
                run_id=run_id,
                idempotency_key=idempotency_key,
                reserved_micros=estimated_micros,
                settled_micros=None,
                status="RESERVED",
            )

    def settle(self, reservation_id: str, actual_micros: int | None) -> Reservation:
        """Finalize a ``RESERVED`` entry with provider-reported usage.

        If ``actual_micros`` is ``None`` (e.g., timeout or response without usage metadata),
        the reservation transitions to ``RETAINED`` so the full reserved amount stays
        counted against the budget (fail-closed).

        If ``actual_micros`` exceeds ``reserved_micros``, the actual cost is still
        recorded accurately so ``remaining_micros`` reflects true spend and blocks further
        calls.
        """
        if actual_micros is not None and actual_micros < 0:
            raise ValueError("actual_micros must be non-negative")

        with self._write_tx() as conn:
            row = conn.execute(
                """
                SELECT reservation_id, run_id, idempotency_key,
                       reserved_micros, settled_micros, status
                FROM reservations
                WHERE reservation_id = ?
                """,
                (reservation_id,),
            ).fetchone()
            if row is None:
                raise ReservationNotFoundError(f"Unknown reservation_id: {reservation_id!r}")
            if row["status"] != "RESERVED":
                raise InvalidStateTransitionError(
                    f"Cannot settle reservation {reservation_id!r} in state {row['status']!r}"
                )

            new_status: ReservationStatus = "RETAINED" if actual_micros is None else "SETTLED"
            now = _utc_now_iso()
            conn.execute(
                """
                UPDATE reservations
                SET status = ?, settled_micros = ?, updated_at = ?
                WHERE reservation_id = ?
                """,
                (new_status, actual_micros, now, reservation_id),
            )
            return Reservation(
                reservation_id=str(row["reservation_id"]),
                run_id=str(row["run_id"]),
                idempotency_key=str(row["idempotency_key"]),
                reserved_micros=int(row["reserved_micros"]),
                settled_micros=actual_micros,
                status=new_status,
            )

    def release(self, reservation_id: str) -> Reservation:
        """Release a ``RESERVED`` entry when a call definitely never left the client."""
        with self._write_tx() as conn:
            row = conn.execute(
                """
                SELECT reservation_id, run_id, idempotency_key,
                       reserved_micros, settled_micros, status
                FROM reservations
                WHERE reservation_id = ?
                """,
                (reservation_id,),
            ).fetchone()
            if row is None:
                raise ReservationNotFoundError(f"Unknown reservation_id: {reservation_id!r}")
            if row["status"] != "RESERVED":
                raise InvalidStateTransitionError(
                    f"Cannot release reservation {reservation_id!r} in state {row['status']!r}"
                )

            now = _utc_now_iso()
            conn.execute(
                """
                UPDATE reservations
                SET status = 'RELEASED', settled_micros = 0, updated_at = ?
                WHERE reservation_id = ?
                """,
                (now, reservation_id),
            )
            return Reservation(
                reservation_id=str(row["reservation_id"]),
                run_id=str(row["run_id"]),
                idempotency_key=str(row["idempotency_key"]),
                reserved_micros=int(row["reserved_micros"]),
                settled_micros=0,
                status="RELEASED",
            )

    def snapshot(self, run_id: str) -> BudgetSnapshot:
        """Return a consistent point-in-time budget breakdown for ``run_id``."""
        with self._read_tx() as conn:
            budget_row = conn.execute(
                "SELECT limit_micros FROM budgets WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            if budget_row is None:
                raise BudgetNotFoundError(f"No budget initialized for run {run_id!r}")
            limit_micros = int(budget_row["limit_micros"])

            agg = conn.execute(
                """
                SELECT
                    COALESCE(SUM(CASE WHEN status = 'RESERVED'
                                      THEN reserved_micros ELSE 0 END), 0) AS reserved,
                    COALESCE(SUM(CASE WHEN status = 'RETAINED'
                                      THEN reserved_micros ELSE 0 END), 0) AS retained,
                    COALESCE(SUM(CASE WHEN status = 'SETTLED'
                                      THEN settled_micros ELSE 0 END), 0) AS settled
                FROM reservations
                WHERE run_id = ?
                """,
                (run_id,),
            ).fetchone()
            reserved = int(agg["reserved"]) if agg is not None else 0
            retained = int(agg["retained"]) if agg is not None else 0
            settled = int(agg["settled"]) if agg is not None else 0
            remaining = max(0, limit_micros - reserved - retained - settled)
            return BudgetSnapshot(
                run_id=run_id,
                limit_micros=limit_micros,
                reserved_micros=reserved,
                retained_micros=retained,
                settled_micros=settled,
                remaining_micros=remaining,
            )
