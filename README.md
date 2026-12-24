# stageguard

A small, standalone extract of the budget and checkpoint layer behind [Koheria](https://koheria.com), a pipeline that audits construction design documents. Koheria's AI pipeline is private and is not part of this repository.

Zero-dependency Python primitives for running expensive, multi-stage LLM/API batch pipelines safely without standing up external orchestration infrastructure:

1. **Pessimistic SQLite budget caps (`BudgetLedger`)** — reserves estimated spend inside `BEGIN IMMEDIATE` WAL transactions *before* concurrent calls and retries, and retains reservations fail-closed when provider usage metadata is missing (e.g. timeouts).
2. **Resumable stage checkpoints (`StageRunner`)** — persists canonical SHA-256 input manifests and per-stage outputs to `LocalStore` or `GCSStore`, reusing completed stages after crashes while blocking recovery if source files or stage versions changed.

## Quickstart

```python
from pathlib import Path
from stageguard import BudgetLedger, CallOutcome, LocalStore, StageRunner, execute_with_budget

ledger = BudgetLedger("budget.db")
ledger.init_budget("job-42", limit_micros=50_000, exist_ok=True)

def call_model() -> CallOutcome[str]:
    return CallOutcome(value="ok", actual_micros=1_200)

value = execute_with_budget(
    ledger,
    run_id="job-42",
    call_id="item-1",
    estimated_micros=2_000,
    fn=call_model,
    max_attempts=3,
    is_retryable=lambda exc: isinstance(exc, TimeoutError),
)
```

## Runnable crash/resume demo

```bash
# 1. Run stage 1 concurrently (with a simulated timeout), then crash in stage 2
python examples/batch_pipeline.py --work-dir /tmp/sg-demo --crash-stage-2

# 2. Resume: stage 1 is reused from checkpoint with zero additional API spend
python examples/batch_pipeline.py --work-dir /tmp/sg-demo
```

## Development & verification

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

ruff check src tests examples
mypy src tests examples
pytest -v
```

Optional Google Cloud Storage backend:

```bash
pip install -e ".[gcs]"
```

## Design trade-offs & limits

* **Why `isolation_level=None` + `BEGIN IMMEDIATE` + WAL:** Python's `sqlite3` defaults to `DEFERRED` transactions. Under concurrent workers, two connections that start with a `SELECT` and then upgrade to `INSERT` immediately hit `SQLITE_BUSY` without honoring `busy_timeout`. Acquiring the write lock upfront via `BEGIN IMMEDIATE` serializes reservation checks cleanly across both threads and processes (`tests/test_budget_concurrency.py`).
* **Integer micro-units, never floats:** All caps and charges are stored as integer micro-units (`1 USD = 1_000_000`) to avoid floating-point rounding drift.
* **Fail-closed on ambiguous failures:** If an external call times out or returns without usage metadata, the provider may still have billed the request. `settle(reservation_id, None)` moves the entry to `RETAINED` so subsequent retries cannot silently burn past the cap. Only explicit `PreSendError` releases budget back to the pool.
* **Checkpoints are per stage, not per call:** If a run crashes partway through a stage, resuming starts that stage over and repeats its paid calls. Each repeated call reserves new budget, so the ledger counts both charges and the cap still applies. Split expensive work into smaller stages to limit the repeated spend.
* **Atomic writes and conditional creation:** `LocalStore` writes to a temp file in the target directory with `fsync`, publishing via `os.replace` (`put_atomic`) or `os.link` (`put_if_absent`, eliminating TOCTOU races). `GCSStore` uses `if_generation_match=0` for exclusive plan creation and maps HTTP 412 (`PreconditionFailed`) to `ConcurrentWriteError`.
* **When not to use SQLite:** `BudgetLedger` targets single-host/single-runner batch jobs (e.g., CI runners or a single worker box). Because SQLite serializes writes on a local file, multi-node distributed workers should replace `BudgetLedger` with Postgres (`SELECT ... FOR UPDATE`) or Redis Lua scripts while keeping the same ledger contract.
* **Manifest boundary:** `compute_input_manifest` verifies input integrity before resume, assuming input files are not mutated externally *while* a stage is actively running.
