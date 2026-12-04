"""TRAP-57: SQLite persistence and read-back for compliance rollback receipts.

The verification form (``ComplianceRollbackReceipt`` plus its adjudication decision
and dual-end evidence) is stored in the ``rollback_receipts`` table keyed by a
client-supplied or system-generated receipt id and a unique idempotency key.

Same-key retries read the completed row back and replay the exact signed receipt;
a pending claim lets concurrent callers coalesce instead of producing duplicate
generations or segments.
"""

from __future__ import annotations

import json
import sqlite3
import time
from typing import Any

from news_vector_rollup.core.segment_db import SegmentStore
from news_vector_rollup.rollup_journal.contracts import ComplianceRollbackReceipt


def find_receipt_row(
    store: SegmentStore,
    *,
    receipt_id: str | None = None,
    idempotency_key: str | None = None,
) -> dict[str, Any] | None:
    """Look up a receipt row by idempotency key and/or receipt id."""
    with store.connect() as conn:
        if idempotency_key:
            row = conn.execute(
                "SELECT * FROM rollback_receipts WHERE idempotency_key = ?",
                (str(idempotency_key),),
            ).fetchone()
            if row is not None:
                return dict(row)
        if receipt_id:
            row = conn.execute(
                "SELECT * FROM rollback_receipts WHERE receipt_id = ?",
                (str(receipt_id),),
            ).fetchone()
            if row is not None:
                return dict(row)
    return None


def claim_receipt(
    store: SegmentStore,
    *,
    receipt_id: str,
    idempotency_key: str,
    request_fingerprint: str,
    now: float | None = None,
) -> dict[str, Any] | None:
    """Insert a pending claim for the form.

    Returns an existing row (completed/pending/failed) when the receipt id or
    idempotency key is already present, otherwise ``None`` after claiming.
    """
    existing = find_receipt_row(
        store, receipt_id=receipt_id, idempotency_key=idempotency_key
    )
    if existing is not None:
        return existing
    timestamp = now if now is not None else time.time()
    try:
        with store.connect() as conn:
            conn.execute(
                """
                INSERT INTO rollback_receipts (
                    receipt_id, idempotency_key, status, target_generation_id,
                    rollback_generation_id, from_generation_id, purification_mode,
                    request_fingerprint, compliance_passed, receipt_digest,
                    receipt_json, decision_json, verification_json, error_message,
                    created_at, updated_at
                ) VALUES (?, ?, 'pending', 0, 0, 0, '', ?, 0, '', '{}', '{}', '{}', '', ?, ?)
                """,
                (
                    receipt_id,
                    idempotency_key,
                    request_fingerprint,
                    timestamp,
                    timestamp,
                ),
            )
    except sqlite3.IntegrityError:
        return find_receipt_row(
            store, receipt_id=receipt_id, idempotency_key=idempotency_key
        )
    return None


def complete_receipt_row(
    store: SegmentStore,
    *,
    receipt: ComplianceRollbackReceipt,
    decision: dict[str, Any],
    verification: dict[str, Any],
    target_generation_id: int,
    from_generation_id: int,
    request_fingerprint: str,
    now: float | None = None,
) -> None:
    """Atomically fill the pending claim with the signed receipt and evidence."""
    timestamp = now if now is not None else time.time()
    receipt_json = json.dumps(receipt.to_dict(), ensure_ascii=False, sort_keys=True)
    decision_json = json.dumps(decision, ensure_ascii=False, sort_keys=True)
    verification_json = json.dumps(verification, ensure_ascii=False, sort_keys=True)
    with store.connect() as conn:
        conn.execute(
            """
            UPDATE rollback_receipts SET
                status = 'completed',
                target_generation_id = ?,
                rollback_generation_id = ?,
                from_generation_id = ?,
                purification_mode = ?,
                request_fingerprint = ?,
                compliance_passed = ?,
                receipt_digest = ?,
                receipt_json = ?,
                decision_json = ?,
                verification_json = ?,
                error_message = '',
                updated_at = ?
            WHERE receipt_id = ?
            """,
            (
                target_generation_id,
                receipt.rollback_generation_id,
                from_generation_id,
                receipt.purification_mode,
                request_fingerprint,
                1 if receipt.compliance_passed else 0,
                receipt.receipt_digest,
                receipt_json,
                decision_json,
                verification_json,
                timestamp,
                receipt.receipt_id,
            ),
        )


def discard_receipt_claim(store: SegmentStore, receipt_id: str, *, error: str = "") -> None:
    """Release a pending claim after a failed attempt so the same 单 can be retried."""
    with store.connect() as conn:
        row = conn.execute(
            "SELECT status FROM rollback_receipts WHERE receipt_id = ?",
            (receipt_id,),
        ).fetchone()
        if row is None:
            return
        if str(row["status"]) == "pending":
            conn.execute(
                "DELETE FROM rollback_receipts WHERE receipt_id = ? AND status = 'pending'",
                (receipt_id,),
            )
        else:
            conn.execute(
                "UPDATE rollback_receipts SET status = 'failed', error_message = ?, updated_at = ? "
                "WHERE receipt_id = ?",
                (error[:1000], time.time(), receipt_id),
            )


def load_receipt(store: SegmentStore, receipt_id_or_key: str) -> ComplianceRollbackReceipt:
    """Read back a completed receipt by receipt id or idempotency key."""
    row = find_receipt_row(
        store, receipt_id=receipt_id_or_key, idempotency_key=receipt_id_or_key
    )
    if row is None or str(row.get("status")) != "completed":
        from news_vector_rollup.core.segment_db import ReceiptNotFoundError

        raise ReceiptNotFoundError(
            f"Rollback receipt not found: {receipt_id_or_key}",
            {"receipt_id": receipt_id_or_key},
        )
    data = json.loads(row["receipt_json"])
    return ComplianceRollbackReceipt.from_dict(data)


def list_receipt_rows(store: SegmentStore, limit: int = 100) -> list[dict[str, Any]]:
    """List persisted receipt rows newest-first (full receipt payload included)."""
    limit = max(1, min(int(limit), 1000))
    with store.connect() as conn:
        rows = conn.execute(
            "SELECT * FROM rollback_receipts ORDER BY created_at DESC, receipt_id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]
