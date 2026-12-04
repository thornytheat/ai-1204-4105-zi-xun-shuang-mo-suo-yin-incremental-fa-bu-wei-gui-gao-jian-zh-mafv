"""Service facade for committing index generations and executing compliance-safe rollbacks.

Two entries coexist:

* :meth:`RollupJournalService.rollback_to_generation` is the original pointer
  rollback (optional ``sanitize_with_compaction`` physical cleanse) used by the
  CLI demo and the base test suite; its default semantics are unchanged.
* :meth:`RollupJournalService.submit_rollback_verification` is the TRAP-57
  rollback-and-verification entry: the system adjudicates the purification mode
  with an auditable basis, allocates collision-free new segment ids, retries
  purification when a concurrent takedown advances the watermark, verifies both
  index ends clean, and persists an idempotently replayable compliance receipt.
"""

from __future__ import annotations

import dataclasses
import json
import time
import uuid
from typing import Any

from news_vector_rollup.core.segment_db import (
    IdempotencyKeyConflictError,
    PolicyConfig,
    RollbackDualEndDirtyError,
    RollbackPurgeRaceError,
    RollupError,
    SegmentStore,
    StaleVersionConflictError,
    load_policy,
)
from news_vector_rollup.rollup_journal.contracts import (
    ComplianceRollbackReceipt,
    GenerationEntry,
    JournalOverview,
    MODE_PHYSICAL_PURGE,
    MODE_POINTER_MASK,
    MODE_POINTER_SWITCH,
    PurificationDecision,
    RollbackVerificationRequest,
)
from news_vector_rollup.rollup_journal.dual_end_verifier import (
    analyze_target_residue,
    verify_dual_end_cleanliness,
)
from news_vector_rollup.rollup_journal.generation_ledger import (
    allocate_unique_clean_segment_id,
    build_rollback_receipt,
    fetch_generation,
    insert_generation_record,
    list_all_generations,
    verify_segments_for_rollback,
)
from news_vector_rollup.rollup_journal.purification_arbiter import PurificationModeArbiter
from news_vector_rollup.rollup_journal.receipt_store import (
    claim_receipt,
    complete_receipt_row,
    discard_receipt_claim,
    find_receipt_row,
    list_receipt_rows,
    load_receipt,
)
from news_vector_rollup.segment_compactor.contracts import DualIndexSegmentPayload
from news_vector_rollup.segment_compactor.service import SegmentCompactorService
from news_vector_rollup.takedown_barrier.service import TakedownBarrierService


class RollupJournalService:
    """Commits incremental/compacted segment generations and switches rollback pointers safely."""

    def __init__(
        self,
        store: SegmentStore,
        barrier_service: TakedownBarrierService,
        compactor_service: SegmentCompactorService | None = None,
        policy: PolicyConfig | None = None,
    ) -> None:
        self.store = store
        self.barrier_service = barrier_service
        self.compactor_service = compactor_service
        self.policy = policy or load_policy()
        self.arbiter = PurificationModeArbiter(self.policy)

    def get_overview(self) -> JournalOverview:
        state = self.store.get_control_state()
        generations = list_all_generations(self.store)
        active_gen_id = int(state["active_generation"])
        active_segments: list[str] = []
        for g in generations:
            if g.generation_id == active_gen_id:
                active_segments = list(g.active_segment_ids)
                break
        return JournalOverview(
            active_generation_id=active_gen_id,
            takedown_watermark=int(state["takedown_watermark"]),
            lock_version=int(state["lock_version"]),
            active_segment_ids=active_segments,
            total_generations=len(generations),
            generations=generations,
        )

    def get_generation(self, generation_id: int) -> GenerationEntry:
        return fetch_generation(self.store, generation_id)

    def commit_delta_segment(
        self,
        payload: DualIndexSegmentPayload,
        *,
        expected_lock_version: int | None = None,
        expected_watermark: int | None = None,
        summary: dict[str, Any] | None = None,
    ) -> GenerationEntry:
        lock_res = self.barrier_service.verify_and_advance_lock(
            expected_lock_version=expected_lock_version,
            expected_watermark=expected_watermark,
            reason="commit_delta",
        )
        overview = self.get_overview()
        next_active = list(overview.active_segment_ids)
        if payload.segment_id not in next_active:
            next_active.append(payload.segment_id)

        self.store.register_segment(
            segment_id=payload.segment_id,
            kind=payload.kind,
            status="active",
            generation_id=overview.active_generation_id + 1,
            takedown_watermark=lock_res.takedown_watermark,
            doc_count=payload.inverted.doc_count,
            config_hash=payload.config_hash,
            payload=payload.to_dict(),
        )
        return insert_generation_record(
            self.store,
            parent_generation_id=overview.active_generation_id,
            action="ingest_delta",
            active_segment_ids=next_active,
            takedown_watermark=lock_res.takedown_watermark,
            lock_version=lock_res.new_lock_version,
            config_hash=payload.config_hash,
            summary=summary or {"segment_id": payload.segment_id, "doc_count": payload.inverted.doc_count},
        )

    def commit_compaction_rollup(
        self,
        compacted_payload: DualIndexSegmentPayload,
        replaced_segment_ids: list[str],
        *,
        expected_lock_version: int | None = None,
        expected_watermark: int | None = None,
        summary: dict[str, Any] | None = None,
    ) -> GenerationEntry:
        lock_res = self.barrier_service.verify_and_advance_lock(
            expected_lock_version=expected_lock_version,
            expected_watermark=expected_watermark,
            reason="commit_compaction",
        )
        overview = self.get_overview()
        replaced = set(replaced_segment_ids)
        remaining = [sid for sid in overview.active_segment_ids if sid not in replaced]
        if compacted_payload.segment_id not in remaining:
            remaining.append(compacted_payload.segment_id)

        self.store.register_segment(
            segment_id=compacted_payload.segment_id,
            kind="compacted",
            status="active",
            generation_id=overview.active_generation_id + 1,
            takedown_watermark=lock_res.takedown_watermark,
            doc_count=compacted_payload.inverted.doc_count,
            config_hash=compacted_payload.config_hash,
            payload=compacted_payload.to_dict(),
        )
        return insert_generation_record(
            self.store,
            parent_generation_id=overview.active_generation_id,
            action="compact_rollup",
            active_segment_ids=remaining,
            takedown_watermark=lock_res.takedown_watermark,
            lock_version=lock_res.new_lock_version,
            config_hash=compacted_payload.config_hash,
            summary=summary
            or {
                "compacted_segment_id": compacted_payload.segment_id,
                "replaced_segment_ids": list(replaced_segment_ids),
                "doc_count": compacted_payload.inverted.doc_count,
            },
        )

    # ------------------------------------------------------------------ legacy

    def rollback_to_generation(
        self,
        target_generation_id: int,
        *,
        expected_lock_version: int | None = None,
        sanitize_with_compaction: bool = False,
        idempotency_key: str | None = None,
        receipt_id: str | None = None,
        mode: str | None = None,
        urgency: str = "normal",
        recovery_budget_ms: float | None = None,
        require_physical_purge: bool = False,
        max_purge_attempts: int | None = None,
        operator_id: str = "rollback-operator",
        reason: str = "compliance_rollback",
    ) -> ComplianceRollbackReceipt:
        """Roll back active pointer while preserving current compliance watermark.

        When TRAP-57 envelope options (``idempotency_key``/``receipt_id``/``mode``
        /urgency/budget/attempts) are supplied, the call is routed to the full
        verified entry.  Otherwise the original lightweight behaviour is preserved.
        """
        envelope_requested = any(
            [
                idempotency_key is not None,
                receipt_id is not None,
                mode is not None,
                urgency != "normal",
                recovery_budget_ms is not None,
                require_physical_purge,
                max_purge_attempts is not None,
            ]
        )
        if envelope_requested:
            request = RollbackVerificationRequest(
                target_generation_id=target_generation_id,
                idempotency_key=idempotency_key,
                receipt_id=receipt_id,
                mode=mode or (MODE_PHYSICAL_PURGE if sanitize_with_compaction else "auto"),
                urgency=urgency,
                recovery_budget_ms=recovery_budget_ms,
                require_physical_purge=require_physical_purge,
                expected_lock_version=expected_lock_version,
                operator_id=operator_id,
                reason=reason,
                max_purge_attempts=max_purge_attempts,
                sanitize_with_compaction=sanitize_with_compaction,
            )
            return self.submit_rollback_verification(request)

        target = fetch_generation(self.store, target_generation_id)
        barrier = self.barrier_service.get_snapshot()
        blocked = set(barrier.blocked_article_ids)
        verified_checksums, masked_articles = verify_segments_for_rollback(
            self.store,
            target.active_segment_ids,
            blocked,
        )

        lock_res = self.barrier_service.verify_and_advance_lock(
            expected_lock_version=expected_lock_version,
            expected_watermark=barrier.takedown_watermark,
            reason=f"rollback_to_gen_{target_generation_id}",
        )
        overview = self.get_overview()
        restored_ids = list(target.active_segment_ids)
        notes = [
            f"restored_pointer_from_generation_{target.generation_id}",
            f"retained_live_takedown_watermark_{barrier.takedown_watermark}",
        ]

        if sanitize_with_compaction and masked_articles and self.compactor_service is not None:
            sanitized_id = f"seg_rollback_clean_g{target.generation_id}_wm{barrier.takedown_watermark}"
            outcome = self.compactor_service.compact_segments(
                restored_ids,
                target_segment_id=sanitized_id,
            )
            self.store.register_segment(
                segment_id=outcome.compacted_segment_id,
                kind="compacted",
                status="active",
                generation_id=overview.active_generation_id + 1,
                takedown_watermark=barrier.takedown_watermark,
                doc_count=outcome.kept_doc_count,
                config_hash=outcome.config_hash,
                payload=outcome.payload.to_dict(),
            )
            restored_ids = [outcome.compacted_segment_id]
            verified_checksums[outcome.compacted_segment_id] = self.store.list_segments(status="active")[-1]["checksum"]
            notes.append(f"physically_sanitized_{len(masked_articles)}_taken_down_articles_during_rollback")
        elif masked_articles:
            notes.append(f"live_barrier_masks_{len(masked_articles)}_taken_down_articles_without_resurrection")

        entry = insert_generation_record(
            self.store,
            parent_generation_id=overview.active_generation_id,
            action="rollback",
            active_segment_ids=restored_ids,
            takedown_watermark=barrier.takedown_watermark,
            lock_version=lock_res.new_lock_version,
            config_hash=target.config_hash,
            summary={
                "restored_from_generation_id": target.generation_id,
                "masked_taken_down_articles": masked_articles,
                "sanitize_with_compaction": sanitize_with_compaction,
            },
        )
        return build_rollback_receipt(
            rollback_generation_id=entry.generation_id,
            from_generation_id=overview.active_generation_id,
            target_entry=target,
            active_segment_ids=restored_ids,
            current_takedown_watermark=barrier.takedown_watermark,
            masked_taken_down_articles=masked_articles,
            verified_segment_checksums=verified_checksums,
            notes=notes,
        )

    # ------------------------------------------------- TRAP-57 verified entry

    def submit_rollback_verification(
        self,
        request: RollbackVerificationRequest,
    ) -> ComplianceRollbackReceipt:
        """Execute the adjudicated, verified, receipt-persisted rollback entry."""
        return self._execute_verified_rollback(request)

    def execute_rollback_verification(
        self,
        request: RollbackVerificationRequest,
    ) -> ComplianceRollbackReceipt:
        """Alias for :meth:`submit_rollback_verification` (the rollback-and-verification entry)."""
        return self._execute_verified_rollback(request)

    def rollback_and_verify(
        self,
        target_generation_id: int,
        *,
        idempotency_key: str | None = None,
        receipt_id: str | None = None,
        mode: str = "auto",
        urgency: str = "normal",
        recovery_budget_ms: float | None = None,
        require_physical_purge: bool = False,
        expected_lock_version: int | None = None,
        operator_id: str = "rollback-operator",
        reason: str = "compliance_rollback_verification",
        max_purge_attempts: int | None = None,
        sanitize_with_compaction: bool = False,
    ) -> ComplianceRollbackReceipt:
        """Keyword-friendly alias for :meth:`submit_rollback_verification`."""
        return self._execute_verified_rollback(
            RollbackVerificationRequest(
                target_generation_id=int(target_generation_id),
                idempotency_key=idempotency_key,
                receipt_id=receipt_id,
                mode=mode,
                urgency=urgency,
                recovery_budget_ms=recovery_budget_ms,
                require_physical_purge=require_physical_purge,
                expected_lock_version=expected_lock_version,
                operator_id=operator_id,
                reason=reason,
                max_purge_attempts=max_purge_attempts,
                sanitize_with_compaction=sanitize_with_compaction,
            )
        )

    def get_rollback_receipt(self, receipt_id_or_key: str) -> ComplianceRollbackReceipt:
        """Read a persisted compliance rollback form back by receipt id or idempotency key."""
        return load_receipt(self.store, receipt_id_or_key)

    def fetch_rollback_receipt(self, receipt_id_or_key: str) -> ComplianceRollbackReceipt:
        """Alias for :meth:`get_rollback_receipt`."""
        return self.get_rollback_receipt(receipt_id_or_key)

    def list_rollback_receipts(self, limit: int = 100) -> list[dict[str, Any]]:
        """List persisted receipt forms (serialized receipt envelopes)."""
        rows = list_receipt_rows(self.store, limit=limit)
        result: list[dict[str, Any]] = []
        for row in rows:
            item: dict[str, Any] = {
                "receipt_id": row["receipt_id"],
                "idempotency_key": row["idempotency_key"],
                "status": row["status"],
                "target_generation_id": row["target_generation_id"],
                "rollback_generation_id": row["rollback_generation_id"],
                "from_generation_id": row["from_generation_id"],
                "purification_mode": row["purification_mode"],
                "compliance_passed": bool(row["compliance_passed"]),
                "receipt_digest": row["receipt_digest"],
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
            }
            if row.get("receipt_json") and row["receipt_json"] != "{}":
                item["receipt"] = json.loads(row["receipt_json"])
            result.append(item)
        return result

    def _resolve_form_identity(
        self, request: RollbackVerificationRequest
    ) -> tuple[str, str, str]:
        """Return (receipt_id, idempotency_key, fingerprint) for the request."""
        fingerprint = request.fingerprint()
        if request.receipt_id and request.idempotency_key:
            return request.receipt_id, request.idempotency_key, fingerprint
        if request.receipt_id:
            return request.receipt_id, request.receipt_id, fingerprint
        if request.idempotency_key:
            receipt_id = f"RBR-{uuid.uuid4().hex[:12].upper()}"
            return receipt_id, request.idempotency_key, fingerprint
        receipt_id = f"RBR-{uuid.uuid4().hex[:12].upper()}"
        return receipt_id, f"idem_{receipt_id.lower()}", fingerprint

    def _replay_completed(
        self,
        *,
        receipt_id: str,
        idempotency_key: str,
        fingerprint: str,
        wait_pending: bool = True,
    ) -> ComplianceRollbackReceipt | None:
        row = find_receipt_row(
            self.store, receipt_id=receipt_id, idempotency_key=idempotency_key
        )
        if row is None:
            return None
        if row.get("status") == "completed":
            if row.get("request_fingerprint") and row["request_fingerprint"] != fingerprint:
                raise IdempotencyKeyConflictError(
                    "Idempotency key was already used with a different rollback request",
                    {
                        "idempotency_key": idempotency_key,
                        "receipt_id": receipt_id,
                        "previous_fingerprint": row["request_fingerprint"],
                        "request_fingerprint": fingerprint,
                    },
                )
            receipt = ComplianceRollbackReceipt.from_dict(json.loads(row["receipt_json"]))
            return dataclasses.replace(receipt, idempotent_replay=True)
        if row.get("status") == "pending" and wait_pending:
            for _ in range(50):  # bounded coalesce wait (~1s) for a concurrent in-flight form
                time.sleep(0.02)
                row = find_receipt_row(
                    self.store, receipt_id=receipt_id, idempotency_key=idempotency_key
                )
                if row is None:
                    return None
                if row.get("status") == "completed":
                    receipt = ComplianceRollbackReceipt.from_dict(
                        json.loads(row["receipt_json"])
                    )
                    return dataclasses.replace(receipt, idempotent_replay=True)
                if row.get("status") == "failed":
                    return None
        return None

    def _load_payloads_for_segments(
        self, segment_ids: list[str]
    ) -> list[DualIndexSegmentPayload]:
        if self.compactor_service is not None:
            return [self.compactor_service.load_segment_payload(sid) for sid in segment_ids]
        return [
            DualIndexSegmentPayload.from_dict(self.store.read_snapshot(sid))
            for sid in segment_ids
        ]

    def _execute_verified_rollback(
        self, request: RollbackVerificationRequest
    ) -> ComplianceRollbackReceipt:
        receipt_id, idempotency_key, fingerprint = self._resolve_form_identity(request)

        # Same 单 retry: return the persisted signed form with zero new side effects.
        replayed = self._replay_completed(
            receipt_id=receipt_id,
            idempotency_key=idempotency_key,
            fingerprint=fingerprint,
        )
        if replayed is not None:
            return replayed

        # Claim the form key before doing work so concurrent retries coalesce.
        existing = claim_receipt(
            self.store,
            receipt_id=receipt_id,
            idempotency_key=idempotency_key,
            request_fingerprint=fingerprint,
        )
        if existing is not None:
            if existing.get("status") == "completed":
                replayed = self._replay_completed(
                    receipt_id=receipt_id,
                    idempotency_key=idempotency_key,
                    fingerprint=fingerprint,
                    wait_pending=False,
                )
                if replayed is not None:
                    return replayed
            # A pending claim from a concurrent/previous attempt: wait briefly for its
            # completion; otherwise adopt the claimed form identity and drive it to completion.
            if existing.get("status") == "pending":
                coalesced = self._replay_completed(
                    receipt_id=str(existing["receipt_id"]),
                    idempotency_key=str(existing["idempotency_key"]),
                    fingerprint=fingerprint,
                    wait_pending=True,
                )
                if coalesced is not None:
                    return coalesced
            receipt_id = str(existing["receipt_id"])
            idempotency_key = str(existing["idempotency_key"])

        max_attempts = max(
            1,
            int(request.max_purge_attempts or self.policy.rollback_max_purge_attempts),
        )
        trace: list[dict[str, Any]] = []
        race_aborts = 0
        last_decision: PurificationDecision | None = None
        report = None
        clean_segment_id: str | None = None

        try:
            for attempt in range(1, max_attempts + 1):
                attempt_started = time.perf_counter()
                snapshot = self.barrier_service.get_snapshot()
                target = fetch_generation(self.store, request.target_generation_id)
                blocked = set(snapshot.blocked_article_ids)
                verified_checksums, masked_articles = verify_segments_for_rollback(
                    self.store, target.active_segment_ids, blocked
                )
                signals = analyze_target_residue(
                    self.store, target.active_segment_ids, snapshot
                )
                decision = self.arbiter.decide(request=request, signals=signals)
                mode = decision.mode
                attempt_record: dict[str, Any] = {
                    "attempt": attempt,
                    "mode": mode,
                    "watermark": snapshot.takedown_watermark,
                }

                if mode == MODE_PHYSICAL_PURGE:
                    if self.compactor_service is None:
                        raise RollupError(
                            "physical_purge mode requires a SegmentCompactorService",
                            {"target_generation_id": request.target_generation_id},
                        )
                    # Fresh non-colliding id for EVERY attempt; old segments are never
                    # reused or overwritten even after an abort/retry.
                    clean_segment_id = allocate_unique_clean_segment_id(
                        self.store,
                        target_generation_id=target.generation_id,
                        watermark=snapshot.takedown_watermark,
                    )
                    outcome = self.compactor_service.compact_segments(
                        target.active_segment_ids,
                        target_segment_id=clean_segment_id,
                        use_cache=False,
                    )
                    after = self.barrier_service.get_snapshot()
                    duration_ms = round((time.perf_counter() - attempt_started) * 1000, 3)
                    attempt_record.update(
                        {
                            "purge_segment_id": clean_segment_id,
                            "purge_duration_ms": duration_ms,
                            "post_purge_watermark": after.takedown_watermark,
                        }
                    )

                    # Concurrent new takedown landed while purifying: abort this attempt
                    # (nothing was registered/pointed yet) and retry under the new watermark.
                    if (
                        after.takedown_watermark != snapshot.takedown_watermark
                        or set(after.blocked_article_ids) != blocked
                    ):
                        race_aborts += 1
                        attempt_record["aborted"] = (
                            "concurrent_takedown_advanced_watermark_during_purification"
                        )
                        attempt_record["race_watermark"] = after.takedown_watermark
                        trace.append(attempt_record)
                        continue

                    after_blocked = set(after.blocked_article_ids)
                    pre_report = verify_dual_end_cleanliness(
                        [outcome.payload],
                        after_blocked,
                        mode=MODE_PHYSICAL_PURGE,
                        watermark=after.takedown_watermark,
                        masked_article_ids=masked_articles,
                    )
                    if not pre_report.physical_clean:
                        raise RollbackDualEndDirtyError(
                            "Physical purge produced residual violations on the dual index",
                            pre_report.to_dict(),
                        )

                    overview = self.get_overview()
                    registered = self.store.register_new_segment(
                        segment_id=clean_segment_id,
                        kind="compacted",
                        status="active",
                        generation_id=overview.active_generation_id + 1,
                        takedown_watermark=after.takedown_watermark,
                        doc_count=outcome.kept_doc_count,
                        config_hash=outcome.config_hash,
                        payload=outcome.payload.to_dict(),
                    )
                    # Read back through the checksum-verifying snapshot path and re-scan
                    # the bytes that will actually be served.
                    readback_payload = self.compactor_service.load_segment_payload(
                        clean_segment_id
                    )
                    report = verify_dual_end_cleanliness(
                        [readback_payload],
                        after_blocked,
                        mode=MODE_PHYSICAL_PURGE,
                        watermark=after.takedown_watermark,
                        masked_article_ids=masked_articles,
                    )
                    if not report.physical_clean:
                        self.store.delete_segment(clean_segment_id)
                        raise RollbackDualEndDirtyError(
                            "Read-back dual-end verification found residual violations",
                            report.to_dict(),
                        )
                    verified_checksums[clean_segment_id] = registered["checksum"]
                    restored_ids = [clean_segment_id]
                    final_watermark = after.takedown_watermark
                else:
                    # pointer_switch / pointer_mask: restore the historical segment set and
                    # evidence the physical residue vs. live watermark masking coverage.
                    payloads = self._load_payloads_for_segments(target.active_segment_ids)
                    report = verify_dual_end_cleanliness(
                        payloads,
                        blocked,
                        mode=mode,
                        watermark=snapshot.takedown_watermark,
                        masked_article_ids=masked_articles,
                    )
                    if mode == MODE_POINTER_MASK and not report.online_mask_covers_residual:
                        raise RollbackDualEndDirtyError(
                            "Live watermark does not cover all residual taken-down articles",
                            report.to_dict(),
                        )
                    restored_ids = list(target.active_segment_ids)
                    final_watermark = snapshot.takedown_watermark
                    duration_ms = round((time.perf_counter() - attempt_started) * 1000, 3)
                    attempt_record["verification_duration_ms"] = duration_ms

                try:
                    lock_res = self.barrier_service.verify_and_advance_lock(
                        expected_lock_version=request.expected_lock_version,
                        expected_watermark=final_watermark,
                        reason=f"verified_rollback_to_gen_{target.generation_id}_{mode}",
                    )
                except StaleVersionConflictError as cas_exc:
                    # A concurrent takedown advanced the barrier in the commit window.
                    # Caller-supplied optimistic locks are a hard TRAP-26 conflict;
                    # system-initiated rollbacks abort and retry under the new watermark.
                    if request.expected_lock_version is not None or attempt >= max_attempts:
                        raise
                    race_aborts += 1
                    if mode == MODE_PHYSICAL_PURGE and clean_segment_id:
                        self.store.update_segment_status(clean_segment_id, "inactive")
                    attempt_record["aborted"] = (
                        "concurrent_takedown_advanced_watermark_at_commit_cas"
                    )
                    attempt_record["cas_conflict"] = cas_exc.details
                    trace.append(attempt_record)
                    continue
                overview = self.get_overview()
                observed_ms = round((time.perf_counter() - attempt_started) * 1000, 3)
                attempt_record["committed"] = True
                attempt_record["duration_ms"] = observed_ms
                trace.append(attempt_record)
                last_decision = dataclasses.replace(
                    decision,
                    attempts=attempt,
                    race_aborts=race_aborts,
                    observed_duration_ms=observed_ms,
                    attempt_trace=list(trace),
                )

                notes = [
                    f"verified_rollback_entry_operator:{request.operator_id}",
                    f"mode_adjudicated:{mode}_by:{last_decision.decided_by}",
                    f"restored_pointer_from_generation_{target.generation_id}",
                    f"retained_live_takedown_watermark_{final_watermark}",
                    f"receipt_id:{receipt_id}",
                    f"idempotency_key:{idempotency_key}",
                ]
                if mode == MODE_PHYSICAL_PURGE and clean_segment_id:
                    notes.append(
                        f"physically_purified_collision_free_segment:{clean_segment_id}"
                    )
                    notes.append(
                        f"dual_end_verified_inverted_clean={report.inverted_clean},"
                        f"vector_clean={report.vector_clean}"
                    )
                elif mode == MODE_POINTER_MASK:
                    notes.append(
                        f"live_barrier_masks_{len(masked_articles)}_articles_ms_recovery_"
                        "disk_residue_audited"
                    )
                else:
                    notes.append("target_generation_has_no_taken_down_residue")
                if race_aborts:
                    notes.append(
                        f"concurrent_takedown_abort_retry_cycles:{race_aborts}"
                    )

                entry = insert_generation_record(
                    self.store,
                    parent_generation_id=overview.active_generation_id,
                    action="rollback",
                    active_segment_ids=restored_ids,
                    takedown_watermark=final_watermark,
                    lock_version=lock_res.new_lock_version,
                    config_hash=target.config_hash,
                    summary={
                        "restored_from_generation_id": target.generation_id,
                        "masked_taken_down_articles": masked_articles,
                        "purification_mode": mode,
                        "idempotency_key": idempotency_key,
                        "receipt_id": receipt_id,
                        "purge_attempts": attempt,
                        "race_aborts": race_aborts,
                        "decision_reasons": list(last_decision.reasons),
                        "dual_end_clean": report.all_clean if report is not None else False,
                    },
                )

                receipt = build_rollback_receipt(
                    rollback_generation_id=entry.generation_id,
                    from_generation_id=overview.active_generation_id,
                    target_entry=target,
                    active_segment_ids=restored_ids,
                    current_takedown_watermark=final_watermark,
                    masked_taken_down_articles=masked_articles,
                    verified_segment_checksums=verified_checksums,
                    notes=notes,
                    receipt_id=receipt_id,
                    idempotency_key=idempotency_key,
                    purification_mode=mode,
                    decision=last_decision.to_dict(),
                    dual_end_verification=report.to_dict() if report is not None else {},
                    purge_attempts=attempt,
                    race_aborts=race_aborts,
                )
                complete_receipt_row(
                    self.store,
                    receipt=receipt,
                    decision=last_decision.to_dict(),
                    verification=report.to_dict() if report is not None else {},
                    target_generation_id=target.generation_id,
                    from_generation_id=overview.active_generation_id,
                    request_fingerprint=fingerprint,
                )
                return receipt
        except Exception as exc:
            discard_receipt_claim(
                self.store,
                receipt_id,
                error=f"{type(exc).__name__}: {exc}"[:1000],
            )
            raise

        # All attempts were aborted by concurrent takedown races.
        discard_receipt_claim(self.store, receipt_id, error="purge race retries exhausted")
        raise RollbackPurgeRaceError(
            "Purification kept observing concurrent takedown watermark advances; "
            f"aborted after {max_attempts} attempt(s)",
            {
                "target_generation_id": request.target_generation_id,
                "max_attempts": max_attempts,
                "race_aborts": race_aborts,
                "attempt_trace": trace,
            },
        )


class RollbackVerificationService(RollupJournalService):
    """Semantic alias for the TRAP-57 rollback-and-verification entry service.

    It inherits the full journal facade; the verified entry methods
    (``submit_rollback_verification`` / ``execute_rollback_verification`` /
    ``rollback_and_verify``) are the primary new surface.
    """
