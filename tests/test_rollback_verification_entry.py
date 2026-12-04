"""TRAP-57 tests for the rollback-and-verification entry.

Covers the delivered contract from the task ticket:

* system adjudicates pointer-mask vs physical-purge and records the basis;
* rollback-purified segment ids are unique and never overwrite old segments;
* the compliance receipt is persisted to SQLite and readable back (also across
  a fresh service stack / process-like re-open);
* both inverted and INT8 vector ends are verified clean;
* same-form retries are idempotent (same receipt/generation/segments);
* a concurrent takedown during purification aborts the attempt and retries;
* the HTTP entry and receipt read-back routes behave identically.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from news_vector_rollup.api import serve_request
from news_vector_rollup.breaking_stream_intake.contracts import NormalizedArticle
from news_vector_rollup.cli import RollupRuntime
from news_vector_rollup.core.segment_db import (
    IdempotencyKeyConflictError,
    PolicyConfig,
    ReceiptNotFoundError,
    SegmentIdCollisionError,
    SegmentStore,
    StaleVersionConflictError,
)
from news_vector_rollup.quant_vector_bucket import QuantVectorBucketService
from news_vector_rollup.rollup_journal import (
    RollbackVerificationRequest,
    RollbackVerificationService,
    RollupJournalService,
)
from news_vector_rollup.rollup_journal.rollback_verification import (
    RollbackVerificationService as ReExportedService,
    verify_dual_end_cleanliness as reexport_verify,
)
from news_vector_rollup.segment_compactor import (
    CompactionConfig,
    DualIndexSegmentPayload,
    SegmentCompactorService,
)
from news_vector_rollup.takedown_barrier import TakedownBarrierService
from news_vector_rollup.term_posting_writer import TermPostingWriterService


def _art(article_id: str, tokens: list[str], embedding: list[float]) -> NormalizedArticle:
    return NormalizedArticle(
        article_id=article_id,
        version=1,
        title=f"Title {article_id}",
        body="body",
        channel="breaking",
        publish_ts=1764820000.0,
        effective_from=1764820000.0,
        effective_to=1764906400.0,
        tokens=tokens,
        embedding=embedding,
        hot_score=85.0,
        content_hash=f"h-{article_id}",
    )


class RollbackVerificationTestBase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.root = root
        self.store = SegmentStore(root / "journal.db", root / "snaps")
        self.barrier = TakedownBarrierService(self.store)
        self.posting = TermPostingWriterService()
        self.quant = QuantVectorBucketService(dim=8, mode="asymmetric")
        self.compactor = SegmentCompactorService(
            store=self.store,
            barrier_service=self.barrier,
            posting_service=self.posting,
            quant_service=self.quant,
            config=CompactionConfig(),
        )
        self.journal = RollupJournalService(
            store=self.store,
            barrier_service=self.barrier,
            compactor_service=self.compactor,
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _make_payload(self, seg_id: str, articles: list[NormalizedArticle]) -> DualIndexSegmentPayload:
        inv, _ = self.posting.build_segment(seg_id, articles)
        vec, _ = self.quant.build_segment(seg_id, articles)
        return DualIndexSegmentPayload(
            segment_id=seg_id,
            kind="delta",
            takedown_watermark=self.barrier.get_snapshot().takedown_watermark,
            source_segment_ids=[seg_id],
            purged_article_ids=[],
            config_hash=self.compactor.config.config_hash(),
            inverted=inv,
            vectors=vec,
        )

    def _seed_generation_with_bad_article(
        self,
        *,
        bad_id: str = "a-bad",
        good_id: str = "a1",
        bad_severity: str = "P0",
        takedown: bool = True,
    ) -> int:
        payload = self._make_payload(
            "d1",
            [
                _art(good_id, ["降准", "流动性"], [0.6] * 8),
                _art(bad_id, ["传闻", "房贷"], [0.4] * 8),
            ],
        )
        gen = self.journal.commit_delta_segment(payload)
        if takedown:
            self.barrier.record_takedown(bad_id, reason="legal_removal", severity=bad_severity)
        return gen.generation_id

    def _assert_payload_free_of(self, payload: DualIndexSegmentPayload, bad_ids: set[str]) -> None:
        for bad in bad_ids:
            self.assertNotIn(bad, payload.inverted.doc_versions)
            self.assertNotIn(bad, payload.inverted.doc_lengths)
            self.assertNotIn(bad, payload.inverted.doc_titles)
            for entries in payload.inverted.postings.values():
                self.assertNotIn(
                    bad, [e.article_id for e in entries],
                    f"inverted posting list still contains {bad}",
                )
            self.assertNotIn(bad, payload.vectors.records)
            for aids in payload.vectors.buckets.values():
                self.assertNotIn(bad, aids, f"vector bucket still lists {bad}")


class TestVerifiedRollbackAdjudicationAndReceipt(RollbackVerificationTestBase):
    def test_auto_chooses_physical_purge_for_p0_and_delivers_dual_end_clean_receipt(self) -> None:
        target_gen = self._seed_generation_with_bad_article()

        receipt = self.journal.submit_rollback_verification(
            RollbackVerificationRequest(
                target_generation_id=target_gen,
                idempotency_key="rb-auto-p0-1",
                operator_id="tester",
            )
        )

        # The system adjudicates and explains the basis.
        self.assertEqual(receipt.purification_mode, "physical_purge")
        self.assertEqual(receipt.decision["mode"], "physical_purge")
        self.assertEqual(receipt.decision["decided_by"], "policy_arbiter")
        self.assertIn("hard_compliance_severity_requires_physical_purge", receipt.decision["reasons"])
        self.assertTrue(
            any("a-bad" in reason for reason in receipt.decision["reasons"]),
            receipt.decision["reasons"],
        )
        basis = receipt.decision["basis"]
        self.assertEqual(basis["hard_compliance_hits"], ["a-bad"])
        self.assertEqual(basis["residue"]["masked_articles"], ["a-bad"])
        self.assertGreater(basis["residue"]["total_posting_entries"], 0)

        # Receipt identity and signed digest.
        self.assertTrue(receipt.receipt_id.startswith("RBR-"))
        self.assertEqual(receipt.idempotency_key, "rb-auto-p0-1")
        self.assertEqual(len(receipt.receipt_digest), 24)
        self.assertTrue(receipt.compliance_passed)
        self.assertEqual(receipt.purge_attempts, 1)

        # A brand-new collision-free segment replaced the pointer.
        self.assertEqual(len(receipt.active_segment_ids), 1)
        clean_id = receipt.active_segment_ids[0]
        self.assertNotEqual(clean_id, "d1")
        self.assertTrue(clean_id.startswith(f"seg_rollback_clean_g{target_gen}_wm1_"), clean_id)
        self.assertIn(clean_id, receipt.verified_segment_checksums)

        # Dual-end verification evidence is attached and green on both ends.
        report = receipt.dual_end_verification
        self.assertTrue(report["physical_clean"])
        self.assertTrue(report["inverted_clean"])
        self.assertTrue(report["vector_clean"])
        self.assertTrue(report["all_clean"])
        self.assertEqual(report["inverted_residual_article_ids"], [])
        self.assertEqual(report["vector_residual_article_ids"], [])
        self.assertEqual(report["segment_reports"][0]["segment_id"], clean_id)

        # The served clean segment is physically free of the violation on BOTH ends.
        clean_payload = self.compactor.load_segment_payload(clean_id)
        self.assertEqual(clean_payload.segment_id, clean_id)
        self._assert_payload_free_of(clean_payload, {"a-bad"})
        self.assertIn("a1", clean_payload.inverted.doc_versions)
        self.assertIn("a1", clean_payload.vectors.records)

        # The OLD segment is untouched on disk and in the catalog (no overwrite).
        old_raw = self.store.read_snapshot("d1")
        old_payload = DualIndexSegmentPayload.from_dict(old_raw)
        self.assertIn("a-bad", old_payload.inverted.doc_versions)
        self.assertIn("a-bad", old_payload.vectors.records)
        old_row = next(r for r in self.store.list_segments() if r["segment_id"] == "d1")
        self.assertEqual(old_row["status"], "inactive")
        self.assertTrue(Path(old_row["snapshot_path"]).is_file())

        # Receipt is persisted and readable back by key and by receipt id.
        readback_by_key = self.journal.get_rollback_receipt("rb-auto-p0-1")
        self.assertEqual(readback_by_key.receipt_digest, receipt.receipt_digest)
        self.assertEqual(readback_by_key.rollback_generation_id, receipt.rollback_generation_id)
        readback_by_id = self.journal.get_rollback_receipt(receipt.receipt_id)
        self.assertEqual(readback_by_id.receipt_digest, receipt.receipt_digest)

        rows = self.store.connect().execute(
            "SELECT COUNT(*) AS c FROM rollback_receipts"
        ).fetchone()
        self.assertEqual(int(rows["c"]), 1)
        listed = self.journal.list_rollback_receipts()
        self.assertEqual(len(listed), 1)
        self.assertEqual(listed[0]["purification_mode"], "physical_purge")
        self.assertIn("receipt", listed[0])

    def test_receipt_survives_reopening_the_store(self) -> None:
        target_gen = self._seed_generation_with_bad_article()
        receipt = self.journal.submit_rollback_verification(
            RollbackVerificationRequest(target_generation_id=target_gen, idempotency_key="rb-durable-1")
        )

        # Simulate a process restart: new store/service stack against the same files.
        store2 = SegmentStore(self.root / "journal.db", self.root / "snaps")
        barrier2 = TakedownBarrierService(store2)
        compactor2 = SegmentCompactorService(
            store=store2,
            barrier_service=barrier2,
            posting_service=TermPostingWriterService(),
            quant_service=QuantVectorBucketService(dim=8, mode="asymmetric"),
            config=CompactionConfig(),
        )
        journal2 = RollupJournalService(store=store2, barrier_service=barrier2, compactor_service=compactor2)
        restored = journal2.get_rollback_receipt("rb-durable-1")
        self.assertEqual(restored.receipt_digest, receipt.receipt_digest)
        self.assertEqual(restored.active_segment_ids, receipt.active_segment_ids)
        self.assertTrue(restored.dual_end_verification["all_clean"])
        self.assertEqual(journal2.get_overview().active_generation_id, receipt.rollback_generation_id)

    def test_same_form_retry_is_idempotent(self) -> None:
        target_gen = self._seed_generation_with_bad_article()
        request = RollbackVerificationRequest(
            target_generation_id=target_gen, idempotency_key="rb-idem-1"
        )
        first = self.journal.submit_rollback_verification(request)
        generations_after_first = len(self.journal.get_overview().generations)
        segments_after_first = len(self.store.list_segments())

        second = self.journal.submit_rollback_verification(request)
        self.assertTrue(second.idempotent_replay)
        self.assertEqual(second.receipt_id, first.receipt_id)
        self.assertEqual(second.receipt_digest, first.receipt_digest)
        self.assertEqual(second.rollback_generation_id, first.rollback_generation_id)
        self.assertEqual(second.from_generation_id, first.from_generation_id)
        self.assertEqual(second.active_segment_ids, first.active_segment_ids)
        self.assertEqual(len(self.journal.get_overview().generations), generations_after_first)
        self.assertEqual(len(self.store.list_segments()), segments_after_first)

        # Read-back of the persisted form is the same signed receipt (not a replay flag).
        stored = self.journal.get_rollback_receipt("rb-idem-1")
        self.assertFalse(stored.idempotent_replay)
        self.assertEqual(stored.receipt_digest, first.receipt_digest)

    def test_same_key_different_intent_is_conflict(self) -> None:
        target_gen = self._seed_generation_with_bad_article()
        self.journal.submit_rollback_verification(
            RollbackVerificationRequest(
                target_generation_id=target_gen,
                idempotency_key="rb-conflict-1",
                mode="physical_purge",
            )
        )
        with self.assertRaises(IdempotencyKeyConflictError) as ctx:
            self.journal.submit_rollback_verification(
                RollbackVerificationRequest(
                    target_generation_id=target_gen,
                    idempotency_key="rb-conflict-1",
                    mode="pointer_mask",
                )
            )
        self.assertEqual(ctx.exception.error_code, "IDEMPOTENCY_KEY_CONFLICT")

    def test_legacy_rollback_method_envelope_kwargs_route_to_verified_entry(self) -> None:
        target_gen = self._seed_generation_with_bad_article()
        first = self.journal.rollback_to_generation(
            target_gen,
            idempotency_key="rb-legacy-kw-1",
            mode="auto",
        )
        self.assertEqual(first.purification_mode, "physical_purge")
        self.assertTrue(first.dual_end_verification["all_clean"])
        second = self.journal.rollback_to_generation(
            target_gen,
            idempotency_key="rb-legacy-kw-1",
            mode="auto",
        )
        self.assertTrue(second.idempotent_replay)
        self.assertEqual(second.receipt_digest, first.receipt_digest)

    def test_verification_service_alias_and_reexport_surface(self) -> None:
        self.assertIs(RollbackVerificationService, ReExportedService)
        self.assertTrue(callable(reexport_verify))
        entry = RollbackVerificationService(
            store=self.store,
            barrier_service=self.barrier,
            compactor_service=self.compactor,
        )
        target_gen = self._seed_generation_with_bad_article()
        receipt = entry.execute_rollback_verification(
            RollbackVerificationRequest(
                target_generation_id=target_gen, idempotency_key="rb-alias-1"
            )
        )
        self.assertEqual(receipt.receipt_id, entry.fetch_rollback_receipt("rb-alias-1").receipt_id)

    def test_repeated_rollbacks_to_same_generation_allocate_distinct_segments(self) -> None:
        target_gen = self._seed_generation_with_bad_article()
        r1 = self.journal.rollback_and_verify(
            target_gen, idempotency_key="rb-repeat-1", mode="physical_purge"
        )
        r2 = self.journal.rollback_and_verify(
            target_gen, idempotency_key="rb-repeat-2", mode="physical_purge"
        )
        c1, c2 = r1.active_segment_ids[0], r2.active_segment_ids[0]
        self.assertNotEqual(c1, c2)
        all_ids = {s["segment_id"] for s in self.store.list_segments()}
        self.assertIn(c1, all_ids)
        self.assertIn(c2, all_ids)
        self.assertTrue((self.root / "snaps" / f"{c1}.json").is_file())
        self.assertTrue((self.root / "snaps" / f"{c2}.json").is_file())
        # First new segment was never overwritten by the second allocation.
        payload_c1 = DualIndexSegmentPayload.from_dict(self.store.read_snapshot(c1))
        self._assert_payload_free_of(payload_c1, {"a-bad"})
        self.assertIn("a1", payload_c1.inverted.doc_versions)
        self.assertEqual(len(self.journal.get_overview().generations), 3)  # ingest + 2 rollbacks


class TestPointerMaskAdjudication(RollbackVerificationTestBase):
    def test_explicit_pointer_mask_keeps_disk_residue_but_watermark_covers_both_ends(self) -> None:
        target_gen = self._seed_generation_with_bad_article(bad_severity="P0")
        receipt = self.journal.rollback_and_verify(
            target_gen,
            idempotency_key="rb-mask-1",
            mode="pointer_mask",
            operator_id="emergency-operator",
        )
        self.assertEqual(receipt.purification_mode, "pointer_mask")
        self.assertEqual(receipt.active_segment_ids, ["d1"])
        self.assertEqual(receipt.decision["decided_by"], "caller")
        self.assertIn("caller_specified_pointer_mask", receipt.decision["reasons"])
        self.assertTrue(
            any("compliance_advisory" in r for r in receipt.decision["reasons"]),
            "P0 residue under explicit mask must carry a compliance advisory",
        )

        report = receipt.dual_end_verification
        self.assertFalse(report["physical_clean"])
        self.assertFalse(report["inverted_clean"])
        self.assertFalse(report["vector_clean"])
        self.assertEqual(report["inverted_residual_article_ids"], ["a-bad"])
        self.assertEqual(report["vector_residual_article_ids"], ["a-bad"])
        self.assertTrue(report["online_mask_covers_residual"])
        self.assertTrue(report["all_clean"])  # gate: live barrier covers every residual

        # The old segment genuinely still carries text + vectors on disk.
        old = DualIndexSegmentPayload.from_dict(self.store.read_snapshot("d1"))
        self.assertIn("a-bad", old.inverted.doc_versions)
        self.assertIn("a-bad", old.vectors.records)

        # The serving path still hides the violation via the live watermark.
        from news_vector_rollup.dual_index_search.contracts import DualSearchQuery
        from news_vector_rollup.dual_index_search.service import DualIndexSearchService

        search = DualIndexSearchService(
            store=self.store,
            barrier_service=self.barrier,
            quant_service=self.quant,
        )
        response = search.search(
            DualSearchQuery(
                query_text="降准 流动性",
                query_vector=[0.6, 0.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                top_k=5,
            )
        )
        hit_ids = [h.article_id for h in response.hits]
        self.assertNotIn("a-bad", hit_ids)
        self.assertIn("a1", hit_ids)
        self.assertGreaterEqual(response.suppressed_takedown_hits, 1)

    def test_auto_emergency_tight_budget_without_hard_trigger_chooses_pointer_mask(self) -> None:
        # Policy makes TF distortion non-triggering and keeps only P0/LEGAL hard; the
        # P2 removal then falls through to the emergency-budget rule.
        policy = PolicyConfig(
            rollback_physical_severities=("P0", "LEGAL"),
            rollback_tf_distortion_threshold=1.0,
            rollback_emergency_budget_ms=500.0,
            rollback_max_purge_attempts=3,
        )
        journal = RollupJournalService(
            store=self.store,
            barrier_service=self.barrier,
            compactor_service=self.compactor,
            policy=policy,
        )
        target_gen = self._seed_generation_with_bad_article(bad_id="a-soft", bad_severity="P2")
        receipt = journal.submit_rollback_verification(
            RollbackVerificationRequest(
                target_generation_id=target_gen,
                idempotency_key="rb-emergency-1",
                mode="auto",
                urgency="emergency",
                recovery_budget_ms=0.001,
            )
        )
        self.assertEqual(receipt.purification_mode, "pointer_mask")
        self.assertIn("emergency_recovery_budget_tight", receipt.decision["reasons"])
        self.assertTrue(receipt.decision["basis"]["emergency_budget_triggered"])
        self.assertFalse(receipt.decision["basis"]["hard_compliance_triggered"])
        self.assertEqual(receipt.active_segment_ids, ["d1"])

    def test_generation_without_residue_uses_pointer_switch_and_clean_report(self) -> None:
        payload = self._make_payload("d-clean", [_art("a1", ["降准"], [0.5] * 8)])
        gen = self.journal.commit_delta_segment(payload)
        receipt = self.journal.submit_rollback_verification(
            RollbackVerificationRequest(target_generation_id=gen.generation_id, idempotency_key="rb-clean-1")
        )
        self.assertEqual(receipt.purification_mode, "pointer_switch")
        self.assertEqual(receipt.active_segment_ids, ["d-clean"])
        self.assertTrue(receipt.dual_end_verification["physical_clean"])
        self.assertTrue(receipt.dual_end_verification["all_clean"])


class TestConcurrentTakedownRetry(RollbackVerificationTestBase):
    def test_purification_race_aborts_and_retries_with_fresh_watermark(self) -> None:
        target_gen = self._seed_generation_with_bad_article()  # a-bad P0 -> wm 1

        orig_compact = self.compactor.compact_segments
        calls = {"n": 0}

        def racing_compact(source_segment_ids, *, target_segment_id=None, config_override=None, use_cache=True):
            calls["n"] += 1
            if calls["n"] == 1:
                # A new removal lands while the first purification is in flight:
                # the previously-good article a1 is now also taken down.
                self.barrier.record_takedown("a1", reason="concurrent_new_removal", severity="P1")
            return orig_compact(
                source_segment_ids,
                target_segment_id=target_segment_id,
                config_override=config_override,
                use_cache=use_cache,
            )

        self.compactor.compact_segments = racing_compact  # type: ignore[method-assign]

        receipt = self.journal.submit_rollback_verification(
            RollbackVerificationRequest(target_generation_id=target_gen, idempotency_key="rb-race-1")
        )

        self.assertEqual(calls["n"], 2)
        self.assertEqual(receipt.purge_attempts, 2)
        self.assertEqual(receipt.race_aborts, 1)
        self.assertEqual(receipt.current_takedown_watermark, 2)
        self.assertEqual(receipt.decision["attempts"], 2)
        self.assertEqual(receipt.decision["race_aborts"], 1)
        trace = receipt.decision["attempt_trace"]
        self.assertEqual(len(trace), 2)
        self.assertEqual(trace[0]["attempt"], 1)
        self.assertIn("concurrent_takedown", trace[0]["aborted"])
        aborted_first_id = trace[0]["purge_segment_id"]
        committed_id = receipt.active_segment_ids[0]
        self.assertNotEqual(aborted_first_id, committed_id)

        # The aborted attempt never registered a segment row or snapshot.
        catalog_ids = {s["segment_id"] for s in self.store.list_segments()}
        self.assertNotIn(aborted_first_id, catalog_ids)
        self.assertFalse((self.root / "snaps" / f"{aborted_first_id}.json").exists())

        # The retried segment was built under watermark 2 and is clean of BOTH removals.
        clean = self.compactor.load_segment_payload(committed_id)
        self._assert_payload_free_of(clean, {"a-bad", "a1"})
        self.assertEqual(clean.inverted.doc_count, 0)
        self.assertTrue(receipt.dual_end_verification["all_clean"])
        self.assertTrue(receipt.dual_end_verification["inverted_clean"])
        self.assertTrue(receipt.dual_end_verification["vector_clean"])
        self.assertIn(
            "concurrent_takedown_abort_retry_cycles:1",
            receipt.notes,
        )

    def test_commit_cas_watermark_race_also_aborts_and_retries(self) -> None:
        target_gen = self._seed_generation_with_bad_article()
        orig_cas = self.barrier.verify_and_advance_lock
        cas_calls = {"n": 0}

        def flaky_cas(*args, **kwargs):
            cas_calls["n"] += 1
            if cas_calls["n"] == 1:
                raise StaleVersionConflictError(
                    "simulated concurrent takedown at commit CAS",
                    {"expected_watermark": 1, "actual_takedown_watermark": 2},
                )
            return orig_cas(*args, **kwargs)

        self.barrier.verify_and_advance_lock = flaky_cas  # type: ignore[method-assign]

        receipt = self.journal.submit_rollback_verification(
            RollbackVerificationRequest(target_generation_id=target_gen, idempotency_key="rb-cas-race-1")
        )
        self.assertEqual(cas_calls["n"], 2)
        self.assertEqual(receipt.purge_attempts, 2)
        self.assertEqual(receipt.race_aborts, 1)
        self.assertIn("commit_cas", receipt.decision["attempt_trace"][0]["aborted"])

        aborted_id = receipt.decision["attempt_trace"][0]["purge_segment_id"]
        aborted_row = next(s for s in self.store.list_segments() if s["segment_id"] == aborted_id)
        self.assertEqual(aborted_row["status"], "inactive")
        committed_id = receipt.active_segment_ids[0]
        committed = self.compactor.load_segment_payload(committed_id)
        self._assert_payload_free_of(committed, {"a-bad"})
        self.assertTrue(receipt.dual_end_verification["all_clean"])


class TestSegmentIdAllocationGuard(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.store = SegmentStore(root / "alloc.db", root / "snaps")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_allocator_returns_unique_ids_never_clashing_with_catalog(self) -> None:
        from news_vector_rollup.rollup_journal.generation_ledger import allocate_unique_clean_segment_id

        existing = {
            self.store.register_new_segment(
                segment_id=f"old-seg-{i}",
                kind="delta",
                status="active",
                generation_id=1,
                takedown_watermark=0,
                doc_count=1,
                config_hash="cfg",
                payload={"segment_id": f"old-seg-{i}"},
            )["segment_id"]
            for i in range(5)
        }
        allocated = {
            allocate_unique_clean_segment_id(
                self.store, target_generation_id=7, watermark=3
            )
            for _ in range(60)
        }
        self.assertEqual(len(allocated), 60)
        self.assertTrue(all(a.startswith("seg_rollback_clean_g7_wm3_") for a in allocated))
        self.assertFalse(allocated & existing)

    def test_collision_safe_registration_refuses_to_overwrite(self) -> None:
        self.store.register_new_segment(
            segment_id="seg-fixed",
            kind="compacted",
            status="active",
            generation_id=1,
            takedown_watermark=1,
            doc_count=1,
            config_hash="cfg",
            payload={"version": "first"},
        )
        with self.assertRaises(SegmentIdCollisionError):
            self.store.register_new_segment(
                segment_id="seg-fixed",
                kind="compacted",
                status="active",
                generation_id=2,
                takedown_watermark=2,
                doc_count=2,
                config_hash="cfg",
                payload={"version": "second"},
            )
        # The original snapshot and catalog checksum were not replaced.
        payload = self.store.read_snapshot("seg-fixed")
        self.assertEqual(payload["version"], "first")


class TestRollbackVerificationHTTP(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.runtime = RollupRuntime(root / "http.db", root / "snaps")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _ingest_and_takedown(self) -> int:
        body = json.dumps(
            {
                "segment_id": "api-seg-1",
                "articles": [
                    {
                        "article_id": "api-1",
                        "version": 1,
                        "title": "央行降准补充流动性",
                        "body": "存款准备金率下调",
                        "channel": "finance",
                        "publish_ts": 1764820000,
                        "effective_from": 1764820000,
                        "effective_to": 1764906400,
                        "hot_score": 95.0,
                        "embedding": [0.8, 0.4, -0.1, 0.2, 0.0, 0.5, -0.2, 0.3],
                    },
                    {
                        "article_id": "api-bad",
                        "version": 1,
                        "title": "违规谣言稿件",
                        "body": "银行暂停房贷传闻",
                        "channel": "finance",
                        "publish_ts": 1764820100,
                        "effective_from": 1764820100,
                        "effective_to": 1764906500,
                        "hot_score": 99.0,
                        "embedding": [0.79, 0.41, -0.12, 0.22, 0.0, 0.48, -0.18, 0.28],
                    },
                ],
            }
        ).encode("utf-8")
        status, ing = serve_request(self.runtime, "POST", "/api/ingest", body)
        self.assertEqual(status, 200, ing)
        gen_id = ing["generation"]["generation_id"]
        td = json.dumps(
            {"article_id": "api-bad", "reason": "rumor_retracted", "severity": "P0"}
        ).encode("utf-8")
        status, td_resp = serve_request(self.runtime, "POST", "/api/takedown", td)
        self.assertEqual(status, 200, td_resp)
        self.assertEqual(td_resp["barrier"]["takedown_watermark"], 1)
        return gen_id

    def test_verify_route_persists_receipt_and_replays_idempotently(self) -> None:
        gen_id = self._ingest_and_takedown()
        rb_body = json.dumps(
            {"generation_id": gen_id, "idempotency_key": "http-rb-key-1"}
        ).encode("utf-8")

        status, first = serve_request(self.runtime, "POST", "/api/rollback/verify", rb_body)
        self.assertEqual(status, 200, first)
        self.assertEqual(first["purification_mode"], "physical_purge")
        self.assertTrue(first["dual_end_verification"]["all_clean"])
        self.assertEqual(first["dual_end_verification"]["inverted_residual_article_ids"], [])
        self.assertEqual(first["dual_end_verification"]["vector_residual_article_ids"], [])
        self.assertFalse(first["idempotent_replay"])
        receipt_id = first["receipt_id"]
        self.assertTrue(receipt_id)

        status, second = serve_request(self.runtime, "POST", "/api/rollback/verify", rb_body)
        self.assertEqual(status, 200, second)
        self.assertTrue(second["idempotent_replay"])
        self.assertEqual(second["receipt_digest"], first["receipt_digest"])
        self.assertEqual(second["rollback_generation_id"], first["rollback_generation_id"])

        # Read back by idempotency key and by receipt id.
        status, by_key = serve_request(
            self.runtime, "GET", "/api/rollback/receipts/http-rb-key-1"
        )
        self.assertEqual(status, 200, by_key)
        self.assertEqual(by_key["receipt_digest"], first["receipt_digest"])

        status, by_id = serve_request(
            self.runtime, "GET", f"/api/rollback/receipts/{receipt_id}"
        )
        self.assertEqual(status, 200, by_id)
        self.assertEqual(by_id["receipt_id"], receipt_id)

        status, listing = serve_request(self.runtime, "GET", "/api/rollback/receipts")
        self.assertEqual(status, 200)
        self.assertGreaterEqual(listing["count"], 1)
        self.assertTrue(any(r["idempotency_key"] == "http-rb-key-1" for r in listing["receipts"]))

        status, missing = serve_request(
            self.runtime, "GET", "/api/rollback/receipts/no-such-form"
        )
        self.assertEqual(status, 404)
        self.assertEqual(missing["error_code"], "RECEIPT_NOT_FOUND")

    def test_idempotency_key_header_is_supported_and_same_header_retries_replay(self) -> None:
        gen_id = self._ingest_and_takedown()
        rb_body = json.dumps({"generation_id": gen_id}).encode("utf-8")
        headers = {"Idempotency-Key": "header-rb-key-1"}

        status, first = serve_request(
            self.runtime, "POST", "/api/rollback", rb_body, headers=headers
        )
        self.assertEqual(status, 200, first)
        self.assertEqual(first["idempotency_key"], "header-rb-key-1")

        status, second = serve_request(
            self.runtime, "POST", "/api/rollback", rb_body, headers=headers
        )
        self.assertEqual(status, 200, second)
        self.assertTrue(second["idempotent_replay"])
        self.assertEqual(second["receipt_digest"], first["receipt_digest"])

    def test_rollback_without_generation_id_still_validates(self) -> None:
        status, err = serve_request(
            self.runtime, "POST", "/api/rollback/verify", b"{}"
        )
        self.assertEqual(status, 400)
        self.assertEqual(err["error_code"], "VALIDATION_ERROR")


if __name__ == "__main__":
    unittest.main()
