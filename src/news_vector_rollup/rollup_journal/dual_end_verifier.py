"""TRAP-57: dual-end cleanliness verification and rollback residue analysis.

A rollback target generation may contain articles that were taken down *after* the
generation was written.  The compliance entry must prove, separately for the
inverted term-posting end and the INT8 quantized vector end, whether any violating
article id remains in the physical segment payload, and quantify the term-frequency
distortion that pointer-only masking would leave behind.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from news_vector_rollup.core.segment_db import SegmentStore
from news_vector_rollup.rollup_journal.contracts import (
    DualEndCleanlinessReport,
    DualEndSegmentReport,
    MODE_POINTER_MASK,
    MODE_PHYSICAL_PURGE,
    MODE_POINTER_SWITCH,
)
from news_vector_rollup.segment_compactor.contracts import DualIndexSegmentPayload
from news_vector_rollup.takedown_barrier.contracts import BarrierSnapshot


@dataclass(frozen=True)
class ResidueSignals:
    """Measured residue of later-taken-down articles inside a target generation."""

    source_segment_ids: list[str]
    masked_articles: list[str]
    severity_by_article: dict[str, str]
    inverted_present_articles: list[str]
    vector_present_articles: list[str]
    masked_posting_tf: float
    total_posting_tf: float
    masked_tf_share: float
    masked_posting_entries: int
    total_posting_entries: int
    affected_term_count: int
    distorted_df_terms: list[str]
    vector_residual_count: int
    bucket_residual_entries: int
    total_vector_records: int

    def to_basis(self) -> dict[str, Any]:
        return {
            "source_segment_ids": list(self.source_segment_ids),
            "masked_articles": list(self.masked_articles),
            "severity_by_article": dict(self.severity_by_article),
            "inverted_present_articles": list(self.inverted_present_articles),
            "vector_present_articles": list(self.vector_present_articles),
            "masked_posting_tf": round(self.masked_posting_tf, 6),
            "total_posting_tf": round(self.total_posting_tf, 6),
            "masked_tf_share": round(self.masked_tf_share, 6),
            "masked_posting_entries": self.masked_posting_entries,
            "total_posting_entries": self.total_posting_entries,
            "affected_term_count": self.affected_term_count,
            "distorted_df_terms": list(self.distorted_df_terms),
            "vector_residual_count": self.vector_residual_count,
            "bucket_residual_entries": self.bucket_residual_entries,
            "total_vector_records": self.total_vector_records,
        }


def scan_inverted_end(
    payload: DualIndexSegmentPayload,
    blocked_article_ids: set[str],
) -> tuple[set[str], int, float, int, set[str], float, int]:
    """Return residual ids plus TF/term distortion telemetry for the inverted end."""
    inv = payload.inverted
    doc_ids = set(inv.doc_versions.keys())
    posting_doc_ids: set[str] = set()
    total_tf = 0.0
    masked_tf = 0.0
    total_entries = 0
    masked_entries = 0
    affected_terms: set[str] = set()
    for term, entries in inv.postings.items():
        term_has_blocked = False
        for entry in entries:
            total_entries += 1
            total_tf += float(entry.tf)
            posting_doc_ids.add(entry.article_id)
            if entry.article_id in blocked_article_ids:
                masked_entries += 1
                masked_tf += float(entry.tf)
                term_has_blocked = True
        if term_has_blocked:
            affected_terms.add(term)
    residual = (doc_ids | posting_doc_ids) & blocked_article_ids
    return (
        residual,
        len(doc_ids),
        total_tf,
        total_entries,
        affected_terms,
        masked_tf,
        masked_entries,
    )


def scan_vector_end(
    payload: DualIndexSegmentPayload,
    blocked_article_ids: set[str],
) -> tuple[set[str], int, int, int]:
    """Return residual vector record ids plus bucket-list stray entries."""
    vec = payload.vectors
    record_ids = set(vec.records.keys())
    bucket_ids: set[str] = set()
    bucket_stray = 0
    for aids in vec.buckets.values():
        for aid in aids:
            bucket_ids.add(aid)
            if aid in blocked_article_ids:
                bucket_stray += 1
    residual = (record_ids | bucket_ids) & blocked_article_ids
    return residual, len(record_ids), len(record_ids & blocked_article_ids), bucket_stray


def verify_dual_end_cleanliness(
    payloads: list[DualIndexSegmentPayload],
    blocked_article_ids: set[str],
    *,
    mode: str,
    watermark: int = 0,
    masked_article_ids: list[str] | None = None,
) -> DualEndCleanlinessReport:
    """Scan every active segment on both index ends and build the verification report."""
    segment_reports: list[DualEndSegmentReport] = []
    inv_residual_all: set[str] = set()
    vec_residual_all: set[str] = set()
    for payload in payloads:
        inv_res, inv_docs, _, _, _, _, _ = scan_inverted_end(payload, blocked_article_ids)
        vec_res, vec_docs, _, _ = scan_vector_end(payload, blocked_article_ids)
        inv_residual_all |= inv_res
        vec_residual_all |= vec_res
        segment_reports.append(
            DualEndSegmentReport(
                segment_id=payload.segment_id,
                inverted_clean=not inv_res,
                vector_clean=not vec_res,
                inverted_residual_article_ids=sorted(inv_res),
                vector_residual_article_ids=sorted(vec_res),
                inverted_scanned_docs=inv_docs,
                vector_scanned_docs=vec_docs,
            )
        )

    physical_clean = not inv_residual_all and not vec_residual_all
    known_masked = set(masked_article_ids or []) | inv_residual_all | vec_residual_all
    # Online watermark masking is effective exactly when every residual id is covered
    # by the current monotonic barrier (the same predicate the search path applies).
    online_cover = all(aid in blocked_article_ids for aid in known_masked)
    return DualEndCleanlinessReport(
        mode=mode,
        watermark=watermark,
        physical_clean=physical_clean,
        inverted_clean=not inv_residual_all,
        vector_clean=not vec_residual_all,
        online_mask_covers_residual=online_cover,
        masked_article_ids=sorted(known_masked),
        inverted_residual_article_ids=sorted(inv_residual_all),
        vector_residual_article_ids=sorted(vec_residual_all),
        segments=segment_reports,
        checked_at=time.time(),
    )


def _severity_map(snapshot: BarrierSnapshot) -> dict[str, str]:
    severity: dict[str, str] = {}
    for record in snapshot.records:  # ordered by watermark ascending: latest wins
        severity[record.article_id] = record.severity
    return severity


def analyze_target_residue(
    store: SegmentStore,
    segment_ids: list[str],
    snapshot: BarrierSnapshot,
) -> ResidueSignals:
    """Load target segments and measure exactly what later takedowns would leave behind."""
    blocked = set(snapshot.blocked_article_ids)
    severity_by_article = _severity_map(snapshot)

    masked: set[str] = set()
    inv_present: set[str] = set()
    vec_present: set[str] = set()
    masked_tf = 0.0
    total_tf = 0.0
    masked_entries = 0
    total_entries = 0
    affected_terms: set[str] = set()
    vector_residual = 0
    bucket_stray = 0
    total_vector_records = 0

    for sid in segment_ids:
        raw = store.read_snapshot(sid)
        payload = DualIndexSegmentPayload.from_dict(raw)
        inv_res, inv_docs, seg_total_tf, seg_total_entries, terms, seg_masked_tf, seg_masked_entries = (
            scan_inverted_end(payload, blocked)
        )
        vec_res, vec_docs, seg_vec_residual, seg_bucket_stray = scan_vector_end(payload, blocked)
        masked |= inv_res | vec_res
        inv_present |= set(payload.inverted.doc_versions.keys()) & blocked
        vec_present |= set(payload.vectors.records.keys()) & blocked
        total_tf += seg_total_tf
        masked_tf += seg_masked_tf
        total_entries += seg_total_entries
        masked_entries += seg_masked_entries
        affected_terms |= terms
        vector_residual += seg_vec_residual
        bucket_stray += seg_bucket_stray
        total_vector_records += vec_docs

    # Every term whose posting list contains a taken-down doc has its DF/IDF and
    # Welford weight statistics distorted until the segment is physically re-merged.
    distorted_terms = sorted(affected_terms)
    tf_share = (masked_tf / total_tf) if total_tf > 0 else 0.0
    return ResidueSignals(
        source_segment_ids=list(segment_ids),
        masked_articles=sorted(masked),
        severity_by_article={aid: severity_by_article.get(aid, "UNKNOWN") for aid in sorted(masked)},
        inverted_present_articles=sorted(inv_present),
        vector_present_articles=sorted(vec_present),
        masked_posting_tf=masked_tf,
        total_posting_tf=total_tf,
        masked_tf_share=tf_share,
        masked_posting_entries=masked_entries,
        total_posting_entries=total_entries,
        affected_term_count=len(affected_terms),
        distorted_df_terms=distorted_terms,
        vector_residual_count=vector_residual,
        bucket_residual_entries=bucket_stray,
        total_vector_records=total_vector_records,
    )
