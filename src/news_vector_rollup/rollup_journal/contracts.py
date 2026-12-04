"""Data contracts for generation journal ledger and compliance rollback receipts."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

from news_vector_rollup.core.segment_db import ValidationError

# Purification modes adjudicated by the rollback verification entry (TRAP-57).
MODE_AUTO = "auto"
MODE_POINTER_SWITCH = "pointer_switch"  # target generation carries no taken-down residue
MODE_POINTER_MASK = "pointer_mask"  # keep old segments, live watermark masks violations (ms recovery)
MODE_PHYSICAL_PURGE = "physical_purge"  # build collision-free purified segments before switching
VALID_PURIFICATION_MODES = frozenset(
    {MODE_AUTO, MODE_POINTER_SWITCH, MODE_POINTER_MASK, MODE_PHYSICAL_PURGE}
)


@dataclass(frozen=True)
class GenerationEntry:
    """Immutable SQLite WAL journal record of an active segment set transition."""

    generation_id: int
    parent_generation_id: int
    action: str
    active_segment_ids: list[str]
    takedown_watermark: int
    lock_version: int
    config_hash: str
    summary: dict[str, Any]
    created_at: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "generation_id": self.generation_id,
            "parent_generation_id": self.parent_generation_id,
            "action": self.action,
            "active_segment_ids": list(self.active_segment_ids),
            "takedown_watermark": self.takedown_watermark,
            "lock_version": self.lock_version,
            "config_hash": self.config_hash,
            "summary": dict(self.summary),
            "created_at": self.created_at,
        }


@dataclass(frozen=True)
class ComplianceRollbackReceipt:
    """Signed audit receipt issued whenever the active segment generation rolls back."""

    rollback_generation_id: int
    from_generation_id: int
    restored_from_generation_id: int
    active_segment_ids: list[str]
    current_takedown_watermark: int
    target_original_watermark: int
    masked_taken_down_articles: list[str]
    verified_segment_checksums: dict[str, str]
    compliance_passed: bool
    receipt_digest: str
    notes: list[str] = field(default_factory=list)
    # TRAP-57 delivery envelope: persisted form identity, adjudication and dual-end proof.
    receipt_id: str = ""
    idempotency_key: str = ""
    purification_mode: str = ""
    decision: dict[str, Any] = field(default_factory=dict)
    dual_end_verification: dict[str, Any] = field(default_factory=dict)
    purge_attempts: int = 1
    race_aborts: int = 0
    idempotent_replay: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "rollback_generation_id": self.rollback_generation_id,
            "from_generation_id": self.from_generation_id,
            "restored_from_generation_id": self.restored_from_generation_id,
            "active_segment_ids": list(self.active_segment_ids),
            "current_takedown_watermark": self.current_takedown_watermark,
            "target_original_watermark": self.target_original_watermark,
            "masked_taken_down_articles": list(self.masked_taken_down_articles),
            "verified_segment_checksums": dict(self.verified_segment_checksums),
            "compliance_passed": self.compliance_passed,
            "receipt_digest": self.receipt_digest,
            "notes": list(self.notes),
            "receipt_id": self.receipt_id,
            "idempotency_key": self.idempotency_key,
            "purification_mode": self.purification_mode,
            "decision": dict(self.decision),
            "dual_end_verification": dict(self.dual_end_verification),
            "purge_attempts": self.purge_attempts,
            "race_aborts": self.race_aborts,
            "idempotent_replay": self.idempotent_replay,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ComplianceRollbackReceipt:
        """Reconstruct a persisted receipt row (receipt_json) for read-back."""
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        kwargs: dict[str, Any] = {}
        for name in known:
            if name in data:
                value = data[name]
                if name in {"active_segment_ids", "masked_taken_down_articles", "notes"}:
                    value = [str(v) for v in value]
                elif name == "verified_segment_checksums":
                    value = {str(k): str(v) for k, v in (value or {}).items()}
                elif name in {"decision", "dual_end_verification"}:
                    value = dict(value or {})
                kwargs[name] = value
        return cls(**kwargs)


@dataclass(frozen=True)
class RollbackVerificationRequest:
    """Entry request for the rollback-and-verification workflow (TRAP-57).

    The same ``idempotency_key``/``receipt_id`` retried with the same intent returns
    the persisted receipt without creating another generation or segment.
    """

    target_generation_id: int
    idempotency_key: str | None = None
    receipt_id: str | None = None
    mode: str = MODE_AUTO
    urgency: str = "normal"  # normal | emergency
    recovery_budget_ms: float | None = None
    require_physical_purge: bool = False
    expected_lock_version: int | None = None
    operator_id: str = "rollback-operator"
    reason: str = "compliance_rollback_verification"
    max_purge_attempts: int | None = None
    sanitize_with_compaction: bool = False

    def normalized_mode(self) -> str:
        mode = str(self.mode or MODE_AUTO).strip().lower()
        if mode not in VALID_PURIFICATION_MODES:
            raise ValidationError(
                f"Unsupported purification mode: {self.mode}",
                {"mode": self.mode, "allowed": sorted(VALID_PURIFICATION_MODES)},
            )
        if self.sanitize_with_compaction and mode == MODE_AUTO:
            return MODE_PHYSICAL_PURGE
        return mode

    def fingerprint(self) -> str:
        """Stable intent fingerprint used to detect same-key/different-request reuse."""
        body = json.dumps(
            {
                "target_generation_id": int(self.target_generation_id),
                "mode": self.normalized_mode(),
                "urgency": str(self.urgency or "normal"),
                "recovery_budget_ms": self.recovery_budget_ms,
                "require_physical_purge": bool(self.require_physical_purge),
                "expected_lock_version": self.expected_lock_version,
                "max_purge_attempts": self.max_purge_attempts,
                "sanitize_with_compaction": bool(self.sanitize_with_compaction),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(body.encode("utf-8")).hexdigest()[:32]

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_generation_id": self.target_generation_id,
            "idempotency_key": self.idempotency_key,
            "receipt_id": self.receipt_id,
            "mode": self.mode,
            "urgency": self.urgency,
            "recovery_budget_ms": self.recovery_budget_ms,
            "require_physical_purge": self.require_physical_purge,
            "expected_lock_version": self.expected_lock_version,
            "operator_id": self.operator_id,
            "reason": self.reason,
            "max_purge_attempts": self.max_purge_attempts,
            "sanitize_with_compaction": self.sanitize_with_compaction,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RollbackVerificationRequest:
        if not isinstance(data, dict):
            raise ValueError("Rollback verification request must be a JSON object")
        target = data.get("generation_id", data.get("target_generation_id"))
        if target is None:
            raise ValueError("'generation_id' (or 'target_generation_id') is required for rollback")
        mode = data.get("mode", data.get("purification_mode", data.get("sanitize_mode", MODE_AUTO)))
        if isinstance(mode, bool):
            mode = MODE_PHYSICAL_PURGE if mode else MODE_AUTO
        budget = data.get("recovery_budget_ms", data.get("recovery_budget"))
        max_attempts = data.get("max_purge_attempts", data.get("max_attempts"))
        return cls(
            target_generation_id=int(target),
            idempotency_key=(
                str(data["idempotency_key"]).strip()
                if data.get("idempotency_key") is not None
                else (str(data.get("idempotency_key") or data.get("idempotencyKey") or "").strip() or None)
            ),
            receipt_id=(
                str(data["receipt_id"]).strip()
                if data.get("receipt_id") is not None
                else (str(data.get("receiptId") or "").strip() or None)
            ),
            mode=str(mode or MODE_AUTO),
            urgency=str(data.get("urgency", "normal") or "normal"),
            recovery_budget_ms=float(budget) if budget is not None else None,
            require_physical_purge=bool(
                data.get("require_physical_purge", data.get("force_physical_purge", False))
            ),
            expected_lock_version=(
                int(data["expected_lock_version"])
                if data.get("expected_lock_version") is not None
                else None
            ),
            operator_id=str(data.get("operator_id", "rollback-operator") or "rollback-operator"),
            reason=str(data.get("reason", "compliance_rollback_verification") or ""),
            max_purge_attempts=int(max_attempts) if max_attempts is not None else None,
            sanitize_with_compaction=bool(data.get("sanitize_with_compaction", False)),
        )


@dataclass(frozen=True)
class PurificationDecision:
    """System adjudication of the rollback purification mode with auditable basis."""

    mode: str
    decided_by: str  # "caller" | "policy_arbiter"
    reasons: list[str]
    basis: dict[str, Any]
    estimated_purge_ms: float
    attempts: int = 1
    race_aborts: int = 0
    observed_duration_ms: float = 0.0
    attempt_trace: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "decided_by": self.decided_by,
            "reasons": list(self.reasons),
            "basis": dict(self.basis),
            "estimated_purge_ms": self.estimated_purge_ms,
            "attempts": self.attempts,
            "race_aborts": self.race_aborts,
            "observed_duration_ms": self.observed_duration_ms,
            "attempt_trace": list(self.attempt_trace),
        }


@dataclass(frozen=True)
class DualEndSegmentReport:
    """Cleanliness scan of one segment on both the inverted and quantized-vector ends."""

    segment_id: str
    inverted_clean: bool
    vector_clean: bool
    inverted_residual_article_ids: list[str]
    vector_residual_article_ids: list[str]
    inverted_scanned_docs: int
    vector_scanned_docs: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "segment_id": self.segment_id,
            "inverted_clean": self.inverted_clean,
            "vector_clean": self.vector_clean,
            "all_clean": self.inverted_clean and self.vector_clean,
            "inverted_residual_article_ids": list(self.inverted_residual_article_ids),
            "vector_residual_article_ids": list(self.vector_residual_article_ids),
            "inverted_scanned_docs": self.inverted_scanned_docs,
            "vector_scanned_docs": self.vector_scanned_docs,
        }


@dataclass(frozen=True)
class DualEndCleanlinessReport:
    """Aggregated dual-end (inverted text + INT8 vector) verification evidence."""

    mode: str
    watermark: int
    physical_clean: bool
    inverted_clean: bool
    vector_clean: bool
    online_mask_covers_residual: bool
    masked_article_ids: list[str]
    inverted_residual_article_ids: list[str]
    vector_residual_article_ids: list[str]
    segments: list[DualEndSegmentReport]
    checked_at: float

    @property
    def all_clean(self) -> bool:
        """Gate result: purge/switch must be physically clean; mask mode needs barrier coverage."""
        if self.mode in {MODE_PHYSICAL_PURGE, MODE_POINTER_SWITCH}:
            return self.physical_clean
        return self.online_mask_covers_residual

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "watermark": self.watermark,
            "physical_clean": self.physical_clean,
            "inverted_clean": self.inverted_clean,
            "vector_clean": self.vector_clean,
            "all_clean": self.all_clean,
            "online_mask_covers_residual": self.online_mask_covers_residual,
            "masked_article_ids": list(self.masked_article_ids),
            "inverted_residual_article_ids": list(self.inverted_residual_article_ids),
            "vector_residual_article_ids": list(self.vector_residual_article_ids),
            "segment_reports": [s.to_dict() for s in self.segments],
            "checked_at": self.checked_at,
        }


@dataclass(frozen=True)
class JournalOverview:
    """High-level status snapshot of the generation journal and active segments."""

    active_generation_id: int
    takedown_watermark: int
    lock_version: int
    active_segment_ids: list[str]
    total_generations: int
    generations: list[GenerationEntry]

    def to_dict(self) -> dict[str, Any]:
        return {
            "active_generation_id": self.active_generation_id,
            "takedown_watermark": self.takedown_watermark,
            "lock_version": self.lock_version,
            "active_segment_ids": list(self.active_segment_ids),
            "total_generations": self.total_generations,
            "generations": [g.to_dict() for g in self.generations],
        }
