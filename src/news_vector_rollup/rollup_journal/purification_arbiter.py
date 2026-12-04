"""TRAP-57: system adjudication of rollback purification mode and its basis.

Two recovery strategies exist when a historical generation contains articles that
were later taken down:

* ``pointer_mask``  — switch the generation pointer only; the live monotonic
  takedown watermark masks violations on the read path in milliseconds, but the
  violating text and INT8 vectors stay on disk and their TF/DF statistics keep
  distorting BM25 weights.
* ``physical_purge`` — build a brand-new, collision-free purified segment from the
  target generation under the current watermark before moving the pointer; the
  inverted and vector ends are verified clean, at the cost of merge latency and
  an abort/retry cycle if a new takedown lands during purification.

The arbiter is deterministic: every decision carries stable reason codes and the
measured signals + policy thresholds that produced it, so the receipt can explain
*why* the system chose the mode.
"""

from __future__ import annotations

from typing import Any

from news_vector_rollup.core.segment_db import PolicyConfig, load_policy
from news_vector_rollup.rollup_journal.contracts import (
    MODE_AUTO,
    MODE_PHYSICAL_PURGE,
    MODE_POINTER_MASK,
    MODE_POINTER_SWITCH,
    PurificationDecision,
    RollbackVerificationRequest,
)
from news_vector_rollup.rollup_journal.dual_end_verifier import ResidueSignals


def estimate_purge_ms(signals: ResidueSignals, segment_count: int) -> float:
    """Rough deterministic merge-cost estimate used by the emergency budget rule."""
    return round(
        1.0
        + 0.8 * max(1, segment_count)
        + 0.01 * signals.total_posting_entries
        + 0.02 * signals.total_vector_records,
        3,
    )


class PurificationModeArbiter:
    """Decides ``pointer_mask`` vs ``physical_purge`` from policy and measured residue."""

    def __init__(self, policy: PolicyConfig | None = None) -> None:
        self.policy = policy or load_policy()

    def decide(
        self,
        *,
        request: RollbackVerificationRequest,
        signals: ResidueSignals,
    ) -> PurificationDecision:
        policy = self.policy
        requested = request.normalized_mode()
        budget_ms = (
            float(request.recovery_budget_ms)
            if request.recovery_budget_ms is not None
            else float(policy.rollback_emergency_budget_ms)
        )
        estimated_ms = estimate_purge_ms(signals, len(signals.source_segment_ids))

        hard_severities = set(policy.rollback_physical_severities)
        hard_hits = sorted(
            aid for aid, sev in signals.severity_by_article.items() if sev in hard_severities
        )
        distortion_triggered = (
            bool(signals.masked_articles)
            and signals.masked_tf_share >= float(policy.rollback_tf_distortion_threshold)
        )
        emergency = str(request.urgency or "normal").strip().lower() == "emergency"
        budget_tight = emergency and estimated_ms > budget_ms

        basis: dict[str, Any] = {
            "requested_mode": requested,
            "urgency": request.urgency,
            "recovery_budget_ms": budget_ms,
            "estimated_purge_ms": estimated_ms,
            "policy_purification_mode": policy.rollback_purification_mode,
            "policy_physical_purge_severities": sorted(hard_severities),
            "policy_tf_distortion_threshold": policy.rollback_tf_distortion_threshold,
            "policy_emergency_budget_ms": policy.rollback_emergency_budget_ms,
            "policy_max_purge_attempts": policy.rollback_max_purge_attempts,
            "hard_compliance_hits": hard_hits,
            "hard_compliance_triggered": bool(hard_hits),
            "tf_distortion_triggered": distortion_triggered,
            "emergency_budget_triggered": budget_tight,
            "residue": signals.to_basis(),
        }

        # 1) Nothing violating lives in the target generation: a plain pointer switch.
        if not signals.masked_articles:
            return PurificationDecision(
                mode=MODE_POINTER_SWITCH,
                decided_by="policy_arbiter",
                reasons=[
                    "no_taken_down_articles_in_target_generation",
                    "pointer_switch_needs_no_purification",
                ],
                basis=basis,
                estimated_purge_ms=0.0,
            )

        # 2) Explicit compliance mandate / caller-selected concrete mode is honored and
        #    recorded as a caller decision (the system still attaches the measured basis).
        if request.require_physical_purge or requested == MODE_PHYSICAL_PURGE:
            reasons = ["caller_specified_physical_purge"]
            if request.require_physical_purge:
                reasons = ["explicit_require_physical_purge"]
            if hard_hits:
                reasons.append("hard_compliance_severity_requires_physical_purge")
            if distortion_triggered:
                reasons.append("term_frequency_distortion_above_threshold")
            reasons.append("physical_purge_builds_collision_free_new_segment_and_dual_end_verified")
            return PurificationDecision(
                mode=MODE_PHYSICAL_PURGE,
                decided_by="caller",
                reasons=reasons,
                basis=basis,
                estimated_purge_ms=estimated_ms,
            )

        if requested == MODE_POINTER_MASK:
            reasons = ["caller_specified_pointer_mask"]
            reasons.append("live_takedown_watermark_provides_millisecond_online_masking")
            advisory: list[str] = []
            if hard_hits:
                advisory.append(
                    "compliance_advisory:P0/LEGAL_residue_remains_on_disk_under_explicit_mask_choice"
                )
            if distortion_triggered:
                advisory.append(
                    "compliance_advisory:masked_tf_share_above_threshold_term_stats_remain_distorted"
                )
            reasons.extend(advisory)
            reasons.append("disk_residue_and_tf_distortion_recorded_in_receipt_for_audit")
            basis["caller_accepted_disk_residue"] = True
            basis["compliance_advisories"] = advisory
            return PurificationDecision(
                mode=MODE_POINTER_MASK,
                decided_by="caller",
                reasons=reasons,
                basis=basis,
                estimated_purge_ms=estimated_ms,
            )

        # 3) Auto adjudication (requested == "auto"). A policy-level concrete default may
        #    pin the mode; otherwise the measured compliance/distortion/SLA signals rule.
        policy_mode = str(policy.rollback_purification_mode or MODE_AUTO).strip().lower()
        if policy_mode == MODE_PHYSICAL_PURGE:
            return PurificationDecision(
                mode=MODE_PHYSICAL_PURGE,
                decided_by="policy_arbiter",
                reasons=[
                    "policy_default_physical_purge",
                    "physical_purge_produces_compliant_collision_free_segment",
                ],
                basis=basis,
                estimated_purge_ms=estimated_ms,
            )
        if policy_mode == MODE_POINTER_MASK:
            return PurificationDecision(
                mode=MODE_POINTER_MASK,
                decided_by="policy_arbiter",
                reasons=[
                    "policy_default_pointer_mask",
                    "live_watermark_masking_recovers_in_milliseconds",
                    "disk_residue_recorded_in_receipt",
                ],
                basis=basis,
                estimated_purge_ms=estimated_ms,
            )

        if hard_hits:
            return PurificationDecision(
                mode=MODE_PHYSICAL_PURGE,
                decided_by="policy_arbiter",
                reasons=[
                    "hard_compliance_severity_requires_physical_purge",
                    f"severity_match:{','.join(hard_hits)}",
                    "online_masking_would_leave_violating_text_and_vectors_on_disk",
                ],
                basis=basis,
                estimated_purge_ms=estimated_ms,
            )

        if distortion_triggered:
            return PurificationDecision(
                mode=MODE_PHYSICAL_PURGE,
                decided_by="policy_arbiter",
                reasons=[
                    "term_frequency_distortion_above_threshold",
                    f"masked_tf_share={signals.masked_tf_share:.6f}>={policy.rollback_tf_distortion_threshold}",
                    "physical_remerge_recomputes_df_idf_and_welford_weights_without_violating_docs",
                ],
                basis=basis,
                estimated_purge_ms=estimated_ms,
            )

        if budget_tight:
            return PurificationDecision(
                mode=MODE_POINTER_MASK,
                decided_by="policy_arbiter",
                reasons=[
                    "emergency_recovery_budget_tight",
                    f"estimated_purge_ms={estimated_ms}>budget_ms={budget_ms}",
                    "pointer_switch_with_live_watermark_masking_restores_service_in_milliseconds",
                    "schedule_physical_purge_followup_and_keep_receipt_audit_trail",
                ],
                basis=basis,
                estimated_purge_ms=estimated_ms,
            )

        # Default compliance-safe choice for ordinary rollbacks with residue: physically
        # purify so the delivered dual index is clean on both ends.
        return PurificationDecision(
            mode=MODE_PHYSICAL_PURGE,
            decided_by="policy_arbiter",
            reasons=[
                "default_compliance_safe_physical_purge",
                "no_emergency_budget_or_explicit_mask_choice_so_physical_cleansing_required",
                "dual_end_verification_gate_must_pass_before_receipt_is_issued",
            ],
            basis=basis,
            estimated_purge_ms=estimated_ms,
        )
