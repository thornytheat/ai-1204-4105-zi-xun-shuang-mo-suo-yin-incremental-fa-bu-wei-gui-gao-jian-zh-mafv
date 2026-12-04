"""Public facade for SQLite WAL segment generation journaling and compliance rollback."""

from news_vector_rollup.rollup_journal.contracts import (
    ComplianceRollbackReceipt,
    DualEndCleanlinessReport,
    DualEndSegmentReport,
    GenerationEntry,
    JournalOverview,
    PurificationDecision,
    RollbackVerificationRequest,
)
from news_vector_rollup.rollup_journal.dual_end_verifier import (
    ResidueSignals,
    analyze_target_residue,
    verify_dual_end_cleanliness,
)
from news_vector_rollup.rollup_journal.purification_arbiter import (
    PurificationModeArbiter,
    estimate_purge_ms,
)
from news_vector_rollup.rollup_journal.service import (
    RollbackVerificationService,
    RollupJournalService,
)

__all__ = [
    "ComplianceRollbackReceipt",
    "DualEndCleanlinessReport",
    "DualEndSegmentReport",
    "GenerationEntry",
    "JournalOverview",
    "PurificationDecision",
    "PurificationModeArbiter",
    "ResidueSignals",
    "RollbackVerificationRequest",
    "RollbackVerificationService",
    "RollupJournalService",
    "analyze_target_residue",
    "estimate_purge_ms",
    "verify_dual_end_cleanliness",
]
