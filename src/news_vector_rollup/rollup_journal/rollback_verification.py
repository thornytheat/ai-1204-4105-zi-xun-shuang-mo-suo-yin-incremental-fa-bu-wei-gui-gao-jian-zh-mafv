"""TRAP-57 rollback-and-verification entry surface.

Convenience re-export module so callers can import the whole verified rollback
contract from one place::

    from news_vector_rollup.rollup_journal.rollback_verification import (
        RollbackVerificationService,
        RollbackVerificationRequest,
        PurificationModeArbiter,
        verify_dual_end_cleanliness,
    )
"""

from news_vector_rollup.rollup_journal.contracts import (
    ComplianceRollbackReceipt,
    DualEndCleanlinessReport,
    PurificationDecision,
    RollbackVerificationRequest,
)
from news_vector_rollup.rollup_journal.dual_end_verifier import (
    ResidueSignals,
    analyze_target_residue,
    verify_dual_end_cleanliness,
)
from news_vector_rollup.rollup_journal.purification_arbiter import PurificationModeArbiter
from news_vector_rollup.rollup_journal.service import (
    RollbackVerificationService,
    RollupJournalService,
)

__all__ = [
    "ComplianceRollbackReceipt",
    "DualEndCleanlinessReport",
    "PurificationDecision",
    "PurificationModeArbiter",
    "ResidueSignals",
    "RollbackVerificationRequest",
    "RollbackVerificationService",
    "RollupJournalService",
    "analyze_target_residue",
    "verify_dual_end_cleanliness",
]
