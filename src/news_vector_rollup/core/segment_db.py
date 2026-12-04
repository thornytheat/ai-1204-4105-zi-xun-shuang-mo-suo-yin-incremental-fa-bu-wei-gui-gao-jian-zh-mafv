"""SQLite WAL state store, atomic JSON segment snapshot persistence, and domain errors."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class RollupError(Exception):
    """Base error for news vector rollup operations."""

    error_code: str = "ROLLUP_ERROR"
    http_status: int = 400

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        return {
            "error_code": self.error_code,
            "message": self.message,
            "details": self.details,
        }


class ValidationError(RollupError):
    error_code = "VALIDATION_ERROR"
    http_status = 400


class IntervalConflictError(RollupError):
    """Raised when article effective intervals overlap or regress (TRAP-25)."""

    error_code = "INTERVAL_CONFLICT"
    http_status = 409


class StaleVersionConflictError(RollupError):
    """Raised when optimistic version / watermark lock check fails (TRAP-26)."""

    error_code = "STALE_VERSION_CONFLICT"
    http_status = 409


class SegmentNotFoundError(RollupError):
    error_code = "SEGMENT_NOT_FOUND"
    http_status = 404


class RollbackViolationError(RollupError):
    error_code = "ROLLBACK_VIOLATION"
    http_status = 422


class RollbackDualEndDirtyError(RollupError):
    """Physical inverted/vector ends still contain taken-down articles after purification."""

    error_code = "ROLLBACK_DUAL_END_NOT_CLEAN"
    http_status = 422


class SegmentIdCollisionError(RollupError):
    """A newly allocated segment id already exists in the catalog or on disk (never overwrite old segments)."""

    error_code = "SEGMENT_ID_COLLISION"
    http_status = 409


class IdempotencyKeyConflictError(RollupError):
    """Same rollback receipt/idempotency key reused with a different request fingerprint."""

    error_code = "IDEMPOTENCY_KEY_CONFLICT"
    http_status = 409


class RollbackReceiptInProgressError(RollupError):
    """A receipt with the same idempotency key is currently being produced by another caller."""

    error_code = "ROLLBACK_RECEIPT_IN_PROGRESS"
    http_status = 409


class ReceiptNotFoundError(RollupError):
    error_code = "RECEIPT_NOT_FOUND"
    http_status = 404


class RollbackPurgeRaceError(RollupError):
    """Purification kept observing concurrent takedown watermark advances; retries exhausted."""

    error_code = "ROLLBACK_PURGE_RACE_CONFLICT"
    http_status = 409


@dataclass(frozen=True)
class PolicyConfig:
    service_name: str = "news_vector_rollup"
    embedding_dim: int = 8
    bm25_k1: float = 1.4
    bm25_b: float = 0.72
    bm25_zscore_floor: float = 1e-9
    quant_mode: str = "asymmetric"
    quant_bits: int = 8
    quant_scale_floor: float = 1e-8
    preserve_zero_point: bool = True
    max_delta_segments_before_rollup: int = 3
    purge_taken_down_articles: bool = True
    cache_capacity: int = 32
    fusion_strategy: str = "rrf_calibrated"
    rrf_k: int = 60
    lexical_weight: float = 0.48
    vector_weight: float = 0.52
    default_top_k: int = 5
    require_optimistic_lock: bool = True
    enforce_takedown_on_rollback: bool = True
    # TRAP-57: rollback purification adjudication policy
    rollback_purification_mode: str = "auto"  # auto | physical_purge | pointer_mask
    rollback_physical_severities: tuple[str, ...] = field(
        default_factory=lambda: ("P0", "LEGAL")
    )
    rollback_emergency_budget_ms: float = 500.0
    rollback_tf_distortion_threshold: float = 0.05
    rollback_max_purge_attempts: int = 3
    rollback_persist_receipts: bool = True
    raw: dict[str, Any] = field(default_factory=dict)

    def config_digest(self) -> str:
        canonical = json.dumps(
            {
                "embedding_dim": self.embedding_dim,
                "bm25_k1": self.bm25_k1,
                "bm25_b": self.bm25_b,
                "quant_mode": self.quant_mode,
                "quant_bits": self.quant_bits,
                "quant_scale_floor": self.quant_scale_floor,
                "preserve_zero_point": self.preserve_zero_point,
                "purge_taken_down_articles": self.purge_taken_down_articles,
                "fusion_strategy": self.fusion_strategy,
                "rrf_k": self.rrf_k,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def load_policy(policy_path: str | Path | None = None) -> PolicyConfig:
    if policy_path is None:
        env_path = os.environ.get("ROLLUP_POLICY_PATH")
        if env_path:
            policy_path = Path(env_path)
        else:
            candidate = Path(__file__).resolve().parents[3] / "configs" / "rollup_policy.json"
            policy_path = candidate if candidate.is_file() else None
    if policy_path is None or not Path(policy_path).is_file():
        return PolicyConfig()
    data = json.loads(Path(policy_path).read_text(encoding="utf-8"))
    bm25 = data.get("bm25", {})
    quant = data.get("quantization", {})
    comp = data.get("compaction", {})
    fusion = data.get("rank_fusion", {})
    compliance = data.get("compliance", {})
    rollback = data.get("rollback", {})
    physical_severities = rollback.get("physical_purge_severities") or ["P0", "LEGAL"]
    return PolicyConfig(
        service_name=str(data.get("service_name", "news_vector_rollup")),
        embedding_dim=int(data.get("embedding_dim", 8)),
        bm25_k1=float(bm25.get("k1", 1.4)),
        bm25_b=float(bm25.get("b", 0.72)),
        bm25_zscore_floor=float(bm25.get("zscore_floor", 1e-9)),
        quant_mode=str(quant.get("mode", "asymmetric")),
        quant_bits=int(quant.get("bits", 8)),
        quant_scale_floor=float(quant.get("scale_floor", 1e-8)),
        preserve_zero_point=bool(quant.get("preserve_zero_point", True)),
        max_delta_segments_before_rollup=int(comp.get("max_delta_segments_before_rollup", 3)),
        purge_taken_down_articles=bool(comp.get("purge_taken_down_articles", True)),
        cache_capacity=int(comp.get("cache_capacity", 32)),
        fusion_strategy=str(fusion.get("strategy", "rrf_calibrated")),
        rrf_k=int(fusion.get("rrf_k", 60)),
        lexical_weight=float(fusion.get("lexical_weight", 0.48)),
        vector_weight=float(fusion.get("vector_weight", 0.52)),
        default_top_k=int(fusion.get("default_top_k", 5)),
        require_optimistic_lock=bool(compliance.get("require_optimistic_lock", True)),
        enforce_takedown_on_rollback=bool(compliance.get("enforce_takedown_on_rollback", True)),
        rollback_purification_mode=str(rollback.get("purification_mode", "auto")),
        rollback_physical_severities=tuple(str(s) for s in physical_severities),
        rollback_emergency_budget_ms=float(rollback.get("emergency_recovery_budget_ms", 500.0)),
        rollback_tf_distortion_threshold=float(rollback.get("tf_distortion_threshold", 0.05)),
        rollback_max_purge_attempts=int(rollback.get("max_purge_attempts", 3)),
        rollback_persist_receipts=bool(rollback.get("persist_receipts", True)),
        raw=data,
    )


def compute_payload_checksum(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class SegmentStore:
    """Thread-safe SQLite WAL metadata store paired with atomic JSON segment snapshots."""

    def __init__(self, db_path: str | Path, snapshot_dir: str | Path) -> None:
        self.db_path = Path(db_path)
        self.snapshot_dir = Path(snapshot_dir)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS control_state (
                    singleton_id INTEGER PRIMARY KEY CHECK (singleton_id = 1),
                    takedown_watermark INTEGER NOT NULL DEFAULT 0,
                    lock_version INTEGER NOT NULL DEFAULT 0,
                    active_generation INTEGER NOT NULL DEFAULT 0,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS article_intervals (
                    article_id TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    effective_from REAL NOT NULL,
                    effective_to REAL NOT NULL,
                    content_hash TEXT NOT NULL,
                    recorded_at REAL NOT NULL,
                    PRIMARY KEY (article_id, version)
                );
                CREATE TABLE IF NOT EXISTS takedown_events (
                    watermark INTEGER PRIMARY KEY AUTOINCREMENT,
                    article_id TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    operator_id TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_takedown_article
                    ON takedown_events (article_id, watermark);
                CREATE TABLE IF NOT EXISTS segments (
                    segment_id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    status TEXT NOT NULL,
                    generation_id INTEGER NOT NULL,
                    takedown_watermark INTEGER NOT NULL,
                    doc_count INTEGER NOT NULL,
                    config_hash TEXT NOT NULL,
                    snapshot_path TEXT NOT NULL,
                    checksum TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS generations (
                    generation_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    parent_generation_id INTEGER NOT NULL,
                    action TEXT NOT NULL,
                    active_segment_ids_json TEXT NOT NULL,
                    takedown_watermark INTEGER NOT NULL,
                    lock_version INTEGER NOT NULL,
                    config_hash TEXT NOT NULL,
                    summary_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS rollback_receipts (
                    receipt_id TEXT PRIMARY KEY,
                    idempotency_key TEXT NOT NULL UNIQUE,
                    status TEXT NOT NULL DEFAULT 'completed',
                    target_generation_id INTEGER NOT NULL,
                    rollback_generation_id INTEGER NOT NULL DEFAULT 0,
                    from_generation_id INTEGER NOT NULL DEFAULT 0,
                    purification_mode TEXT NOT NULL DEFAULT '',
                    request_fingerprint TEXT NOT NULL DEFAULT '',
                    compliance_passed INTEGER NOT NULL DEFAULT 1,
                    receipt_digest TEXT NOT NULL DEFAULT '',
                    receipt_json TEXT NOT NULL DEFAULT '{}',
                    decision_json TEXT NOT NULL DEFAULT '{}',
                    verification_json TEXT NOT NULL DEFAULT '{}',
                    error_message TEXT NOT NULL DEFAULT '',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_rollback_receipts_generation
                    ON rollback_receipts (rollback_generation_id);
                CREATE INDEX IF NOT EXISTS idx_rollback_receipts_status
                    ON rollback_receipts (status);
                """
            )
            row = conn.execute("SELECT singleton_id FROM control_state WHERE singleton_id = 1").fetchone()
            if row is None:
                now = time.time()
                conn.execute(
                    "INSERT INTO control_state (singleton_id, takedown_watermark, lock_version, active_generation, updated_at) "
                    "VALUES (1, 0, 0, 0, ?)",
                    (now,),
                )

    def get_control_state(self) -> dict[str, Any]:
        with self._lock, self.connect() as conn:
            row = conn.execute(
                "SELECT takedown_watermark, lock_version, active_generation, updated_at "
                "FROM control_state WHERE singleton_id = 1"
            ).fetchone()
            return dict(row) if row is not None else {
                "takedown_watermark": 0,
                "lock_version": 0,
                "active_generation": 0,
                "updated_at": 0.0,
            }

    def write_snapshot(
        self,
        segment_id: str,
        payload: dict[str, Any],
        *,
        overwrite: bool = True,
    ) -> tuple[Path, str]:
        checksum = compute_payload_checksum(payload)
        target = self.snapshot_dir / f"{segment_id}.json"
        if target.exists() and not overwrite:
            raise SegmentIdCollisionError(
                f"Refusing to overwrite existing segment snapshot: {target.name}",
                {"segment_id": segment_id, "snapshot_path": str(target)},
            )
        serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{segment_id}.", suffix=".tmp", dir=str(self.snapshot_dir))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(serialized)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, target)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise
        return target, checksum

    def read_snapshot(self, segment_id: str) -> dict[str, Any]:
        with self._lock, self.connect() as conn:
            row = conn.execute(
                "SELECT snapshot_path, checksum FROM segments WHERE segment_id = ?",
                (segment_id,),
            ).fetchone()
        if row is None:
            raise SegmentNotFoundError(f"Segment not found: {segment_id}", {"segment_id": segment_id})
        snap_path = Path(row["snapshot_path"])
        if not snap_path.is_file():
            raise SegmentNotFoundError(
                f"Segment snapshot file missing: {snap_path.name}",
                {"segment_id": segment_id},
            )
        payload = json.loads(snap_path.read_text(encoding="utf-8"))
        actual = compute_payload_checksum(payload)
        if actual != row["checksum"]:
            raise ValidationError(
                f"Segment snapshot checksum mismatch for {segment_id}",
                {"segment_id": segment_id, "expected": row["checksum"], "actual": actual},
            )
        return payload

    def register_segment(
        self,
        *,
        segment_id: str,
        kind: str,
        status: str,
        generation_id: int,
        takedown_watermark: int,
        doc_count: int,
        config_hash: str,
        payload: dict[str, Any],
        collision_safe: bool = False,
    ) -> dict[str, Any]:
        """Register a segment.

        ``collision_safe=True`` (used by rollback-purified new segments) never
        replaces an existing catalog row or snapshot file: a reused id raises
        :class:`SegmentIdCollisionError` instead of overwriting an old segment.
        """
        snap_path, checksum = self.write_snapshot(segment_id, payload, overwrite=not collision_safe)
        now = time.time()
        sql = (
            """
            INSERT INTO segments (
                segment_id, kind, status, generation_id, takedown_watermark,
                doc_count, config_hash, snapshot_path, checksum, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """
            if collision_safe
            else """
            INSERT OR REPLACE INTO segments (
                segment_id, kind, status, generation_id, takedown_watermark,
                doc_count, config_hash, snapshot_path, checksum, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """
        )
        params = (
            segment_id,
            kind,
            status,
            generation_id,
            takedown_watermark,
            doc_count,
            config_hash,
            str(snap_path),
            checksum,
            now,
        )
        with self._lock, self.connect() as conn:
            try:
                conn.execute(sql, params)
            except sqlite3.IntegrityError as exc:
                raise SegmentIdCollisionError(
                    f"Segment id already registered and collision-safe insert rejected: {segment_id}",
                    {"segment_id": segment_id},
                ) from exc
        return {
            "segment_id": segment_id,
            "kind": kind,
            "status": status,
            "generation_id": generation_id,
            "takedown_watermark": takedown_watermark,
            "doc_count": doc_count,
            "config_hash": config_hash,
            "snapshot_path": str(snap_path),
            "checksum": checksum,
            "created_at": now,
        }

    def register_new_segment(self, **kwargs: Any) -> dict[str, Any]:
        """Collision-safe registration for freshly allocated rollback segments."""
        kwargs["collision_safe"] = True
        return self.register_segment(**kwargs)

    def list_segments(self, status: str | None = None) -> list[dict[str, Any]]:
        with self._lock, self.connect() as conn:
            if status is None:
                rows = conn.execute("SELECT * FROM segments ORDER BY created_at ASC, segment_id ASC").fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM segments WHERE status = ? ORDER BY created_at ASC, segment_id ASC",
                    (status,),
                ).fetchall()
            return [dict(r) for r in rows]

    def update_segment_statuses(self, active_ids: list[str]) -> None:
        active_set = set(active_ids)
        with self._lock, self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                rows = conn.execute("SELECT segment_id FROM segments").fetchall()
                for row in rows:
                    sid = row["segment_id"]
                    new_status = "active" if sid in active_set else "inactive"
                    conn.execute("UPDATE segments SET status = ? WHERE segment_id = ?", (new_status, sid))
                conn.execute("COMMIT;")
            except Exception:
                conn.execute("ROLLBACK;")
                raise

    def update_segment_status(self, segment_id: str, status: str) -> None:
        """Flip a single segment's lifecycle status (e.g. quarantine a failed rollback segment)."""
        with self._lock, self.connect() as conn:
            conn.execute(
                "UPDATE segments SET status = ? WHERE segment_id = ?",
                (status, segment_id),
            )

    def delete_segment(self, segment_id: str) -> None:
        """Delete a segment catalog row and its atomic snapshot (used for rollback cleanup only)."""
        with self._lock, self.connect() as conn:
            row = conn.execute(
                "SELECT snapshot_path FROM segments WHERE segment_id = ?",
                (segment_id,),
            ).fetchone()
            conn.execute("DELETE FROM segments WHERE segment_id = ?", (segment_id,))
        if row is not None:
            snap_path = Path(row["snapshot_path"])
            try:
                snap_path.unlink(missing_ok=True)
            except OSError:
                pass
