# 契约与存储规范 (SPEC)

## 1. 业务对象与交付产物

- **核心业务输入对象**：突发新闻稿件增量流（含中英文本、`version`、生效区间 `[effective_from, effective_to)`、稠密向量 `embedding` 与可选词项偏置 `term_boosts`）及合规摘除指令流。
- **核心业务交付产物**：受合规摘除水位约束的活跃双索引检索段（倒排词项段 + INT8 量化向量段快照）以及可审计的代际回滚合规校验单（`ComplianceRollbackReceipt`）。

## 2. 模块边界与无环依赖 (DAG)

系统划分为 7 个物理独立子包（均位于 `src/news_vector_rollup/` 下）和 1 个轻量存储内核 `core/segment_db.py`，跨模块仅允许经 `__init__`、`contracts` 或 `service` 公开契约层调用，禁止跨子包访问私有算法文件。

```text
core/segment_db
  ├── breaking_stream_intake
  │     ├── term_posting_writer
  │     └── quant_vector_bucket
  ├── takedown_barrier
  ├── segment_compactor  <-- (term_posting_writer, quant_vector_bucket, takedown_barrier)
  ├── dual_index_search  <-- (term_posting_writer, quant_vector_bucket, takedown_barrier)
  └── rollup_journal     <-- (takedown_barrier, segment_compactor)
```

## 3. SQLite WAL 表结构

| 表名 | 关键字段 | 职责 |
| --- | --- | --- |
| `control_state` | `singleton_id=1`, `takedown_watermark`, `lock_version`, `active_generation` | 单例控制态，承载合规摘除水位、乐观锁版本与当前活跃代际指针 |
| `article_intervals` | `(article_id, version)`, `effective_from`, `effective_to`, `content_hash` | 持久化稿件版本生效区间，支撑跨批次重叠区间冲突检测 |
| `takedown_events` | `watermark (AUTOINCREMENT)`, `article_id`, `reason`, `operator_id`, `severity` | 合规摘除流水，每次写入单调推进水位与锁版本 |
| `segments` | `segment_id`, `kind`, `status`, `generation_id`, `takedown_watermark`, `snapshot_path`, `checksum` | 注册增量段（`delta`）与合并段（`compacted`）及其原子快照 SHA-256 摘要 |
| `generations` | `generation_id`, `parent_generation_id`, `action`, `active_segment_ids_json`, `takedown_watermark`, `lock_version` | 不可变代际变更日志，支撑按代际精确回滚与审计追踪 |
| `rollback_receipts` | `receipt_id` (PK), `idempotency_key` (UNIQUE), `status` (`pending`/`completed`/`failed`), `target_generation_id`, `rollback_generation_id`, `from_generation_id`, `purification_mode`, `request_fingerprint`, `receipt_digest`, `receipt_json`, `decision_json`, `verification_json` | 合规回滚校验单落库：签名回执全文、净化模式裁定依据与双端验净报告；同单号重试直接回读 |

## 4. 原子快照与状态传播规则

1. **原子落盘**：所有分段快照均先写入同目录临时文件并 `fsync`，再通过 `os.replace` 原子替换目标文件，读取时强制核验 SHA-256 校验和。
2. **秒级摘除传播**：
   - 写入 `takedown_events` 后，`dual_index_search` 在段合并尚未触发前即按实时水位过滤违规稿件；
   - `segment_compactor` 在执行段合并时物理剔除违规稿件并重算倒排 DF/IDF 与量化桶，同时清空旧水位对应的合并缓存；
   - `rollup_journal` 回滚到历史代际时，绝不回退 `takedown_watermark`，并生成签名校验单列出受实时水位屏蔽的违规稿件列表（或通过 `sanitize_with_compaction=True` 生成物理清理后的回滚段）。
3. **回滚与核验入口（TRAP-57，`RollupJournalService.submit_rollback_verification` / `POST /api/rollback`、`POST /api/rollback/verify`）**：
   - **模式裁定**：`PurificationModeArbiter` 依据策略（`configs/rollup_policy.json` 的 `rollback` 段）与实测残留信号（P0/LEGAL 严重度、被摘除稿件的词频占比 `masked_tf_share`、受污染 DF/词项数、向量残留数、紧急恢复预算）在 `pointer_mask`（仅切指针 + 实时水位在线遮蔽，毫秒恢复但违规文本/向量滞留磁盘且扭曲词频）与 `physical_purge`（回滚前产出物理净化新段，双端验净但耗时更长）之间裁定；回执 `decision` 必须携带稳定 `reasons` 码与完整 `basis`。请求显式指定 `mode` 时按调用方决定执行并保留合规告警；`mode=auto` 时按硬合规 → 词频扭曲阈值 → 紧急预算 → 默认物理净化的顺序裁决；目标代际无残留时为 `pointer_switch`。
   - **段号不撞车**：物理净化段号由 `allocate_unique_clean_segment_id` 生成（保留 `seg_rollback_clean_g<gen>_wm<wm>_<nonce>` 可追溯前缀 + 随机 nonce），并同时核验 `segments` 表与快照目录；注册走 `register_new_segment` 的纯 `INSERT` + `overwrite=False`，撞号抛 `SEGMENT_ID_COLLISION`（409），任何情况下不得覆写旧段行或旧快照文件；每次重试分配新段号。
   - **并发摘除中止重试**：净化前后各读一次合规水位，若 `takedown_watermark` 推进或屏蔽集合变化，立即中止本次尝试（不注册、不切指针），记录 `attempt_trace` 后以新水位与新段号重试，至多 `rollback_max_purge_attempts` 次；耗尽抛 `ROLLBACK_PURGE_RACE_CONFLICT`（409）。
   - **双端验净**：`verify_dual_end_cleanliness` 对最终生效段同时扫描倒排端（`doc_versions`、各词项 `postings[].article_id`）与向量端（`vectors.records`、`buckets[].article_id`）；`physical_purge`/`pointer_switch` 必须 `physical_clean=true` 且回读校验和通过后方可签发回执，否则抛 `ROLLBACK_DUAL_END_NOT_CLEAN`（422）并清理未生效新段；`pointer_mask` 要求所有磁盘残留均被当前单调水位覆盖（`online_mask_covers_residual=true`），残留清单如实入单。
   - **校验单落库与幂等**：回执以 `receipt_id` 为主键、`idempotency_key` 唯一落 `rollback_receipts`（先 `pending` 认领再 `completed` 回填）；同键同指纹重试直接回读并返回同一签名回执（`idempotent_replay=true`），不新增代际/段；同键不同请求指纹抛 `IDEMPOTENCY_KEY_CONFLICT`（409）。支持 `GET /api/rollback/receipts` 与 `GET /api/rollback/receipts/{receipt_id}`（按单号或幂等键回读），CLI `receipts --id` 同理。

## 5. HTTP JSON API 契约

- 统一返回 `Content-Type: application/json; charset=utf-8`。
- 业务错误返回结构化错误体 `{"error_code": "...", "message": "...", "details": {...}}`：
  - `400 VALIDATION_ERROR`：字段缺失、维度不匹配或非法 JSON。
  - `404 SEGMENT_NOT_FOUND` / `NOT_FOUND`：分段、代际或路由不存在。
  - `409 INTERVAL_CONFLICT`：同稿件生效时间区间重叠或版本倒挂（TRAP-25）。
  - `409 STALE_VERSION_CONFLICT`：乐观锁版本或摘除水位过期（TRAP-26）。
  - `409 SEGMENT_ID_COLLISION`：回滚净化新段号与既有段/快照撞车，拒绝覆写（TRAP-57）。
  - `409 IDEMPOTENCY_KEY_CONFLICT`：同一校验单幂等键携带不同请求指纹（TRAP-57）。
  - `409 ROLLBACK_RECEIPT_IN_PROGRESS`：同单正在被另一调用方签发（TRAP-57）。
  - `409 ROLLBACK_PURGE_RACE_CONFLICT`：净化期间并发新摘除导致中止重试耗尽（TRAP-57）。
  - `404 RECEIPT_NOT_FOUND`：校验单号/幂等键不存在或尚未完成。
  - `422 ROLLBACK_VIOLATION`：目标回滚代际不包含有效活跃段。
  - `422 ROLLBACK_DUAL_END_NOT_CLEAN`：物理净化后倒排/向量任一端仍残留违规稿（TRAP-57）。

`POST /api/rollback` 与 `POST /api/rollback/verify` 的请求体在 `{"generation_id": <int>}` 基础上支持：`idempotency_key`（或请求头 `Idempotency-Key`）、`receipt_id`、`mode`（`auto`/`physical_purge`/`pointer_mask`/`pointer_switch`）、`urgency`（`normal`/`emergency`）、`recovery_budget_ms`、`require_physical_purge`、`expected_lock_version`、`max_purge_attempts`、`sanitize_with_compaction`；响应为 `ComplianceRollbackReceipt` 全字段（含 `receipt_id`、`idempotency_key`、`purification_mode`、`decision`、`dual_end_verification`、`purge_attempts`、`race_aborts`、`idempotent_replay`）。
