# PocketLedger 工程日志

## 2025-10-25 16:30 - 本地双分录 SQLite 账本与 SQLCipher 加密落地
- **完成内容**：搭建离线优先记账核心库，使用 SQLite WAL 模式并开启 `PRAGMA foreign_keys = ON`，主库通过 SQLCipher AES-256-CBC 加密落盘，密钥保存在系统 Keychain。完成 `ledger_entries`、`accounts` 与 `receipt_ocr_cache` 三张核心表与迁移脚本。
- **关键路径**：`core/db/schema_v1.sql`, `core/db/cipher_store.dart`
- **遗留与下一步**：接入端侧离线小票 OCR 模型。

## 2025-11-28 23:10 - 端侧离线小票 OCR 模型 INT8 量化提速
- **完成内容**：把离线识别权重从单精度 FP32 量化压缩成八位整型 INT8（ONNX Runtime + 校准集 300 张自绘模拟小票），在旧中端安卓机上单张小票识别耗时从 1420ms 压到 310ms，同时小数点与金额栏识别准确率保持在 98.4%，包体积缩小了 61%。
- **关键路径**：`ml/quantize_receipt_ocr.py`, `app/lib/services/ocr_engine.dart`
- **遗留与下一步**：排查多人分账时的舍入误差问题。

## 2026-01-09 20:45 - 修复浮点分账精度漂移 `ERR_LEDGER_DRIFT_001`
- **完成内容**：复现并根治了 `ERR_LEDGER_DRIFT_001`：此前金额列用 SQLite `REAL` 浮点类型，三人 AA 聚餐 100 元时二进制浮点累计误差导致总账试算不平衡差 0.01 元。将数据库与领域模型里所有金额列全改成以分为单位的整数存储（`amount_cents: INTEGER`），并在分账器中实现确定性余数分配，彻底避免浮点数算 AA 账单时多出一分钱尾差。
- **关键路径**：`core/domain/money.dart`, `core/db/migrations/002_integer_cents.sql`
- **遗留与下一步**：设计端到端加密多端同步协议。

## 2026-02-17 22:15 - 多端加密同步选型：HLC 操作日志替代 CouchDB
- **完成内容**：系统对比了 WebDAV 整库覆盖、CouchDB 主从同步与自研混合逻辑时钟（HLC）追加式操作日志三种方案。最终放弃 CouchDB 是因为手机端常驻运行同步守护进程内存占用过高且需要用户额外维护带公网暴露的数据库服务端；选定 HLC op-log + `XChaCha20-Poly1305` 端到端加密后上传至任意廉价对象存储/WebDAV（自托管部署极简），服务端只看到不可读密文块，离线冲突按 HLC 偏序自动确定性合并。
- **关键路径**：`core/sync/hlc_oplog.dart`, `core/sync/crypto_envelope.dart`
- **遗留与下一步**：补齐月度报销 PDF 导出与自动分类器。

## 2026-03-26 18:20 - 报销 PDF 导出瘦身与本地 TF-IDF 消费分类
- **完成内容**：导出的报销 PDF 本来十四兆太大，排查发现整包嵌入了完整的 NotoSansCJK 字体文件。使用 `fonttools` 按实际出现字符对中文字体做完子集裁剪后瘦到 380KB，发邮件秒传。顺便上线了基于商户名 + 历史纠偏词频的本地 TF-IDF 自动分类器，餐饮/交通/数码耗材的首选命中率达到 91%。
- **关键路径**：`app/lib/export/pdf_builder.dart`, `core/classifier/tfidf_tagger.dart`
- **遗留与下一步**：增加导出前敏感卡号自动脱敏回归测试。

## 2026-05-03 15:40 - 小票脱敏单元测试与预算超支提醒
- **完成内容**：为可选的云端兜底 OCR 分支增加前置脱敏过滤器，新增自动化回归测试使用虚构银行卡号 `6222020200123456788` 验证 Luhn 卡号在发出前 100% 替换为 `[CARD_REDACTED]`。同时加入月度非刚需预算超支 85% 本地弹窗提醒。
- **关键路径**：`core/privacy/receipt_redactor.dart`, `test/privacy_redactor_test.dart`
- **遗留与下一步**：对接苏晴的新版暗色模式卡片视觉稿。
