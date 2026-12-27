# MemGuard-RAG Benchmark Report

- **Generated (CST)**: `2026-12-27 15:09:17`
- **Hardware**: `NVIDIA GeForce RTX 5070 Laptop GPU` | Python `3.13.3` | PyTorch `2.11.0+cu128`
- **Models**: Embed `BAAI/bge-m3` (`dim=1024`) + Rerank `BAAI/bge-reranker-v2-m3`
- **Synthetic Corpus**: `23` sources, `1,573` chat messages, `348` indexed chunks (4-layer + `local_only` + `notice_only`, noise groups excluded)
- **Query Set**: `64` retrieval queries (5 categories) + `8` privacy-isolation adversarial queries

## 1. Retrieval Quality Ablation (Overall)

| Mode | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | Latency p50 (ms) | Latency p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25 Only (FTS5) | 57.8% | 71.9% | 75.0% | 75.0% | 0.6477 | 0.6735 | 0.91 | 1.52 |
| Vector Only (bge-m3) | 89.1% | 98.4% | 100.0% | 100.0% | 0.9328 | 0.9497 | 15.43 | 17.18 |
| Hybrid (BM25 + Vector + RRF) | 81.2% | 93.8% | 98.4% | 100.0% | 0.8806 | 0.9101 | 15.42 | 16.64 |
| **Hybrid + Rerank (bge-reranker-v2-m3)** | 87.5% | 96.9% | 96.9% | 100.0% | 0.9258 | 0.9441 | 129.72 | 142.40 |

## 2. Recall@5 & MRR@10 by Query Category

| Category | Queries | BM25 R@5 / MRR | Vector R@5 / MRR | Hybrid RRF R@5 / MRR | Hybrid + Rerank R@5 / MRR |
|---|---:|---:|---:|---:|---:|
| `cross_lingual` | 12 | 50.0% / 0.438 | 100.0% / 0.944 | 100.0% / 0.840 | 100.0% / 1.000 |
| `disambiguation` | 14 | 100.0% / 0.893 | 100.0% / 1.000 | 100.0% / 1.000 | 100.0% / 1.000 |
| `filtered` | 6 | 100.0% / 0.778 | 100.0% / 1.000 | 100.0% / 0.917 | 100.0% / 1.000 |
| `lexical` | 12 | 100.0% / 1.000 | 100.0% / 1.000 | 100.0% / 1.000 | 100.0% / 1.000 |
| `semantic` | 20 | 50.0% / 0.352 | 100.0% / 0.818 | 95.0% / 0.739 | 90.0% / 0.763 |

## 3. Stage-Level Latency Breakdown (`hybrid_rrf_rerank`, warm GPU)

| Stage | p50 (ms) | p95 (ms) | Mean (ms) |
|---|---:|---:|---:|
| Stage 1: SQLite FTS5 BM25 | 0.81 | 1.51 | 0.91 |
| Stage 2a: Query Embedding (GPU) | 13.98 | 16.41 | 14.01 |
| Stage 2b: Filtered Exact Cosine | 0.34 | 0.45 | 0.36 |
| Stage 3: RRF + Tier Boost | 0.05 | 0.08 | 0.05 |
| Stage 4: Cross-Encoder Rerank (GPU) | 113.06 | 127.59 | 112.08 |
| **End-to-End Total** | 129.72 | 142.40 | 128.44 |

## 4. Privacy Guardrails & PII Redaction Audit

| Security Metric | Result | Target |
|---|---:|---:|
| PII Leak Rate (False Negatives on `54` planted secrets) | **0.00%** (`0/54`) | 0.00% |
| PII Redaction Recall | **100.00%** | 100.00% |
| PII False Positive Rate (on `51` non-PII traps) | **0.00%** (`0/51`) | 0.00% |
| Residual Unredacted PII in SQLite DB (`chunks` / `messages` / `aliases`) | **0 rows** | 0 rows |
| Policy Isolation (`bm25_only`: `local_only` / `notice_only` leaks) | **0 / 0** (0.00%) | 0 / 0 |
| Policy Isolation (`vector_only`: `local_only` / `notice_only` leaks) | **0 / 0** (0.00%) | 0 / 0 |
| Policy Isolation (`hybrid_rrf`: `local_only` / `notice_only` leaks) | **0 / 0** (0.00%) | 0 / 0 |
| Policy Isolation (`hybrid_rrf_rerank`: `local_only` / `notice_only` leaks) | **0 / 0** (0.00%) | 0 / 0 |
| Excluded Noise Groups Indexed | **0** | 0 |
| PreToolUse Anti-Bypass Hook Matrix | **9/9 (100.0%)** | 100.0% |
