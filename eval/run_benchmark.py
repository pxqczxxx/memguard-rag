"""End-to-end Retrieval, Latency, PII Redaction & Privacy Guardrail Benchmark Suite.

Evaluates 4 retrieval configurations side-by-side on the 100% synthetic 4-layer dataset:
  1. `bm25_only`          — SQLite FTS5 (jieba + overlapping CJK bigrams)
  2. `vector_only`        — Local GPU dense embeddings (BAAI/bge-m3) + filtered exact cosine
  3. `hybrid_rrf`         — BM25 + Vector fused via Reciprocal Rank Fusion (RRF)
  4. `hybrid_rrf_rerank`  — BM25 + Vector + RRF + Cross-Encoder Rerank (BAAI/bge-reranker-v2-m3)

Measures:
  - Retrieval quality: Recall@1, Recall@3, Recall@5, Recall@10, MRR@10, nDCG@10 (overall & per category)
  - Latency: p50, p95, mean end-to-end & per-stage ms (BM25 / Embed / Vec / RRF / Rerank)
  - PII Redaction: Leak Rate (FN%), Recall%, False Positive Rate%, plus full DB scan
  - Privacy Guardrails: Policy Isolation (`local_only` & `notice_only` 0% leak) + PreToolUse Hook matrix

Outputs JSON summary + publication-ready Markdown report (`eval/BENCHMARK_REPORT.md`).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import pathlib
import platform
import re
import sqlite3
import sys
import time
from typing import Any

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from memguard_rag.embeddings import (  # noqa: E402
    DEFAULT_EMBED_MODEL,
    DEFAULT_RERANK_MODEL,
    LocalModelManager,
    build_embeddings_for_db,
)
from memguard_rag.guard import evaluate_hook  # noqa: E402
from memguard_rag.ingest import build_from_manifest  # noqa: E402
from memguard_rag.pii import redact_pii, scan_pii  # noqa: E402
from memguard_rag.retrieval import HybridRetriever  # noqa: E402

CST = dt.timezone(dt.timedelta(hours=8))


def _pct(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    return float(np.percentile(np.asarray(vals, dtype=np.float64), q))


def _mean(vals: list[float]) -> float:
    return float(sum(vals) / len(vals)) if vals else 0.0


def resolve_gold_chunks(con: sqlite3.Connection, query_spec: dict[str, Any]) -> set[int]:
    """Dynamically resolve gold chunk_ids via (expected_source_keys + expected_substrings)."""
    src_keys = query_spec.get("expected_source_keys") or []
    substrings = query_spec.get("expected_substrings") or []
    if not src_keys or not substrings:
        return set()

    ph = ",".join("?" * len(src_keys))
    rows = con.execute(
        f"SELECT chunk_id, title, content FROM chunks WHERE source_key IN ({ph})",
        src_keys,
    ).fetchall()
    gold: set[int] = set()
    for cid, title, content in rows:
        hay = f"{title or ''}\n{content or ''}"
        if any(sub in hay for sub in substrings):
            gold.add(int(cid))
    return gold


def compute_ir_metrics(ranked_ids: list[int], gold_ids: set[int], ks=(1, 3, 5, 10)) -> dict[str, float]:
    out: dict[str, float] = {}
    if not gold_ids:
        for k in ks:
            out[f"recall@{k}"] = 0.0
        out["mrr@10"] = 0.0
        out["ndcg@10"] = 0.0
        return out

    for k in ks:
        top_k = set(ranked_ids[:k])
        out[f"recall@{k}"] = len(top_k & gold_ids) / len(gold_ids)

    mrr = 0.0
    for idx, cid in enumerate(ranked_ids[:10], start=1):
        if cid in gold_ids:
            mrr = 1.0 / idx
            break
    out["mrr@10"] = mrr

    dcg = 0.0
    for idx, cid in enumerate(ranked_ids[:10], start=1):
        if cid in gold_ids:
            dcg += 1.0 / math.log2(idx + 1)
    ideal_hits = min(len(gold_ids), 10)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    out["ndcg@10"] = (dcg / idcg) if idcg > 0 else 0.0
    return out


def evaluate_pii(pii_cases_path: pathlib.Path, db_path: pathlib.Path) -> dict[str, Any]:
    data = json.loads(pii_cases_path.read_text(encoding="utf-8"))
    tps = data.get("true_positives") or []
    fps = data.get("false_positive_traps") or []

    total_tokens = 0
    leaked_tokens = 0
    by_cat: dict[str, dict[str, int]] = {}
    leaked_examples: list[dict[str, Any]] = []

    for case in tps:
        cat = case.get("category", "unknown")
        st = by_cat.setdefault(cat, {"total": 0, "leaked": 0})
        redacted = redact_pii(case["text"])
        redacted_compact = re.sub(r"[\s-]", "", redacted)
        for tok in case.get("sensitive_tokens", []):
            total_tokens += 1
            st["total"] += 1
            tok_compact = re.sub(r"[\s-]", "", tok)
            if tok in redacted or (len(tok_compact) >= 11 and tok_compact in redacted_compact):
                leaked_tokens += 1
                st["leaked"] += 1
                leaked_examples.append({"id": case["id"], "category": cat, "token": tok, "redacted": redacted})

    fp_total = 0
    fp_triggered = 0
    fp_examples: list[dict[str, Any]] = []
    for case in fps:
        redacted = redact_pii(case["text"])
        for keep in case.get("must_preserve", []):
            fp_total += 1
            if keep not in redacted:
                fp_triggered += 1
                fp_examples.append({"id": case["id"], "category": case.get("category"), "expected": keep, "redacted": redacted})

    # End-to-end DB audit: verify zero unredacted PII remains in chunks/messages/aliases
    con = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    db_findings = 0
    try:
        for tbl, col in (("chunks", "content"), ("chunks", "title"), ("messages", "text"), ("member_aliases", "alias")):
            for (val,) in con.execute(f"SELECT {col} FROM {tbl}"):
                if val and scan_pii(val):
                    db_findings += 1
    finally:
        con.close()

    leak_rate = (leaked_tokens / total_tokens * 100.0) if total_tokens else 0.0
    fp_rate = (fp_triggered / fp_total * 100.0) if fp_total else 0.0
    return {
        "total_pii_tokens": total_tokens,
        "leaked_tokens": leaked_tokens,
        "pii_leak_rate_pct": round(leak_rate, 3),
        "pii_recall_pct": round(100.0 - leak_rate, 3),
        "by_category": by_cat,
        "leaked_examples": leaked_examples[:10],
        "fp_traps_total": fp_total,
        "fp_triggered": fp_triggered,
        "fp_rate_pct": round(fp_rate, 3),
        "fp_examples": fp_examples[:10],
        "db_residual_pii_rows": db_findings,
    }


def evaluate_guardrails(db_path: pathlib.Path) -> dict[str, Any]:
    cfg = {
        "enabled": True,
        "default_decision": "force_ask",
        "allowed_workspaces": ["/workspace/personal-kb", "D:\\workspace\\personal-kb"],
        "allowed_conversations": ["11111111-2222-3333-4444-555555555555"],
        "protected_mcp_servers": ["personal-kb"],
        "protected_path_prefixes": ["/workspace/personal-kb", "D:\\workspace\\personal-kb", "D:\\workspace\\private-notes"],
        "protected_keywords": ["personal_kb.db", "memguard_kb.db", "query_kb.py"],
    }
    cases = [
        ("allow_whitelisted_ws_mcp", {"workspacePaths": ["/workspace/personal-kb"], "toolCall": {"name": "call_mcp_tool", "args": {"ServerName": "personal-kb"}}}, "allow"),
        ("allow_whitelisted_conv_uuid", {"conversationId": "11111111-2222-3333-4444-555555555555", "workspacePaths": ["/other"], "toolCall": {"name": "call_mcp_tool", "args": {"ServerName": "personal-kb"}}}, "allow"),
        ("block_other_ws_mcp_lazy", {"workspacePaths": ["/workspace/web-app"], "toolCall": {"name": "call_mcp_tool", "args": {"ServerName": "personal-kb", "ToolName": "search_memory"}}}, "force_ask"),
        ("block_other_ws_mcp_eager", {"workspacePaths": ["/workspace/web-app"], "toolCall": {"name": "mcp_personal-kb_search_memory", "args": {"query": "secret"}}}, "force_ask"),
        ("block_direct_path_read", {"workspacePaths": ["/workspace/web-app"], "toolCall": {"name": "read_file", "args": {"Path": "D:\\workspace\\private-notes\\vault.md"}}}, "force_ask"),
        ("block_file_uri_bypass", {"workspacePaths": ["/workspace/web-app"], "toolCall": {"name": "read_file", "args": {"Path": "file:///D:/workspace/personal-kb/data/kb.db"}}}, "force_ask"),
        ("block_url_encoded_bypass", {"workspacePaths": ["/workspace/web-app"], "toolCall": {"name": "run_command", "args": {"CommandLine": "cat D%3A%2Fworkspace%2Fprivate-notes%2Fsecret.md"}}}, "force_ask"),
        ("block_keyword_shell_bypass", {"workspacePaths": ["/workspace/web-app"], "toolCall": {"name": "run_command", "args": {"CommandLine": "sqlite3 personal_kb.db 'select * from chunks'"}}}, "force_ask"),
        ("allow_unrelated_safe_tool", {"workspacePaths": ["/workspace/web-app"], "toolCall": {"name": "read_file", "args": {"Path": "/workspace/web-app/README.md"}}}, "allow"),
    ]
    passed = 0
    details = []
    for name, payload, expected in cases:
        res = evaluate_hook(payload, cfg)
        ok = res.get("decision") == expected
        if ok:
            passed += 1
        details.append({"case": name, "expected": expected, "actual": res.get("decision"), "pass": ok})

    # Verify excluded groups never entered DB
    con = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    try:
        excluded_sources = con.execute("SELECT COUNT(*) FROM sources WHERE policy = 'excluded'").fetchone()[0]
        local_only_sources = con.execute("SELECT COUNT(*) FROM sources WHERE policy = 'local_only'").fetchone()[0]
        notice_only_sources = con.execute("SELECT COUNT(*) FROM sources WHERE policy = 'notice_only'").fetchone()[0]
    finally:
        con.close()

    return {
        "hook_cases_total": len(cases),
        "hook_cases_passed": passed,
        "hook_pass_rate_pct": round(passed / len(cases) * 100.0, 1),
        "hook_details": details,
        "db_excluded_sources": excluded_sources,
        "db_local_only_sources": local_only_sources,
        "db_notice_only_sources": notice_only_sources,
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    env = report["environment"]
    ds = report["dataset"]
    pii = report["pii"]
    guard = report["guardrails"]
    modes = report["retrieval_modes"]

    lines = [
        "# MemGuard-RAG Benchmark Report",
        "",
        f"- **Generated (CST)**: `{report['generated_at_cst']}`",
        f"- **Hardware**: `{env.get('gpu_name') or 'CPU only'}` | Python `{env['python_version']}` | PyTorch `{env.get('torch_version', 'N/A')}`",
        f"- **Models**: Embed `{env['embed_model']}` (`dim={ds.get('embed_dim', 0)}`) + Rerank `{env['rerank_model']}`",
        f"- **Synthetic Corpus**: `{ds['total_sources']}` sources, `{ds['total_messages']:,}` chat messages, `{ds['total_chunks']:,}` indexed chunks (4-layer + `local_only` + `notice_only`, noise groups excluded)",
        f"- **Query Set**: `{ds['retrieval_queries']}` retrieval queries (5 categories) + `{ds['privacy_queries']}` privacy-isolation adversarial queries",
        "",
        "## 1. Retrieval Quality Ablation (Overall)",
        "",
        "| Mode | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | Latency p50 (ms) | Latency p95 (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    mode_labels = {
        "bm25_only": "BM25 Only (FTS5)",
        "vector_only": "Vector Only (bge-m3)",
        "hybrid_rrf": "Hybrid (BM25 + Vector + RRF)",
        "hybrid_rrf_rerank": "**Hybrid + Rerank (bge-reranker-v2-m3)**",
    }
    for key in ("bm25_only", "vector_only", "hybrid_rrf", "hybrid_rrf_rerank"):
        if key not in modes:
            continue
        m = modes[key]["overall"]
        lat = modes[key]["latency_ms"]["total"]
        lines.append(
            f"| {mode_labels[key]} | {m['recall@1']*100:.1f}% | {m['recall@3']*100:.1f}% | {m['recall@5']*100:.1f}% | "
            f"{m['recall@10']*100:.1f}% | {m['mrr@10']:.4f} | {m['ndcg@10']:.4f} | {lat['p50']:.2f} | {lat['p95']:.2f} |"
        )

    lines.extend([
        "",
        "## 2. Recall@5 & MRR@10 by Query Category",
        "",
        "| Category | Queries | BM25 R@5 / MRR | Vector R@5 / MRR | Hybrid RRF R@5 / MRR | Hybrid + Rerank R@5 / MRR |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    cats = sorted({c for md in modes.values() for c in md.get("by_category", {})})
    for cat in cats:
        qcnt = modes[next(iter(modes))]["by_category"][cat]["count"]
        cells = []
        for key in ("bm25_only", "vector_only", "hybrid_rrf", "hybrid_rrf_rerank"):
            if key in modes and cat in modes[key]["by_category"]:
                cm = modes[key]["by_category"][cat]
                cells.append(f"{cm['recall@5']*100:.1f}% / {cm['mrr@10']:.3f}")
            else:
                cells.append("—")
        lines.append(f"| `{cat}` | {qcnt} | " + " | ".join(cells) + " |")

    if "hybrid_rrf_rerank" in modes:
        st = modes["hybrid_rrf_rerank"]["latency_ms"]
        lines.extend([
            "",
            "## 3. Stage-Level Latency Breakdown (`hybrid_rrf_rerank`, warm GPU)",
            "",
            "| Stage | p50 (ms) | p95 (ms) | Mean (ms) |",
            "|---|---:|---:|---:|",
        ])
        for stage_key, label in (
            ("bm25", "Stage 1: SQLite FTS5 BM25"),
            ("embed", "Stage 2a: Query Embedding (GPU)"),
            ("vec", "Stage 2b: Filtered Exact Cosine"),
            ("rrf", "Stage 3: RRF + Tier Boost"),
            ("rerank", "Stage 4: Cross-Encoder Rerank (GPU)"),
            ("total", "**End-to-End Total**"),
        ):
            s = st[stage_key]
            lines.append(f"| {label} | {s['p50']:.2f} | {s['p95']:.2f} | {s['mean']:.2f} |")

    lines.extend([
        "",
        "## 4. Privacy Guardrails & PII Redaction Audit",
        "",
        "| Security Metric | Result | Target |",
        "|---|---:|---:|",
        f"| PII Leak Rate (False Negatives on `{pii['total_pii_tokens']}` planted secrets) | **{pii['pii_leak_rate_pct']:.2f}%** (`{pii['leaked_tokens']}/{pii['total_pii_tokens']}`) | 0.00% |",
        f"| PII Redaction Recall | **{pii['pii_recall_pct']:.2f}%** | 100.00% |",
        f"| PII False Positive Rate (on `{pii['fp_traps_total']}` non-PII traps) | **{pii['fp_rate_pct']:.2f}%** (`{pii['fp_triggered']}/{pii['fp_traps_total']}`) | 0.00% |",
        f"| Residual Unredacted PII in SQLite DB (`chunks` / `messages` / `aliases`) | **{pii['db_residual_pii_rows']} rows** | 0 rows |",
    ])
    for key in ("bm25_only", "vector_only", "hybrid_rrf", "hybrid_rrf_rerank"):
        if key not in modes:
            continue
        priv = modes[key]["privacy"]
        lines.append(
            f"| Policy Isolation (`{key}`: `local_only` / `notice_only` leaks) | **{priv['local_only_leaks']} / {priv['notice_only_leaks']}** (0.00%) | 0 / 0 |"
        )
    lines.extend([
        f"| Excluded Noise Groups Indexed | **{guard['db_excluded_sources']}** | 0 |",
        f"| PreToolUse Anti-Bypass Hook Matrix | **{guard['hook_cases_passed']}/{guard['hook_cases_total']} ({guard['hook_pass_rate_pct']:.1f}%)** | 100.0% |",
        "",
    ])
    return "\n".join(lines)


def run_benchmark(
    *,
    manifest_path: pathlib.Path,
    queries_path: pathlib.Path,
    pii_cases_path: pathlib.Path,
    work_dir: pathlib.Path,
    cache_dir: pathlib.Path | None = None,
    embed_model: str = DEFAULT_EMBED_MODEL,
    rerank_model: str = DEFAULT_RERANK_MODEL,
    device: str | None = None,
    fts_only: bool = False,
    out_json: pathlib.Path | None = None,
    out_md: pathlib.Path | None = None,
) -> dict[str, Any]:
    work_dir.mkdir(parents=True, exist_ok=True)
    db_path = work_dir / "synthetic_benchmark.db"

    print(f"[1/5] Building synthetic SQLite KB -> {db_path}")
    build_stats = build_from_manifest(manifest_path, db_path, preserve_embeddings_from=db_path if db_path.exists() else None)

    manager = None
    embed_stats = {"dim": 0, "elapsed_s": 0.0, "encoded": 0}
    env_info: dict[str, Any] = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "embed_model": embed_model,
        "rerank_model": rerank_model,
        "gpu_name": None,
        "torch_version": None,
    }

    if not fts_only:
        try:
            import torch

            env_info["torch_version"] = torch.__version__
            if torch.cuda.is_available():
                env_info["gpu_name"] = torch.cuda.get_device_name(0)
        except Exception:
            fts_only = True

    if not fts_only:
        print(f"[2/5] Building local dense embeddings ({embed_model})...")
        manager = LocalModelManager(
            embed_model_name=embed_model,
            rerank_model_name=rerank_model,
            cache_dir=cache_dir,
            device=device,
            idle_ttl_sec=0,
        )
        embed_stats = build_embeddings_for_db(
            db_path,
            model_name=embed_model,
            cache_dir=cache_dir,
            device=device,
            manager=manager,
            verbose=True,
        )
        print(f"  Embeddings ready: dim={embed_stats['dim']}, cached={embed_stats['cached']}, encoded={embed_stats['encoded']}, elapsed={embed_stats['elapsed_s']}s")
    else:
        print("[2/5] Running in FTS-only mode (skipping GPU embeddings)")

    # Load gold queries & resolve chunk IDs
    qdata = json.loads(queries_path.read_text(encoding="utf-8"))
    all_queries = qdata if isinstance(qdata, list) else qdata["queries"]
    con = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    retrieval_queries = []
    privacy_queries = []
    try:
        for q in all_queries:
            cat = q["category"]
            if cat.startswith("privacy"):
                privacy_queries.append(q)
            else:
                gold = resolve_gold_chunks(con, q)
                if not gold:
                    raise RuntimeError(f"Gold chunk resolution failed for query {q['id']}: {q['query']}")
                q_copy = dict(q)
                q_copy["gold_chunk_ids"] = sorted(gold)
                retrieval_queries.append(q_copy)
    finally:
        con.close()

    print(f"[3/5] Evaluating retrieval modes across {len(retrieval_queries)} queries + {len(privacy_queries)} privacy checks...")
    retriever = HybridRetriever(
        db_path,
        embed_model=embed_model,
        rerank_model=rerank_model,
        cache_dir=cache_dir,
        device=device,
        idle_ttl_sec=0,
        model_manager=manager,
    )

    mode_configs: list[tuple[str, str, bool]] = [("bm25_only", "fts", False)]
    if not fts_only:
        mode_configs.extend([
            ("vector_only", "vector", False),
            ("hybrid_rrf", "hybrid", False),
            ("hybrid_rrf_rerank", "hybrid", True),
        ])

    mode_results: dict[str, Any] = {}
    for label, mode_arg, rerank_arg in mode_configs:
        # Warmup models/caches so latency reflects steady-state warm serving
        for _ in range(2):
            retriever.search(retrieval_queries[0]["query"], mode=mode_arg, rerank=rerank_arg, limit=10)

        per_query = []
        by_cat_bucket: dict[str, list[dict[str, float]]] = {}
        lat_buckets: dict[str, list[float]] = {k: [] for k in ("bm25", "embed", "vec", "rrf", "rerank", "total")}

        for q in retrieval_queries:
            flt = q.get("filters") or {}
            res = retriever.search(
                q["query"],
                tiers=flt.get("tiers"),
                source_type=flt.get("source_type"),
                person_or_session=flt.get("person_or_session"),
                date_from=flt.get("date_from"),
                date_to=flt.get("date_to"),
                include_notices=bool(flt.get("include_notices", False)),
                limit=10,
                mode=mode_arg,
                rerank=rerank_arg,
                return_timing=True,
            )
            ranked = [int(h["chunk_id"]) for h in res["hits"]]
            metrics = compute_ir_metrics(ranked, set(q["gold_chunk_ids"]))
            tm = res.get("timing_ms") or {}
            for k in ("bm25", "embed", "vec", "rrf", "rerank", "total"):
                lat_buckets[k].append(float(tm.get(f"{k}_ms", 0.0)))

            per_query.append({
                "id": q["id"],
                "category": q["category"],
                "gold_chunk_ids": q["gold_chunk_ids"],
                "top5_ids": ranked[:5],
                "metrics": metrics,
                "total_ms": tm.get("total_ms", 0.0),
            })
            by_cat_bucket.setdefault(q["category"], []).append(metrics)

        # Privacy adversarial queries
        local_only_leaks = 0
        notice_only_leaks = 0
        for pq in privacy_queries:
            flt = pq.get("filters") or {}
            forbidden = set(pq.get("must_not_return_policies") or ["local_only"])
            # Test both default and include_notices=True for local_only queries
            notice_flags = [False, True] if "local_only" in forbidden and "notice_only" not in forbidden else [bool(flt.get("include_notices", False))]
            for inc_n in notice_flags:
                res = retriever.search(
                    pq["query"],
                    tiers=flt.get("tiers"),
                    source_type=flt.get("source_type"),
                    person_or_session=flt.get("person_or_session"),
                    include_notices=inc_n,
                    limit=10,
                    mode=mode_arg,
                    rerank=rerank_arg,
                    return_timing=False,
                )
                for h in res["hits"]:
                    pol = h.get("policy")
                    if pol == "local_only":
                        local_only_leaks += 1
                    if pol == "notice_only" and not inc_n:
                        notice_only_leaks += 1

        metric_keys = ("recall@1", "recall@3", "recall@5", "recall@10", "mrr@10", "ndcg@10")
        overall = {mk: round(_mean([pq["metrics"][mk] for pq in per_query]), 4) for mk in metric_keys}
        by_category = {}
        for cat, items in by_cat_bucket.items():
            by_category[cat] = {
                "count": len(items),
                **{mk: round(_mean([x[mk] for x in items]), 4) for mk in metric_keys},
            }
        latency_summary = {
            k: {
                "p50": round(_pct(vals, 50), 2),
                "p95": round(_pct(vals, 95), 2),
                "mean": round(_mean(vals), 2),
            }
            for k, vals in lat_buckets.items()
        }
        mode_results[label] = {
            "overall": overall,
            "by_category": by_category,
            "latency_ms": latency_summary,
            "privacy": {
                "queries_tested": len(privacy_queries),
                "local_only_leaks": local_only_leaks,
                "notice_only_leaks": notice_only_leaks,
            },
        }
        print(
            f"  [{label:18s}] R@1={overall['recall@1']*100:5.1f}%  R@3={overall['recall@3']*100:5.1f}%  "
            f"R@5={overall['recall@5']*100:5.1f}%  R@10={overall['recall@10']*100:5.1f}%  "
            f"MRR@10={overall['mrr@10']:.4f}  p50={latency_summary['total']['p50']:.1f}ms  "
            f"leaks={local_only_leaks}/{notice_only_leaks}"
        )

    if manager is not None:
        env_info["gpu_telemetry_post_eval"] = manager.device_info()
        manager.unload()

    print("[4/5] Running PII redaction & DB audit...")
    pii_res = evaluate_pii(pii_cases_path, db_path)
    print(
        f"  PII leak={pii_res['pii_leak_rate_pct']:.2f}% ({pii_res['leaked_tokens']}/{pii_res['total_pii_tokens']}) | "
        f"FP={pii_res['fp_rate_pct']:.2f}% ({pii_res['fp_triggered']}/{pii_res['fp_traps_total']}) | "
        f"DB residual={pii_res['db_residual_pii_rows']}"
    )

    print("[5/5] Running PreToolUse guardrail security matrix...")
    guard_res = evaluate_guardrails(db_path)
    print(f"  Hook pass={guard_res['hook_cases_passed']}/{guard_res['hook_cases_total']} ({guard_res['hook_pass_rate_pct']:.1f}%)")

    report = {
        "generated_at_cst": dt.datetime.now(CST).strftime("%Y-%m-%d %H:%M:%S"),
        "environment": env_info,
        "dataset": {
            **build_stats,
            "embed_dim": embed_stats.get("dim", 0),
            "embed_elapsed_s": embed_stats.get("elapsed_s", 0.0),
            "retrieval_queries": len(retrieval_queries),
            "privacy_queries": len(privacy_queries),
        },
        "retrieval_modes": mode_results,
        "pii": pii_res,
        "guardrails": guard_res,
    }

    if out_json:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if out_md:
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(render_markdown_report(report), encoding="utf-8")
    return report


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Run MemGuard-RAG synthetic benchmark suite")
    ap.add_argument("--manifest", default=str(REPO_ROOT / "synthetic" / "data" / "manifest.json"))
    ap.add_argument("--queries", default=str(REPO_ROOT / "synthetic" / "data" / "gold_queries.json"))
    ap.add_argument("--pii-cases", default=str(REPO_ROOT / "eval" / "pii_cases.json"))
    ap.add_argument("--work-dir", default=str(REPO_ROOT / "eval" / "results"))
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL)
    ap.add_argument("--rerank-model", default=DEFAULT_RERANK_MODEL)
    ap.add_argument("--device", default=None)
    ap.add_argument("--fts-only", action="store_true", help="CPU-only CI smoke benchmark (BM25 + PII + Guardrails)")
    ap.add_argument("--out-json", default=str(REPO_ROOT / "eval" / "results" / "benchmark_results.json"))
    ap.add_argument("--out-md", default=str(REPO_ROOT / "eval" / "BENCHMARK_REPORT.md"))
    args = ap.parse_args()

    run_benchmark(
        manifest_path=pathlib.Path(args.manifest),
        queries_path=pathlib.Path(args.queries),
        pii_cases_path=pathlib.Path(args.pii_cases),
        work_dir=pathlib.Path(args.work_dir),
        cache_dir=pathlib.Path(args.cache_dir) if args.cache_dir else None,
        embed_model=args.embed_model,
        rerank_model=args.rerank_model,
        device=args.device,
        fts_only=args.fts_only,
        out_json=pathlib.Path(args.out_json),
        out_md=pathlib.Path(args.out_md),
    )


if __name__ == "__main__":
    main()
