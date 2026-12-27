"""End-to-end tests for ingestion, FTS5 BM25, synthetic vector RRF fusion, policy isolation, aliases & MCP JSON-RPC."""
from __future__ import annotations

import pathlib
import sqlite3
import tempfile
import unittest

import numpy as np

from memguard_rag.embeddings import compute_content_hash, ensure_embedding_schema, format_chunk_for_embedding
from memguard_rag.ingest import build_from_manifest
from memguard_rag.mcp_server import MemGuardMCPServer
from memguard_rag.pii import scan_pii
from memguard_rag.retrieval import HybridRetriever

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SYNTH_MANIFEST = REPO_ROOT / "synthetic" / "data" / "manifest.json"


class _FakeModelManager:
    """Deterministic lightweight mock model manager for CPU CI testing of Vector + RRF + Rerank."""

    def __init__(self, dim: int = 16):
        self.embed_model_name = "mock-embed-v1"
        self.rerank_model_name = "mock-rerank-v1"
        self.dim = dim

    def _embed_one(self, text: str) -> np.ndarray:
        vec = np.zeros((self.dim,), dtype=np.float32)
        for ch in text:
            vec[ord(ch) % self.dim] += 1.0
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else vec

    def encode_query(self, query: str, max_length: int = 256) -> np.ndarray:
        return self._embed_one(query)

    def rerank(self, query: str, passages, **_kwargs) -> list[float]:
        q_chars = set(query)
        scores = []
        for p in passages:
            overlap = len(q_chars & set(p)) / max(1, len(q_chars))
            scores.append(float(overlap))
        return scores


@unittest.skipUnless(SYNTH_MANIFEST.exists(), "synthetic dataset not generated yet")
class TestRetrievalAndMCP(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.db_path = pathlib.Path(cls._tmpdir.name) / "test_kb.db"
        cls.stats = build_from_manifest(SYNTH_MANIFEST, cls.db_path)

    @classmethod
    def tearDownClass(cls):
        cls._tmpdir.cleanup()

    def test_build_counts_and_excluded_policy(self):
        self.assertGreater(self.stats["total_sources"], 10)
        self.assertGreater(self.stats["total_chunks"], 100)
        con = sqlite3.connect(f"file:{self.db_path.as_posix()}?mode=ro", uri=True)
        try:
            excl = con.execute("SELECT COUNT(*) FROM sources WHERE policy = 'excluded'").fetchone()[0]
            self.assertEqual(excl, 0, "excluded noise groups must never be indexed")
            local_cnt = con.execute("SELECT COUNT(*) FROM sources WHERE policy = 'local_only'").fetchone()[0]
            self.assertGreaterEqual(local_cnt, 1, "local_only sources should exist to test isolation")
        finally:
            con.close()

    def test_zero_residual_pii_in_db(self):
        con = sqlite3.connect(f"file:{self.db_path.as_posix()}?mode=ro", uri=True)
        try:
            for tbl, col in (("chunks", "content"), ("messages", "text"), ("member_aliases", "alias")):
                for (val,) in con.execute(f"SELECT {col} FROM {tbl}"):
                    if val:
                        findings = scan_pii(val)
                        self.assertEqual(findings, [], f"Residual PII in {tbl}.{col}: {findings}")
        finally:
            con.close()

    def test_fts_fallback_and_policy_isolation(self):
        srv = MemGuardMCPServer(self.db_path)
        # Hybrid mode gracefully degrades to FTS when no embeddings exist yet
        res = srv.tool_search_memory({"query": "AeroNav PID", "mode": "hybrid", "limit": 5})
        self.assertEqual(res["mode_used"], "fts")
        self.assertEqual(res.get("fallback_reason"), "no_chunk_embeddings_in_db")
        self.assertGreater(res["count"], 0)
        for h in res["hits"]:
            self.assertEqual(h["policy"], "cloud_allowed")

        # Verify local_only chunk cannot be fetched via get_chunk
        con = sqlite3.connect(f"file:{self.db_path.as_posix()}?mode=ro", uri=True)
        try:
            row = con.execute("SELECT chunk_id, source_key FROM chunks WHERE policy = 'local_only' LIMIT 1").fetchone()
            self.assertIsNotNone(row)
            local_cid, local_skey = row
        finally:
            con.close()

        chunk_res = srv.tool_get_chunk({"chunk_id": local_cid})
        self.assertIn("error", chunk_res)
        ctx_res = srv.tool_get_chat_context({"source_key": local_skey})
        self.assertIn("error", ctx_res)

    def test_notice_only_opt_in(self):
        srv = MemGuardMCPServer(self.db_path)
        res_default = srv.tool_list_sources({"include_notices": False, "limit": 80})
        self.assertTrue(all(s["policy"] == "cloud_allowed" for s in res_default["sources"]))

        res_with = srv.tool_list_sources({"include_notices": True, "limit": 80})
        policies = {s["policy"] for s in res_with["sources"]}
        self.assertIn("notice_only", policies)
        self.assertNotIn("local_only", policies)

    def test_member_aliases_timeline(self):
        srv = MemGuardMCPServer(self.db_path)
        res = srv.tool_get_member_aliases({"sender_id": "u_chenyu"})
        self.assertGreater(res["count"], 0)
        timelines = [len(m["timeline"]) for m in res["members"]]
        self.assertTrue(any(n >= 2 for n in timelines), "Expected multi-alias switch timeline for u_chenyu")

    def test_hybrid_rrf_and_rerank_with_mock_vectors(self):
        # Copy DB to a temp file and populate deterministic mock embeddings to test full 4-stage pipeline on CPU
        with tempfile.TemporaryDirectory() as td:
            db2 = pathlib.Path(td) / "vec_test.db"
            db2.write_bytes(self.db_path.read_bytes())
            mgr = _FakeModelManager(dim=16)

            con = sqlite3.connect(db2)
            ensure_embedding_schema(con)
            rows = con.execute(
                "SELECT chunk_id, title, time_range_cst, participants, content FROM chunks"
            ).fetchall()
            ins = []
            for cid, title, trange, parts, content in rows:
                etext = format_chunk_for_embedding(title, trange, parts, content)
                vec = mgr.encode_query(etext).astype(np.float16)
                ins.append((cid, compute_content_hash(etext), mgr.embed_model_name, mgr.dim, "float16", vec.tobytes()))
            con.executemany(
                "INSERT OR REPLACE INTO chunk_embeddings(chunk_id, content_hash, model, dim, dtype, vec) VALUES (?, ?, ?, ?, ?, ?)",
                ins,
            )
            con.commit()
            con.close()

            retriever = HybridRetriever(db2, model_manager=mgr)
            res = retriever.search("AeroNav PID", mode="hybrid", rerank=True, limit=5)
            self.assertEqual(res["mode_used"], "hybrid")
            self.assertTrue(res["rerank_used"])
            self.assertGreater(res["count"], 0)
            self.assertIn("rerank_score", res["hits"][0]["signals"])
            for h in res["hits"]:
                self.assertEqual(h["policy"], "cloud_allowed")

            # Ensure vector-only search NEVER leaks local_only chunks
            res_vec = retriever.search("银行卡 房租 体检 税", mode="vector", rerank=False, limit=10)
            for h in res_vec["hits"]:
                self.assertEqual(h["policy"], "cloud_allowed")

    def test_mcp_jsonrpc_protocol(self):
        srv = MemGuardMCPServer(self.db_path)
        init_resp = srv.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        self.assertEqual(init_resp["result"]["serverInfo"]["name"], "memguard-rag")
        tools_resp = srv.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        names = {t["name"] for t in tools_resp["result"]["tools"]}
        self.assertEqual(
            names,
            {"kb_overview", "search_memory", "get_chunk", "get_chat_context", "list_sources", "get_member_aliases", "recent_activity"},
        )
        call_resp = srv.handle_request(
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "kb_overview", "arguments": {}}}
        )
        self.assertFalse(call_resp["result"]["isError"])


if __name__ == "__main__":
    unittest.main()
