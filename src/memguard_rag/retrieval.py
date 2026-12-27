"""4-stage Hybrid Retrieval Engine: BM25 (FTS5) + Filtered Exact Vector + RRF + Cross-Encoder Rerank.

Design guarantees:
1. Policy enforcement BEFORE vector scoring via SQL predicate pushdown: `local_only` and
   `excluded` chunks are never loaded into the vector matrix or scored.
2. Exact filtered cosine similarity avoids ANN post-filtering recall collapse when date,
   person, or tier filters are active, while staying <5 ms for personal KB scales (<100k chunks).
3. Graceful degradation to FTS5 BM25 when embeddings or GPU models are absent.
4. Full stage-level latency observability (`timing_ms`).
"""
from __future__ import annotations

import datetime as dt
import pathlib
import re
import sqlite3
import threading
import time
from typing import Any

import numpy as np

from .embeddings import (
    DEFAULT_EMBED_MODEL,
    DEFAULT_IDLE_TTL_SEC,
    DEFAULT_RERANK_MODEL,
    LocalModelManager,
    format_chunk_for_embedding,
)
from .pii import redact_pii
from .tokenizer import build_fts_query

CST = dt.timezone(dt.timedelta(hours=8))


def parse_date_ts(date_str: str | None, end_of_day: bool = False) -> int | None:
    if not date_str:
        return None
    s = date_str.strip()
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            d = dt.datetime.strptime(s, fmt)
            if fmt == "%Y-%m-%d" and end_of_day:
                d = d.replace(hour=23, minute=59, second=59)
            d = d.replace(tzinfo=CST)
            return int(d.timestamp())
        except ValueError:
            continue
    return None


def allowed_policies(include_notices: bool) -> tuple[str, ...]:
    return ("cloud_allowed", "notice_only") if include_notices else ("cloud_allowed",)


_CHAT_LINE_PREFIX_RE = re.compile(r"^\[\d{2}:\d{2}\]\s+[^:\n]{1,40}:\s*")
_CHAT_NOISE_TAG_RE = re.compile(
    r"\[(?:图片|表情(?:\s+[^\]]*)?|语音|视频|通话|音视频通话|位置|红包|转账|回复|消息\s+type=\d+|其他|文件|卡片|合并转发)\]"
)


def chat_substantive_length(source_type: str | None, content: str | None) -> int:
    """Return meaningful non-placeholder char count for chat chunks (9999 for non-chat docs)."""
    if source_type not in ("chat_dm", "chat_group"):
        return 9999
    total = 0
    for raw_line in (content or "").splitlines():
        body = _CHAT_LINE_PREFIX_RE.sub("", raw_line).strip()
        if not body or body.startswith("[系统]"):
            continue
        cleaned = _CHAT_NOISE_TAG_RE.sub("", body)
        cleaned = re.sub(r"\s+", "", cleaned)
        total += len(cleaned)
    return total


def chat_length_factor(sub_len: int) -> float:
    """Smooth information-density factor dampening 1-2 line filler chat chunks."""
    if sub_len >= 40:
        return 1.0
    if sub_len <= 0:
        return 0.20
    if sub_len < 10:
        return 0.42 + 0.28 * (sub_len / 10.0)
    return 0.70 + 0.30 * ((sub_len - 10) / 30.0)


def clip_text(text: str, limit: int = 900) -> str:
    text = redact_pii(text or "")
    if len(text) <= limit:
        return text
    return text[:limit] + "\n…[truncated; use get_chunk or get_chat_context for full content]"


class _VectorCache:
    """In-memory normalized float32 embedding matrix auto-synced with SQLite DB file mtime/size."""

    def __init__(self, db_path: pathlib.Path):
        self.db_path = db_path
        self._lock = threading.RLock()
        self._sig: tuple[int, int] | None = None
        self.model: str | None = None
        self.dim: int = 0
        self.chunk_ids: np.ndarray = np.zeros((0,), dtype=np.int64)
        self.id_to_row: dict[int, int] = {}
        self.matrix: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self.len_factors: np.ndarray = np.zeros((0,), dtype=np.float32)
        self.cloud_rows: np.ndarray = np.zeros((0,), dtype=np.int64)
        self.cloud_cids: np.ndarray = np.zeros((0,), dtype=np.int64)
        self.cloud_weights: np.ndarray = np.zeros((0,), dtype=np.float32)
        self.cloud_len_factors: np.ndarray = np.zeros((0,), dtype=np.float32)
        self.notice_rows: np.ndarray = np.zeros((0,), dtype=np.int64)
        self.notice_cids: np.ndarray = np.zeros((0,), dtype=np.int64)
        self.notice_weights: np.ndarray = np.zeros((0,), dtype=np.float32)
        self.notice_len_factors: np.ndarray = np.zeros((0,), dtype=np.float32)

    def ensure_loaded(self, con: sqlite3.Connection) -> bool:
        st = self.db_path.stat()
        sig = (st.st_mtime_ns, st.st_size)
        with self._lock:
            if self._sig == sig:
                return self.matrix.shape[0] > 0

            has_tbl = con.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='chunk_embeddings'"
            ).fetchone()
            if not has_tbl:
                self._reset_empty(sig)
                return False

            rows = con.execute(
                """
                SELECT e.chunk_id, e.model, e.dim, e.dtype, e.vec, c.policy, c.weight, c.source_type, c.content
                FROM chunk_embeddings e
                JOIN chunks c ON c.chunk_id = e.chunk_id
                WHERE c.policy IN ('cloud_allowed', 'notice_only')
                ORDER BY e.chunk_id
                """
            ).fetchall()
            if not rows:
                self._reset_empty(sig)
                return False

            dim = int(rows[0][2])
            model = str(rows[0][1])
            n = len(rows)
            mat = np.empty((n, dim), dtype=np.float32)
            cids = np.empty((n,), dtype=np.int64)
            lfacs = np.empty((n,), dtype=np.float32)
            id_to_row: dict[int, int] = {}
            cloud_r, cloud_c, cloud_w, cloud_lf = [], [], [], []
            notice_r, notice_c, notice_w, notice_lf = [], [], [], []

            for i, (cid, _m, rdim, rdtype, blob, pol, weight, stype, content) in enumerate(rows):
                if int(rdim) != dim:
                    continue
                np_dt = np.float16 if rdtype == "float16" else np.float32
                mat[i] = np.frombuffer(blob, dtype=np_dt).astype(np.float32, copy=False)
                cids[i] = int(cid)
                lf = chat_length_factor(chat_substantive_length(stype, content))
                lfacs[i] = lf
                id_to_row[int(cid)] = i
                w = float(weight)
                if pol == "cloud_allowed":
                    cloud_r.append(i)
                    cloud_c.append(int(cid))
                    cloud_w.append(w)
                    cloud_lf.append(lf)
                notice_r.append(i)
                notice_c.append(int(cid))
                notice_w.append(w)
                notice_lf.append(lf)

            self._sig = sig
            self.model = model
            self.dim = dim
            self.chunk_ids = cids
            self.id_to_row = id_to_row
            self.matrix = mat
            self.len_factors = lfacs
            self.cloud_rows = np.asarray(cloud_r, dtype=np.int64)
            self.cloud_cids = np.asarray(cloud_c, dtype=np.int64)
            self.cloud_weights = np.asarray(cloud_w, dtype=np.float32)
            self.cloud_len_factors = np.asarray(cloud_lf, dtype=np.float32)
            self.notice_rows = np.asarray(notice_r, dtype=np.int64)
            self.notice_cids = np.asarray(notice_c, dtype=np.int64)
            self.notice_weights = np.asarray(notice_w, dtype=np.float32)
            self.notice_len_factors = np.asarray(notice_lf, dtype=np.float32)
            return n > 0

    def _reset_empty(self, sig: tuple[int, int]):
        self._sig = sig
        self.model = None
        self.dim = 0
        self.chunk_ids = np.zeros((0,), dtype=np.int64)
        self.id_to_row = {}
        self.matrix = np.zeros((0, 0), dtype=np.float32)
        self.len_factors = np.zeros((0,), dtype=np.float32)


class HybridRetriever:
    """Unified 4-stage retrieval engine over SQLite FTS5 + local GPU embeddings + RRF + rerank."""

    def __init__(
        self,
        db_path: pathlib.Path | str,
        *,
        embed_model: str = DEFAULT_EMBED_MODEL,
        rerank_model: str = DEFAULT_RERANK_MODEL,
        cache_dir: pathlib.Path | str | None = None,
        device: str | None = None,
        idle_ttl_sec: float = DEFAULT_IDLE_TTL_SEC,
        model_manager: LocalModelManager | None = None,
    ):
        self.db_path = pathlib.Path(db_path)
        self.model_manager = model_manager or LocalModelManager(
            embed_model_name=embed_model,
            rerank_model_name=rerank_model,
            cache_dir=cache_dir,
            device=device,
            idle_ttl_sec=idle_ttl_sec,
        )
        self._vec_cache = _VectorCache(self.db_path)

    def _connect_ro(self) -> sqlite3.Connection:
        if not self.db_path.exists():
            raise FileNotFoundError(f"KB database not found: {self.db_path}")
        uri = f"file:{self.db_path.as_posix()}?mode=ro"
        con = sqlite3.connect(uri, uri=True, timeout=5.0)
        con.row_factory = sqlite3.Row
        return con

    @staticmethod
    def _build_where(
        *,
        tiers: list[str] | None,
        source_type: str | None,
        person: str,
        date_from: int | None,
        date_to: int | None,
        include_notices: bool,
    ) -> tuple[list[str], list[Any], bool]:
        policies = allowed_policies(include_notices)
        where = [f"c.policy IN ({','.join('?' * len(policies))})"]
        params: list[Any] = list(policies)
        has_extra = False

        if tiers and isinstance(tiers, list):
            clean_tiers = [str(t) for t in tiers if t]
            if clean_tiers:
                where.append(f"c.tier IN ({','.join('?' * len(clean_tiers))})")
                params.extend(clean_tiers)
                has_extra = True
        if source_type:
            where.append("c.source_type = ?")
            params.append(str(source_type))
            has_extra = True
        if person:
            where.append("(c.title LIKE ? OR c.participants LIKE ? OR c.source_key LIKE ?)")
            like = f"%{person}%"
            params.extend([like, like, like])
            has_extra = True
        if date_from is not None:
            where.append("c.end_ts >= ?")
            params.append(date_from)
            has_extra = True
        if date_to is not None:
            where.append("c.start_ts <= ?")
            params.append(date_to)
            has_extra = True
        return where, params, has_extra

    def _search_bm25(
        self,
        con: sqlite3.Connection,
        raw_query: str,
        where: list[str],
        filter_params: list[Any],
        top_k: int,
    ) -> tuple[list[tuple[int, float, float, bool]], str]:
        """Return [(chunk_id, bm25_score, tier_weight, is_strict_match)] + fts_expr."""
        fts_q = build_fts_query(raw_query)
        if not fts_q:
            return [], ""

        sql = f"""
            SELECT c.chunk_id, c.source_type, c.weight, c.content,
                   (-bm25(chunks_fts, 2.0, 1.0, 1.5)) * c.weight AS score
            FROM chunks_fts
            JOIN chunks c ON c.chunk_id = chunks_fts.rowid
            WHERE chunks_fts MATCH ?
              AND {' AND '.join(where)}
            ORDER BY score DESC
            LIMIT ?
        """
        fetch_k = min(max(top_k * 2, 40), 120)
        is_strict_query = " OR " not in fts_q
        rows = con.execute(sql, [fts_q, *filter_params, fetch_k]).fetchall()

        def _adjust_rows(db_rows, is_strict: bool) -> list[tuple[int, float, float, bool]]:
            adj = []
            for r in db_rows:
                lf = chat_length_factor(chat_substantive_length(r["source_type"], r["content"]))
                adj.append((int(r["chunk_id"]), float(r["score"]) * lf, float(r["weight"]), is_strict))
            adj.sort(key=lambda x: x[1], reverse=True)
            return adj

        results = _adjust_rows(rows, is_strict_query)[:top_k]
        used_expr = fts_q

        if len(results) < min(top_k, 10) and " AND " in fts_q:
            or_q = fts_q.replace(" AND ", " OR ")
            or_rows = con.execute(sql, [or_q, *filter_params, min(fetch_k, 40)]).fetchall()
            seen = {cid for cid, _, _, _ in results}
            for item in _adjust_rows(or_rows, False):
                if item[0] not in seen:
                    seen.add(item[0])
                    results.append(item)
                    if len(results) >= top_k:
                        break
            if not rows and results:
                used_expr = or_q
        return results, used_expr

    def _search_vector(
        self,
        con: sqlite3.Connection,
        raw_query: str,
        where: list[str],
        filter_params: list[Any],
        has_extra_filters: bool,
        include_notices: bool,
        top_k: int,
    ) -> tuple[list[tuple[int, float, float, float]], float, float]:
        t_emb0 = time.perf_counter()
        q_vec = self.model_manager.encode_query(raw_query)
        embed_ms = (time.perf_counter() - t_emb0) * 1000.0

        t_vec0 = time.perf_counter()
        vc = self._vec_cache
        if not has_extra_filters:
            row_idxs = vc.notice_rows if include_notices else vc.cloud_rows
            cids = vc.notice_cids if include_notices else vc.cloud_cids
            weights = vc.notice_weights if include_notices else vc.cloud_weights
            lfacs = vc.notice_len_factors if include_notices else vc.cloud_len_factors
            if row_idxs.size == 0:
                return [], embed_ms, (time.perf_counter() - t_vec0) * 1000.0
            sub_mat = vc.matrix if (include_notices and row_idxs.size == vc.matrix.shape[0]) else vc.matrix[row_idxs]
        else:
            sql = f"SELECT c.chunk_id, c.weight FROM chunks c WHERE {' AND '.join(where)}"
            allowed_rows = con.execute(sql, filter_params).fetchall()
            if not allowed_rows:
                return [], embed_ms, (time.perf_counter() - t_vec0) * 1000.0
            r_list, c_list, w_list = [], [], []
            id_to_row = vc.id_to_row
            for r in allowed_rows:
                cid = int(r[0])
                ri = id_to_row.get(cid)
                if ri is not None:
                    r_list.append(ri)
                    c_list.append(cid)
                    w_list.append(float(r[1]))
            if not r_list:
                return [], embed_ms, (time.perf_counter() - t_vec0) * 1000.0
            row_idxs = np.asarray(r_list, dtype=np.int64)
            cids = np.asarray(c_list, dtype=np.int64)
            weights = np.asarray(w_list, dtype=np.float32)
            lfacs = vc.len_factors[row_idxs]
            sub_mat = vc.matrix[row_idxs]

        raw_sims = sub_mat @ q_vec
        adj_sims = raw_sims * lfacs
        k = min(top_k, adj_sims.shape[0])
        if k <= 0:
            return [], embed_ms, (time.perf_counter() - t_vec0) * 1000.0
        if k < adj_sims.shape[0]:
            top_local = np.argpartition(adj_sims, -k)[-k:]
            top_local = top_local[np.argsort(adj_sims[top_local])[::-1]]
        else:
            top_local = np.argsort(adj_sims)[::-1]

        results = [(int(cids[i]), float(raw_sims[i]), float(weights[i]), float(adj_sims[i])) for i in top_local]
        vec_ms = (time.perf_counter() - t_vec0) * 1000.0
        return results, embed_ms, vec_ms

    def search(
        self,
        raw_query: str,
        *,
        tiers: list[str] | None = None,
        source_type: str | None = None,
        person_or_session: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        include_notices: bool = False,
        limit: int = 8,
        max_chars_per_hit: int = 900,
        mode: str = "hybrid",
        rerank: bool = True,
        bm25_k: int = 40,
        vec_k: int = 50,
        rrf_k: int = 20,
        rerank_k: int = 24,
        w_bm25: float = 0.7,
        w_vec: float = 1.3,
        tier_boost_alpha: float = 0.04,
        rerank_tier_alpha: float = 0.02,
        return_timing: bool = True,
    ) -> dict[str, Any]:
        t_total0 = time.perf_counter()
        raw_query = (raw_query or "").strip()
        if not raw_query:
            return {"error": "query is required", "hits": []}

        mode_req = (mode or "hybrid").strip().lower()
        if mode_req not in ("hybrid", "fts", "vector"):
            mode_req = "hybrid"

        limit = max(1, min(int(limit), 50))
        max_chars = max(200, min(int(max_chars_per_hit), 3000))
        person = (person_or_session or "").strip()
        ts_from = parse_date_ts(date_from, end_of_day=False)
        ts_to = parse_date_ts(date_to, end_of_day=True)
        where, filter_params, has_extra = self._build_where(
            tiers=tiers,
            source_type=source_type,
            person=person,
            date_from=ts_from,
            date_to=ts_to,
            include_notices=include_notices,
        )

        timing: dict[str, float] = {
            "bm25_ms": 0.0,
            "embed_ms": 0.0,
            "vec_ms": 0.0,
            "rrf_ms": 0.0,
            "rerank_ms": 0.0,
            "fetch_ms": 0.0,
            "total_ms": 0.0,
        }
        fallback_reason: str | None = None
        mode_used = mode_req
        rerank_used = False
        fts_expr = ""

        con = self._connect_ro()
        try:
            vec_ready = False
            if mode_req in ("hybrid", "vector"):
                try:
                    vec_ready = self._vec_cache.ensure_loaded(con)
                    if not vec_ready:
                        fallback_reason = "no_chunk_embeddings_in_db"
                        mode_used = "fts"
                except Exception as e:
                    fallback_reason = f"vector_cache_error: {e}"
                    mode_used = "fts"

            bm25_hits: list[tuple[int, float, float, bool]] = []
            vec_hits: list[tuple[int, float, float, float]] = []

            if mode_used in ("fts", "hybrid"):
                t0 = time.perf_counter()
                bm25_hits, fts_expr = self._search_bm25(
                    con, raw_query, where, filter_params, max(bm25_k, limit)
                )
                timing["bm25_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

            if mode_used in ("vector", "hybrid") and vec_ready:
                try:
                    if self._vec_cache.model and self._vec_cache.model != self.model_manager.embed_model_name:
                        self.model_manager.embed_model_name = self._vec_cache.model
                    vec_hits, emb_ms, v_ms = self._search_vector(
                        con,
                        raw_query,
                        where,
                        filter_params,
                        has_extra,
                        include_notices,
                        max(vec_k, limit),
                    )
                    timing["embed_ms"] = round(emb_ms, 2)
                    timing["vec_ms"] = round(v_ms, 2)
                except Exception as e:
                    fallback_reason = f"vector_inference_error: {e}"
                    if mode_used == "vector":
                        t0 = time.perf_counter()
                        bm25_hits, fts_expr = self._search_bm25(
                            con, raw_query, where, filter_params, max(bm25_k, limit)
                        )
                        timing["bm25_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
                    mode_used = "fts"
                    vec_hits = []

            t_rrf0 = time.perf_counter()
            bm25_rank_map: dict[int, int] = {}
            bm25_score_map: dict[int, float] = {}
            bm25_strict_map: dict[int, bool] = {}
            vec_rank_map: dict[int, int] = {}
            vec_sim_map: dict[int, float] = {}
            vec_adj_map: dict[int, float] = {}
            weight_map: dict[int, float] = {}

            for r_idx, (cid, sc, w, is_strict) in enumerate(bm25_hits, start=1):
                bm25_rank_map[cid] = r_idx
                bm25_score_map[cid] = sc
                bm25_strict_map[cid] = is_strict
                weight_map[cid] = w
            for r_idx, (cid, sim, w, adj_sim) in enumerate(vec_hits, start=1):
                vec_rank_map[cid] = r_idx
                vec_sim_map[cid] = sim
                vec_adj_map[cid] = adj_sim
                weight_map[cid] = w

            candidate_scores: dict[int, float] = {}
            if mode_used == "fts":
                for cid, sc, _w, _is_strict in bm25_hits:
                    candidate_scores[cid] = sc
            elif mode_used == "vector":
                for cid, _sim, w, adj_sim in vec_hits:
                    candidate_scores[cid] = adj_sim * (1.0 + tier_boost_alpha * (w - 1.0))
            else:
                for cid in set(bm25_rank_map) | set(vec_rank_map):
                    s = 0.0
                    if cid in bm25_rank_map:
                        eff_w_bm25 = w_bm25 if bm25_strict_map.get(cid, False) else (w_bm25 * 0.35)
                        s += eff_w_bm25 / (rrf_k + bm25_rank_map[cid])
                    if cid in vec_rank_map:
                        s += w_vec / (rrf_k + vec_rank_map[cid])
                    w = weight_map.get(cid, 1.0)
                    candidate_scores[cid] = s * (1.0 + tier_boost_alpha * (w - 1.0))

            ranked_cids = sorted(candidate_scores.keys(), key=lambda c: candidate_scores[c], reverse=True)
            timing["rrf_ms"] = round((time.perf_counter() - t_rrf0) * 1000.0, 2)

            if not ranked_cids:
                timing["total_ms"] = round((time.perf_counter() - t_total0) * 1000.0, 2)
                out: dict[str, Any] = {
                    "query": raw_query,
                    "mode_requested": mode_req,
                    "mode_used": mode_used,
                    "rerank_used": False,
                    "fts_expr": fts_expr,
                    "count": 0,
                    "hits": [],
                }
                if fallback_reason:
                    out["fallback_reason"] = fallback_reason
                if return_timing:
                    out["timing_ms"] = timing
                return out

            do_rerank = bool(rerank) and mode_used in ("hybrid", "vector")
            fetch_n = max(limit, rerank_k) if do_rerank else limit
            shortlist = ranked_cids[:fetch_n]
            if do_rerank and mode_used == "hybrid":
                must_keep = [cid for cid, _, _, _ in vec_hits[:8]] + [cid for cid, _, _, _ in bm25_hits[:4]]
                shortlist_set = set(shortlist)
                for cid in must_keep:
                    if cid not in shortlist_set:
                        shortlist.append(cid)
                        shortlist_set.add(cid)
                if len(shortlist) > fetch_n:
                    protected = set(must_keep)
                    trimmed = [c for c in shortlist if c in protected]
                    for c in shortlist:
                        if c not in protected and len(trimmed) < fetch_n:
                            trimmed.append(c)
                    shortlist = trimmed

            t_fetch0 = time.perf_counter()
            policies = allowed_policies(include_notices)
            ph_ids = ",".join("?" * len(shortlist))
            ph_pol = ",".join("?" * len(policies))
            rows = con.execute(
                f"""
                SELECT chunk_id, source_key, source_type, tier, policy, weight,
                       title, time_range_cst, participants, msg_start_id, msg_end_id,
                       item_count, content
                FROM chunks
                WHERE chunk_id IN ({ph_ids})
                  AND policy IN ({ph_pol})
                """,
                [*shortlist, *policies],
            ).fetchall()
            row_by_id = {int(r["chunk_id"]): r for r in rows}
            shortlist = [cid for cid in shortlist if cid in row_by_id]
            timing["fetch_ms"] = round((time.perf_counter() - t_fetch0) * 1000.0, 2)

            rerank_score_map: dict[int, float] = {}
            final_score_map: dict[int, float] = {}
            if do_rerank and len(shortlist) > 1:
                t_rr0 = time.perf_counter()
                try:
                    passages = [
                        f"{(row_by_id[cid]['title'] or '').strip()}\n{(row_by_id[cid]['content'] or '')[:1400]}".strip()
                        for cid in shortlist
                    ]
                    probs = self.model_manager.rerank(raw_query, passages)
                    p_max = max(probs) if probs else 0.0
                    if p_max >= 0.20:
                        ce_w = 0.90
                    elif p_max >= 0.05:
                        ce_w = 0.50 + 0.40 * ((p_max - 0.05) / 0.15)
                    else:
                        ce_w = 0.45
                    max_s3 = max((candidate_scores.get(c, 0.0) for c in shortlist), default=1.0) or 1.0
                    for cid, prob in zip(shortlist, probs):
                        rerank_score_map[cid] = prob
                        r_row = row_by_id[cid]
                        sub_len = chat_substantive_length(r_row["source_type"], r_row["content"])
                        lf = chat_length_factor(sub_len)
                        s3_norm = candidate_scores.get(cid, 0.0) / max_s3
                        prior_vec = max(0.0, vec_adj_map.get(cid, 0.0))
                        prior = 0.65 * prior_vec + 0.35 * s3_norm
                        blended = ce_w * prob + (1.0 - ce_w) * prior
                        if r_row["source_type"] in ("chat_dm", "chat_group") and sub_len < 20 and prob < 0.15:
                            blended *= lf
                        w = float(r_row["weight"])
                        final_score_map[cid] = blended * (1.0 + rerank_tier_alpha * (w - 1.0))
                    shortlist.sort(key=lambda c: final_score_map[c], reverse=True)
                    rerank_used = True
                except Exception as e:
                    fallback_reason = (f"{fallback_reason}; " if fallback_reason else "") + f"rerank_error: {e}"
                    for cid in shortlist:
                        final_score_map[cid] = candidate_scores[cid]
                timing["rerank_ms"] = round((time.perf_counter() - t_rr0) * 1000.0, 2)
            else:
                for cid in shortlist:
                    final_score_map[cid] = candidate_scores[cid]

            final_cids = shortlist[:limit]
            hits = []
            for cid in final_cids:
                r = row_by_id[cid]
                hit: dict[str, Any] = {
                    "chunk_id": cid,
                    "tier": r["tier"],
                    "source_type": r["source_type"],
                    "source_key": r["source_key"],
                    "policy": r["policy"],
                    "title": redact_pii(r["title"]),
                    "time_range_cst": r["time_range_cst"],
                    "participants": redact_pii(r["participants"] or ""),
                    "msg_range": [r["msg_start_id"], r["msg_end_id"]] if r["msg_start_id"] else None,
                    "score": round(float(final_score_map[cid]), 4),
                    "content": clip_text(r["content"], max_chars),
                }
                signals: dict[str, Any] = {}
                if cid in bm25_rank_map:
                    signals["bm25_rank"] = bm25_rank_map[cid]
                    signals["bm25_score"] = round(bm25_score_map[cid], 3)
                if cid in vec_rank_map:
                    signals["vec_rank"] = vec_rank_map[cid]
                    signals["vec_sim"] = round(vec_sim_map[cid], 4)
                if mode_used == "hybrid":
                    signals["rrf_score"] = round(candidate_scores[cid], 5)
                if cid in rerank_score_map:
                    signals["rerank_score"] = round(rerank_score_map[cid], 4)
                hit["signals"] = signals
                hits.append(hit)

            timing["total_ms"] = round((time.perf_counter() - t_total0) * 1000.0, 2)
            out = {
                "query": raw_query,
                "mode_requested": mode_req,
                "mode_used": mode_used,
                "rerank_used": rerank_used,
                "fts_expr": fts_expr,
                "count": len(hits),
                "hits": hits,
            }
            if fallback_reason:
                out["fallback_reason"] = fallback_reason
            if return_timing:
                out["timing_ms"] = timing
            return out
        finally:
            con.close()
