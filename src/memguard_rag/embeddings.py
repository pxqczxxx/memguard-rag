"""Local GPU embedding & cross-encoder manager + incremental SQLite vector indexer.

Default models (configurable via env vars or CLI flags):
- Embedding: BAAI/bge-m3 (1024-dim, multilingual CN/EN/code, CLS pooling + L2 norm)
- Reranker:  BAAI/bge-reranker-v2-m3 (multilingual cross-encoder)

Engineering highlights:
- Lazy loading + automatic idle VRAM unload (TTL timer) for zero idle VRAM in MCP.
- Length-sorted dynamic batching in bf16/fp16 on CUDA with automatic OOM backoff.
- Incremental SHA-256 content-hash caching in SQLite `chunk_embeddings` so rebuilds
  only encode new or modified chunks.
"""
from __future__ import annotations

import datetime as dt
import gc
import hashlib
import os
import pathlib
import sqlite3
import threading
import time
from typing import Sequence

import numpy as np

from .schema import EMBEDDING_SCHEMA_SQL

DEFAULT_EMBED_MODEL = os.environ.get("MEMGUARD_EMBED_MODEL", "BAAI/bge-m3")
DEFAULT_RERANK_MODEL = os.environ.get("MEMGUARD_RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
DEFAULT_IDLE_TTL_SEC = float(os.environ.get("MEMGUARD_GPU_IDLE_TTL_SEC", "300"))
CST = dt.timezone(dt.timedelta(hours=8))


def resolve_cache_dir(cache_dir: pathlib.Path | str | None = None) -> pathlib.Path | None:
    if cache_dir:
        return pathlib.Path(cache_dir)
    env_dir = os.environ.get("MEMGUARD_MODEL_CACHE") or os.environ.get("HF_HOME")
    return pathlib.Path(env_dir) if env_dir else None


def format_chunk_for_embedding(
    title: str | None,
    time_range_cst: str | None,
    participants: str | None,
    content: str | None,
    max_body_chars: int = 2000,
) -> str:
    """Format chunk metadata + body consistently for dense indexing and reranking."""
    header_parts = [p.strip() for p in (title, time_range_cst, participants) if p and str(p).strip()]
    header = " | ".join(header_parts)
    body = (content or "")[:max_body_chars].strip()
    if header and body:
        return f"{header}\n{body}"
    return body or header


def compute_content_hash(embed_text: str) -> str:
    return hashlib.sha256(embed_text.encode("utf-8", errors="replace")).hexdigest()[:24]


def _query_prefix_for_model(model_name: str) -> str:
    low = model_name.lower()
    if "bge-" in low and "zh" in low and "v1.5" in low:
        return "为这个句子生成表示以用于检索相关文章："
    if "bge-" in low and "en" in low and "v1.5" in low:
        return "Represent this sentence for searching relevant passages: "
    return ""


def _resolve_device_and_dtype(device: str | None = None):
    import torch

    if device:
        dev = torch.device(device)
    elif torch.cuda.is_available():
        dev = torch.device("cuda")
    else:
        dev = torch.device("cpu")

    if dev.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        dtype = torch.float32
    return dev, dtype


def _load_hf_with_offline_fallback(loader_fn, model_name: str, cache_dir: pathlib.Path | None, **kwargs):
    """Try local cache first (zero network latency), then fall back to online download."""
    extra = dict(kwargs)
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("HF_HOME", str(cache_dir))
        extra["cache_dir"] = str(cache_dir)
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

    def _call(local_only: bool):
        try:
            return loader_fn(model_name, local_files_only=local_only, **extra)
        except TypeError:
            if "dtype" in extra:
                alt = dict(extra)
                alt["torch_dtype"] = alt.pop("dtype")
                return loader_fn(model_name, local_files_only=local_only, **alt)
            raise

    try:
        return _call(True)
    except Exception:
        return _call(False)


class LocalModelManager:
    """Thread-safe lazy loader for local GPU embedding + cross-encoder reranker with idle VRAM TTL."""

    def __init__(
        self,
        embed_model_name: str = DEFAULT_EMBED_MODEL,
        rerank_model_name: str = DEFAULT_RERANK_MODEL,
        cache_dir: pathlib.Path | str | None = None,
        device: str | None = None,
        idle_ttl_sec: float = DEFAULT_IDLE_TTL_SEC,
    ):
        self.embed_model_name = embed_model_name
        self.rerank_model_name = rerank_model_name
        self.cache_dir = resolve_cache_dir(cache_dir)
        self.requested_device = device
        self.idle_ttl_sec = float(idle_ttl_sec)

        self._lock = threading.RLock()
        self._embed_tok = None
        self._embed_model = None
        self._rerank_tok = None
        self._rerank_model = None
        self._device = None
        self._dtype = None
        self._last_used = 0.0
        self._timer: threading.Timer | None = None

    def _touch_locked(self):
        self._last_used = time.monotonic()
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        if self.idle_ttl_sec > 0:
            t = threading.Timer(self.idle_ttl_sec, self._maybe_unload)
            t.daemon = True
            t.start()
            self._timer = t

    def _maybe_unload(self):
        with self._lock:
            if self.idle_ttl_sec <= 0:
                return
            if (time.monotonic() - self._last_used) >= (self.idle_ttl_sec - 0.5):
                self._unload_locked()

    def _unload_locked(self):
        changed = any(x is not None for x in (self._embed_model, self._rerank_model, self._embed_tok, self._rerank_tok))
        self._embed_tok = None
        self._embed_model = None
        self._rerank_tok = None
        self._rerank_model = None
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        if changed:
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    def unload(self):
        with self._lock:
            self._unload_locked()

    def _ensure_embed_locked(self):
        if self._embed_model is not None:
            return
        from transformers import AutoModel, AutoTokenizer

        dev, dtype = _resolve_device_and_dtype(self.requested_device)
        self._device, self._dtype = dev, dtype
        tok = _load_hf_with_offline_fallback(AutoTokenizer.from_pretrained, self.embed_model_name, self.cache_dir)
        model = _load_hf_with_offline_fallback(
            AutoModel.from_pretrained,
            self.embed_model_name,
            self.cache_dir,
            dtype=dtype,
        )
        model.eval()
        model.to(dev)
        self._embed_tok = tok
        self._embed_model = model

    def _ensure_rerank_locked(self):
        if self._rerank_model is not None:
            return
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        dev, dtype = _resolve_device_and_dtype(self.requested_device)
        self._device, self._dtype = dev, dtype
        tok = _load_hf_with_offline_fallback(AutoTokenizer.from_pretrained, self.rerank_model_name, self.cache_dir)
        model = _load_hf_with_offline_fallback(
            AutoModelForSequenceClassification.from_pretrained,
            self.rerank_model_name,
            self.cache_dir,
            dtype=dtype,
        )
        model.eval()
        model.to(dev)
        self._rerank_tok = tok
        self._rerank_model = model

    def device_info(self) -> dict:
        with self._lock:
            try:
                import torch

                cuda_ok = torch.cuda.is_available()
                return {
                    "device": str(self._device) if self._device else ("cuda" if cuda_ok else "cpu"),
                    "cuda_available": cuda_ok,
                    "gpu_name": torch.cuda.get_device_name(0) if cuda_ok else None,
                    "vram_allocated_mb": round(torch.cuda.memory_allocated(0) / (1024 * 1024), 1) if cuda_ok else 0.0,
                    "vram_reserved_mb": round(torch.cuda.memory_reserved(0) / (1024 * 1024), 1) if cuda_ok else 0.0,
                    "embed_loaded": self._embed_model is not None,
                    "rerank_loaded": self._rerank_model is not None,
                }
            except Exception as e:
                return {"device": "unavailable", "error": str(e)}

    def encode_texts(
        self,
        texts: Sequence[str],
        *,
        batch_size: int = 64,
        max_length: int = 512,
        is_query: bool = False,
        out_dtype: np.dtype = np.float32,
        show_progress: bool = False,
    ) -> np.ndarray:
        """Encode texts into L2-normalized dense embeddings with length-sorted batching."""
        if not texts:
            return np.zeros((0, 0), dtype=out_dtype)

        import torch
        import torch.nn.functional as F

        prefix = _query_prefix_for_model(self.embed_model_name) if is_query else ""
        prepped = [f"{prefix}{t}" if prefix else t for t in texts]

        with self._lock:
            self._ensure_embed_locked()
            self._touch_locked()
            tok = self._embed_tok
            model = self._embed_model
            dev = self._device
            amp_dtype = self._dtype

            n = len(prepped)
            order = [0] if n == 1 else sorted(range(n), key=lambda i: len(prepped[i]))
            cur_bs = max(1, int(batch_size))
            if dev.type == "cpu":
                cur_bs = min(cur_bs, 16)

            out_chunks: list[tuple[list[int], np.ndarray]] = []
            idx = 0
            t0 = time.perf_counter()
            last_log = t0

            with torch.inference_mode():
                while idx < n:
                    batch_indices = order[idx : idx + cur_bs]
                    batch_texts = [prepped[i] for i in batch_indices]
                    try:
                        enc = tok(
                            batch_texts,
                            padding=True,
                            truncation=True,
                            max_length=max_length,
                            return_tensors="pt",
                        )
                        enc = {k: v.to(dev, non_blocking=True) for k, v in enc.items()}
                        if dev.type == "cuda":
                            with torch.amp.autocast("cuda", dtype=amp_dtype):
                                outputs = model(**enc)
                        else:
                            outputs = model(**enc)
                        cls_emb = outputs.last_hidden_state[:, 0].float()
                        cls_emb = F.normalize(cls_emb, p=2, dim=-1)
                        arr = cls_emb.cpu().numpy().astype(out_dtype, copy=False)
                        out_chunks.append((batch_indices, arr))
                        idx += len(batch_indices)

                        if show_progress and (idx == n or (time.perf_counter() - last_log) >= 5.0):
                            elapsed = max(1e-6, time.perf_counter() - t0)
                            rate = idx / elapsed
                            print(f"  [embed] {idx:,}/{n:,} chunks ({rate:.1f} chunks/s, elapsed {elapsed:.1f}s)", flush=True)
                            last_log = time.perf_counter()
                    except torch.cuda.OutOfMemoryError:
                        if dev.type == "cuda":
                            torch.cuda.empty_cache()
                        if cur_bs == 1:
                            raise
                        cur_bs = max(1, cur_bs // 2)

            dim = out_chunks[0][1].shape[1]
            result = np.empty((n, dim), dtype=out_dtype)
            for batch_indices, arr in out_chunks:
                for row_i, orig_i in enumerate(batch_indices):
                    result[orig_i] = arr[row_i]
            return result

    def encode_query(self, query: str, max_length: int = 256) -> np.ndarray:
        arr = self.encode_texts([query], batch_size=1, max_length=max_length, is_query=True, out_dtype=np.float32)
        return arr[0]

    def rerank(
        self,
        query: str,
        passages: Sequence[str],
        *,
        batch_size: int = 8,
        max_length: int = 384,
        apply_sigmoid: bool = True,
    ) -> list[float]:
        """Score (query, passage) pairs via local cross-encoder with length-sorted micro-batching."""
        if not passages:
            return []

        import torch

        with self._lock:
            self._ensure_rerank_locked()
            self._touch_locked()
            tok = self._rerank_tok
            model = self._rerank_model
            dev = self._device
            amp_dtype = self._dtype

            n = len(passages)
            order = [0] if n == 1 else sorted(range(n), key=lambda i: len(passages[i]))
            out_scores = [0.0] * n
            cur_bs = max(1, int(batch_size))
            if dev.type == "cpu":
                cur_bs = min(cur_bs, 8)

            idx = 0
            with torch.inference_mode():
                while idx < n:
                    b_idxs = order[idx : idx + cur_bs]
                    pairs = [(query, passages[i]) for i in b_idxs]
                    try:
                        enc = tok(
                            pairs,
                            padding=True,
                            truncation=True,
                            max_length=max_length,
                            return_tensors="pt",
                        )
                        enc = {k: v.to(dev, non_blocking=True) for k, v in enc.items()}
                        if dev.type == "cuda":
                            with torch.amp.autocast("cuda", dtype=amp_dtype):
                                logits = model(**enc).logits.view(-1).float()
                        else:
                            logits = model(**enc).logits.view(-1).float()
                        probs = torch.sigmoid(logits).cpu().tolist() if apply_sigmoid else logits.cpu().tolist()
                        for orig_i, val in zip(b_idxs, probs):
                            out_scores[orig_i] = float(val)
                        idx += len(b_idxs)
                    except torch.cuda.OutOfMemoryError:
                        if dev.type == "cuda":
                            torch.cuda.empty_cache()
                        if cur_bs == 1:
                            raise
                        cur_bs = max(1, cur_bs // 2)
            return out_scores


def ensure_embedding_schema(con: sqlite3.Connection):
    con.executescript(EMBEDDING_SCHEMA_SQL)


def build_embeddings_for_db(
    db_path: pathlib.Path | str,
    *,
    model_name: str = DEFAULT_EMBED_MODEL,
    cache_dir: pathlib.Path | str | None = None,
    device: str | None = None,
    batch_size: int = 64,
    max_length: int = 512,
    force: bool = False,
    manager: LocalModelManager | None = None,
    verbose: bool = True,
) -> dict:
    """Incrementally build or update SQLite `chunk_embeddings` for all chunks in `db_path`."""
    t0 = time.perf_counter()
    db_path = pathlib.Path(db_path)
    con = sqlite3.connect(db_path, timeout=30.0)
    try:
        ensure_embedding_schema(con)
        chunks = con.execute(
            "SELECT chunk_id, title, time_range_cst, participants, content FROM chunks ORDER BY chunk_id"
        ).fetchall()
        total_chunks = len(chunks)
        if total_chunks == 0:
            return {"total_chunks": 0, "cached": 0, "encoded": 0, "elapsed_s": 0.0}

        existing_by_id: dict[int, tuple[str, str]] = {}
        existing_by_hash: dict[str, tuple[int, str, bytes]] = {}
        if not force:
            for cid, chash, mdl, dim, dtype, vec in con.execute(
                "SELECT chunk_id, content_hash, model, dim, dtype, vec FROM chunk_embeddings WHERE model = ?",
                (model_name,),
            ):
                existing_by_id[cid] = (chash, mdl)
                existing_by_hash[chash] = (dim, dtype, vec)

        valid_cids = {row[0] for row in chunks}
        if force:
            con.execute("DELETE FROM chunk_embeddings")
        else:
            con.execute("DELETE FROM chunk_embeddings WHERE model != ?", (model_name,))
            stale_ids = [cid for cid in existing_by_id if cid not in valid_cids]
            if stale_ids:
                con.executemany("DELETE FROM chunk_embeddings WHERE chunk_id = ?", [(c,) for c in stale_ids])

        to_relink: list[tuple[int, str, str, int, str, bytes]] = []
        to_encode_meta: list[tuple[int, str]] = []
        to_encode_texts: list[str] = []
        reused = 0
        dim_seen: int | None = None

        for cid, title, trange, parts, content in chunks:
            etext = format_chunk_for_embedding(title, trange, parts, content)
            chash = compute_content_hash(etext)
            cur_existing = existing_by_id.get(cid)
            if cur_existing and cur_existing[0] == chash and cur_existing[1] == model_name:
                reused += 1
                if dim_seen is None and chash in existing_by_hash:
                    dim_seen = existing_by_hash[chash][0]
                continue
            cached_vec = existing_by_hash.get(chash)
            if cached_vec is not None:
                dim, dtype, vec = cached_vec
                to_relink.append((cid, chash, model_name, dim, dtype, vec))
                dim_seen = dim
                reused += 1
                continue
            to_encode_meta.append((cid, chash))
            to_encode_texts.append(etext)

        if to_relink:
            con.executemany(
                "INSERT OR REPLACE INTO chunk_embeddings(chunk_id, content_hash, model, dim, dtype, vec) VALUES (?, ?, ?, ?, ?, ?)",
                to_relink,
            )

        encoded = len(to_encode_texts)
        own_manager = manager is None
        if encoded > 0:
            if manager is None:
                manager = LocalModelManager(
                    embed_model_name=model_name,
                    cache_dir=cache_dir,
                    device=device,
                    idle_ttl_sec=0,
                )
            vecs = manager.encode_texts(
                to_encode_texts,
                batch_size=batch_size,
                max_length=max_length,
                is_query=False,
                out_dtype=np.float16,
                show_progress=verbose,
            )
            dim_seen = int(vecs.shape[1])
            rows = [
                (cid, chash, model_name, dim_seen, "float16", vecs[i].tobytes())
                for i, (cid, chash) in enumerate(to_encode_meta)
            ]
            con.executemany(
                "INSERT OR REPLACE INTO chunk_embeddings(chunk_id, content_hash, model, dim, dtype, vec) VALUES (?, ?, ?, ?, ?, ?)",
                rows,
            )
            if own_manager:
                manager.unload()

        if dim_seen is None:
            row = con.execute("SELECT dim FROM chunk_embeddings LIMIT 1").fetchone()
            dim_seen = int(row[0]) if row else 0

        now_cst = dt.datetime.now(CST).strftime("%Y-%m-%d %H:%M:%S")
        embed_count = con.execute("SELECT COUNT(*) FROM chunk_embeddings WHERE model = ?", (model_name,)).fetchone()[0]
        con.executemany(
            "INSERT OR REPLACE INTO kb_meta(key, value) VALUES (?, ?)",
            [
                ("embed_model", model_name),
                ("embed_dim", str(dim_seen)),
                ("embed_count", str(embed_count)),
                ("embed_built_at_cst", now_cst),
            ],
        )
        con.commit()
        elapsed = time.perf_counter() - t0
        return {
            "db_path": str(db_path),
            "model": model_name,
            "dim": dim_seen,
            "total_chunks": total_chunks,
            "embed_count": embed_count,
            "cached": reused,
            "encoded": encoded,
            "elapsed_s": round(elapsed, 2),
        }
    finally:
        con.close()
