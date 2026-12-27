"""MemGuard-RAG: Privacy-first layered local personal knowledge base & MCP engine."""
from __future__ import annotations

__version__ = "0.2.0"

from .guard import evaluate_hook, load_guard_config
from .ingest import build_from_manifest, parse_date_hint, split_markdown_sections
from .pii import redact_pii, scan_pii
from .schema import (
    BUILD_PRAGMAS_SQL,
    EMBEDDING_SCHEMA_SQL,
    INDEX_SQL,
    SCHEMA_SQL,
    compute_chunk_hash,
)
from .tokenizer import build_fts_or_query, build_fts_query, tokenize_for_fts

__all__ = [
    "__version__",
    "BUILD_PRAGMAS_SQL",
    "EMBEDDING_SCHEMA_SQL",
    "INDEX_SQL",
    "SCHEMA_SQL",
    "build_from_manifest",
    "build_fts_or_query",
    "build_fts_query",
    "compute_chunk_hash",
    "evaluate_hook",
    "load_guard_config",
    "parse_date_hint",
    "redact_pii",
    "scan_pii",
    "split_markdown_sections",
    "tokenize_for_fts",
]
