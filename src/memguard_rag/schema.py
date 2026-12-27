"""SQLite schema DDL for the 4-layer MemGuard-RAG knowledge base."""
from __future__ import annotations

import hashlib

SCHEMA_VERSION = "2"

BUILD_PRAGMAS_SQL = """
PRAGMA journal_mode = OFF;
PRAGMA synchronous = OFF;
PRAGMA temp_store = MEMORY;
PRAGMA cache_size = -128000;
"""

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS kb_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sources (
    source_key TEXT PRIMARY KEY,
    source_type TEXT NOT NULL,
    platform TEXT NOT NULL,
    tier TEXT NOT NULL,
    policy TEXT NOT NULL,
    weight REAL NOT NULL,
    title TEXT NOT NULL,
    file_path TEXT,
    item_count INTEGER NOT NULL DEFAULT 0,
    first_ts INTEGER,
    last_ts INTEGER,
    first_time_cst TEXT,
    last_time_cst TEXT
);

CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_key TEXT NOT NULL,
    platform TEXT NOT NULL,
    ts INTEGER NOT NULL,
    time_cst TEXT NOT NULL,
    sender_name TEXT NOT NULL,
    sender_id TEXT NOT NULL DEFAULT '',
    is_me INTEGER NOT NULL,
    kind TEXT NOT NULL,
    text TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS member_aliases (
    source_key TEXT NOT NULL,
    sender_id TEXT NOT NULL,
    alias TEXT NOT NULL,
    alias_source TEXT NOT NULL,
    msg_count INTEGER NOT NULL DEFAULT 0,
    first_ts INTEGER,
    last_ts INTEGER,
    first_time_cst TEXT,
    last_time_cst TEXT,
    PRIMARY KEY (source_key, sender_id, alias, alias_source)
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_key TEXT NOT NULL,
    source_type TEXT NOT NULL,
    tier TEXT NOT NULL,
    policy TEXT NOT NULL,
    weight REAL NOT NULL,
    title TEXT NOT NULL,
    start_ts INTEGER,
    end_ts INTEGER,
    time_range_cst TEXT,
    participants TEXT,
    msg_start_id INTEGER,
    msg_end_id INTEGER,
    item_count INTEGER NOT NULL DEFAULT 1,
    content TEXT NOT NULL,
    content_hash TEXT NOT NULL DEFAULT ''
);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    title_tokens,
    body_tokens,
    participants_tokens,
    tokenize = 'unicode61 remove_diacritics 0'
);
"""

EMBEDDING_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS chunk_embeddings (
    chunk_id INTEGER PRIMARY KEY,
    content_hash TEXT NOT NULL,
    model TEXT NOT NULL,
    dim INTEGER NOT NULL,
    dtype TEXT NOT NULL DEFAULT 'float16',
    vec BLOB NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_chunk_embeddings_model_hash
    ON chunk_embeddings(model, content_hash);
"""

INDEX_SQL = """
CREATE INDEX IF NOT EXISTS idx_messages_source_ts ON messages(source_key, ts, id);
CREATE INDEX IF NOT EXISTS idx_member_aliases_source ON member_aliases(source_key, sender_id, first_ts);
CREATE INDEX IF NOT EXISTS idx_member_aliases_alias ON member_aliases(alias);
CREATE INDEX IF NOT EXISTS idx_chunks_source ON chunks(source_key);
CREATE INDEX IF NOT EXISTS idx_chunks_tier_policy ON chunks(tier, policy);
CREATE INDEX IF NOT EXISTS idx_chunks_time ON chunks(end_ts);
CREATE INDEX IF NOT EXISTS idx_chunks_content_hash ON chunks(content_hash);
CREATE INDEX IF NOT EXISTS idx_sources_policy ON sources(policy, tier);
"""


def compute_chunk_hash(
    title: str | None,
    content: str | None,
    time_range_cst: str | None = None,
    participants: str | None = None,
    max_body_chars: int = 2000,
) -> str:
    """Compute the deterministic 24-hex SHA-256 content hash used for embedding carryover.

    Matches ``embeddings.compute_content_hash(format_chunk_for_embedding(...))``.
    """
    header_parts = [
        str(p).strip()
        for p in (title, time_range_cst, participants)
        if p and str(p).strip()
    ]
    header = " | ".join(header_parts)
    body = (content or "")[:max_body_chars].strip()
    embed_text = f"{header}\n{body}" if (header and body) else (body or header)
    return hashlib.sha256(embed_text.encode("utf-8", errors="replace")).hexdigest()[:24]
