"""Unit tests for tokenizer, schema, 4-layer ingest, and embedding carryover."""
from __future__ import annotations

import json
import pathlib
import sqlite3

from memguard_rag.ingest import build_from_manifest, parse_date_hint, split_markdown_sections
from memguard_rag.pii import scan_pii
from memguard_rag.tokenizer import build_fts_or_query, build_fts_query, tokenize_for_fts


def test_tokenizer_cjk_bigrams_and_code_identifiers():
    toks = tokenize_for_fts("林晓岚在 getChatContext 中修复了 memguard-rag 的 FTS5 查询")
    assert "林晓" in toks
    assert "晓岚" in toks
    assert "getchatcontext" in toks
    assert "chat" in toks
    assert "context" in toks
    assert "memguard-rag" in toks
    assert "fts5" in toks

    q_and = build_fts_query("林晓岚 赛题")
    assert " AND " in q_and
    q_or = build_fts_or_query("林晓岚 赛题")
    assert " OR " in q_or
    assert build_fts_query("--- ...") == ""


def test_markdown_section_splitting_and_date_hint():
    md = "# Profile\nIntro text\n\n## 2026-03-15 Milestone\nDetails here.\n"
    secs = split_markdown_sections(md, max_chars=200)
    assert len(secs) == 2
    assert secs[1][0] == "2026-03-15 Milestone"
    assert parse_date_hint(secs[1][0]) is not None


def test_four_layer_ingest_policy_pii_aliases_and_embedding_carryover(tmp_path: pathlib.Path):
    # Prepare synthetic 4-layer files
    life_md = tmp_path / "profile.md"
    life_md.write_text(
        "# Bio\nContact phone 13812345678\n\n## 2026-02-01 Goals\nShip MemGuard-RAG v0.2.\n",
        encoding="utf-8",
    )
    local_md = tmp_path / "private_journal.md"
    local_md.write_text(
        "# Journal\nTop secret local_only note with ID 110101199505121234.\n",
        encoding="utf-8",
    )
    worklog_md = tmp_path / "WORKLOG.md"
    worklog_md.write_text(
        "## 2026-04-01 - Built FTS5\nImplemented hybrid retrieval.\n",
        encoding="utf-8",
    )

    # Chat with 30-min gap, alias change, and PII
    base_ts = 1770000000
    group_json = tmp_path / "group_robotics.json"
    group_json.write_text(
        json.dumps(
            {
                "profiles": {"u_1001": {"remark": "Alex", "nick": "AlexOld"}},
                "messages": [
                    {
                        "ts": base_ts,
                        "sender_id": "u_1001",
                        "sender_name": "Alex_2025",
                        "group_card": "Alex_2025",
                        "is_me": False,
                        "text": "My phone is 138-1234-5678",
                    },
                    {
                        "ts": base_ts + 120,
                        "sender_id": "u_me",
                        "sender_name": "Me",
                        "is_me": True,
                        "text": "Got it, card 4532-0151-1283-0366 received",
                    },
                    # > 30 min gap triggers a second segment
                    {
                        "ts": base_ts + 3600,
                        "sender_id": "u_1001",
                        "sender_name": "Alex_Captain",
                        "group_card": "Alex_Captain",
                        "is_me": False,
                        "text": "Next session after 1 hour gap",
                    },
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    notice_json = tmp_path / "group_notice.json"
    notice_json.write_text(
        json.dumps(
            [
                {
                    "ts": base_ts + 7200,
                    "sender_id": "u_admin",
                    "sender_name": "Admin",
                    "text": "Campus lab closes at 22:00",
                }
            ]
        ),
        encoding="utf-8",
    )

    excluded_json = tmp_path / "group_excluded.json"
    excluded_json.write_text(
        json.dumps([{"ts": base_ts, "sender_id": "u_x", "sender_name": "Spam", "text": "Never index"}]),
        encoding="utf-8",
    )

    manifest = {
        "defaults": {"segment_gap_minutes": 30, "max_segment_messages": 60},
        "sources": [
            {"source_key": "life:profile", "source_type": "life_doc", "policy": "cloud_allowed", "path": "profile.md"},
            {"source_key": "life:journal", "source_type": "life_doc", "policy": "local_only", "path": "private_journal.md"},
            {"source_key": "worklog:core", "source_type": "worklog", "policy": "cloud_allowed", "path": "WORKLOG.md"},
            {"source_key": "chat:group:robotics", "source_type": "chat_group", "policy": "cloud_allowed", "title": "Robotics Club", "path": "group_robotics.json"},
            {"source_key": "chat:group:notice", "source_type": "chat_group", "policy": "notice_only", "title": "Campus Notices", "path": "group_notice.json"},
            {"source_key": "chat:group:spam", "source_type": "chat_group", "policy": "excluded", "title": "Spam", "path": "group_excluded.json"},
        ],
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    db_path = tmp_path / "kb.db"
    stats = build_from_manifest(manifest_path, db_path)

    assert stats["skipped_excluded"] == 1
    assert stats["sources"] == 5
    assert stats["messages"] == 4
    # 2 life_doc(profile) + 1 life_doc(journal) + 1 worklog + 2 chat_group(robotics) + 1 chat_group(notice) = 7
    assert stats["chunks"] == 7
    assert stats["by_policy"]["local_only"] == 1
    assert stats["by_policy"]["notice_only"] == 1
    assert stats["by_policy"]["cloud_allowed"] == 5

    con = sqlite3.connect(db_path)
    try:
        # Excluded source must NOT be in DB
        assert con.execute("SELECT COUNT(*) FROM sources WHERE source_key='chat:group:spam'").fetchone()[0] == 0
        # local_only source MUST be preserved in DB for query-time isolation verification
        assert con.execute("SELECT policy FROM sources WHERE source_key='life:journal'").fetchone()[0] == "local_only"

        # Zero unredacted PII in chunks or messages
        for title, content in con.execute("SELECT title, content FROM chunks"):
            assert scan_pii(f"{title}\n{content}") == []
        for sname, text in con.execute("SELECT sender_name, text FROM messages"):
            assert scan_pii(f"{sname}\n{text}") == []

        # Alias timeline recorded for u_1001
        aliases = {
            row[0]
            for row in con.execute(
                "SELECT alias FROM member_aliases WHERE source_key='chat:group:robotics' AND sender_id='u_1001'"
            ).fetchall()
        }
        assert {"Alex_2025", "Alex_Captain", "Alex", "AlexOld"}.issubset(aliases)

        # Insert fake embeddings to test preserve_embeddings_from carryover on rebuild
        chunk_rows = con.execute("SELECT chunk_id, content_hash FROM chunks").fetchall()
        for cid, chash in chunk_rows:
            con.execute(
                "INSERT INTO chunk_embeddings(chunk_id, content_hash, model, dim, dtype, vec) VALUES (?, ?, ?, ?, ?, ?)",
                (cid, chash, "test-model", 4, "float16", b"\x00" * 8),
            )
        con.commit()
    finally:
        con.close()

    # Rebuild in-place with preserve_embeddings_from=db_path
    stats2 = build_from_manifest(manifest_path, db_path, preserve_embeddings_from=db_path)
    assert stats2["preserved_embeddings"] == 7
    assert stats2["total_sources"] == 5
    assert stats2["total_chunks"] == 7

    con2 = sqlite3.connect(db_path)
    try:
        emb_cnt = con2.execute("SELECT COUNT(*) FROM chunk_embeddings WHERE model='test-model'").fetchone()[0]
        assert emb_cnt == 7
    finally:
        con2.close()


def test_noise_chat_segment_filtering_and_short_length_factor(tmp_path: pathlib.Path):
    from memguard_rag.retrieval import chat_length_factor, chat_substantive_length

    chat_file = tmp_path / "noise_chat.json"
    chat_file.write_text(
        json.dumps(
            [
                # Segment 1: pure [系统] + [图片] + [表情] -> MUST be skipped from chunks, kept in messages
                {"ts": 1700000000, "sender_id": "u1", "sender_name": "系统", "is_me": False, "kind": "system", "text": "[系统] 老陈"},
                {"ts": 1700000010, "sender_id": "u1", "sender_name": "老陈", "is_me": False, "kind": "image", "text": "[图片]"},
                {"ts": 1700000020, "sender_id": "u2", "sender_name": "我", "is_me": True, "kind": "sticker", "text": "[表情 狗头]"},
                # Segment 2 (>30 min later): mixed [系统] + substantive text -> kept, with stray [系统] stripped
                {"ts": 1700005000, "sender_id": "u1", "sender_name": "系统", "is_me": False, "kind": "system", "text": "[系统] 老陈拍了拍我"},
                {"ts": 1700005010, "sender_id": "u1", "sender_name": "老陈", "is_me": False, "kind": "text", "text": "下周三我们把无人机的光流定高联调方案敲定一下"},
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "chats": [
                    {
                        "source_key": "chat:group:g_noise_test",
                        "platform": "synth",
                        "source_type": "chat_group",
                        "tier": "L3",
                        "policy": "cloud_allowed",
                        "title": "群聊 · 噪声过滤测试",
                        "path": str(chat_file),
                    }
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    db_path = tmp_path / "noise_test.db"
    stats = build_from_manifest(manifest, db_path)
    assert stats["total_messages"] == 5
    assert stats["total_chunks"] == 1

    con = sqlite3.connect(db_path)
    try:
        (content,) = con.execute("SELECT content FROM chunks").fetchone()
        assert "[系统]" not in content
        assert "光流定高联调方案" in content
    finally:
        con.close()

    # Verify short-chat information-density dampening curve
    short_len = chat_substantive_length("chat_group", "[11:57] 我: 哈哈")
    long_len = chat_substantive_length(
        "chat_group",
        "[11:57] 老陈: 昨晚我们详细复盘了整套控制器的参数整定和滤波方案，把高频抖动压低了百分之六十，明天再测一次悬停稳定性",
    )
    assert short_len == 2
    assert long_len >= 40
    assert chat_length_factor(short_len) < 0.55
    assert chat_length_factor(long_len) == 1.0
    assert chat_length_factor(chat_substantive_length("life_doc", "短记")) == 1.0
