"""Read-only Stdio MCP Server for MemGuard-RAG.

Opens the SQLite knowledge base in strict read-only mode (`mode=ro`), enforces
four-tier privacy policy in SQL (`cloud_allowed` by default, `notice_only` opt-in,
`local_only`/`excluded` hard-blocked), applies output-layer PII redaction, and
exposes 7 read-only MCP tools over stdlib JSON-RPC 2.0 stdio transport.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import pathlib
import sqlite3
import sys
import traceback
from typing import Any

from .pii import redact_pii
from .retrieval import CST, HybridRetriever, allowed_policies, clip_text, parse_date_ts


class MemGuardMCPServer:
    """Stateful read-only MCP tool host backed by SQLite + lazy GPU HybridRetriever."""

    def __init__(
        self,
        db_path: pathlib.Path | str,
        *,
        embed_model: str | None = None,
        rerank_model: str | None = None,
        cache_dir: pathlib.Path | str | None = None,
        device: str | None = None,
        idle_ttl_sec: float | None = None,
    ):
        self.db_path = pathlib.Path(db_path)
        kwargs: dict[str, Any] = {}
        if embed_model:
            kwargs["embed_model"] = embed_model
        if rerank_model:
            kwargs["rerank_model"] = rerank_model
        if cache_dir:
            kwargs["cache_dir"] = cache_dir
        if device:
            kwargs["device"] = device
        if idle_ttl_sec is not None:
            kwargs["idle_ttl_sec"] = idle_ttl_sec
        self.retriever = HybridRetriever(self.db_path, **kwargs)
        self.dispatch = {
            "kb_overview": self.tool_kb_overview,
            "search_memory": self.tool_search_memory,
            "get_chunk": self.tool_get_chunk,
            "get_chat_context": self.tool_get_chat_context,
            "list_sources": self.tool_list_sources,
            "get_member_aliases": self.tool_get_member_aliases,
            "recent_activity": self.tool_recent_activity,
        }

    def _connect_ro(self) -> sqlite3.Connection:
        if not self.db_path.exists():
            raise FileNotFoundError(f"KB database not found: {self.db_path}")
        uri = f"file:{self.db_path.as_posix()}?mode=ro"
        con = sqlite3.connect(uri, uri=True, timeout=5.0)
        con.row_factory = sqlite3.Row
        return con

    def tool_kb_overview(self, _args: dict[str, Any]) -> dict[str, Any]:
        con = self._connect_ro()
        try:
            meta = dict(con.execute("SELECT key, value FROM kb_meta").fetchall())
            by_tier = [
                dict(r)
                for r in con.execute(
                    """
                    SELECT tier, source_type, policy,
                           COUNT(*) AS source_count,
                           SUM(item_count) AS total_items
                    FROM sources
                    WHERE policy IN ('cloud_allowed', 'notice_only')
                    GROUP BY tier, source_type, policy
                    ORDER BY tier, source_type
                    """
                ).fetchall()
            ]
            life_docs = [
                dict(r)
                for r in con.execute(
                    "SELECT source_key, title, file_path, last_time_cst FROM sources WHERE source_type='life_doc' AND policy='cloud_allowed' ORDER BY title"
                ).fetchall()
            ]
            worklogs = [
                dict(r)
                for r in con.execute(
                    "SELECT source_key, title, file_path, item_count, last_time_cst FROM sources WHERE source_type='worklog' AND policy='cloud_allowed' ORDER BY last_ts DESC"
                ).fetchall()
            ]
            return {
                "built_at_cst": meta.get("built_at_cst"),
                "db_path": str(self.db_path),
                "totals": {
                    "sources": int(meta.get("total_sources", 0)),
                    "messages": int(meta.get("total_messages", 0)),
                    "chunks": int(meta.get("total_chunks", 0)),
                },
                "vector_index": {
                    "embed_model": meta.get("embed_model"),
                    "embed_dim": int(meta.get("embed_dim", 0)) if meta.get("embed_dim") else 0,
                    "embed_count": int(meta.get("embed_count", 0)) if meta.get("embed_count") else 0,
                    "embed_built_at_cst": meta.get("embed_built_at_cst"),
                },
                "layers": by_tier,
                "life_docs": life_docs,
                "worklogs": worklogs,
            }
        finally:
            con.close()

    def tool_list_sources(self, args: dict[str, Any]) -> dict[str, Any]:
        source_type = args.get("source_type")
        query = (args.get("query") or "").strip()
        include_notices = bool(args.get("include_notices", False))
        sort_by = args.get("sort_by", "count")
        limit = max(1, min(int(args.get("limit", 30)), 80))

        policies = allowed_policies(include_notices)
        where = [f"policy IN ({','.join('?' * len(policies))})"]
        params: list[Any] = list(policies)

        if source_type:
            where.append("source_type = ?")
            params.append(source_type)
        if query:
            where.append("(title LIKE ? OR source_key LIKE ? OR IFNULL(file_path,'') LIKE ?)")
            like = f"%{query}%"
            params.extend([like, like, like])

        order = "last_ts DESC" if sort_by == "recent" else "item_count DESC"
        sql = f"""
            SELECT source_key, source_type, platform, tier, policy, title, file_path,
                   item_count, first_time_cst, last_time_cst
            FROM sources
            WHERE {' AND '.join(where)}
            ORDER BY {order}
            LIMIT ?
        """
        params.append(limit)
        con = self._connect_ro()
        try:
            rows = [dict(r) for r in con.execute(sql, params).fetchall()]
            return {"count": len(rows), "sources": rows}
        finally:
            con.close()

    def tool_search_memory(self, args: dict[str, Any]) -> dict[str, Any]:
        raw_query = (args.get("query") or "").strip()
        if not raw_query:
            return {"error": "query is required", "hits": []}
        return self.retriever.search(
            raw_query,
            tiers=args.get("tiers"),
            source_type=args.get("source_type"),
            person_or_session=args.get("person_or_session"),
            date_from=args.get("date_from"),
            date_to=args.get("date_to"),
            include_notices=bool(args.get("include_notices", False)),
            limit=max(1, min(int(args.get("limit", 8)), 15)),
            max_chars_per_hit=max(200, min(int(args.get("max_chars_per_hit", 900)), 2500)),
            mode=str(args.get("mode") or "hybrid").strip().lower(),
            rerank=bool(args.get("rerank", True)),
            return_timing=True,
        )

    def tool_get_chunk(self, args: dict[str, Any]) -> dict[str, Any]:
        cid = int(args["chunk_id"])
        con = self._connect_ro()
        try:
            r = con.execute(
                """
                SELECT chunk_id, source_key, source_type, tier, policy, title,
                       time_range_cst, participants, msg_start_id, msg_end_id, item_count, content
                FROM chunks
                WHERE chunk_id = ? AND policy IN ('cloud_allowed', 'notice_only')
                """,
                (cid,),
            ).fetchone()
            if not r:
                return {"error": f"chunk_id {cid} not found or restricted by policy"}
            d = dict(r)
            d["title"] = redact_pii(d.get("title") or "")
            d["content"] = redact_pii(d.get("content") or "")
            return d
        finally:
            con.close()

    def tool_get_chat_context(self, args: dict[str, Any]) -> dict[str, Any]:
        source_key = (args.get("source_key") or "").strip()
        if not source_key:
            return {"error": "source_key is required"}
        before = max(0, min(int(args.get("before", 15)), 40))
        after = max(0, min(int(args.get("after", 15)), 40))
        around_msg_id = args.get("around_msg_id")
        around_time = args.get("around_time")

        con = self._connect_ro()
        try:
            src = con.execute(
                "SELECT source_key, title, policy, tier FROM sources WHERE source_key = ?",
                (source_key,),
            ).fetchone()
            if not src or src["policy"] not in ("cloud_allowed", "notice_only"):
                return {"error": f"source_key {source_key!r} not found or restricted by policy"}

            if around_msg_id is not None:
                anchor_id = int(around_msg_id)
            elif around_time:
                ts = parse_date_ts(str(around_time))
                if ts is None:
                    return {"error": f"invalid around_time format: {around_time}"}
                row = con.execute(
                    "SELECT id FROM messages WHERE source_key = ? AND ts >= ? ORDER BY ts, id LIMIT 1",
                    (source_key, ts),
                ).fetchone() or con.execute(
                    "SELECT id FROM messages WHERE source_key = ? ORDER BY ts DESC, id DESC LIMIT 1",
                    (source_key,),
                ).fetchone()
                if not row:
                    return {"source_key": source_key, "title": src["title"], "messages": []}
                anchor_id = row["id"]
            else:
                row = con.execute(
                    "SELECT id FROM messages WHERE source_key = ? ORDER BY id DESC LIMIT 1",
                    (source_key,),
                ).fetchone()
                if not row:
                    return {"source_key": source_key, "title": src["title"], "messages": []}
                anchor_id = row["id"]

            prev_rows = con.execute(
                "SELECT id, time_cst, sender_name, sender_id, is_me, kind, text FROM messages WHERE source_key = ? AND id < ? ORDER BY id DESC LIMIT ?",
                (source_key, anchor_id, before),
            ).fetchall()
            cur_and_next = con.execute(
                "SELECT id, time_cst, sender_name, sender_id, is_me, kind, text FROM messages WHERE source_key = ? AND id >= ? ORDER BY id ASC LIMIT ?",
                (source_key, anchor_id, after + 1),
            ).fetchall()

            msgs = []
            for r in list(reversed(prev_rows)) + list(cur_and_next):
                d = dict(r)
                d["text"] = redact_pii(d.get("text") or "")
                msgs.append(d)
            return {
                "source_key": source_key,
                "title": src["title"],
                "anchor_msg_id": anchor_id,
                "count": len(msgs),
                "messages": msgs,
            }
        finally:
            con.close()

    def tool_get_member_aliases(self, args: dict[str, Any]) -> dict[str, Any]:
        source_key = (args.get("source_key") or "").strip()
        sender_id = (args.get("sender_id") or "").strip()
        query = (args.get("query") or "").strip()
        include_notices = bool(args.get("include_notices", False))
        limit = max(1, min(int(args.get("limit", 50)), 200))

        policies = allowed_policies(include_notices)
        where = [f"s.policy IN ({','.join('?' * len(policies))})"]
        params: list[Any] = list(policies)
        if source_key:
            where.append("ma.source_key = ?")
            params.append(source_key)
        if sender_id:
            where.append("ma.sender_id = ?")
            params.append(sender_id)
        if query:
            where.append("(ma.alias LIKE ? OR ma.sender_id LIKE ? OR s.title LIKE ?)")
            like = f"%{query}%"
            params.extend([like, like, like])

        con = self._connect_ro()
        try:
            pairs = con.execute(
                f"""
                SELECT DISTINCT ma.source_key, s.title AS source_title, ma.sender_id
                FROM member_aliases ma
                JOIN sources s ON s.source_key = ma.source_key
                WHERE {' AND '.join(where)}
                ORDER BY ma.source_key, ma.sender_id
                LIMIT ?
                """,
                [*params, limit],
            ).fetchall()
            members = []
            for p in pairs:
                arows = con.execute(
                    """
                    SELECT alias, alias_source, msg_count, first_time_cst, last_time_cst
                    FROM member_aliases
                    WHERE source_key = ? AND sender_id = ?
                    ORDER BY CASE WHEN first_ts IS NULL THEN 1 ELSE 0 END, first_ts ASC, msg_count DESC
                    """,
                    (p["source_key"], p["sender_id"]),
                ).fetchall()
                profile_remark = None
                profile_nick = None
                timeline = []
                for a in arows:
                    al = redact_pii(a["alias"])
                    if a["alias_source"] == "profile_remark":
                        profile_remark = al
                    elif a["alias_source"] == "profile_nick":
                        profile_nick = al
                    else:
                        timeline.append(
                            {
                                "alias": al,
                                "source": a["alias_source"],
                                "msg_count": a["msg_count"],
                                "first_time_cst": a["first_time_cst"],
                                "last_time_cst": a["last_time_cst"],
                            }
                        )
                members.append(
                    {
                        "source_key": p["source_key"],
                        "source_title": p["source_title"],
                        "sender_id": p["sender_id"],
                        "profile_remark": profile_remark,
                        "profile_nick": profile_nick,
                        "timeline": timeline,
                    }
                )
            return {"count": len(members), "members": members}
        finally:
            con.close()

    def tool_recent_activity(self, args: dict[str, Any]) -> dict[str, Any]:
        days = max(1, min(int(args.get("days", 7)), 90))
        limit = max(1, min(int(args.get("limit", 15)), 40))
        con = self._connect_ro()
        try:
            max_ts = con.execute("SELECT MAX(last_ts) FROM sources WHERE policy='cloud_allowed'").fetchone()[0]
            if not max_ts:
                max_ts = int(dt.datetime.now(CST).timestamp())
            cutoff = int(max_ts) - days * 86400

            worklogs = [
                dict(r)
                for r in con.execute(
                    """
                    SELECT chunk_id, source_key, title, time_range_cst, content
                    FROM chunks
                    WHERE source_type = 'worklog' AND policy = 'cloud_allowed' AND end_ts >= ?
                    ORDER BY end_ts DESC LIMIT ?
                    """,
                    (cutoff, min(limit, 10)),
                ).fetchall()
            ]
            for w in worklogs:
                w["content"] = clip_text(w["content"], 450)

            active_chats = [
                dict(r)
                for r in con.execute(
                    """
                    SELECT s.source_key, s.title, s.platform, s.source_type,
                           COUNT(m.id) AS recent_msgs,
                           MAX(m.time_cst) AS latest_time_cst
                    FROM messages m
                    JOIN sources s ON s.source_key = m.source_key
                    WHERE s.policy = 'cloud_allowed' AND m.ts >= ?
                    GROUP BY m.source_key
                    ORDER BY recent_msgs DESC
                    LIMIT ?
                    """,
                    (cutoff, limit),
                ).fetchall()
            ]
            return {
                "window_days": days,
                "reference_time_cst": dt.datetime.fromtimestamp(max_ts, CST).strftime("%Y-%m-%d %H:%M"),
                "recent_worklogs": worklogs,
                "active_chats": active_chats,
            }
        finally:
            con.close()

    def handle_request(self, req: dict[str, Any]) -> dict[str, Any] | None:
        req_id = req.get("id")
        method = req.get("method", "")
        params = req.get("params") or {}

        if method == "initialize":
            client_ver = params.get("protocolVersion") or "2024-11-05"
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": client_ver,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "memguard-rag", "version": "0.2.0"},
                },
            }
        if method.startswith("notifications/"):
            return None
        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}
        if method == "tools/call":
            name = params.get("name")
            arguments = params.get("arguments") or {}
            fn = self.dispatch.get(name)
            if not fn:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps({"error": f"Unknown tool: {name}"})}],
                        "isError": True,
                    },
                }
            try:
                res = fn(arguments)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(res, ensure_ascii=False, indent=2)}],
                        "isError": False,
                    },
                }
            except Exception as e:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps({"error": str(e)}, ensure_ascii=False)}],
                        "isError": True,
                    },
                }

        if req_id is None:
            return None
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }


TOOLS = [
    {
        "name": "kb_overview",
        "description": "Get layer breakdown, totals, vector index status, and lists of L1 profile docs and L2 project worklogs.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "search_memory",
        "description": "4-stage hybrid retrieval across L1-L3 (BM25 FTS5 + local GPU dense vector + RRF fusion + cross-encoder rerank). Enforces SQL policy isolation (`local_only` hard-blocked; `notice_only` opt-in) and dual-layer PII redaction.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Natural language query or keywords (CN/EN)"},
                "mode": {"type": "string", "enum": ["hybrid", "fts", "vector"], "description": "Retrieval mode (default: hybrid)"},
                "rerank": {"type": "boolean", "description": "Enable local cross-encoder reranking (default: true)"},
                "tiers": {"type": "array", "items": {"type": "string", "enum": ["L1", "L2", "L3", "L4"]}},
                "source_type": {"type": "string", "enum": ["life_doc", "worklog", "chat_dm", "chat_group"]},
                "person_or_session": {"type": "string"},
                "date_from": {"type": "string", "description": "YYYY-MM-DD"},
                "date_to": {"type": "string", "description": "YYYY-MM-DD"},
                "include_notices": {"type": "boolean", "description": "Include L4 notice_only sources (default: false)"},
                "limit": {"type": "integer"},
                "max_chars_per_hit": {"type": "integer"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "get_chunk",
        "description": "Read the full unclipped text of a chunk by chunk_id (respecting policy isolation and PII redaction).",
        "inputSchema": {
            "type": "object",
            "properties": {"chunk_id": {"type": "integer"}},
            "required": ["chunk_id"],
        },
    },
    {
        "name": "get_chat_context",
        "description": "Fetch surrounding raw messages before/after an anchor message ID or timestamp in a chat session.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "source_key": {"type": "string"},
                "around_msg_id": {"type": "integer"},
                "around_time": {"type": "string"},
                "before": {"type": "integer"},
                "after": {"type": "integer"},
            },
            "required": ["source_key"],
        },
    },
    {
        "name": "list_sources",
        "description": "List indexed documents, worklogs, and chat sessions with optional filtering and sorting.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "source_type": {"type": "string", "enum": ["life_doc", "worklog", "chat_dm", "chat_group"]},
                "query": {"type": "string"},
                "include_notices": {"type": "boolean"},
                "sort_by": {"type": "string", "enum": ["count", "recent"]},
                "limit": {"type": "integer"},
            },
        },
    },
    {
        "name": "get_member_aliases",
        "description": "Query historical nickname / group-card timelines grouped by stable sender_id.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "source_key": {"type": "string"},
                "sender_id": {"type": "string"},
                "query": {"type": "string"},
                "include_notices": {"type": "boolean"},
                "limit": {"type": "integer"},
            },
        },
    },
    {
        "name": "recent_activity",
        "description": "Summarize recent worklogs and most active chat sessions within the last N days.",
        "inputSchema": {
            "type": "object",
            "properties": {"days": {"type": "integer"}, "limit": {"type": "integer"}},
        },
    },
]


def serve_stdio(db_path: pathlib.Path | str, **kwargs):
    sys.stdin.reconfigure(encoding="utf-8", errors="replace")
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    server = MemGuardMCPServer(db_path, **kwargs)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            continue
        try:
            resp = server.handle_request(req)
            if resp is not None:
                sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                sys.stdout.flush()
        except Exception:
            sys.stderr.write(traceback.format_exc() + "\n")
            sys.stderr.flush()


def main():
    db = os.environ.get("MEMGUARD_DB_PATH", "data/memguard_kb.db")
    serve_stdio(db)


if __name__ == "__main__":
    main()
