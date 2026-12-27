"""Unified CLI for MemGuard-RAG (build, embed, query, serve, guard)."""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

from .embeddings import DEFAULT_EMBED_MODEL, DEFAULT_RERANK_MODEL, build_embeddings_for_db
from .guard import main as guard_main
from .ingest import build_from_manifest
from .mcp_server import MemGuardMCPServer, serve_stdio


def main(argv: list[str] | None = None):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(prog="memguard-rag", description="Local-first Personal RAG & Privacy Guardrails CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build", help="Build SQLite KB + FTS5 index from a dataset manifest.json")
    p_build.add_argument("--manifest", required=True, help="Path to manifest.json")
    p_build.add_argument("--db", required=True, help="Output SQLite DB path")
    p_build.add_argument("--with-embeddings", action="store_true", help="Also build local dense embeddings")
    p_build.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL)
    p_build.add_argument("--cache-dir", default=None)

    p_emb = sub.add_parser("embed", help="Build/update incremental dense embeddings in SQLite DB")
    p_emb.add_argument("--db", required=True)
    p_emb.add_argument("--model", default=DEFAULT_EMBED_MODEL)
    p_emb.add_argument("--cache-dir", default=None)
    p_emb.add_argument("--device", default=None)
    p_emb.add_argument("--batch-size", type=int, default=64)
    p_emb.add_argument("--force", action="store_true")

    p_q = sub.add_parser("query", help="Run a read-only search query against SQLite KB")
    p_q.add_argument("--db", required=True)
    p_q.add_argument("query")
    p_q.add_argument("--mode", choices=["hybrid", "fts", "vector"], default="hybrid")
    p_q.add_argument("--no-rerank", action="store_false", dest="rerank")
    p_q.set_defaults(rerank=True)
    p_q.add_argument("--tiers", nargs="*")
    p_q.add_argument("--type", dest="source_type")
    p_q.add_argument("--person", dest="person_or_session")
    p_q.add_argument("--from", dest="date_from")
    p_q.add_argument("--to", dest="date_to")
    p_q.add_argument("--notices", action="store_true", dest="include_notices")
    p_q.add_argument("--limit", type=int, default=8)
    p_q.add_argument("--cache-dir", default=None)

    p_srv = sub.add_parser("serve", help="Run read-only Stdio MCP server")
    p_srv.add_argument("--db", required=True)
    p_srv.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL)
    p_srv.add_argument("--rerank-model", default=DEFAULT_RERANK_MODEL)
    p_srv.add_argument("--cache-dir", default=None)

    sub.add_parser("guard", help="Run PreToolUse privacy guardrail hook (reads JSON from stdin)")

    args = ap.parse_args(argv)
    if args.cmd == "build":
        db_p = pathlib.Path(args.db)
        stats = build_from_manifest(
            pathlib.Path(args.manifest),
            db_p,
            preserve_embeddings_from=db_p if db_p.exists() else None,
        )
        print(json.dumps(stats, ensure_ascii=False, indent=2))
        if args.with_embeddings:
            estats = build_embeddings_for_db(
                db_p,
                model_name=args.embed_model,
                cache_dir=args.cache_dir,
                verbose=True,
            )
            print(json.dumps(estats, ensure_ascii=False, indent=2))
    elif args.cmd == "embed":
        estats = build_embeddings_for_db(
            pathlib.Path(args.db),
            model_name=args.model,
            cache_dir=args.cache_dir,
            device=args.device,
            batch_size=args.batch_size,
            force=args.force,
            verbose=True,
        )
        print(json.dumps(estats, ensure_ascii=False, indent=2))
    elif args.cmd == "query":
        srv = MemGuardMCPServer(args.db, cache_dir=args.cache_dir)
        out = srv.tool_search_memory(vars(args))
        print(json.dumps(out, ensure_ascii=False, indent=2))
    elif args.cmd == "serve":
        serve_stdio(
            args.db,
            embed_model=args.embed_model,
            rerank_model=args.rerank_model,
            cache_dir=args.cache_dir,
        )
    elif args.cmd == "guard":
        guard_main()


if __name__ == "__main__":
    main()
