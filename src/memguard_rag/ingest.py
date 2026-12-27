"""Clean 4-layer knowledge base ingestion builder for MemGuard-RAG.

Builds an atomic, self-contained SQLite + FTS5 knowledge base from a manifest (JSON or YAML):
- L1 (life_doc):     Markdown files chunked by heading (# / ## / ###) with paragraph overflow splitting
- L2 (worklog):      Project WORKLOG / PROGRESS Markdown files chunked by heading with date hints
- L3 (chat_dm / chat_group): Chat JSON streams segmented by inactivity gap (default 30 min) or max msgs (60)
- L4 (notice_only):  Announcement / notice groups isolated via policy='notice_only'

Policy handling:
- ``excluded`` sources are skipped completely and never enter the DB.
- ``local_only`` sources ARE stored with ``policy='local_only'`` so SQL-level policy isolation
  can be strictly enforced and audited at query time.
- Dual-layer PII redaction runs mandatorily at ingest time on titles, contents, sender names,
  participants, and alias timelines.
- When ``preserve_embeddings_from`` points to an existing DB, previously computed vectors in
  ``chunk_embeddings`` are carried over automatically by ``(model, content_hash)``.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import pathlib
import re
import sqlite3
import time
from typing import Any

import yaml

from .pii import redact_pii
from .schema import (
    BUILD_PRAGMAS_SQL,
    EMBEDDING_SCHEMA_SQL,
    INDEX_SQL,
    SCHEMA_SQL,
    SCHEMA_VERSION,
    compute_chunk_hash,
)
from .tokenizer import tokenize_for_fts

DEFAULT_TIER_WEIGHTS: dict[str, float] = {
    "L1_life_doc": 3.0,
    "L2_worklog": 2.5,
    "L3_chat_dm": 1.2,
    "L3_chat_group": 1.0,
    "L4_notice": 0.6,
}

DATE_RE = re.compile(r"(20\d{2})[-/.年](\d{1,2})[-/.月](\d{1,2})")


def _tz(offset_hours: int = 8) -> dt.timezone:
    return dt.timezone(dt.timedelta(hours=offset_hours))


def fmt_ts(ts: int | None, *, full: bool = True, tz: dt.timezone | None = None) -> str | None:
    if not ts or ts <= 0:
        return None
    tzinfo = tz or _tz(8)
    try:
        fmt = "%Y-%m-%d %H:%M:%S" if full else "%Y-%m-%d %H:%M"
        return dt.datetime.fromtimestamp(int(ts), tzinfo).strftime(fmt)
    except Exception:
        return None


def parse_date_hint(text: str, tz: dt.timezone | None = None) -> int | None:
    """Extract a YYYY-MM-DD / YYYY年M月D日 date hint as a Unix timestamp (noon local time)."""
    if not text:
        return None
    m = DATE_RE.search(text)
    if not m:
        return None
    tzinfo = tz or _tz(8)
    try:
        d = dt.datetime(int(m.group(1)), int(m.group(2)), int(m.group(3)), 12, 0, tzinfo=tzinfo)
        return int(d.timestamp())
    except ValueError:
        return None


def _parse_msg_ts(raw_msg: dict[str, Any], tz: dt.timezone) -> int:
    raw_ts = raw_msg.get("ts")
    if raw_ts is not None and raw_ts != "":
        val = int(float(raw_ts))
        if val > 10**12:  # milliseconds -> seconds
            val //= 1000
        return val

    for key in ("time_cst", "time", "timestamp", "datetime"):
        s = raw_msg.get(key)
        if not s:
            continue
        text = str(s).strip()
        try:
            iso = text.replace("Z", "+00:00")
            parsed = dt.datetime.fromisoformat(iso)
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=tz)
            return int(parsed.timestamp())
        except ValueError:
            pass
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y/%m/%d %H:%M:%S", "%Y-%m-%d"):
            try:
                parsed = dt.datetime.strptime(text, fmt).replace(tzinfo=tz)
                return int(parsed.timestamp())
            except ValueError:
                continue
    return 0


def split_markdown_sections(text: str, max_chars: int = 2200) -> list[tuple[str, str]]:
    """Split Markdown by #/##/### headings, further splitting oversized sections by paragraph."""
    lines = text.splitlines()
    sections: list[tuple[str, list[str]]] = []
    cur_heading = "Overview"
    cur_lines: list[str] = []

    for line in lines:
        if re.match(r"^#{1,3}\s+", line):
            if cur_lines and any(ln.strip() for ln in cur_lines):
                sections.append((cur_heading, cur_lines))
            cur_heading = line.lstrip("#").strip()
            cur_lines = [line]
        else:
            cur_lines.append(line)

    if cur_lines and any(ln.strip() for ln in cur_lines):
        sections.append((cur_heading, cur_lines))

    chunks: list[tuple[str, str]] = []
    for heading, slines in sections:
        body = "\n".join(slines).strip()
        if not body:
            continue
        if len(body) <= max_chars:
            chunks.append((heading, body))
        else:
            paras = re.split(r"\n\s*\n", body)
            buf = ""
            part = 1
            for para in paras:
                if buf and len(buf) + len(para) + 2 > max_chars:
                    chunks.append((f"{heading} (part {part})", buf.strip()))
                    buf = para
                    part += 1
                else:
                    buf = f"{buf}\n\n{para}" if buf else para
            if buf.strip():
                suffix = f" (part {part})" if part > 1 else ""
                chunks.append((f"{heading}{suffix}", buf.strip()))
    return chunks


def _insert_chunk(
    con: sqlite3.Connection,
    *,
    source_key: str,
    source_type: str,
    tier: str,
    policy: str,
    weight: float,
    title: str,
    start_ts: int | None,
    end_ts: int | None,
    time_range_cst: str | None,
    participants: str,
    msg_start_id: int | None,
    msg_end_id: int | None,
    item_count: int,
    content: str,
) -> int:
    clean_title = redact_pii(title)
    clean_content = redact_pii(content)
    clean_participants = redact_pii(participants)
    chash = compute_chunk_hash(
        clean_title,
        clean_content,
        time_range_cst=time_range_cst,
        participants=clean_participants,
    )

    cur = con.execute(
        """
        INSERT INTO chunks(
            source_key, source_type, tier, policy, weight, title,
            start_ts, end_ts, time_range_cst, participants,
            msg_start_id, msg_end_id, item_count, content, content_hash
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            source_key,
            source_type,
            tier,
            policy,
            weight,
            clean_title,
            start_ts,
            end_ts,
            time_range_cst,
            clean_participants,
            msg_start_id,
            msg_end_id,
            item_count,
            clean_content,
            chash,
        ),
    )
    cid = int(cur.lastrowid)
    con.execute(
        "INSERT INTO chunks_fts(rowid, title_tokens, body_tokens, participants_tokens) VALUES (?, ?, ?, ?)",
        (
            cid,
            tokenize_for_fts(clean_title),
            tokenize_for_fts(clean_content),
            tokenize_for_fts(clean_participants),
        ),
    )
    return cid


def _record_alias(
    alias_map: dict[tuple[str, str, str, str], list[Any]],
    source_key: str,
    sender_id: str,
    alias: str | None,
    alias_source: str,
    ts: int | None,
) -> None:
    if not sender_id or not alias:
        return
    clean = redact_pii(str(alias).strip())
    if not clean or clean == "0":
        return
    key = (source_key, str(sender_id), clean, alias_source)
    state = alias_map.get(key)
    if state is None:
        alias_map[key] = [1 if ts is not None else 0, ts, ts]
        return
    if ts is not None:
        state[0] += 1
        if state[1] is None or ts < state[1]:
            state[1] = ts
        if state[2] is None or ts > state[2]:
            state[2] = ts


def _flush_aliases(
    con: sqlite3.Connection,
    alias_map: dict[tuple[str, str, str, str], list[Any]],
    tz: dt.timezone,
) -> None:
    if not alias_map:
        return
    rows = [
        (
            skey,
            sid,
            alias,
            asrc,
            cnt,
            fts,
            lts,
            fmt_ts(fts, full=False, tz=tz),
            fmt_ts(lts, full=False, tz=tz),
        )
        for (skey, sid, alias, asrc), (cnt, fts, lts) in alias_map.items()
    ]
    con.executemany(
        """
        INSERT OR REPLACE INTO member_aliases(
            source_key, sender_id, alias, alias_source, msg_count,
            first_ts, last_ts, first_time_cst, last_time_cst
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )


_CHAT_NOISE_TAG_RE = re.compile(
    r"\[(?:图片|表情(?:\s+[^\]]*)?|语音|视频|通话|音视频通话|位置|红包|转账|回复|消息\s+type=\d+|其他|文件|卡片|合并转发)\]"
)


def _msg_substantive_len(txt: str) -> int:
    s = (txt or "").strip()
    if not s or s.startswith("[系统]"):
        return 0
    cleaned = _CHAT_NOISE_TAG_RE.sub("", s)
    cleaned = re.sub(r"\s+", "", cleaned)
    return len(cleaned)


def _flush_chat_segment(
    con: sqlite3.Connection,
    seg: list[tuple[int, int, str, str, str]],
    *,
    source_key: str,
    source_type: str,
    tier: str,
    policy: str,
    weight: float,
    session_title: str,
    tz: dt.timezone,
) -> int:
    if not seg:
        return 0
    non_sys = [item for item in seg if not (item[4] or "").strip().startswith("[系统]")]
    if not non_sys or sum(_msg_substantive_len(item[4]) for item in non_sys) == 0:
        return 0

    start_id, start_ts = seg[0][0], seg[0][1]
    end_id, end_ts = seg[-1][0], seg[-1][1]
    start_str = fmt_ts(start_ts, full=False, tz=tz) or ""
    end_str = fmt_ts(end_ts, full=False, tz=tz) or ""
    if start_str[:10] == end_str[:10] and len(end_str) >= 16:
        trange = f"{start_str} ~ {end_str[11:16]}"
    else:
        trange = f"{start_str} ~ {end_str}"

    participants_ordered: list[str] = []
    for _, _, _, sname, _ in non_sys:
        if sname not in participants_ordered:
            participants_ordered.append(sname)
    participants = ", ".join(participants_ordered[:12])

    lines: list[str] = []
    for _, _, tcst, sname, txt in non_sys:
        hhmm = tcst[11:16] if len(tcst) >= 16 else tcst
        clean_line = txt.replace("\r\n", "\n").replace("\n", " / ")
        lines.append(f"[{hhmm}] {sname}: {clean_line}")
    content = "\n".join(lines)

    _insert_chunk(
        con,
        source_key=source_key,
        source_type=source_type,
        tier=tier,
        policy=policy,
        weight=weight,
        title=session_title,
        start_ts=start_ts,
        end_ts=end_ts,
        time_range_cst=trange,
        participants=participants,
        msg_start_id=start_id,
        msg_end_id=end_id,
        item_count=len(non_sys),
        content=content,
    )
    return 1


def _resolve_path(raw_path: str | pathlib.Path, base_dir: pathlib.Path) -> pathlib.Path:
    p = pathlib.Path(raw_path)
    if p.is_absolute():
        return p
    return (base_dir / p).resolve()


def _default_weight(source_type: str, tier: str, policy: str, weights: dict[str, float]) -> float:
    if policy == "notice_only" or tier == "L4":
        return float(weights.get("L4_notice", weights.get("L4", DEFAULT_TIER_WEIGHTS["L4_notice"])))
    if source_type == "life_doc" or tier == "L1":
        return float(
            weights.get(
                "L1_life_doc",
                weights.get("L1_life", weights.get("L1", DEFAULT_TIER_WEIGHTS["L1_life_doc"])),
            )
        )
    if source_type == "worklog" or tier == "L2":
        return float(weights.get("L2_worklog", weights.get("L2", DEFAULT_TIER_WEIGHTS["L2_worklog"])))
    if source_type == "chat_dm":
        return float(weights.get("L3_chat_dm", DEFAULT_TIER_WEIGHTS["L3_chat_dm"]))
    return float(weights.get("L3_chat_group", DEFAULT_TIER_WEIGHTS["L3_chat_group"]))


def _default_tier(source_type: str, policy: str) -> str:
    if policy == "notice_only":
        return "L4"
    if source_type == "life_doc":
        return "L1"
    if source_type == "worklog":
        return "L2"
    return "L3"


def _load_manifest(manifest_path: pathlib.Path) -> dict[str, Any]:
    raw = manifest_path.read_text(encoding="utf-8")
    if manifest_path.suffix.lower() == ".json":
        data = json.loads(raw)
    else:
        data = yaml.safe_load(raw)
    if not isinstance(data, dict):
        raise ValueError(f"Manifest must decode to a mapping/object: {manifest_path}")
    return data


def _collect_sources(manifest: dict[str, Any], base_dir: pathlib.Path) -> list[dict[str, Any]]:
    """Normalize both unified ``sources`` manifests and layered manifests into one list."""
    overrides: dict[str, str] = dict(manifest.get("manual_overrides") or {})
    collected: list[dict[str, Any]] = []

    def add_item(item: dict[str, Any], default_type: str | None = None) -> None:
        entry = dict(item)
        stype = str(entry.get("source_type") or entry.get("type") or default_type or "").strip()
        if not stype:
            raise ValueError(f"Manifest source missing source_type/type: {entry}")
        entry["source_type"] = stype

        skey = str(entry.get("source_key") or entry.get("id") or "").strip()
        if not skey:
            raw_p = entry.get("path") or entry.get("file") or entry.get("file_path") or ""
            stem = pathlib.Path(str(raw_p)).stem if raw_p else f"src_{len(collected) + 1}"
            skey = f"{stype}:{stem}"
        entry["source_key"] = skey

        if skey in overrides:
            entry["policy"] = overrides[skey]
        elif not entry.get("policy"):
            entry["policy"] = "cloud_allowed"

        collected.append(entry)

    for item in manifest.get("sources") or []:
        add_item(item)

    for item in manifest.get("life_docs") or []:
        add_item(item, default_type="life_doc")

    for item in manifest.get("worklogs") or []:
        add_item(item, default_type="worklog")

    for root_spec in manifest.get("worklog_roots") or []:
        root = _resolve_path(root_spec["root"], base_dir)
        excluded_dirs = {str(d).lower() for d in (root_spec.get("exclude_dirs") or [])}
        if not root.exists():
            continue
        for child in sorted(root.iterdir()):
            if not child.is_dir() or child.name.lower() in excluded_dirs:
                continue
            for fname in ("WORKLOG.md", "PROGRESS.md"):
                fp = child / fname
                if not fp.exists():
                    continue
                skey = f"worklog:{root.name}/{child.name}/{fname}"
                add_item(
                    {
                        "source_key": skey,
                        "source_type": "worklog",
                        "platform": "worklog",
                        "tier": "L2",
                        "policy": overrides.get(skey, "cloud_allowed"),
                        "title": f"[{root.name}/{child.name}] {fname}",
                        "path": str(fp),
                    }
                )

    for key, fallback_type in (
        ("chats", "chat_group"),
        ("chat_sessions", "chat_group"),
        ("chat_dm", "chat_dm"),
        ("chat_groups", "chat_group"),
    ):
        for item in manifest.get(key) or []:
            add_item(item, default_type=fallback_type)

    return collected


def _ingest_markdown_source(
    con: sqlite3.Connection,
    entry: dict[str, Any],
    *,
    base_dir: pathlib.Path,
    weights: dict[str, float],
    max_doc_chars: int,
    tz: dt.timezone,
) -> int:
    source_key = entry["source_key"]
    source_type = entry["source_type"]
    policy = str(entry.get("policy") or "cloud_allowed")
    tier = str(entry.get("tier") or _default_tier(source_type, policy))
    weight = float(entry.get("weight") or _default_weight(source_type, tier, policy, weights))
    platform = str(entry.get("platform") or ("life" if source_type == "life_doc" else "worklog"))

    raw_path = entry.get("path") or entry.get("file") or entry.get("file_path")
    if raw_path:
        fp = _resolve_path(raw_path, base_dir)
        if not fp.exists():
            raise FileNotFoundError(f"Markdown source file not found: {fp}")
        text = fp.read_text(encoding="utf-8", errors="replace")
        mtime = int(fp.stat().st_mtime)
        file_path_str = str(raw_path)
        base_title = str(entry.get("title") or fp.stem)
    else:
        text = str(entry.get("content") or "")
        mtime = int(entry.get("ts") or time.time())
        file_path_str = None
        base_title = str(entry.get("title") or source_key)

    clean_source_title = redact_pii(base_title)
    sections = split_markdown_sections(text, max_chars=max_doc_chars)
    ts_list: list[int] = []

    for heading, body in sections:
        ts_hint = (
            parse_date_hint(heading, tz=tz)
            or parse_date_hint(base_title, tz=tz)
            or parse_date_hint(body[:200], tz=tz)
            or mtime
        )
        ts_list.append(ts_hint)
        _insert_chunk(
            con,
            source_key=source_key,
            source_type=source_type,
            tier=tier,
            policy=policy,
            weight=weight,
            title=f"{base_title} · {heading}",
            start_ts=ts_hint,
            end_ts=ts_hint,
            time_range_cst=fmt_ts(ts_hint, full=False, tz=tz),
            participants=file_path_str or source_key,
            msg_start_id=None,
            msg_end_id=None,
            item_count=body.count("\n") + 1,
            content=body,
        )

    first_ts = min(ts_list) if ts_list else mtime
    last_ts = max(ts_list) if ts_list else mtime
    con.execute(
        """
        INSERT INTO sources(
            source_key, source_type, platform, tier, policy, weight,
            title, file_path, item_count, first_ts, last_ts, first_time_cst, last_time_cst
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            source_key,
            source_type,
            platform,
            tier,
            policy,
            weight,
            clean_source_title,
            file_path_str,
            len(sections),
            first_ts,
            last_ts,
            fmt_ts(first_ts, full=False, tz=tz),
            fmt_ts(last_ts, full=False, tz=tz),
        ),
    )
    return len(sections)


def _ingest_chat_source(
    con: sqlite3.Connection,
    entry: dict[str, Any],
    *,
    base_dir: pathlib.Path,
    weights: dict[str, float],
    gap_sec: int,
    max_seg_msgs: int,
    tz: dt.timezone,
    alias_map: dict[tuple[str, str, str, str], list[Any]],
) -> tuple[int, int]:
    raw_path = entry.get("path") or entry.get("file") or entry.get("file_path")
    payload_obj: dict[str, Any] = {}
    messages_raw: list[dict[str, Any]]

    if raw_path:
        fp = _resolve_path(raw_path, base_dir)
        if not fp.exists():
            raise FileNotFoundError(f"Chat JSON file not found: {fp}")
        loaded = json.loads(fp.read_text(encoding="utf-8"))
        if isinstance(loaded, list):
            messages_raw = loaded
        elif isinstance(loaded, dict):
            payload_obj = loaded
            messages_raw = list(loaded.get("messages") or [])
        else:
            raise ValueError(f"Unsupported chat JSON root in {fp}")
        file_path_str: str | None = str(raw_path)
    else:
        messages_raw = list(entry.get("messages") or [])
        file_path_str = None

    source_key = str(entry.get("source_key") or payload_obj.get("source_key") or "")
    source_type = str(entry.get("source_type") or payload_obj.get("source_type") or "chat_group")
    policy = str(entry.get("policy") or payload_obj.get("policy") or "cloud_allowed")
    tier = str(entry.get("tier") or payload_obj.get("tier") or _default_tier(source_type, policy))
    weight = float(
        entry.get("weight")
        or payload_obj.get("weight")
        or _default_weight(source_type, tier, policy, weights)
    )
    platform = str(entry.get("platform") or payload_obj.get("platform") or "chat")
    session_title = redact_pii(
        str(entry.get("title") or payload_obj.get("title") or source_key)
    )

    # Normalize and chronologically sort messages
    normalized_msgs: list[tuple[int, int, dict[str, Any]]] = []
    for idx, msg in enumerate(messages_raw):
        if not isinstance(msg, dict):
            continue
        ts = _parse_msg_ts(msg, tz)
        normalized_msgs.append((ts, idx, msg))
    normalized_msgs.sort(key=lambda x: (x[0], x[1]))

    # Collect optional static profile metadata (remark / nick)
    profiles: dict[str, tuple[str, str]] = {}
    for prof_container in (
        payload_obj.get("profiles"),
        payload_obj.get("member_profiles"),
        entry.get("profiles"),
        entry.get("member_profiles"),
    ):
        if isinstance(prof_container, dict):
            for sid, info in prof_container.items():
                if isinstance(info, dict):
                    rm = str(info.get("remark") or info.get("profile_remark") or "").strip()
                    nk = str(info.get("nick") or info.get("profile_nick") or "").strip()
                    profiles[str(sid)] = (rm, nk)
    for members_list in (payload_obj.get("members"), entry.get("members")):
        if isinstance(members_list, list):
            for mem in members_list:
                if isinstance(mem, dict) and mem.get("sender_id"):
                    sid = str(mem["sender_id"])
                    rm = str(mem.get("remark") or mem.get("profile_remark") or "").strip()
                    nk = str(mem.get("nick") or mem.get("profile_nick") or "").strip()
                    profiles[sid] = (rm, nk)

    seg: list[tuple[int, int, str, str, str]] = []
    last_ts: int | None = None
    first_ts: int | None = None
    end_ts: int | None = None
    msg_cnt = 0
    chunk_cnt = 0
    seen_senders: set[str] = set()

    for ts, _idx, msg in normalized_msgs:
        raw_text = str(msg.get("text") if msg.get("text") is not None else (msg.get("content") or ""))
        txt = redact_pii(raw_text)
        if not txt:
            continue

        is_me = 1 if bool(msg.get("is_me", False)) else 0
        sender_id = str(msg.get("sender_id") or msg.get("uid") or msg.get("user_id") or "").strip()
        raw_sname = (
            msg.get("sender_name")
            or msg.get("sender")
            or msg.get("display_name")
            or msg.get("group_card")
            or msg.get("card")
            or msg.get("nick")
            or ("Me" if is_me else (sender_id or "Unknown"))
        )
        sname = redact_pii(str(raw_sname).strip() or "Unknown")
        kind = str(msg.get("kind") or "text")
        tcst = fmt_ts(ts, full=True, tz=tz) or ""

        if sender_id:
            seen_senders.add(sender_id)
            card_val = msg.get("group_card") or msg.get("card")
            nick_val = msg.get("nick") or msg.get("nickname")
            explicit_src = msg.get("alias_source")
            if card_val:
                _record_alias(alias_map, source_key, sender_id, str(card_val), "group_card", ts)
            if nick_val:
                _record_alias(alias_map, source_key, sender_id, str(nick_val), "nick", ts)
            if explicit_src:
                _record_alias(alias_map, source_key, sender_id, sname, str(explicit_src), ts)
            elif not card_val and not nick_val and not is_me:
                _record_alias(alias_map, source_key, sender_id, sname, "chat_display", ts)

        cur = con.execute(
            """
            INSERT INTO messages(
                source_key, platform, ts, time_cst, sender_name, sender_id, is_me, kind, text
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (source_key, platform, ts, tcst, sname, sender_id, is_me, kind, txt),
        )
        mid = int(cur.lastrowid)
        msg_cnt += 1
        if first_ts is None:
            first_ts = ts
        end_ts = ts

        if seg and last_ts is not None and ((ts - last_ts) > gap_sec or len(seg) >= max_seg_msgs):
            chunk_cnt += _flush_chat_segment(
                con,
                seg,
                source_key=source_key,
                source_type=source_type,
                tier=tier,
                policy=policy,
                weight=weight,
                session_title=session_title,
                tz=tz,
            )
            seg = []
        seg.append((mid, ts, tcst, sname, txt))
        last_ts = ts

    if seg:
        chunk_cnt += _flush_chat_segment(
            con,
            seg,
            source_key=source_key,
            source_type=source_type,
            tier=tier,
            policy=policy,
            weight=weight,
            session_title=session_title,
            tz=tz,
        )

    for sid in seen_senders | set(profiles.keys()):
        if sid in profiles:
            rm, nk = profiles[sid]
            _record_alias(alias_map, source_key, sid, rm, "profile_remark", None)
            _record_alias(alias_map, source_key, sid, nk, "profile_nick", None)

    con.execute(
        """
        INSERT INTO sources(
            source_key, source_type, platform, tier, policy, weight,
            title, file_path, item_count, first_ts, last_ts, first_time_cst, last_time_cst
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            source_key,
            source_type,
            platform,
            tier,
            policy,
            weight,
            session_title,
            file_path_str,
            msg_cnt,
            first_ts,
            end_ts,
            fmt_ts(first_ts, full=False, tz=tz),
            fmt_ts(end_ts, full=False, tz=tz),
        ),
    )
    return msg_cnt, chunk_cnt


def _carry_over_embeddings(
    new_con: sqlite3.Connection,
    prev_db_path: pathlib.Path,
) -> int:
    """Carry over cached embeddings from ``prev_db_path`` matching ``(model, content_hash)``."""
    if not prev_db_path.exists():
        return 0
    prev_uri = f"file:{prev_db_path.resolve().as_posix()}?mode=ro"
    pcon = sqlite3.connect(prev_uri, uri=True, timeout=5.0)
    try:
        has_tbl = pcon.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='chunk_embeddings'"
        ).fetchone()
        if not has_tbl:
            return 0

        cols = {row[1] for row in pcon.execute("PRAGMA table_info(chunk_embeddings)").fetchall()}
        vec_col = "vec" if "vec" in cols else ("vector" if "vector" in cols else None)
        if not vec_col or not {"model", "dim", "content_hash"}.issubset(cols):
            return 0

        dtype_expr = "dtype" if "dtype" in cols else "'float16'"
        select_sql = f"SELECT model, content_hash, dim, {dtype_expr}, {vec_col} FROM chunk_embeddings"

        # Map content_hash -> (model, dim, dtype, vec)
        by_hash: dict[str, tuple[str, int, str, bytes]] = {}
        for model, chash, dim, dtype, vec in pcon.execute(select_sql):
            if not chash or vec is None:
                continue
            by_hash[str(chash)] = (
                str(model),
                int(dim),
                str(dtype or "float16"),
                bytes(vec),
            )
    finally:
        pcon.close()

    if not by_hash:
        return 0

    to_insert: list[tuple[int, str, str, int, str, bytes]] = []
    for cid, chash in new_con.execute("SELECT chunk_id, content_hash FROM chunks"):
        hit = by_hash.get(chash)
        if not hit:
            continue
        model, dim, dtype, vec = hit
        to_insert.append((int(cid), chash, model, dim, dtype, vec))

    if not to_insert:
        return 0

    new_con.executemany(
        """
        INSERT OR REPLACE INTO chunk_embeddings(
            chunk_id, content_hash, model, dim, dtype, vec
        ) VALUES (?, ?, ?, ?, ?, ?)
        """,
        to_insert,
    )
    return len(to_insert)


def build_from_manifest(
    manifest_path: str | pathlib.Path,
    db_path: str | pathlib.Path,
    preserve_embeddings_from: str | pathlib.Path | None = None,
) -> dict[str, Any]:
    """Build a MemGuard-RAG SQLite database atomically from a JSON/YAML manifest.

    Args:
        manifest_path: Path to manifest JSON or YAML describing L1-L4 sources.
        db_path: Target SQLite database file path.
        preserve_embeddings_from: Optional existing SQLite DB path to carry over
            ``chunk_embeddings`` rows matched by ``(model, content_hash)``.

    Returns:
        Summary dictionary with build statistics (sources, messages, chunks,
        preserved_embeddings, skipped_excluded, by_policy, elapsed_sec).
    """
    t0 = time.time()
    mpath = pathlib.Path(manifest_path).resolve()
    target_db = pathlib.Path(db_path).resolve()
    target_db.parent.mkdir(parents=True, exist_ok=True)
    tmp_db = target_db.with_name(f"{target_db.stem}.building.{os.getpid()}.db")
    if tmp_db.exists():
        tmp_db.unlink()

    manifest = _load_manifest(mpath)
    defaults = manifest.get("defaults") or {}
    weights = dict(DEFAULT_TIER_WEIGHTS)
    weights.update(manifest.get("tier_weights") or {})

    gap_sec = int(defaults.get("segment_gap_minutes", 30)) * 60
    max_seg_msgs = int(defaults.get("max_segment_messages", 60))
    max_doc_chars = int(defaults.get("max_doc_chunk_chars", 2200))
    tz = _tz(int(defaults.get("timezone_offset_hours", 8)))

    sources_list = _collect_sources(manifest, mpath.parent)

    con = sqlite3.connect(tmp_db)
    try:
        con.executescript(BUILD_PRAGMAS_SQL)
        con.executescript(SCHEMA_SQL)
        con.executescript(EMBEDDING_SCHEMA_SQL)

        alias_map: dict[tuple[str, str, str, str], list[Any]] = {}
        skipped_excluded = 0

        for entry in sources_list:
            policy = str(entry.get("policy") or "cloud_allowed").strip()
            if policy == "excluded":
                skipped_excluded += 1
                continue

            stype = entry["source_type"]
            if stype in ("life_doc", "worklog"):
                _ingest_markdown_source(
                    con,
                    entry,
                    base_dir=mpath.parent,
                    weights=weights,
                    max_doc_chars=max_doc_chars,
                    tz=tz,
                )
            elif stype in ("chat_dm", "chat_group"):
                _ingest_chat_source(
                    con,
                    entry,
                    base_dir=mpath.parent,
                    weights=weights,
                    gap_sec=gap_sec,
                    max_seg_msgs=max_seg_msgs,
                    tz=tz,
                    alias_map=alias_map,
                )
            else:
                raise ValueError(f"Unsupported source_type: {stype!r}")

        _flush_aliases(con, alias_map, tz)

        preserved_embeddings = 0
        if preserve_embeddings_from is not None:
            preserved_embeddings = _carry_over_embeddings(con, pathlib.Path(preserve_embeddings_from))

        con.executescript(INDEX_SQL)
        con.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('optimize')")

        total_sources = int(con.execute("SELECT COUNT(*) FROM sources").fetchone()[0])
        total_messages = int(con.execute("SELECT COUNT(*) FROM messages").fetchone()[0])
        total_chunks = int(con.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
        by_policy = {
            row[0]: int(row[1])
            for row in con.execute("SELECT policy, COUNT(*) FROM chunks GROUP BY policy").fetchall()
        }
        by_tier = {
            row[0]: int(row[1])
            for row in con.execute("SELECT tier, COUNT(*) FROM chunks GROUP BY tier").fetchall()
        }

        now_str = dt.datetime.now(tz).strftime("%Y-%m-%d %H:%M:%S")
        meta_rows = [
            ("schema_version", SCHEMA_VERSION),
            ("built_at_cst", now_str),
            ("total_sources", str(total_sources)),
            ("total_messages", str(total_messages)),
            ("total_chunks", str(total_chunks)),
            ("skipped_excluded", str(skipped_excluded)),
            ("preserved_embeddings", str(preserved_embeddings)),
            ("by_policy", json.dumps(by_policy, ensure_ascii=False)),
            ("by_tier", json.dumps(by_tier, ensure_ascii=False)),
        ]
        con.executemany("INSERT OR REPLACE INTO kb_meta(key, value) VALUES (?, ?)", meta_rows)
        con.commit()
        con.execute("PRAGMA journal_mode = DELETE;")
        con.close()

        os.replace(tmp_db, target_db)
    except Exception:
        try:
            con.close()
        except Exception:
            pass
        if tmp_db.exists():
            try:
                tmp_db.unlink()
            except OSError:
                pass
        raise

    return {
        "db_path": str(target_db),
        "total_sources": total_sources,
        "total_messages": total_messages,
        "total_chunks": total_chunks,
        "sources": total_sources,
        "messages": total_messages,
        "chunks": total_chunks,
        "skipped_excluded": skipped_excluded,
        "preserved_embeddings": preserved_embeddings,
        "by_policy": by_policy,
        "by_tier": by_tier,
        "elapsed_sec": round(time.time() - t0, 3),
    }
