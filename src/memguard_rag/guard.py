"""Configurable PreToolUse privacy guardrail for MemGuard-RAG.

Restricts access to protected MCP servers, sensitive directory prefixes, and
protected database/export keywords to allowlisted workspaces or conversations.
All other callers receive ``force_ask`` (or ``ask`` / ``deny`` if configured).

Configuration resolution order for CLI ``main()``:
1. ``--config <path>`` CLI argument
2. ``MEMGUARD_ACCESS_CONTROL`` environment variable
3. Safe built-in defaults (no hardcoded personal paths)
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import sys
import urllib.parse
from typing import Any

ENV_CONFIG_VAR = "MEMGUARD_ACCESS_CONTROL"

DEFAULT_CONFIG: dict[str, Any] = {
    "enabled": True,
    "default_decision": "force_ask",
    "allowed_workspaces": [],
    "allowed_conversations": [],
    "protected_mcp_servers": ["personal-kb", "memguard-rag"],
    "protected_path_prefixes": [],
    "protected_keywords": ["personal_kb.db", "memguard.db"],
}

_VALID_DECISIONS = ("force_ask", "ask", "deny")


def _unquote_deep(value: str, passes: int = 2) -> str:
    s = str(value or "")
    for _ in range(passes):
        nxt = urllib.parse.unquote(s)
        if nxt == s:
            break
        s = nxt
    return s


def _norm_path(path: str) -> str:
    """Normalize a POSIX or Windows path / ``file://`` URI for prefix comparisons."""
    s = _unquote_deep(path).strip().strip("\"'")
    if not s:
        return ""
    s = s.replace("\\", "/")
    # Strip file:// or file://localhost while preserving POSIX leading '/' and Windows 'x:/'
    s = re.sub(r"(?i)^file://(?:localhost)?/?(?=[a-z]:/)", "", s)
    s = re.sub(r"(?i)^file://(?:localhost)?(?=/)", "", s)
    s = re.sub(r"(?i)^file://", "", s)
    s = re.sub(r"/{2,}", "/", s)
    if len(s) > 1:
        s = s.rstrip("/")
    return s.lower()


def _normalize_arg_string(raw: str) -> str:
    """Normalize arbitrary tool argument / shell command text for anti-bypass inspection."""
    decoded = _unquote_deep(raw).replace("\\", "/").lower()
    decoded = re.sub(r"file://(?:localhost)?/?(?=[a-z]:/)", "", decoded)
    decoded = re.sub(r"file://(?:localhost)?(?=/)", "", decoded)
    decoded = re.sub(r"/{2,}", "/", decoded)
    return decoded


def _iter_strings(obj: Any):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _iter_strings(v)
    elif isinstance(obj, list):
        for item in obj:
            yield from _iter_strings(item)


def load_guard_config(config_path: str | pathlib.Path | None = None) -> dict[str, Any]:
    """Load guard configuration JSON merged onto ``DEFAULT_CONFIG``."""
    cfg = dict(DEFAULT_CONFIG)
    resolved: pathlib.Path | None = None
    if config_path is not None:
        resolved = pathlib.Path(config_path)
    else:
        env_path = os.environ.get(ENV_CONFIG_VAR, "").strip()
        if env_path:
            resolved = pathlib.Path(env_path)

    if resolved is not None and resolved.exists():
        with resolved.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict):
            cfg.update(data)
    return cfg


def _is_allowed_caller(payload: dict[str, Any], cfg: dict[str, Any]) -> bool:
    conv_id = str(payload.get("conversationId") or payload.get("session_id") or "").strip().lower()
    allowed_convs = {str(x).strip().lower() for x in (cfg.get("allowed_conversations") or []) if x}
    if conv_id and conv_id in allowed_convs:
        return True

    allowed_ws = [_norm_path(x) for x in (cfg.get("allowed_workspaces") or []) if x]
    ws_paths = list(payload.get("workspacePaths") or [])
    if not ws_paths and payload.get("cwd"):
        ws_paths = [payload["cwd"]]

    for wp in ws_paths:
        nwp = _norm_path(wp)
        if not nwp:
            continue
        for aw in allowed_ws:
            if not aw:
                continue
            if nwp == aw or nwp.startswith(aw + "/"):
                return True
    return False


def _match_sensitive_access(payload: dict[str, Any], cfg: dict[str, Any]) -> str | None:
    tool_call = payload.get("toolCall")
    if isinstance(tool_call, dict):
        tool_name = str(tool_call.get("name") or "").strip()
        args = tool_call.get("args") or {}
    else:
        tool_name = str(payload.get("tool_name") or "").strip()
        args = payload.get("tool_input") or {}

    tool_name_l = tool_name.lower()
    servers = {str(s).strip().lower() for s in (cfg.get("protected_mcp_servers") or []) if s}

    # 1. MCP tool calls (lazy call_mcp_tool / resource calls / direct eager mcp_<server>_*)
    if tool_name_l in ("call_mcp_tool", "read_resource", "list_resources"):
        if isinstance(args, dict):
            srv = str(args.get("ServerName") or args.get("serverName") or "").strip().lower()
            if srv in servers:
                return f"attempted call to protected MCP server `{srv}`"

    for srv in servers:
        if tool_name_l.startswith(f"mcp_{srv}_"):
            return f"attempted call to protected MCP tool `{tool_name}`"

    # 2. Direct file / shell command anti-bypass inspection
    prefixes = [_norm_path(p) for p in (cfg.get("protected_path_prefixes") or []) if p]
    keywords = [str(k).strip().lower() for k in (cfg.get("protected_keywords") or []) if k]

    prefix_patterns = [
        (
            p,
            re.compile(
                (r"(?<![a-z0-9_.-])" if re.match(r"^[a-z]:/", p) else r"(?<![a-z0-9_./-])")
                + re.escape(p)
                + r"(?:$|[/\s\"'`,;)|&>\]}?#])",
                re.IGNORECASE,
            ),
        )
        for p in prefixes
        if p
    ]

    for s in _iter_strings(args):
        decoded = _normalize_arg_string(s)
        for p, pat in prefix_patterns:
            if pat.search(decoded):
                return f"attempted direct access to protected path `{p}`"
        for kw in keywords:
            if kw and kw in decoded:
                return f"attempted direct access to protected keyword `{kw}`"

    return None


def evaluate_hook(payload: dict[str, Any], cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Evaluate a PreToolUse hook payload against ``cfg`` and return a decision dict."""
    merged = dict(DEFAULT_CONFIG)
    if isinstance(cfg, dict):
        merged.update(cfg)

    if not merged.get("enabled", True):
        return {"decision": "allow"}

    if not isinstance(payload, dict):
        return {"decision": "allow"}

    hit = _match_sensitive_access(payload, merged)
    if not hit:
        return {"decision": "allow"}

    if _is_allowed_caller(payload, merged):
        return {"decision": "allow"}

    decision = str(merged.get("default_decision") or "force_ask").strip()
    if decision not in _VALID_DECISIONS:
        decision = "force_ask"

    ws_list = ", ".join(str(x) for x in (payload.get("workspacePaths") or [])) or "(no workspace)"
    allowed_label = ", ".join(str(x) for x in (merged.get("allowed_workspaces") or [])) or "(none)"
    reason = (
        f"[MemGuard] Workspace {ws_list} is not in the allowlist ({allowed_label}): {hit}. "
        f"Manual confirmation required."
    )
    return {"decision": decision, "reason": reason}


def _emit(obj: dict[str, Any]) -> None:
    raw = (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")
    if hasattr(sys.stdout, "buffer"):
        sys.stdout.buffer.write(raw)
        sys.stdout.buffer.flush()
    else:
        sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
        sys.stdout.flush()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MemGuard-RAG PreToolUse privacy guardrail")
    parser.add_argument(
        "--config",
        default=None,
        help=f"Path to access_control.json (overrides {ENV_CONFIG_VAR})",
    )
    args = parser.parse_args(argv)

    if hasattr(sys.stdin, "buffer"):
        raw = sys.stdin.buffer.read().decode("utf-8", errors="replace").strip()
    else:
        raw = sys.stdin.read().strip()

    if not raw:
        _emit({"decision": "allow"})
        return 0

    try:
        payload = json.loads(raw)
        cfg = load_guard_config(args.config)
    except Exception:
        # Invalid JSON or unreadable config: fail open cleanly per hook contract
        _emit({"decision": "allow"})
        return 0

    result = evaluate_hook(payload, cfg)
    _emit(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
