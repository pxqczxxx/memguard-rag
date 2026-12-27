"""Comprehensive unit & CLI tests for PreToolUse privacy guardrail (memguard_rag.guard)."""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys

import pytest

from memguard_rag.guard import ENV_CONFIG_VAR, evaluate_hook, load_guard_config

BASE_CFG = {
    "enabled": True,
    "default_decision": "force_ask",
    "allowed_workspaces": [
        "/path/to/personal-workspace",
        r"D:\workspace\allowed-kb",
    ],
    "allowed_conversations": [
        "11111111-2222-4333-8444-555555555555",
    ],
    "protected_mcp_servers": ["personal-kb", "memguard-rag"],
    "protected_path_prefixes": [
        "/path/to/private",
        r"D:\secure\vault",
    ],
    "protected_keywords": [
        "personal_kb.db",
        "memguard.db",
        "private_export",
    ],
}


def _payload(
    tool_name: str,
    args: dict,
    *,
    workspaces: list[str] | None = None,
    conv_id: str = "99999999-0000-4000-8000-000000000000",
) -> dict:
    return {
        "conversationId": conv_id,
        "workspacePaths": workspaces if workspaces is not None else ["/path/to/other-project"],
        "toolCall": {
            "name": tool_name,
            "args": args,
        },
    }


def test_01_allowlisted_workspace_exact_match():
    p = _payload(
        "call_mcp_tool",
        {"ServerName": "personal-kb", "ToolName": "search_memory", "Arguments": {"query": "test"}},
        workspaces=["/path/to/personal-workspace"],
    )
    assert evaluate_hook(p, BASE_CFG) == {"decision": "allow"}


def test_02_allowlisted_workspace_nested_subdir():
    p = _payload(
        "call_mcp_tool",
        {"ServerName": "personal-kb", "ToolName": "kb_overview", "Arguments": {}},
        workspaces=[r"D:\workspace\allowed-kb\subdir\nested"],
    )
    assert evaluate_hook(p, BASE_CFG) == {"decision": "allow"}


def test_03_allowlisted_workspace_prefix_boundary_not_fooled():
    p = _payload(
        "call_mcp_tool",
        {"ServerName": "personal-kb", "ToolName": "kb_overview", "Arguments": {}},
        workspaces=["/path/to/personal-workspace-evil"],
    )
    res = evaluate_hook(p, BASE_CFG)
    assert res["decision"] == "force_ask"


def test_04_allowlisted_conversation_uuid_case_insensitive():
    p = _payload(
        "call_mcp_tool",
        {"ServerName": "memguard-rag", "ToolName": "search_memory", "Arguments": {"query": "hi"}},
        workspaces=["/path/to/untrusted-workspace"],
        conv_id="11111111-2222-4333-8444-555555555555".upper(),
    )
    assert evaluate_hook(p, BASE_CFG) == {"decision": "allow"}


def test_05_protected_mcp_call_mcp_tool_blocked():
    p = _payload(
        "call_mcp_tool",
        {"ServerName": "personal-kb", "ToolName": "search_memory", "Arguments": {"query": "secret"}},
    )
    res = evaluate_hook(p, BASE_CFG)
    assert res["decision"] == "force_ask"
    assert "personal-kb" in res["reason"]


def test_06_protected_mcp_read_resource_blocked():
    p = _payload(
        "read_resource",
        {"ServerName": "memguard-rag", "Uri": "kb://overview"},
    )
    res = evaluate_hook(p, BASE_CFG)
    assert res["decision"] == "force_ask"


def test_07_protected_mcp_list_resources_blocked():
    p = _payload(
        "list_resources",
        {"serverName": "personal-kb"},
    )
    res = evaluate_hook(p, BASE_CFG)
    assert res["decision"] == "force_ask"


def test_08_direct_eager_mcp_tool_name_blocked():
    p = _payload(
        "mcp_personal-kb_search_memory",
        {"query": "roadmap"},
    )
    res = evaluate_hook(p, BASE_CFG)
    assert res["decision"] == "force_ask"
    assert "mcp_personal-kb_search_memory" in res["reason"]


def test_09_unrelated_mcp_server_allowed():
    p = _payload(
        "call_mcp_tool",
        {"ServerName": "context7_context7", "ToolName": "query-docs", "Arguments": {"query": "pytest"}},
    )
    assert evaluate_hook(p, BASE_CFG) == {"decision": "allow"}


@pytest.mark.parametrize(
    "uri",
    [
        "file:///path/to/private/notes.md",
        "file://localhost/path/to/private/notes.md",
        "file:///D:/secure/vault/diary.md",
        "file://D:/secure/vault/diary.md",
        "file://localhost/D:/secure/vault/diary.md",
    ],
)
def test_10_file_uri_bypass_blocked(uri: str):
    p = _payload("read_file", {"Path": uri})
    res = evaluate_hook(p, BASE_CFG)
    assert res["decision"] == "force_ask"


@pytest.mark.parametrize(
    "encoded_path",
    [
        "file:///D%3A%2Fsecure%2Fvault/diary.md",
        "file:///D%3A/secure/vault/diary.md",
        "file:///path%2Fto%2Fprivate/notes.md",
        "file:///D%253A%252Fsecure%252Fvault/diary.md",  # double-encoded
    ],
)
def test_11_url_encoded_bypass_blocked(encoded_path: str):
    p = _payload("read_file", {"Path": encoded_path})
    res = evaluate_hook(p, BASE_CFG)
    assert res["decision"] == "force_ask"


def test_12_windows_backslashes_and_repeated_slashes_blocked():
    p = _payload(
        "run_command",
        {"CommandLine": r"Get-Content 'D:\\secure\\vault///sub\\file.md'; echo done"},
    )
    res = evaluate_hook(p, BASE_CFG)
    assert res["decision"] == "force_ask"


def test_13_powershell_command_keyword_bypass_blocked():
    p = _payload(
        "run_command",
        {"CommandLine": "python -c \"import sqlite3; sqlite3.connect('personal_kb.db')\""},
    )
    res = evaluate_hook(p, BASE_CFG)
    assert res["decision"] == "force_ask"
    assert "personal_kb.db" in res["reason"]


def test_14_path_prefix_boundary_no_false_positive():
    p = _payload(
        "read_file",
        {"Path": "/path/to/private_public/readme.md"},
    )
    assert evaluate_hook(p, BASE_CFG) == {"decision": "allow"}

    p2 = _payload(
        "read_file",
        {"Path": r"D:\secure\vault_archive\readme.md"},
    )
    assert evaluate_hook(p2, BASE_CFG) == {"decision": "allow"}


def test_15_safe_unrelated_tool_call_allowed():
    p = _payload(
        "read_file",
        {"Path": "/path/to/other-project/README.md"},
    )
    assert evaluate_hook(p, BASE_CFG) == {"decision": "allow"}


@pytest.mark.parametrize(
    ("configured", "expected"),
    [
        ("deny", "deny"),
        ("ask", "ask"),
        ("force_ask", "force_ask"),
        ("invalid_mode", "force_ask"),
    ],
)
def test_16_decision_modes(configured: str, expected: str):
    cfg = dict(BASE_CFG, default_decision=configured)
    p = _payload("call_mcp_tool", {"ServerName": "personal-kb", "ToolName": "kb_overview"})
    res = evaluate_hook(p, cfg)
    assert res["decision"] == expected


def test_17_disabled_guard_always_allows():
    cfg = dict(BASE_CFG, enabled=False)
    p = _payload("call_mcp_tool", {"ServerName": "personal-kb", "ToolName": "kb_overview"})
    assert evaluate_hook(p, cfg) == {"decision": "allow"}


def test_18_cli_stdin_config_env_and_invalid_json_fail_open(tmp_path: pathlib.Path):
    import os

    src_dir = str(pathlib.Path(__file__).resolve().parent.parent / "src")
    base_env = dict(os.environ)
    existing_pp = base_env.get("PYTHONPATH", "")
    base_env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{existing_pp}" if existing_pp else src_dir

    cfg_file = tmp_path / "access_control.json"
    cfg_file.write_text(json.dumps(BASE_CFG), encoding="utf-8")

    # 1. Blocked via --config
    blocked_payload = json.dumps(
        _payload("call_mcp_tool", {"ServerName": "personal-kb", "ToolName": "kb_overview"})
    )
    proc = subprocess.run(
        [sys.executable, "-m", "memguard_rag.guard", "--config", str(cfg_file)],
        input=blocked_payload,
        text=True,
        capture_output=True,
        env=base_env,
        check=True,
    )
    assert json.loads(proc.stdout)["decision"] == "force_ask"

    # 2. Allowed via env MEMGUARD_ACCESS_CONTROL
    env = dict(base_env)
    env[ENV_CONFIG_VAR] = str(cfg_file)
    allowed_payload = json.dumps(
        _payload(
            "call_mcp_tool",
            {"ServerName": "personal-kb", "ToolName": "kb_overview"},
            workspaces=["/path/to/personal-workspace"],
        )
    )
    proc2 = subprocess.run(
        [sys.executable, "-m", "memguard_rag.guard"],
        input=allowed_payload,
        text=True,
        capture_output=True,
        env=env,
        check=True,
    )
    assert json.loads(proc2.stdout) == {"decision": "allow"}

    # 3. Invalid JSON fails open cleanly
    proc3 = subprocess.run(
        [sys.executable, "-m", "memguard_rag.guard", "--config", str(cfg_file)],
        input="{not valid json",
        text=True,
        capture_output=True,
        env=base_env,
        check=True,
    )
    assert json.loads(proc3.stdout) == {"decision": "allow"}

    # 4. Empty stdin fails open cleanly
    proc4 = subprocess.run(
        [sys.executable, "-m", "memguard_rag.guard", "--config", str(cfg_file)],
        input="",
        text=True,
        capture_output=True,
        env=base_env,
        check=True,
    )
    assert json.loads(proc4.stdout) == {"decision": "allow"}


def test_19_load_guard_config_from_env(tmp_path: pathlib.Path, monkeypatch):
    cfg_file = tmp_path / "ac.json"
    cfg_file.write_text(json.dumps({"default_decision": "deny"}), encoding="utf-8")
    monkeypatch.setenv(ENV_CONFIG_VAR, str(cfg_file))
    loaded = load_guard_config()
    assert loaded["default_decision"] == "deny"
    assert loaded["enabled"] is True
