"""Unit tests for dual-layer PII redaction engine (memguard_rag.pii)."""
from __future__ import annotations

import json
import pathlib

import pytest

from memguard_rag.pii import redact_pii, scan_pii

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
PII_CASES_PATH = REPO_ROOT / "eval" / "pii_cases.json"


# ==============================================================================
# 1. Mainland China 18-digit ID cards
# ==============================================================================


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("身份证：110101199505121234", "身份证：110*************34"),
        ("ID 31010419980228123X confirmed", "ID 310*************3X confirmed"),
        ("ID 31010419980228123x lowercase", "ID 310*************3x lowercase"),
        ("spaced: 110101 19950512 123X ok", "spaced: 110*************3X ok"),
        ("hyphen: 440301-20001231-9876 ok", "hyphen: 440*************76 ok"),
        # ID starting with 62 (Gansu) must be classified as id_card, NOT bank_card
        ("Gansu ID 620102199603150018 done", "Gansu ID 620*************18 done"),
    ],
)
def test_id_card_redaction(raw: str, expected: str):
    assert redact_pii(raw) == expected
    findings = scan_pii(raw)
    assert len(findings) == 1
    assert findings[0]["type"] == "id_card"


@pytest.mark.parametrize(
    "safe_text",
    [
        "bad year 110101189505121234",
        "bad month 110101199513121234",
        "bad day 110101199505321234",
        "bad feb30 110101199502301234",
        "leading zero 010101199505121234",
        "inside hex a110101199505121234f",
        "19 digits 1101011995051212345",
        "order ORD-110101-19950512-1234",
    ],
)
def test_id_card_false_positive_guards(safe_text: str):
    assert redact_pii(safe_text) == safe_text
    assert scan_pii(safe_text) == []


# ==============================================================================
# 2. Mainland China 11-digit mobile phones
# ==============================================================================


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("电话：13812345678", "电话：138****5678"),
        ("tel:+8613987654321", "tel:+86139****4321"),
        ("联系 +86 15812345678 吧", "联系 +86 158****5678 吧"),
        ("联系 +86-18612345678 吧", "联系 +86-186****5678 吧"),
        ("call 138-1234-5678 now", "call 138****5678 now"),
        ("call 138 1234 5678 now", "call 138****5678 now"),
        ("intl +86 138 1234 5678", "intl +86 138****5678"),
        ("intl +86-138-1234-5678", "intl +86-138****5678"),
        ("two phones 13812345678 19900001111", "two phones 138****5678 199****1111"),
    ],
)
def test_mobile_phone_redaction(raw: str, expected: str):
    assert redact_pii(raw) == expected
    findings = scan_pii(raw)
    assert all(f["type"] == "phone" for f in findings)
    assert len(findings) >= 1


@pytest.mark.parametrize(
    "safe_text",
    [
        "10-digit unix ts 1713168000",
        "13-digit unix ms 1713168000123",
        "12-digit number 138123456789",
        "8-digit chat id 13812345",
        "10-digit chat id 1381234567",
        "wechat group 13812345678@chatroom",
        "wechat group upper 18912345678@CHATROOM",
        "date 2026-04-15 and 20260415",
        "ipv4 138.123.45.67 and 192.168.1.1",
        "version v1.13812345678",
        "float 0.13812345678",
        "git sha 4a7f1381234567890abcdef1234567890abcdef0",
        "compound hyphen 123-138-1234-5678",
        "compound hyphen tail 138-1234-5678-90",
        "hotline 400-123-4567",
    ],
)
def test_phone_and_generic_false_positives(safe_text: str):
    assert redact_pii(safe_text) == safe_text
    assert scan_pii(safe_text) == []


# ==============================================================================
# 3. Luhn-valid 16-19 digit bank cards
# ==============================================================================


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        # Luhn-valid 19-digit UnionPay (contiguous, space-grouped, hyphen-grouped)
        ("卡号：6222020200012345670", "卡号：6222********5670"),
        ("卡号：6222 0202 0001 2345 670", "卡号：6222********5670"),
        ("卡号：6222-0202-0001-2345-670", "卡号：6222********5670"),
        # Luhn-valid 16-digit Visa & Mastercard
        ("visa 4532015112830366 ok", "visa 4532********0366 ok"),
        ("visa 4532-0151-1283-0366 ok", "visa 4532********0366 ok"),
        ("mc 5105 1051 0510 5100 ok", "mc 5105********5100 ok"),
    ],
)
def test_bank_card_redaction(raw: str, expected: str):
    assert redact_pii(raw) == expected
    findings = scan_pii(raw)
    assert len(findings) == 1
    assert findings[0]["type"] == "bank_card"


@pytest.mark.parametrize(
    "safe_text",
    [
        # Non-Luhn 19-digit and 16-digit order IDs
        "order 6222020200012345678",
        "order 4532015112830365",
        # Strict alphanumeric boundary rejects prefixes/suffixes
        "ORD6222020200012345670",
        "ORD-6222-0202-0001-2345-670",
        "hex 4532015112830366abcd",
        "too long 62220202000123456700",
        # Unsupported prefix (starts with 12)
        "number 1234567890123452",
    ],
)
def test_bank_card_false_positives(safe_text: str):
    assert redact_pii(safe_text) == safe_text
    assert scan_pii(safe_text) == []


# ==============================================================================
# 4. API secret tokens
# ==============================================================================


@pytest.mark.parametrize(
    "token",
    [
        "sk-proj-TestFixtureToken1234567890abcdef",
        "sk-TestFixtureToken1234567890abcdef",
        "ghp_TestFixture1234567890ABCDEFGH",
        "github_pat_11TESTFIXTURE_0123456789abcdef",
        "AIzaSyTestFixture1234567890abcdefghijkl",
        "AKIAIOSFODNN7EXAMPLE",
    ],
)
def test_secret_token_redaction(token: str):
    text = f"API_KEY={token} please do not share"
    redacted = redact_pii(text)
    assert redacted == "API_KEY=[REDACTED_SECRET] please do not share"
    findings = scan_pii(text)
    assert len(findings) == 1
    assert findings[0]["type"] == "secret"


def test_secret_embedded_digits_not_split():
    # A secret token containing an 11-digit mobile-like run must be masked as a single secret
    tok = "sk-proj-13812345678abcdef0123456789"
    assert redact_pii(tok) == "[REDACTED_SECRET]"
    findings = scan_pii(tok)
    assert len(findings) == 1
    assert findings[0]["type"] == "secret"


def test_idempotency_and_mixed_message():
    msg = (
        "联系人手机 +86 138 1234 5678，身份证 110101 19950512 123X，"
        "银行卡 4532-0151-1283-0366，密钥 sk-TestFixtureToken1234567890abcdef，"
        "群号 13812345678@chatroom，时间戳 1713168000123。"
    )
    once = redact_pii(msg)
    twice = redact_pii(once)
    assert once == twice
    assert "+86 138****5678" in once
    assert "110*************3X" in once
    assert "4532********0366" in once
    assert "[REDACTED_SECRET]" in once
    assert "13812345678@chatroom" in once
    assert "1713168000123" in once
    assert scan_pii(once) == []


# ==============================================================================
# 5. External fixture integration (eval/pii_cases.json, auto-loaded when present)
# ==============================================================================


def test_external_pii_cases_if_present():
    if not PII_CASES_PATH.exists():
        pytest.skip("eval/pii_cases.json not present yet")

    import re

    raw = json.loads(PII_CASES_PATH.read_text(encoding="utf-8"))

    # Schema A: {"true_positives": [...], "false_positive_traps": [...]}
    if isinstance(raw, dict) and ("true_positives" in raw or "false_positive_traps" in raw):
        for case in raw.get("true_positives") or []:
            cid = case.get("id", "tp")
            text = case["text"]
            redacted = redact_pii(text)
            redacted_compact = re.sub(r"[\s-]", "", redacted)
            for tok in case.get("sensitive_tokens") or []:
                tok_compact = re.sub(r"[\s-]", "", tok)
                assert tok not in redacted, f"[{cid}] leaked sensitive token {tok!r} in {redacted!r}"
                if len(tok_compact) >= 11:
                    assert tok_compact not in redacted_compact, f"[{cid}] leaked compact token {tok!r}"
            assert redact_pii(redacted) == redacted, f"[{cid}] redaction not idempotent"

        for case in raw.get("false_positive_traps") or []:
            cid = case.get("id", "fp")
            text = case["text"]
            redacted = redact_pii(text)
            for keep in case.get("must_preserve") or []:
                assert keep in redacted, f"[{cid}] false-positive mangled {keep!r} -> {redacted!r}"
        return

    # Schema B: list of generic case dicts
    cases = raw if isinstance(raw, list) else list(raw.get("cases") or raw.get("items") or [])
    if not cases:
        pytest.skip("eval/pii_cases.json has no cases")

    for idx, case in enumerate(cases):
        cid = case.get("id", f"case_{idx}")
        text = case.get("input") if "input" in case else case.get("text", "")
        redacted = redact_pii(text)
        findings = scan_pii(text)

        if "expected" in case:
            assert redacted == case["expected"], f"[{cid}] mismatch"
        elif "expected_redacted" in case:
            assert redacted == case["expected_redacted"], f"[{cid}] mismatch"

        if "should_redact" in case:
            if case["should_redact"]:
                assert redacted != text, f"[{cid}] expected redaction but text unchanged"
                assert len(findings) >= 1, f"[{cid}] expected scan_pii findings"
            else:
                assert redacted == text, f"[{cid}] false positive redaction: {redacted!r}"
                assert findings == [], f"[{cid}] unexpected scan_pii findings: {findings}"

        assert redact_pii(redacted) == redacted, f"[{cid}] redaction not idempotent"
