"""Dual-layer PII detection and redaction engine.

Designed to be idempotent so it can run safely at both ingest time and query time.
Detects and masks:
- API secret tokens (OpenAI, GitHub PATs, Google AI/Cloud keys, AWS access key IDs)
- 18-digit Mainland China resident ID cards (contiguous or space/hyphen 6-8-4)
- Luhn-valid 16-19 digit bank cards (UnionPay/Visa/Mastercard/Amex prefixes, contiguous or grouped)
- 11-digit Mainland China mobile phone numbers (contiguous, +86 variants, 3-4-4 space/hyphen)

Strictly avoids false positives on Unix timestamps (10/13 digits), 8-10 digit chat IDs,
non-Luhn order numbers, dates, IPv4 addresses, semantic versions, Git SHAs, and
WeChat ``@chatroom`` identifiers.
"""
from __future__ import annotations

import datetime as dt
import re
from typing import Any

# 1. API secrets (highest priority so embedded digits inside secrets are never misclassified)
_SECRET_RE = re.compile(
    r"(?<![A-Za-z0-9_-])"
    r"(?:"
    r"sk-proj-[A-Za-z0-9_-]{20,}(?![A-Za-z0-9_-])"
    r"|sk-[A-Za-z0-9_-]{20,}(?![A-Za-z0-9_-])"
    r"|ghp_[A-Za-z0-9]{20,}(?![A-Za-z0-9])"
    r"|github_pat_[A-Za-z0-9_]{20,}(?![A-Za-z0-9_])"
    r"|AIza[0-9A-Za-z_-]{35}(?![A-Za-z0-9_-])"
    r"|AKIA[0-9A-Z]{16}(?![A-Za-z0-9])"
    r")"
)

# 2. Mainland China 18-digit ID card: contiguous OR space-separated 6 8 4 (or hyphen 6-8-4)
_BIRTH_DATE = r"(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])"
_ID_CARD_RE = re.compile(
    r"(?<![0-9A-Za-z])"
    rf"(?:"
    rf"(?P<c1>[1-9]\d{{5}})(?P<c2>{_BIRTH_DATE})(?P<c3>\d{{3}}[\dXx])"
    rf"|(?P<s1>[1-9]\d{{5}})[ \t]+(?P<s2>{_BIRTH_DATE})[ \t]+(?P<s3>\d{{3}}[\dXx])"
    rf"|(?P<h1>[1-9]\d{{5}})-(?P<h2>{_BIRTH_DATE})-(?P<h3>\d{{3}}[\dXx])"
    rf")"
    r"(?![0-9A-Za-z])"
)

# 3. Bank card candidates (16-19 digits with known BIN prefixes, verified with Luhn check)
_CARD_PREFIX = r"(?:62|4\d|5[1-5]|3[47])"
_BANK_CARD_RE = re.compile(
    r"(?<![0-9A-Za-z_-])"
    r"("
    rf"{_CARD_PREFIX}\d{{14,17}}"
    rf"|{_CARD_PREFIX}\d{{2,4}}(?:[ \t]+\d{{2,6}}){{1,3}}[ \t]+\d{{1,7}}"
    rf"|{_CARD_PREFIX}\d{{2,4}}(?:-\d{{2,6}}){{1,3}}-\d{{1,7}}"
    r")"
    r"(?![0-9A-Za-z_-])"
)

# 4. Mainland China 11-digit mobile phone (contiguous, +86/+86-/+86 , or 3-4-4 space/hyphen)
_PHONE_RE = re.compile(
    r"(?<![0-9A-Za-z+])"
    r"(?P<prefix>\+86[ -]?)?"
    r"(?:"
    r"(?P<hs>1[3-9]\d)(?P<sep>[ -])(?P<ms>\d{4})(?P=sep)(?P<ts>\d{4})"
    r"|(?P<hc>1[3-9]\d)(?P<mc>\d{4})(?P<tc>\d{4})"
    r")"
    r"(?![0-9A-Za-z]|@chatroom\b)",
    re.IGNORECASE,
)


def _luhn_valid(digits: str) -> bool:
    """Return True if ``digits`` (ASCII 0-9) satisfies the Luhn checksum."""
    if not digits or not digits.isdigit():
        return False
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = ord(ch) - 48
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return (total % 10) == 0


def _valid_calendar_date(yyyymmdd: str) -> bool:
    try:
        dt.date(int(yyyymmdd[0:4]), int(yyyymmdd[4:6]), int(yyyymmdd[6:8]))
        return True
    except ValueError:
        return False


def _overlaps_any(start: int, end: int, claimed: list[tuple[int, int]]) -> bool:
    for cs, ce in claimed:
        if start < ce and end > cs:
            return True
    return False


def _find_pii_spans(text: str) -> list[dict[str, Any]]:
    if not text:
        return []

    findings: list[dict[str, Any]] = []
    claimed: list[tuple[int, int]] = []

    def claim(pii_type: str, start: int, end: int, masked: str) -> None:
        claimed.append((start, end))
        findings.append(
            {
                "type": pii_type,
                "match": text[start:end],
                "masked": masked,
                "start": start,
                "end": end,
            }
        )

    # Pass 1: API secrets
    for m in _SECRET_RE.finditer(text):
        s, e = m.span()
        if _overlaps_any(s, e, claimed):
            continue
        claim("secret", s, e, "[REDACTED_SECRET]")

    # Pass 2: 18-digit Mainland China ID card
    for m in _ID_CARD_RE.finditer(text):
        s, e = m.span()
        if _overlaps_any(s, e, claimed):
            continue
        if m.group("h1") is not None:
            # Avoid matching hyphenated sub-sequences inside longer hyphen-delimited codes
            if (s > 0 and text[s - 1] == "-") or (e < len(text) and text[e] == "-"):
                continue
            p1, p2, p3 = m.group("h1"), m.group("h2"), m.group("h3")
        elif m.group("s1") is not None:
            p1, p2, p3 = m.group("s1"), m.group("s2"), m.group("s3")
        else:
            p1, p2, p3 = m.group("c1"), m.group("c2"), m.group("c3")

        if not _valid_calendar_date(p2):
            continue
        digits = f"{p1}{p2}{p3}"
        masked = f"{digits[:3]}*************{digits[-2:]}"
        claim("id_card", s, e, masked)

    # Pass 3: Luhn-valid 16-19 digit bank cards
    for m in _BANK_CARD_RE.finditer(text):
        s, e = m.span()
        if _overlaps_any(s, e, claimed):
            continue
        raw = m.group(1)
        digits = re.sub(r"[ \t-]+", "", raw)
        if not (16 <= len(digits) <= 19):
            continue
        if not _luhn_valid(digits):
            continue
        masked = f"{digits[:4]}********{digits[-4:]}"
        claim("bank_card", s, e, masked)

    # Pass 4: 11-digit Mainland China mobile phones
    for m in _PHONE_RE.finditer(text):
        s, e = m.span()
        if _overlaps_any(s, e, claimed):
            continue
        prefix = m.group("prefix") or ""
        sep = m.group("sep")

        # Reject numeric decimals / semantic versions (e.g. 0.13812345678, v1.13812345678)
        if not prefix and s >= 2 and text[s - 1] == "." and text[s - 2].isdigit():
            continue
        if e + 1 < len(text) and text[e] == "." and text[e + 1].isdigit():
            continue

        # Reject hyphenated phone embedded inside a longer hyphenated number (e.g. 123-138-1234-5678)
        if sep == "-":
            if not prefix and s >= 2 and text[s - 1] == "-" and text[s - 2].isdigit():
                continue
            if e + 1 < len(text) and text[e] == "-" and text[e + 1].isdigit():
                continue

        if m.group("hs") is not None:
            head, tail = m.group("hs"), m.group("ts")
        else:
            head, tail = m.group("hc"), m.group("tc")

        masked = f"{prefix}{head}****{tail}"
        claim("phone", s, e, masked)

    findings.sort(key=lambda item: item["start"])
    return findings


def scan_pii(text: str) -> list[dict[str, Any]]:
    """Scan ``text`` and return non-overlapping PII findings sorted by offset.

    Each finding is a dict with keys: ``type``, ``match``, ``masked``, ``start``, ``end``.
    """
    if not text:
        return []
    return _find_pii_spans(text)


def redact_pii(text: str) -> str:
    """Redact all detected PII tokens in ``text``. Idempotent on already-redacted text."""
    if not text:
        return text
    findings = _find_pii_spans(text)
    if not findings:
        return text

    parts: list[str] = []
    pos = 0
    for item in findings:
        start = item["start"]
        end = item["end"]
        parts.append(text[pos:start])
        parts.append(item["masked"])
        pos = end
    parts.append(text[pos:])
    return "".join(parts)
