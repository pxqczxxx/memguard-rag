"""CJK + English SQLite FTS5 tokenizer with lazy-loaded jieba and overlapping bigrams."""
from __future__ import annotations

import re
import warnings

_JIEBA = None

_TOKEN_SPLIT_RE = re.compile(r"[A-Za-z0-9_.\-+/#]+|[\u4e00-\u9fff\u3400-\u4dbf]+")
_HAS_ALNUM_RE = re.compile(r"[A-Za-z0-9]")
_CAMEL_BOUNDARY_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


def _get_jieba():
    """Lazy-load jieba while suppressing startup noise and Python 3.12+ SyntaxWarnings."""
    global _JIEBA
    if _JIEBA is None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            import jieba

        jieba.setLogLevel(30)  # WARNING only; never pollute MCP stdout/stderr
        _JIEBA = jieba
    return _JIEBA


def _split_code_identifier(seg: str) -> list[str]:
    """Expand mixed code identifiers (camelCase, snake_case, hyphenated) cleanly."""
    tokens: list[str] = []
    seen: set[str] = set()

    def add(tok: str) -> None:
        tl = tok.lower()
        if tl and tl not in seen and _HAS_ALNUM_RE.search(tl):
            seen.add(tl)
            tokens.append(tl)

    add(seg)
    # Also emit camelCase sub-tokens for identifiers like getChatContext -> get, chat, context
    for part in re.split(r"[_\-./+#]+", seg):
        if not part:
            continue
        add(part)
        camel_parts = _CAMEL_BOUNDARY_RE.split(part)
        if len(camel_parts) > 1:
            for cp in camel_parts:
                add(cp)
    return tokens


def tokenize_for_fts(text: str) -> str:
    """Tokenize mixed Chinese + English/code text for SQLite FTS5 ``unicode61``.

    Emits ``jieba.cut_for_search`` terms AND overlapping 2-char CJK bigrams so every
    2+ character Chinese name or phrase matches regardless of word segmentation boundaries.
    """
    if not text:
        return ""
    jb = _get_jieba()
    out: list[str] = []

    for m in _TOKEN_SPLIT_RE.finditer(text):
        seg = m.group(0)
        if seg[0] >= "\u3400":
            words = [w for w in jb.cut_for_search(seg) if w.strip()]
            seen_seg = set(words)
            out.extend(words)
            for i in range(len(seg) - 1):
                bg = seg[i : i + 2]
                if bg not in seen_seg:
                    seen_seg.add(bg)
                    out.append(bg)
        else:
            if not _HAS_ALNUM_RE.search(seg):
                continue
            out.extend(_split_code_identifier(seg))

    return " ".join(out)


_QUERY_STOPWORDS = frozenset(
    {
        "的", "了", "吗", "呢", "啊", "吧", "呀", "在", "是", "有", "和", "与", "或",
        "也", "都", "就", "还", "很", "把", "被", "给", "让", "对", "从", "到", "为",
        "用", "以", "及", "着", "过", "什么", "怎么", "怎样", "如何", "为什么", "为何",
        "哪个", "哪些", "哪里", "哪儿", "多少", "时候", "一下", "有没有", "是否", "能否",
        "可以", "需要", "应该", "关于", "那个", "这个", "这些", "那些", "自己", "我们",
        "你们", "他们", "之前", "当时", "那次", "曾经", "怎么解决", "怎么办",
        "the", "a", "an", "is", "are", "was", "were", "be", "been", "being", "of",
        "in", "on", "at", "to", "for", "with", "by", "from", "as", "into", "about",
        "how", "what", "why", "when", "where", "who", "which", "did", "do", "does",
        "can", "could", "should", "would", "that", "this", "these", "those", "my",
        "our", "your", "i", "we", "you", "it", "and", "or",
    }
)


def _extract_query_terms(raw_query: str) -> list[str]:
    if not raw_query or not raw_query.strip():
        return []
    jb = _get_jieba()
    raw_terms: list[str] = []
    seen: set[str] = set()

    def add_term(t: str) -> None:
        if t and t not in seen:
            seen.add(t)
            raw_terms.append(t)

    for m in _TOKEN_SPLIT_RE.finditer(raw_query):
        seg = m.group(0)
        if seg[0] >= "\u3400":
            words = [w for w in jb.cut(seg) if w.strip()]
            if 2 <= len(seg) <= 6 and any(len(w) == 1 for w in words):
                for i in range(len(seg) - 1):
                    add_term(seg[i : i + 2])
            else:
                for w in words:
                    add_term(w)
        else:
            if not _HAS_ALNUM_RE.search(seg):
                continue
            cleaned = seg.strip(".-/#+").lower()
            if cleaned and _HAS_ALNUM_RE.search(cleaned):
                add_term(cleaned)

    filtered = [t for t in raw_terms if t not in _QUERY_STOPWORDS and not (len(t) == 1 and t >= "\u3400")]
    return filtered if filtered else raw_terms


def build_fts_query(raw_query: str) -> str:
    """Convert a natural-language query into a safe SQLite FTS5 MATCH expression.

    Uses strict ``AND`` for short queries (<= 4 terms) and ``OR`` for longer queries.
    """
    terms = _extract_query_terms(raw_query)
    if not terms:
        return ""
    quoted = [f'"{t}"' for t in terms]
    if len(quoted) <= 4:
        return " AND ".join(quoted)
    return " OR ".join(quoted)


def build_fts_or_query(raw_query: str) -> str:
    """Convert a natural-language query into a recall-oriented FTS5 ``OR`` MATCH expression."""
    terms = _extract_query_terms(raw_query)
    if not terms:
        return ""
    return " OR ".join(f'"{t}"' for t in terms)
