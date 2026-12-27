"""Repository privacy & leak audit script for MemGuard-RAG.

Scans tracked and non-ignored files in the repository to prevent accidental leaks of:
1. Committed SQLite database binaries (*.db, *.sqlite*, *-wal, *-shm, *-journal)
2. Real personal Windows user profile paths (e.g. C:\\Users\\<real_name>)
3. Real personal local drive workspace paths outside generic/placeholder examples
4. Unredacted API secrets (sk-*, ghp_*, github_pat_*, AIza*, AKIA*) outside test fixtures
5. Optional private blocklist terms provided externally via ``--blocklist`` or
   ``MEMGUARD_PRIVACY_BLOCKLIST`` (never hardcoded in the repository).

Exit code:
    0 -> Repository is clean
    1 -> One or more privacy/leak findings detected
"""
from __future__ import annotations

import argparse
import os
import pathlib
import re
import subprocess
import sys
from typing import Iterable

ENV_BLOCKLIST_VAR = "MEMGUARD_PRIVACY_BLOCKLIST"

DB_SUFFIXES = {".db", ".sqlite", ".sqlite3", ".db-wal", ".db-shm", ".db-journal"}

SKIP_DIR_NAMES = {
    ".git",
    ".venv",
    "venv",
    "env",
    "models",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "node_modules",
    "dist",
    "build",
}

PLACEHOLDER_USERNAMES = {
    "user",
    "username",
    "yourname",
    "you",
    "name",
    "alice",
    "bob",
    "example",
    "runner",
    "me",
}

SECRET_EXEMPT_EXACT = {
    "eval/pii_cases.json",
    "tests/test_pii.py",
    "synthetic/generate_dataset.py",
}
SECRET_EXEMPT_PREFIXES = ("synthetic/data/",)

_WIN_USER_PATH_RE = re.compile(r"(?i)\b[a-z]:[/\\]users[/\\]([a-z0-9._-]+)")
_PERSONAL_DRIVE_PATH_RE = re.compile(
    r"(?i)\b[c-z]:[/\\](?:gemini|dsh)[/\\](?!memguard-rag\b)([a-z0-9._-]+)"
)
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


def _list_repo_files(root: pathlib.Path) -> list[pathlib.Path]:
    """Return tracked and non-ignored files via git when available, else directory walk."""
    if (root / ".git").exists():
        proc = subprocess.run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
            cwd=str(root),
            capture_output=True,
            check=False,
        )
        if proc.returncode == 0:
            out: list[pathlib.Path] = []
            for raw in proc.stdout.split(b"\x00"):
                if not raw:
                    continue
                rel = raw.decode("utf-8", errors="replace")
                fp = root / rel
                if fp.is_file():
                    out.append(fp)
            return sorted(out)

    files: list[pathlib.Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        cur = pathlib.Path(dirpath)
        rel_dir = cur.relative_to(root).as_posix()
        dirnames[:] = [
            d
            for d in dirnames
            if d not in SKIP_DIR_NAMES
            and not d.endswith(".egg-info")
            and not (rel_dir == "eval" and d == "results")
        ]
        for fname in filenames:
            fp = cur / fname
            rel_posix = fp.relative_to(root).as_posix()
            # Mirror .gitignore local scratch exclusions in non-git mode
            if rel_posix.startswith("data/") and _is_db_file(fp):
                continue
            if rel_posix in {"config/policy.yaml", "config/access_control.json", "config/hooks.json"}:
                continue
            files.append(fp)
    return sorted(files)


def _is_db_file(path: pathlib.Path) -> bool:
    name_l = path.name.lower()
    if path.suffix.lower() in DB_SUFFIXES:
        return True
    return any(name_l.endswith(suf) for suf in DB_SUFFIXES)


def _is_binary_bytes(sample: bytes) -> bool:
    return b"\x00" in sample


def _is_secret_exempt(rel_posix: str) -> bool:
    if rel_posix in SECRET_EXEMPT_EXACT:
        return True
    return any(rel_posix.startswith(pref) for pref in SECRET_EXEMPT_PREFIXES)


def _load_blocklist(path: pathlib.Path | None) -> list[str]:
    if path is None:
        return []
    if not path.exists():
        raise FileNotFoundError(f"Blocklist file not found: {path}")
    terms: list[str] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        item = line.strip()
        if not item or item.startswith("#"):
            continue
        terms.append(item)
    return terms


def audit_repository(
    root: pathlib.Path,
    blocklist_terms: Iterable[str] = (),
) -> list[str]:
    """Audit ``root`` and return a list of human-readable violation strings."""
    findings: list[str] = []
    blocklist_lower = [(term, term.lower()) for term in blocklist_terms if term]

    for fp in _list_repo_files(root):
        rel_posix = fp.relative_to(root).as_posix()

        # 1. Accidental database binaries
        if _is_db_file(fp):
            findings.append(f"{rel_posix}: [db_binary] SQLite database file must not be committed")
            continue

        try:
            raw = fp.read_bytes()
        except OSError as exc:
            findings.append(f"{rel_posix}: [read_error] {exc}")
            continue

        if _is_binary_bytes(raw[:4096]):
            continue

        text = raw.decode("utf-8", errors="replace")
        secret_exempt = _is_secret_exempt(rel_posix)

        for lineno, line in enumerate(text.splitlines(), start=1):
            # 2. Personal Windows user profile paths
            for m in _WIN_USER_PATH_RE.finditer(line):
                uname = m.group(1).lower()
                if uname not in PLACEHOLDER_USERNAMES:
                    findings.append(
                        f"{rel_posix}:{lineno}: [personal_user_path] matched {m.group(0)!r}"
                    )

            # 3. Private local workspace drive paths
            for m in _PERSONAL_DRIVE_PATH_RE.finditer(line):
                findings.append(
                    f"{rel_posix}:{lineno}: [personal_local_path] matched {m.group(0)!r}"
                )

            # 4. Unredacted API secrets outside explicit test fixtures
            if not secret_exempt:
                for m in _SECRET_RE.finditer(line):
                    tok = m.group(0)
                    preview = f"{tok[:6]}...{tok[-4:]}" if len(tok) > 12 else "[secret]"
                    findings.append(
                        f"{rel_posix}:{lineno}: [unredacted_secret] matched {preview}"
                    )

            # 5. Optional private blocklist terms
            if blocklist_lower:
                line_l = line.lower()
                for orig_term, low_term in blocklist_lower:
                    if low_term in line_l:
                        findings.append(
                            f"{rel_posix}:{lineno}: [blocklist_match] matched private term (len={len(orig_term)})"
                        )

    return findings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit MemGuard-RAG repo for accidental privacy leaks")
    parser.add_argument(
        "--root",
        default=str(pathlib.Path(__file__).resolve().parent.parent),
        help="Repository root directory to scan (default: repo root)",
    )
    parser.add_argument(
        "--blocklist",
        default=os.environ.get(ENV_BLOCKLIST_VAR, "").strip() or None,
        help=f"Optional path to external newline-separated private blocklist (or set {ENV_BLOCKLIST_VAR})",
    )
    args = parser.parse_args(argv)

    root = pathlib.Path(args.root).resolve()
    blocklist_path = pathlib.Path(args.blocklist).resolve() if args.blocklist else None
    terms = _load_blocklist(blocklist_path)
    findings = audit_repository(root, blocklist_terms=terms)

    if findings:
        sys.stderr.write(f"PRIVACY AUDIT FAILED ({len(findings)} finding(s)):\n")
        for f in findings:
            sys.stderr.write(f"  - {f}\n")
        return 1

    print(f"Privacy audit passed cleanly for {root} (0 findings).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
