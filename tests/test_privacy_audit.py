"""Pytest wrapper around scripts/audit_privacy.py to guarantee zero real-data leaks in CI."""
from __future__ import annotations

import pathlib
import subprocess
import sys
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
AUDIT_SCRIPT = REPO_ROOT / "scripts" / "audit_privacy.py"


@unittest.skipUnless(AUDIT_SCRIPT.exists(), "audit_privacy.py not present")
class TestPrivacyAudit(unittest.TestCase):
    def test_repo_passes_privacy_audit(self):
        proc = subprocess.run(
            [sys.executable, str(AUDIT_SCRIPT)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Privacy audit failed!\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )


if __name__ == "__main__":
    unittest.main()
