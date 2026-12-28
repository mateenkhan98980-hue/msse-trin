"""Fail if a token-like string is present anywhere in the repo. Run before every push."""
import re
import sys
from pathlib import Path

PATTERN = re.compile(r"hf_[A-Za-z0-9]{30,}|ghp_[A-Za-z0-9]{36,}|github_pat_\w{50,}|AKIA[0-9A-Z]{16}|AIza[\w-]{35}")
FAKE = {"AKIAIOSFODNN7REALKEY"}  # dummy key used by the notebooks' self-test
root = Path(__file__).resolve().parent.parent
bad = [p for p in root.rglob("*")
       if p.is_file() and ".git" not in p.parts and set(PATTERN.findall(p.read_text(errors="ignore"))) - FAKE]
for p in bad:
    print("SECRET FOUND:", p.relative_to(root))
print("FAILED" if bad else "OK: no tokens found")
sys.exit(1 if bad else 0)
