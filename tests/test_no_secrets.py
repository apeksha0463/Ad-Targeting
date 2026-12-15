"""Zero leaked secrets: scan every git-tracked text file for credentials."""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

PATTERNS = {
    "AWS access key id": re.compile(r"\b(AKIA|ASIA)[0-9A-Z]{16}\b"),
    "AWS secret key": re.compile(r"aws_secret_access_key\s*[=:]\s*['\"]?[A-Za-z0-9/+=]{40}"),
    "private key": re.compile(r"-----BEGIN (RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"),
    "GitHub token": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b"),
    "Hugging Face token": re.compile(r"\bhf_[A-Za-z0-9]{30,}\b"),
    "Slack token": re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}"),
    "password assignment": re.compile(
        r"(?i)\b(password|passwd|secret|api_key|token)\s*=\s*['\"](?!REPLACE_WITH_)[^'\"\s]{6,}['\"]"),
}
SKIP_SUFFIXES = {".parquet", ".png", ".jpg", ".pkl", ".pt", ".npz", ".zip"}


def tracked_files():
    try:
        out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True,
                             check=True).stdout.split()
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    return [ROOT / f for f in out if Path(f).suffix not in SKIP_SUFFIXES]


def test_no_env_file_tracked():
    names = {p.name for p in tracked_files()}
    assert ".env" not in names
    assert (ROOT / ".env.example").is_file()


def test_env_example_has_only_placeholders_for_secrets():
    for line in (ROOT / ".env.example").read_text().splitlines():
        key, _, val = line.partition("=")
        if any(s in key for s in ("PASSWORD", "TOKEN", "SECRET", "USER")) and not key.startswith("#"):
            v = val.strip()
            assert v == "" or v.startswith("REPLACE_WITH_"), f"{key} must be a placeholder in .env.example"


def test_no_secrets_in_tracked_files():
    hits = []
    for path in tracked_files():
        if not path.is_file() or path.stat().st_size > 5_000_000:
            continue
        try:
            text = path.read_text(errors="ignore")
        except OSError:
            continue
        for name, rx in PATTERNS.items():
            if rx.search(text):
                hits.append(f"{path.relative_to(ROOT)}: {name}")
    assert not hits, hits
