"""Settings must load whatever .env Windows produces, and prefer AWS when real details exist."""
from __future__ import annotations

import pytest

from retrieval import settings

AWS = {"OPENSEARCH_HOST": "search-demo.ap-south-1.es.amazonaws.com",
       "OPENSEARCH_USER": "demo", "OPENSEARCH_PASSWORD": "pw#1"}
KEYS = ["OPENSEARCH_MODE", "OPENSEARCH_URL", "OPENSEARCH_HOST", "OPENSEARCH_USER",
        "OPENSEARCH_PASSWORD", "OPENSEARCH_INDEX", "OPENSEARCH_FORCE_LOCAL"]


@pytest.fixture
def clean_env(monkeypatch, tmp_path):
    for k in KEYS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(settings, "ENV_CANDIDATES", [tmp_path / ".env", tmp_path / ".env.txt"])
    monkeypatch.setattr(settings, "ENV_FILE", tmp_path / ".env")
    yield tmp_path
    for k in KEYS:
        monkeypatch.delenv(k, raising=False)


TEXT = "# comment\nOPENSEARCH_MODE=aws\nOPENSEARCH_INDEX = team1_ads\nOPENSEARCH_PASSWORD=\"pw#1\"\n"


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16"])
def test_env_file_any_windows_encoding(clean_env, encoding):
    (clean_env / ".env").write_bytes(TEXT.encode(encoding))
    assert settings.load_env_files()
    assert settings.env("OPENSEARCH_MODE") == "aws"
    assert settings.env("OPENSEARCH_INDEX") == "team1_ads"
    assert settings.env("OPENSEARCH_PASSWORD") == "pw#1"


def test_env_txt_is_found(clean_env):
    (clean_env / ".env.txt").write_text("OPENSEARCH_MODE=aws\n")
    assert settings.load_env_files() == [str(clean_env / ".env.txt")]
    assert settings.opensearch_mode() == "aws"


def test_real_aws_details_win_over_template_local(clean_env, monkeypatch):
    for k, v in AWS.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("OPENSEARCH_MODE", "local")
    assert settings.opensearch_mode() == "aws"
    monkeypatch.setenv("OPENSEARCH_FORCE_LOCAL", "true")
    assert settings.opensearch_mode() == "local"


def test_placeholders_stay_local(clean_env, monkeypatch):
    monkeypatch.setenv("OPENSEARCH_HOST", "search-team1-xxxx.ap-south-1.es.amazonaws.com")
    monkeypatch.setenv("OPENSEARCH_USER", "REPLACE_WITH_OPENSEARCH_USERNAME")
    assert settings.opensearch_mode() == "local"


def test_save_env_writes_utf8_and_applies(clean_env):
    path = settings.save_env({"OPENSEARCH_MODE": "aws", **AWS})
    raw = (clean_env / ".env").read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf") and b"OPENSEARCH_MODE=aws" in raw
    assert path == str(clean_env / ".env")
    assert settings.opensearch_mode() == "aws" and settings.env("OPENSEARCH_USER") == "demo"
