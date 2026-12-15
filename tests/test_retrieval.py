"""retrieval/ tests.

Offline tests always run. Live tests run only when RUN_LIVE_RETRIEVAL=1 and
OpenSearch / Gremlin are reachable (see docker-compose.yml).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import pytest

from data_pipeline import build_day11, fusion, synthetic
from retrieval import ingest_opensearch, neptune_export, verify_opensearch

LIVE = os.environ.get("RUN_LIVE_RETRIEVAL") == "1"


@pytest.fixture(scope="module")
def day11(tmp_path_factory):
    root = tmp_path_factory.mktemp("retr")
    raw = synthetic.write_raw(root / "raw", n_rows=2000, seed=3)
    build_day11.run(raw, root / "day11", fraction=1.0, seed=42, val_fraction=0.1)
    return root


def test_mapping_matches_embedding_dim():
    m = json.loads(ingest_opensearch.MAPPING.read_text())
    props = m["mappings"]["properties"]
    assert props["embedding"]["dimension"] == fusion.EMBED_DIM
    assert props["ad_text"]["type"] == "text"           # BM25 field
    assert m["settings"]["index"]["knn"] is True


def test_docs_follow_mapping(day11):
    ads = pd.read_parquet(day11 / "day11" / "ads.parquet")
    props = set(json.loads(ingest_opensearch.MAPPING.read_text())["mappings"]["properties"])
    doc = next(ingest_opensearch.ad_docs(ads.head(1), "ads"))
    assert set(doc["_source"]) == props                  # mapping is "strict"
    assert len(doc["_source"]["embedding"]) == fusion.EMBED_DIM


def test_hybrid_query_has_bm25_and_knn():
    q = verify_opensearch.hybrid_query("budget product", [0.1] * 64)
    should = q["query"]["bool"]["should"]
    assert "match" in should[0] and "knn" in should[1]


def test_neptune_export_is_train_only(day11):
    d = day11 / "day11"
    m = neptune_export.export(d, day11 / "neptune")
    train = pd.read_parquet(d / "train.parquet")
    users = pd.read_csv(day11 / "neptune" / "vertices_user.csv")
    ads = pd.read_csv(day11 / "neptune" / "vertices_ad.csv")
    assert set(users["~id"]) == {f"user:{u}" for u in train.userid.unique()}
    assert set(ads["~id"]) == {f"ad:{a}" for a in train.adgroup_id.unique()}
    cold = pd.read_parquet(d / "test_cold.parquet").adgroup_id
    assert not set(ads["~id"]) & {f"ad:{a}" for a in cold}
    imp = pd.read_csv(day11 / "neptune" / "edges_impressed.csv")
    assert imp["impressions:Int"].sum() == len(train)
    assert m["vertices"] == sum(len(pd.read_csv(p)) for p in (day11 / "neptune").glob("vertices_*.csv"))


def test_neptune_csv_headers(day11):
    out = day11 / "neptune_h"
    neptune_export.export(day11 / "day11", out)
    for f in out.glob("vertices_*.csv"):
        assert list(pd.read_csv(f, nrows=0).columns[:2]) == ["~id", "~label"]
    for f in out.glob("edges_*.csv"):
        assert list(pd.read_csv(f, nrows=0).columns[:4]) == ["~id", "~from", "~to", "~label"]
    ids = pd.concat([pd.read_csv(f)["~id"] for f in out.glob("*.csv")])
    assert ids.is_unique


def test_export_refuses_time_overlap(day11, tmp_path):
    d = tmp_path / "bad"
    d.mkdir()
    train = pd.read_parquet(day11 / "day11" / "train.parquet")
    train.to_parquet(d / "train.parquet")
    train.head(5).to_parquet(d / "val.parquet")         # val inside train's time range
    with pytest.raises(SystemExit):
        neptune_export.export(d, tmp_path / "out")


@pytest.mark.skipif(not LIVE, reason="set RUN_LIVE_RETRIEVAL=1 with OpenSearch running")
def test_live_opensearch(day11):
    from retrieval import settings
    ads_path = day11 / "day11" / "ads.parquet"
    assert ingest_opensearch.main(["--ads", str(ads_path), "--index", "team1_ads_pytest",
                                   "--recreate"]) == 0
    assert verify_opensearch.main(["--ads", str(ads_path), "--index", "team1_ads_pytest"]) == 0
    settings.opensearch_client().indices.delete(index="team1_ads_pytest")


@pytest.mark.skipif(not LIVE, reason="set RUN_LIVE_RETRIEVAL=1 with Gremlin Server running")
def test_live_gremlin(day11):
    from retrieval import neptune_loader, verify_neptune
    out = day11 / "neptune_live"
    neptune_export.export(day11 / "day11", out)
    neptune_loader.gremlin_load(out, drop_first=True)
    assert verify_neptune.main(["--csv-dir", str(out), "--data-dir", str(day11 / "day11")]) == 0


# ------------------------------------------------------------ hybrid / RRF
from retrieval import candidates, hybrid  # noqa: E402


def test_rrf_fuse_rewards_agreement():
    fused = hybrid.rrf_fuse([["a", "b", "c"], ["c", "a", "d"]], k=4)
    order = [d for d, _, _ in fused]
    assert order[0] == "a" and order[1] == "c"          # in both lists
    assert fused[0][1] == pytest.approx(1 / 61 + 1 / 62)
    assert set(order) == {"a", "b", "c", "d"}


def test_hybrid_queries_have_filters():
    q = hybrid.knn_query([0.0] * 64, 5, filters=[{"term": {"in_train": True}}])
    assert q["query"]["knn"]["embedding"]["filter"]["bool"]["filter"][0]["term"]
    assert hybrid.bm25_query("x", 5)["query"]["match"]["ad_text"]["query"] == "x"


def test_user_query_uses_history_only():
    text, cc = candidates.user_query([5, 5, 7, 0], [9, 0, 9])
    assert text.startswith("category 5") and "brand 9" in text and cc[5] == 2


def test_default_index_has_team_prefix(monkeypatch):
    from retrieval import settings
    monkeypatch.delenv("OPENSEARCH_INDEX", raising=False)
    assert settings.opensearch_index().startswith("team1_")


@pytest.mark.skipif(not LIVE, reason="set RUN_LIVE_RETRIEVAL=1 with OpenSearch running")
def test_live_candidate_recall_on_ui_subset(tmp_path):
    res = candidates.main(["--ui-subset", "--index", "team1_ads_pytest_ui", "--out", str(tmp_path)])
    n = res["indexed_ads"]
    assert res["users_evaluated"] > 20
    assert res["recall"]["rrf"]["@100"] > 100 / n      # beats random
    assert (tmp_path / "candidate_recall.md").exists()
