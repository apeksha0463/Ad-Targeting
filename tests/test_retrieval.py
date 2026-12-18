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


@pytest.fixture
def test_namespace(monkeypatch):
    """Live graph tests write and drop ONLY under a throw-away namespace (T9_ / team9_pytest),
    never the real team1 graph that shares the cluster."""
    monkeypatch.setattr(neptune_export, "TEAM_PREFIX", "T9")
    monkeypatch.setattr(neptune_export, "TEAM_NAME", "team9_pytest")
    yield "T9"
    if LIVE:                                   # clean up only the test namespace
        from retrieval import neptune_loader, settings as st_
        g, conn = st_.gremlin_traversal()
        try:
            neptune_loader.drop_team(g, "team9_pytest")
        finally:
            conn.close()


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
    assert set(users["~id"]) == {f"T1_U_{u}" for u in train.userid.unique()}
    warm = ads[~ads["is_cold_start:Bool"]]
    assert set(warm["~id"]) == {f"T1_A_{a}" for a in train.adgroup_id.unique()}
    # cold-start ads exist only as metadata vertices: no impressed edge reaches them
    cold = {f"T1_A_{a}" for a in pd.read_parquet(d / "test_cold.parquet").adgroup_id}
    assert cold and cold <= set(ads.loc[ads["is_cold_start:Bool"], "~id"])
    imp = pd.read_csv(day11 / "neptune" / "edges_impressed.csv")
    assert not cold & set(imp["~to"])
    assert imp["impressions:Int"].sum() == len(train)
    cat = pd.read_csv(day11 / "neptune" / "edges_in_category.csv")
    assert cold <= set(cat["~from"])                     # reachable via category
    assert m["cold_ads"] == len(cold | set(ads.loc[ads["is_cold_start:Bool"], "~id"]))
    assert m["vertices"] == sum(len(pd.read_csv(p)) for p in (day11 / "neptune").glob("vertices_*.csv"))


def test_neptune_ids_follow_team_prefix_rule(day11):
    """Day 11: every vertex AND edge ~id is T1_<ENTITY>_<ID>; every vertex has team=team1."""
    out = day11 / "neptune_ids"
    neptune_export.export(day11 / "day11", out)
    for f in out.glob("*.csv"):
        df = pd.read_csv(f)
        assert df["~id"].astype(str).str.match(r"^T1_(U|A|C|B|ADV|E_[A-Z]+)_\d+$").all(), f.name
        if f.name.startswith("vertices"):
            assert (df["team:String"] == "team1").all(), f.name
        else:
            assert df["~from"].str.startswith("T1_").all() and df["~to"].str.startswith("T1_").all()
    assert neptune_export.parse_vid("T1_ADV_42") == ("advertiser", 42)
    assert neptune_export.vid("user", 101) == "T1_U_101"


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
def test_live_gremlin(day11, test_namespace):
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


def test_export_without_cold(day11):
    m = neptune_export.export(day11 / "day11", day11 / "neptune_nocold", include_cold=False)
    assert m["cold_ads"] == 0


# ------------------------------------------------------ settings / placeholders
from retrieval import graph_recs, settings  # noqa: E402


def test_aws_mode_refuses_placeholders(monkeypatch):
    for k in ("OPENSEARCH_URL", "OPENSEARCH_HOST", "OPENSEARCH_USER", "OPENSEARCH_PASSWORD",
              "NEPTUNE_ENDPOINT"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("OPENSEARCH_MODE", "aws")
    monkeypatch.setenv("NEPTUNE_MODE", "aws")
    with pytest.raises(RuntimeError, match="OPENSEARCH_HOST"):
        settings.opensearch_client()
    with pytest.raises(RuntimeError, match="NEPTUNE_ENDPOINT"):
        settings.neptune_ws_url()
    monkeypatch.setenv("OPENSEARCH_HOST", "search-team1-abc123.ap-south-1.es.amazonaws.com")
    with pytest.raises(RuntimeError, match="OPENSEARCH_USER, OPENSEARCH_PASSWORD"):
        settings.opensearch_client()


def test_aws_mode_builds_course_style_connection(monkeypatch):
    monkeypatch.delenv("OPENSEARCH_URL", raising=False)
    monkeypatch.setenv("OPENSEARCH_MODE", "aws")
    monkeypatch.setenv("OPENSEARCH_HOST", "https://search-team1-abc123.ap-south-1.es.amazonaws.com/")
    monkeypatch.setenv("OPENSEARCH_USER", "team1")
    monkeypatch.setenv("OPENSEARCH_PASSWORD", "not-a-real-password")
    c = settings.opensearch_client()
    conn = c.transport.connection_pool.connections[0]
    assert conn.host == "https://search-team1-abc123.ap-south-1.es.amazonaws.com:443"
    monkeypatch.setenv("NEPTUNE_MODE", "aws")
    monkeypatch.setenv("NEPTUNE_ENDPOINT", "team1.cluster-abc123.ap-south-1.neptune.amazonaws.com")
    assert settings.neptune_ws_url() == \
        "wss://team1.cluster-abc123.ap-south-1.neptune.amazonaws.com:8182/gremlin"


def test_local_mode_defaults(monkeypatch):
    for k in ("OPENSEARCH_URL", "OPENSEARCH_MODE", "NEPTUNE_MODE", "NEPTUNE_ENDPOINT",
              "OPENSEARCH_HOST", "OPENSEARCH_USER", "OPENSEARCH_PASSWORD"):   # nothing configured
        monkeypatch.delenv(k, raising=False)
    conn = settings.opensearch_client().transport.connection_pool.connections[0]
    assert conn.host == "http://localhost:9200"
    assert settings.neptune_ws_url() == "ws://localhost:8182/gremlin"


@pytest.mark.skipif(not LIVE, reason="set RUN_LIVE_RETRIEVAL=1 with Gremlin Server running")
def test_live_graph_recs(day11, monkeypatch, test_namespace):
    from retrieval import neptune_loader
    monkeypatch.setenv("NEPTUNE_MODE", "local")
    out = day11 / "neptune_recs"
    neptune_export.export(day11 / "day11", out)
    neptune_loader.gremlin_load(out, drop_first=True)
    train = pd.read_parquet(day11 / "day11" / "train.parquet")
    user = int(train.userid.value_counts().index[0])
    seen = set(train.loc[train.userid == user, "adgroup_id"])
    cold = set(pd.read_parquet(day11 / "day11" / "test_cold.parquet").adgroup_id)
    g, conn = settings.gremlin_traversal()
    try:
        r = graph_recs.recommend(g, user, top_k=5)
        missing = graph_recs.recommend(g, 10**9, top_k=5)
    finally:
        conn.close()
    assert len(r["peers"]["rows"]) == 5 and f"T9_U_{user}" not in set(r["peers"]["rows"].peer)
    assert len(r["cf"]["rows"]) and not set(r["cf"]["rows"].adgroup_id) & seen
    assert len(r["cold"]["rows"]) and set(r["cold"]["rows"].adgroup_id) <= cold
    assert all("T9_C_" in p for p in r["cold"]["rows"].path)
    assert all(v["rows"].empty for v in missing.values())     # unknown user: no crash


@pytest.mark.skipif(not LIVE, reason="set RUN_LIVE_RETRIEVAL=1 with Gremlin Server running")
def test_live_drop_is_scoped_to_team(day11, monkeypatch, test_namespace):
    """Day 11: never g.V().drop() on the shared cluster. Another team's vertex must survive."""
    from gremlin_python.process.traversal import T
    from retrieval import neptune_loader
    monkeypatch.setenv("NEPTUNE_MODE", "local")
    out = day11 / "neptune_scoped"
    neptune_export.export(day11 / "day11", out)
    neptune_loader.gremlin_load(out, drop_first=True)
    g, conn = settings.gremlin_traversal()
    try:
        g.V("T2_U_1").drop().iterate()
        g.addV("user").property(T.id, "T2_U_1").property("team", "team2").iterate()
        ours = g.V().has("team", "team9_pytest").count().next()
        removed = neptune_loader.drop_team(g)
        assert removed == ours and g.V().has("team", "team9_pytest").count().next() == 0
        assert g.V("T2_U_1").count().next() == 1            # other team untouched
        g.V("T2_U_1").drop().iterate()
    finally:
        conn.close()
