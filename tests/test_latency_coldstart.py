"""Day 12 / 13 automated gates: per-stage latency budgets and the cold-start
zero-failure contract (never a NaN score or an empty slate for new users / new ads).

Budgets (Day 10 / sample AEC): Stage 1 < 40 ms, Stage 2 < 40 ms, Stage 3 < 20 ms (p95).
Runs on the committed app data (ui_data/: 150 real test users and their Stage-1 pools).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
UI = ROOT / "ui_data"
pytestmark = pytest.mark.skipif(not (UI / "ui_candidates.parquet").exists(),
                                reason="run python -m models.serve_export first")


@pytest.fixture(scope="module")
def served():
    lgb = pytest.importorskip("lightgbm")
    from models.ltr import build_features

    cand = pd.read_parquet(UI / "ui_candidates.parquet")
    users = (pd.read_parquet(UI / "ui_test_subset.parquet").sort_values("event_idx")
             .drop_duplicates("userid").set_index("userid"))
    cand = cand.join(users[["cate_his", "brand_his", "hist_len"]], on="userid")
    cfg = json.loads((UI / "serving_config.json").read_text())
    from models.lgb_io import load_booster
    booster = load_booster(UI / "ltr_serving.txt")
    return cand, users, cfg, booster, build_features


def _p95(ms):
    return float(np.percentile(ms, 95))


def test_stage2_p95_under_40ms(served):
    cand, _, cfg, booster, build = served
    ms = []
    for _, g in cand.groupby("userid"):
        t0 = time.perf_counter()
        booster.predict(build(g, [], cfg["global_ctr"])[0])
        ms.append((time.perf_counter() - t0) * 1000)
    assert _p95(ms) < 40, f"Stage-2 p95 {_p95(ms):.1f} ms"


def test_stage3_p95_under_20ms(served):
    from reranking.bandit import ThompsonSlot, explorable
    from reranking.policies import Policy, rerank_frame

    cand, _, _, booster, build = served
    exp = pd.read_parquet(UI / "ad_exposure.parquet")
    prior = ThompsonSlot.from_exposure(exp)
    props = json.loads((ROOT / "reranking" / "propensities.json").read_text())["propensities"]
    is_expl = explorable({int(k): v for k, v in props.items()}, set(exp.adgroup_id))
    policy = Policy("balanced", beta=0.25, gamma=0.1, lam=0.7, cap=2)
    ms = []
    for _, g in cand.groupby("userid"):
        g = g.assign(score=g.model_score, propensity=g.adgroup_id.astype(str).map(props).fillna(5e-4))
        t0 = time.perf_counter()
        top = rerank_frame(g, policy, 7, float(exp.train_impressions.sum()), len(exp))
        prior.apply(top.adgroup_id.tolist(), g.adgroup_id.tolist(), is_expl, seed=0)
        ms.append((time.perf_counter() - t0) * 1000)
    assert _p95(ms) < 20, f"Stage-3 p95 {_p95(ms):.1f} ms"


def test_cold_start_users_and_ads_get_finite_scores_and_full_slates(served):
    from reranking.policies import Policy, rerank_frame

    cand, users, cfg, booster, build = served
    new_users = users.index[~users.user_in_train.astype(bool)]
    assert len(new_users) >= 2, "sample must contain cold-start users"
    new_ad_rows = cand[~cand.in_train.astype(bool)]
    assert len(new_ad_rows) > 0, "pools must contain cold-start ads"
    for u in list(new_users)[:10]:
        g = cand[cand.userid == u]
        assert len(g) >= 7, f"new user {u} has an under-filled pool"
        s = booster.predict(build(g, [], cfg["global_ctr"])[0])
        assert np.isfinite(s).all()
        top = rerank_frame(g.assign(score=s, propensity=5e-4), Policy(), 7, 1e6, 1000)
        assert len(top) == 7
    s = booster.predict(build(new_ad_rows, [], cfg["global_ctr"])[0])
    assert np.isfinite(s).all()


@pytest.mark.skipif(os.environ.get("RUN_LIVE_RETRIEVAL") != "1",
                    reason="set RUN_LIVE_RETRIEVAL=1 with OpenSearch + Gremlin running")
def test_live_stage1_p95_under_40ms():
    """Stage 1 on the live local stand-ins: OpenSearch msearch in parallel with Neptune."""
    from concurrent.futures import ThreadPoolExecutor

    from retrieval import candidates as cand_mod
    from retrieval import graph_recs, hybrid, settings
    from retrieval.neptune_export import vid

    client = settings.opensearch_client()
    index = settings.opensearch_index()
    if not client.indices.exists(index=index):
        pytest.skip(f"index {index} not loaded")
    users = (pd.read_parquet(UI / "ui_test_subset.parquet").sort_values("event_idx")
             .drop_duplicates("userid").head(40))
    g, conn = settings.gremlin_traversal()
    ex = ThreadPoolExecutor(max_workers=1)
    ms = []
    try:
        for r in users.itertuples():
            t0 = time.perf_counter()
            text, _ = cand_mod.user_query(r.cate_his, r.brand_his)
            fut = ex.submit(hybrid.search, client, index, text or None, None, 100, 100)
            graph_recs.three_hop_cf(g, vid("user", r.userid), top_k=50)
            graph_recs.kg_cold_start(g, vid("user", r.userid), top_k=20, with_paths=False)
            fut.result()
            ms.append((time.perf_counter() - t0) * 1000)
    finally:
        conn.close()
    assert _p95(ms) < 40, f"Stage-1 p95 {_p95(ms):.1f} ms"
