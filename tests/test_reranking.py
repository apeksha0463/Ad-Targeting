"""reranking/ and app/ tests: propensities >= TAU, frozen contract, skeleton UI."""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from reranking import bias_audit, contract, reranker

ROOT = Path(__file__).resolve().parents[1]
TAU = 0.0005


def test_tau_constant():
    assert bias_audit.TAU == TAU


def test_propensities_json_verified():
    d = json.loads((ROOT / "reranking" / "propensities.json").read_text())
    assert d["tau"] == TAU and d["default"] >= TAU
    vals = np.array(list(d["propensities"].values()))
    assert len(vals) > 0
    assert (vals >= TAU).all(), f"min propensity {vals.min()} < TAU"
    assert (vals <= 1.0).all()


def test_propensities_clip_and_monotone():
    exp = pd.DataFrame({"adgroup_id": [1, 2, 3], "train_impressions": [1, 100, 10_000],
                        "train_clicks": [0, 5, 400]})
    p = bias_audit.propensities(exp)
    assert p[1] == TAU and p[3] == 1.0 and p[1] <= p[2] <= p[3]


def test_gini():
    assert bias_audit.gini([5, 5, 5, 5]) == pytest.approx(0.0)
    assert bias_audit.gini([0, 0, 0, 10]) == pytest.approx(0.75)


def test_audit_runs(tmp_path):
    exp = pd.DataFrame({"adgroup_id": range(50), "train_impressions": np.arange(1, 51),
                        "train_clicks": np.arange(50) // 10})
    exp.to_csv(tmp_path / "exp.csv", index=False)
    bias_audit.main(["--train", str(tmp_path / "none.parquet"),
                     "--exposure", str(tmp_path / "exp.csv"), "--out-dir", str(tmp_path)])
    a = json.loads((tmp_path / "bias_audit.json").read_text())
    assert 0 < a["gini_impressions"] < 1
    d = json.loads((tmp_path / "propensities.json").read_text())
    assert min(d["propensities"].values()) >= TAU


def test_contract_is_frozen():
    c = contract.Candidate(adgroup_id=1, score=0.5)
    with pytest.raises(dataclasses.FrozenInstanceError):
        c.score = 1.0


def test_contract_matches_schema():
    schema = contract.load_schema()
    assert schema["contract_version"] == contract.CONTRACT_VERSION and schema["frozen"]
    for name, fields in schema["types"].items():
        cls = getattr(contract, name)
        assert [f.name for f in dataclasses.fields(cls)] == list(fields), name


def test_reranker_honours_invariants():
    cands = tuple(contract.Candidate(adgroup_id=i, score=s)
                  for i, s in [(1, 0.9), (2, 0.5), (3, 0.4), (4, 0.1)])
    props = {1: 1.0, 2: 0.01, 3: TAU}
    resp = reranker.rerank(contract.RerankRequest(userid=7, candidates=cands, k=3), props, TAU)
    assert resp.contract_version == contract.CONTRACT_VERSION
    assert [i.rank for i in resp.items] == [1, 2, 3]
    assert all(i.propensity >= TAU for i in resp.items)
    scores = [i.final_score for i in resp.items]
    assert scores == sorted(scores, reverse=True)
    json.loads(resp.to_json())
    same = reranker.rerank(contract.RerankRequest(userid=7, candidates=cands, k=4), props, TAU,
                           beta=0.0)
    assert [i.adgroup_id for i in same.items] == [1, 2, 3, 4]


def test_streamlit_skeleton_loads_catalog():
    st_testing = pytest.importorskip("streamlit.testing.v1")
    src = (ROOT / "app" / "streamlit_app.py").read_text()
    assert "@st.cache_data" in src and "def load_catalog" in src
    at = st_testing.AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    assert at.title[0].value.startswith("Ad Targeting")
    assert any(m.label == "Ads in catalog" for m in at.metric)
    assert len(at.dataframe) >= 1


# ---------------------------------------------------------------- policies
from reranking import explain, policies, tradeoff  # noqa: E402


def _cands():
    return pd.DataFrame({
        "adgroup_id": [1, 2, 3, 4, 5, 6],
        "score": [0.9, 0.85, 0.8, 0.5, 0.4, 0.3],
        "cate_id": [7, 7, 7, 8, 9, 7],
        "brand": [1, 1, 2, 3, 0, 1],
        "customer": [100, 100, 100, 200, 300, 100],
        "price": [0.1, 0.1, 0.2, 0.6, 0.9, 0.1],
        "train_impressions": [500, 400, 300, 10, 1, 0],
        "propensity": [1.0, 0.8, 0.6, 0.02, TAU, TAU],
        "clk": [0, 1, 0, 0, 1, 0],
    })


def test_baseline_keeps_model_order():
    top = policies.rerank_frame(_cands(), policies.Policy(), 4, 10_000, 1000)
    assert list(top.adgroup_id) == [1, 2, 3, 4]


def test_mmr_increases_diversity():
    base = policies.rerank_frame(_cands(), policies.Policy(), 3, 10_000, 1000)
    div = policies.rerank_frame(_cands(), policies.Policy(lam=0.3), 3, 10_000, 1000)
    assert div.cate_id.nunique() > base.cate_id.nunique()
    assert div.adgroup_id.iloc[0] == 1          # most relevant ad still first


def test_advertiser_cap():
    top = policies.rerank_frame(_cands(), policies.Policy(cap=1), 3, 10_000, 1000)
    assert top.customer.value_counts().max() == 1


def test_ips_lifts_tail_ads():
    base = policies.rerank_frame(_cands(), policies.Policy(), 6, 10_000, 1000)
    ips = policies.rerank_frame(_cands(), policies.Policy(beta=1.0), 6, 10_000, 1000)
    rank = lambda t, a: list(t.adgroup_id).index(a)
    assert rank(ips, 5) < rank(base, 5)


def test_novelty_is_bounded_and_monotone():
    n = policies.novelty(np.array([0, 10, 1000]), 10_000, 1000)
    assert ((n >= 0) & (n <= 1)).all() and n[0] > n[1] > n[2]


def test_pipeline_honours_contract():
    resp = policies.rerank_pipeline(9, _cands(), policies.Policy("combined", 0.25, 0.1, 0.7, 2),
                                    4, 10_000, 1000)
    assert [i.rank for i in resp.items] == [1, 2, 3, 4]
    assert all(i.propensity >= TAU for i in resp.items)
    scores = [i.final_score for i in resp.items]
    assert scores == sorted(scores, reverse=True)


def test_tradeoff_on_real_subset(tmp_path):
    t, info = tradeoff.run(ROOT / "ui_data", k=10)
    assert info["users"] > 50 and len(t) == len(tradeoff.POLICIES)
    cap1 = t.set_index("policy").loc["cap1"]
    assert cap1.max_per_adv == 1.0
    base = t.set_index("policy").loc["baseline"]
    assert t.set_index("policy").loc["mmr_l0.5"].ILD > base.ILD
    assert t.set_index("policy").loc["ips_b0.5"].tail_share > base.tail_share
    tradeoff.write(t, info, tmp_path)
    assert (tmp_path / "tradeoff.md").exists()


def test_explanations_and_logging(tmp_path):
    ad = {"cate_id": 7, "brand": 0, "customer": 1, "train_impressions": 0,
          "train_clicks": 0, "propensity": TAU}
    why = explain.reasons(ad, base_rank=5, final_rank=2, cate_hist=[7, 7, 3],
                          brand_hist=[], global_ctr=0.05)
    text = " ".join(why)
    assert "category 7 2 times" in text and "New ad" in text and "Moved up 3" in text
    explain.log_event(tmp_path, "feedback", {"userid": 1, "adgroup_id": 2, "feedback": 1})
    rec = json.loads((tmp_path / "feedback.jsonl").read_text().strip())
    assert rec["feedback"] == 1 and "ts" in rec


def test_app_feedback_writes_log(tmp_path, monkeypatch):
    st_testing = pytest.importorskip("streamlit.testing.v1")
    if not (ROOT / "ui_data" / "ui_candidates.parquet").exists():
        pytest.skip("run python -m models.serve_export first")
    monkeypatch.setenv("AD_APP_LOG_DIR", str(tmp_path))
    at = st_testing.AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=90)
    at.run()
    assert not at.exception, at.exception
    assert [t.label for t in at.tabs] == ["Recommendations", "Live retrieval", "Results",
                                          "Bias audit", "Trade-offs", "Logs"]
    tel = [json.loads(l) for l in (tmp_path / "telemetry.jsonl").read_text().splitlines()]
    rec = tel[-1]
    for key in ("impression_id", "user_hash", "model_version", "is_warm", "alpha_eff", "latency_ms"):
        assert key in rec, key
    assert len(rec["shown"]) == 7 and rec["latency_ms"]["total_ms"] > 0
    assert str(rec["user_hash"]) != str(at.session_state["user_Existing user"])   # pseudonymised
    [b for b in at.button if b.label == "Relevant"][0].click().run()
    fb = json.loads((tmp_path / "feedback.jsonl").read_text().splitlines()[-1])
    assert fb["impression_id"] == rec["impression_id"]
    for preset in ("Diverse (MMR)", "Fair to advertisers", "Debias exposure (IPS)", "Balanced"):
        at.radio(key="preset").set_value(preset).run()
        assert not at.exception, preset


def test_app_cold_start_persona_and_non_personalised(tmp_path, monkeypatch):
    st_testing = pytest.importorskip("streamlit.testing.v1")
    if not (ROOT / "ui_data" / "ui_candidates.parquet").exists():
        pytest.skip("run python -m models.serve_export first")
    monkeypatch.setenv("AD_APP_LOG_DIR", str(tmp_path))
    at = st_testing.AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=90)
    at.run()
    at.radio(key="persona").set_value("New user (cold start)").run()
    assert not at.exception
    assert any("New user" in i.value for i in at.info)          # honest cold-start badge
    at.toggle(key="personalised").set_value(False).run()
    assert not at.exception
    at.toggle(key="evaluator").set_value(True).run()
    assert not at.exception and len(at.dataframe) >= 1


# ------------------------------------------------------------- bandit slot
from reranking import bandit  # noqa: E402


def test_thompson_slot_inserts_one_explorable_ad_at_slot_4():
    exp = pd.DataFrame({"adgroup_id": [1, 2, 3, 4, 5, 6], "train_impressions": [1000, 900, 800, 700, 1, 1],
                        "train_clicks": [50, 45, 40, 35, 0, 0]})
    b = bandit.ThompsonSlot.from_exposure(exp)
    ranked = [1, 2, 3, 4]
    new_list, pick = b.apply(ranked, pool=[1, 2, 3, 4, 5, 6, 7], seed=0,
                             is_explorable=bandit.explorable({5: TAU, 6: TAU}, train_ads={1, 2, 3, 4, 5, 6}))
    assert pick in {5, 6, 7} and new_list[3] == pick and len(new_list) == 4
    assert new_list[:3] == [1, 2, 3]


def test_thompson_prefers_arms_that_earn_clicks():
    b = bandit.ThompsonSlot(global_ctr=0.05)
    for _ in range(200):
        b.update(10, clicked=True)
        b.update(11, clicked=False)
    picks = [b.apply([1, 2, 3, 4], [1, 2, 3, 4, 10, 11], lambda a: a >= 10, seed=s)[1] for s in range(50)]
    assert picks.count(10) > 45


def test_thompson_no_arms_keeps_list():
    b = bandit.ThompsonSlot()
    assert b.apply([1, 2, 3, 4], [1, 2, 3, 4], lambda a: True, seed=0) == ([1, 2, 3, 4], None)
