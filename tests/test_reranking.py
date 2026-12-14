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
