"""Skeleton Streamlit UI for the ad-targeting capstone (Day 11).

    streamlit run app/streamlit_app.py

Loads the ad catalog once through @st.cache_data, lets you pick a test user,
scores that user's logged candidate ads with the MostPop exposure prior and
reranks them through the frozen reranking contract. Model-backed scores
replace the prior on Days 12-14.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reranking.contract import CONTRACT_VERSION, Candidate, RerankRequest  # noqa: E402
from reranking.reranker import load_propensities, rerank  # noqa: E402

UI_DATA = ROOT / "ui_data"
CATALOG_COLS = ["adgroup_id", "cate_id", "campaign_id", "customer", "brand", "price", "ad_text"]


@st.cache_data(show_spinner="Loading ad catalog...")
def load_catalog(data_dir: str = str(UI_DATA)) -> pd.DataFrame:
    """Ad catalog: metadata + text from the UI subset, train exposure for every train ad."""
    d = Path(data_dir)
    rows = pd.read_parquet(d / "ui_test_subset.parquet")
    meta = rows.drop_duplicates("adgroup_id")[CATALOG_COLS]
    exp = pd.read_parquet(d / "ad_exposure.parquet")
    cat = meta.merge(exp, on="adgroup_id", how="left")
    cat[["train_impressions", "train_clicks"]] = (
        cat[["train_impressions", "train_clicks"]].fillna(0).astype("int64"))
    cat["in_train"] = cat.train_impressions > 0
    return cat.reset_index(drop=True)


@st.cache_data
def load_test_rows(data_dir: str = str(UI_DATA)) -> pd.DataFrame:
    cols = ["row_id", "userid", "adgroup_id", "clk", "pid", "age_level", "final_gender_code",
            "hist_len"]
    return pd.read_parquet(Path(data_dir) / "ui_test_subset.parquet", columns=cols)


@st.cache_data
def global_ctr(data_dir: str = str(UI_DATA)) -> float:
    exp = pd.read_parquet(Path(data_dir) / "ad_exposure.parquet")
    return float(exp.train_clicks.sum() / exp.train_impressions.sum())


def mostpop_score(cat: pd.DataFrame, prior: float, alpha: float = 20.0) -> pd.Series:
    """Smoothed train CTR (unseen ads fall back to the global CTR)."""
    return (cat.train_clicks + alpha * prior) / (cat.train_impressions + alpha)


def main():
    st.set_page_config(page_title="Ad Targeting", layout="wide")
    st.title("Ad Targeting: skeleton UI")
    st.caption(f"Day 11 skeleton · reranking contract v{CONTRACT_VERSION}")

    catalog = load_catalog()
    rows = load_test_rows()
    c1, c2, c3 = st.columns(3)
    c1.metric("Ads in catalog", f"{len(catalog):,}")
    c2.metric("Cold ads (not in train)", f"{int((~catalog.in_train).sum()):,}")
    c3.metric("Test users", f"{rows.userid.nunique():,}")

    counts = rows.groupby("userid").adgroup_id.nunique().sort_values(ascending=False, kind="stable")
    with st.sidebar:
        user = st.selectbox("User (most candidate ads first)", counts.index.tolist(),
                            format_func=lambda u: f"{u}  ({counts[u]} ads)")
        k = st.slider("Top k", 1, 20, 10)
        beta = st.slider("Exposure debiasing (beta, 0 = model order)", 0.0, 1.0, 0.0, 0.1)

    cand = rows[rows.userid == user].merge(catalog, on="adgroup_id", how="left")
    cand["score"] = mostpop_score(cand, global_ctr())
    req = RerankRequest(
        userid=int(user), k=int(k),
        candidates=tuple(Candidate(adgroup_id=int(r.adgroup_id), score=float(r.score),
                                   cate_id=int(r.cate_id), customer=int(r.customer),
                                   brand=int(r.brand), price=float(r.price))
                         for r in cand.drop_duplicates("adgroup_id").itertuples()))
    props, default = load_propensities()
    resp = rerank(req, props, default, beta=beta)

    st.subheader(f"Top {len(resp.items)} ads for user {user}")
    out = pd.DataFrame([i.__dict__ for i in resp.items]).merge(
        cand.drop_duplicates("adgroup_id")[["adgroup_id", "ad_text", "in_train", "clk"]],
        on="adgroup_id", how="left")
    st.dataframe(out, width="stretch", hide_index=True)

    with st.expander("Catalog sample"):
        st.dataframe(catalog.head(50), width="stretch", hide_index=True)


main()
